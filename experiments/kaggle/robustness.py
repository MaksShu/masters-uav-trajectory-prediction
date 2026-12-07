"""Evaluate frozen predictors under controlled history corruptions, without fitting."""
import argparse
from pathlib import Path
import numpy as np

from .io import load_splits, read_json
from .baselines import predict_baseline
from .evaluation import corrupt_history, save_evaluation


def conditions():
    return ([dict(name="clean")] +
            [dict(name=f"noise_{sigma}", noise_std=sigma) for sigma in (.001, .0025, .005)] +
            [dict(name=f"dropout_{probability}", dropout_probability=probability) for probability in (.05, .1, .2)] +
            [dict(name=f"gap_{length}", gap_length=length) for length in (2, 5, 10)])


def evaluate_robustness(predict, split, output, hz=30, seed=42, metadata=None):
    sizes = np.column_stack((split['widths'], split['heights']))
    scale = sizes / np.linalg.norm(sizes, axis=1)[:, None]
    results = []
    for condition in conditions():
        name = condition['name']
        # Isotropic noise is specified in fractions of the pixel-frame diagonal.
        encoded = split['X'] * scale[:, None]
        corrupted, valid = corrupt_history(encoded, **{k:v for k,v in condition.items() if k != 'name'},
                                            max_gap=int(.25*hz), seed=seed)
        corrupted = corrupted / scale[:, None]
        predictions = np.full_like(split['Y'], np.nan, dtype=np.float64)
        if valid.any():
            predictions[valid] = predict(corrupted[valid], np.flatnonzero(valid))
        results.append(save_evaluation(Path(output)/name, split['Y'], predictions, split['groups'],
                                       split['window_ids'], dict(metadata or {}, corruption=name, seed=seed),
                                       split['widths'], split['heights']))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', choices=('cv','ca','ctrv','imm','checkpoint'), default='cv')
    parser.add_argument('--checkpoint')
    parser.add_argument('--L', type=int, default=30)
    parser.add_argument('--H', type=int, default=60)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split', choices=('validation','test'), default='validation')
    parser.add_argument('--allow-test', action='store_true')
    args = parser.parse_args(argv)
    if args.split == 'test' and not args.allow_test:
        parser.error('Explicit --allow-test required')
    hz = float(read_json(args.manifest)['hz'])
    split = load_splits(args.manifest, args.L, args.H, splits=(args.split,))[args.split]
    if args.model == 'checkpoint':
        if not args.checkpoint:
            parser.error('--checkpoint required')
        import torch
        from .models import build_model, encode_history, decode_prediction
        checkpoint = Path(args.checkpoint)
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        config = state['config']
        if config['L'] != args.L or config['H'] != args.H or config['model_hz'] != hz:
            raise ValueError('Checkpoint dimensions/frequency mismatch')
        if read_json(checkpoint.parent/'dataset_manifest.json')['sha256'] != read_json(args.manifest)['sha256']:
            raise ValueError('Checkpoint dataset version mismatch')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = build_model(config).to(device).eval()
        model.load_state_dict(state['model_state_dict'])
        representation = config.get('representation','absolute')
        def predict(x, indices):
            batches = []
            with torch.inference_mode():
                for start in range(0,len(x),64):
                    history = torch.as_tensor(x[start:start+64],dtype=torch.float32,device=device)
                    batches.append(decode_prediction(history,model(encode_history(history,representation)),representation).cpu().numpy())
            return np.concatenate(batches)
    else:
        def predict(x, indices):
            result = np.full((len(x),args.H,2),np.nan,dtype=float)
            for row,(history,i) in enumerate(zip(x,indices)):
                try:
                    result[row] = predict_baseline(args.model, history, args.H, hz, split['widths'][i], split['heights'][i])
                except (ValueError,np.linalg.LinAlgError,FloatingPointError):
                    pass  # Coverage retains failed forecasts; do not silently remove their windows.
            return result
    metadata = dict(config,source_experiment=config.get('experiment')) if args.model=='checkpoint' else dict(model=args.model)
    metadata.update(experiment='robustness',L=args.L,H=args.H,split=args.split,input_source='publisher_gt',
                    dataset_sha256=read_json(args.manifest)['sha256'])
    evaluate_robustness(predict, split, args.output, hz, args.seed, metadata)
    print('Robustness evaluation completed; no training performed')


if __name__ == '__main__':
    main()
