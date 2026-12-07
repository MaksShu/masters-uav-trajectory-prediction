"""Explicit training with validation-only selection and epoch-boundary resume."""
import csv
import json
import platform
import random
import time
import warnings
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from .models import build_model, encode_history, encode_target, decode_prediction, trajectory_loss


def _json(path, value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def _metric(pred, target, split):
    error = pred-target
    # Normalized x/y become fractions of frame diagonal, accounting for aspect ratio.
    if 'widths' in split and 'heights' in split:
        sizes = np.stack([split['widths'], split['heights']], -1)
        error = error*sizes[:, None]/np.linalg.norm(sizes, axis=1)[:, None, None]
    ade = np.linalg.norm(error, axis=-1).mean(1)
    groups = np.asarray(split['groups']).astype(str)
    return float(np.mean([ade[groups == group].mean() for group in np.unique(groups)]))


def _rng_state(generator):
    state=np.random.get_state()
    return {'python':random.getstate(),'numpy':{'kind':state[0],'keys':state[1].tolist(),'position':state[2],'gaussian':state[3],'cached':state[4]},'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],'loader':generator.get_state()}


def _restore_rng(state,generator):
    random.setstate(state['python'])
    value=state['numpy']
    np.random.set_state((value['kind'],np.asarray(value['keys'],dtype=np.uint32),value['position'],value['gaussian'],value['cached']))
    torch.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available():
        current_count=torch.cuda.device_count()
        saved_count=len(state['cuda'])
        if current_count != saved_count:
            warnings.warn(f'CUDA device count changed from {saved_count} to {current_count}; training state resumes but exact reproducibility is not guaranteed',RuntimeWarning)
        for index in range(min(current_count,saved_count)):
            torch.cuda.set_rng_state(state['cuda'][index].cpu(),device=index)
        # Extra devices retain train_run's manual_seed_all(seed) initialization.
        # cuda:0 is restored whenever a saved state is available.
    elif state['cuda']:
        warnings.warn('CUDA checkpoint resumed without CUDA; exact reproducibility is not guaranteed',RuntimeWarning)
    generator.set_state(state['loader'].cpu())


def _checkpoint(path, value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,temporary)
    temporary.replace(path)


def _pause_requested(history, should_stop):
    return bool(history) and should_stop is not None and bool(should_stop())


def train_run(config, dataset, output_dir, resume=False, should_stop=None):
    """Fit train, select by validation macro-ADE; never access dataset['test'].

    ade_fde is evaluated on decoded coordinates; mse/smooth_l1 operate in the
    selected target representation. All training must be invoked explicitly.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started=time.perf_counter()
    if (output/'status.json').exists() and not resume: raise FileExistsError(f'Run already exists: {output}')
    if resume:
        if not (output/'last.pth').is_file(): raise FileNotFoundError('Resume requires local last.pth')
        if json.loads((output/'config.json').read_text()) != config: raise ValueError('Resume configuration must exactly match saved configuration')
    def log(message):
        with (output/'training.log').open('a',encoding='utf-8') as stream: stream.write(time.strftime('%Y-%m-%d %H:%M:%S')+' '+message+'\n')
        if config.get('verbose',True): print(message,flush=True)
    log('Resuming training' if resume else 'Starting training')
    _json(output/'config.json', config)
    _json(output/'environment.json', {'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__, 'platform': platform.platform(), 'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'})
    _json(output/'status.json', {'status':'running', 'started_at_unix':time.time()})
    try:
        for key, default in [('epochs',100),('batch_size',64),('patience',15),('gradient_clip',1.),('learning_rate',config.get('lr',.001))]:
            if not np.isfinite(float(config.get(key,default))) or float(config.get(key,default)) <= 0: raise ValueError(f'{key} must be positive')
        for key in ('weight_decay','dropout','fde_lambda','fde_weight','smooth_l1_beta'):
            if key in config and (not np.isfinite(float(config[key])) or float(config[key]) < 0): raise ValueError(f'{key} must be finite and nonnegative')
        for key in ('epochs','batch_size','patience'):
            if int(config.get(key,{'epochs':100,'batch_size':64,'patience':15}[key])) != float(config.get(key,{'epochs':100,'batch_size':64,'patience':15}[key])): raise ValueError(f'{key} must be an integer')
        train, validation = dataset['train'], dataset['validation']
        for split in (train,validation):
            if not np.isfinite(split['X']).all() or not np.isfinite(split['Y']).all(): raise ValueError('Training and validation coordinates must be finite')
        if not len(train['X']) or not len(validation['X']): raise ValueError('Empty train/validation split')
        if set(map(str, train['groups'])) & set(map(str, validation['groups'])): raise ValueError('Train/validation source groups overlap')
        seed = int(config.get('seed', 17))
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        device_name = config.get('device', 'auto')
        device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device_name == 'auto' else device_name)
        environment = json.loads((output/'environment.json').read_text())
        environment.update(requested_device=device_name, actual_device=str(device))
        _json(output/'environment.json',environment)
        model = build_model(config).to(device)
        representation = config.get('representation', 'absolute')
        tensors = TensorDataset(torch.as_tensor(train['X'], dtype=torch.float32), torch.as_tensor(train['Y'], dtype=torch.float32))
        generator=torch.Generator().manual_seed(seed)
        loader = DataLoader(tensors, batch_size=int(config.get('batch_size',64)), shuffle=True, generator=generator, num_workers=0)
        optimizer_name = config.get('optimizer', 'adamw').lower()
        if optimizer_name not in {'adam', 'adamw'}: raise ValueError('Unknown optimizer')
        optimizer_class = torch.optim.AdamW if optimizer_name == 'adamw' else torch.optim.Adam
        optimizer = optimizer_class(model.parameters(), lr=float(config.get('learning_rate', config.get('lr',.001))), weight_decay=float(config.get('weight_decay',0)))
        epochs = int(config.get('epochs',100))
        scheduler_name = config.get('scheduler','plateau')
        if scheduler_name == 'plateau': scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=int(config.get('scheduler_patience',5)), factor=.5)
        elif scheduler_name == 'cosine': scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=max(epochs,1))
        elif scheduler_name == 'none': scheduler = None
        else: raise ValueError('Unknown scheduler')
        best, stale, best_epoch = float('inf'), 0, 0
        history = []; first_epoch=1; previous_duration=0.; best_checkpoint=None
        if resume:
            checkpoint=torch.load(output/'last.pth',map_location='cpu',weights_only=True)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if scheduler is not None: scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            best,stale,best_epoch=checkpoint['best'],checkpoint['stale'],checkpoint['best_epoch']
            best_checkpoint=checkpoint.get('best_checkpoint')
            if best_checkpoint is not None:
                # Restore the committed best if interruption occurred between best/last writes.
                _checkpoint(output/'best.pth',best_checkpoint)
            elif not (output/'best.pth').exists():
                raise ValueError('Resume checkpoint has no recoverable best model')
            history=checkpoint['history']; first_epoch=checkpoint['epoch']+1
            previous_duration=checkpoint.get('duration_s',0.)
            _restore_rng(checkpoint['rng_state'],generator)
        paused=False
        for epoch in range(first_epoch,epochs+1):
            if stale >= int(config.get('patience',15)): break
            if _pause_requested(history,should_stop):
                paused=True
                log('Paused at epoch boundary by session budget')
                break
            epoch_started=time.perf_counter()
            model.train(); total, count = 0., 0
            for x,y in loader:
                x,y = x.to(device),y.to(device)
                augmentation = config.get('augmentation', {})
                if isinstance(augmentation, bool): augmentation = {'translation_std': .05, 'noise_std': .002} if augmentation else {}
                if augmentation.get('translation_std',0):
                    offset = torch.randn((len(x),1,2),device=device)*float(augmentation['translation_std'])
                    x,y = x+offset,y+offset
                if augmentation.get('noise_std',0): x = x+torch.randn_like(x)*float(augmentation['noise_std'])
                optimizer.zero_grad(set_to_none=True)
                predicted = model(encode_history(x,representation))
                if config.get('loss','mse') == 'ade_fde': loss = trajectory_loss(decode_prediction(x,predicted,representation), y, config)
                else: loss = trajectory_loss(predicted,encode_target(x,y,representation),config)
                if not torch.isfinite(loss): raise FloatingPointError('Non-finite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),float(config.get('gradient_clip',1.)),error_if_nonfinite=True)
                optimizer.step()
                total += float(loss.detach())*len(x); count += len(x)
            model.eval(); predictions = []
            with torch.inference_mode():
                for start in range(0,len(validation['X']),int(config.get('batch_size',64))):
                    x = torch.as_tensor(validation['X'][start:start+int(config.get('batch_size',64))],dtype=torch.float32,device=device)
                    predictions.append(decode_prediction(x,model(encode_history(x,representation)),representation).cpu().numpy())
            score = _metric(np.concatenate(predictions),np.asarray(validation['Y']),validation)
            if not np.isfinite(score): raise FloatingPointError('Non-finite validation metric')
            if scheduler_name == 'plateau': scheduler.step(score)
            elif scheduler is not None: scheduler.step()
            history.append({'epoch':epoch,'train_loss':total/count,'validation_macro_ade':score,'lr':optimizer.param_groups[0]['lr'],'duration_s':time.perf_counter()-epoch_started})
            with (output/'history.csv').open('w',newline='') as stream:
                writer = csv.DictWriter(stream,fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
            if score < best:
                best,stale,best_epoch = score,0,epoch
                best_checkpoint={'model_state_dict':{key:value.detach().cpu().clone() for key,value in model.state_dict().items()},'config':config,'epoch':epoch,'validation_macro_ade':score}
                _checkpoint(output/'best.pth',best_checkpoint)
            else: stale += 1
            progress={'epoch':epoch,'epochs':epochs,'train_loss':total/count,'validation_macro_ade':score,'best_epoch':best_epoch,'best_validation_macro_ade':best,'stale_epochs':stale,'epoch_duration_s':time.perf_counter()-epoch_started,'duration_s':previous_duration+time.perf_counter()-started}
            _checkpoint(output/'last.pth',{'model_state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),'scheduler_state_dict':scheduler.state_dict() if scheduler is not None else None,'config':config,'epoch':epoch,'best':best,'best_epoch':best_epoch,'best_checkpoint':best_checkpoint,'stale':stale,'history':history,'rng_state':_rng_state(generator),'duration_s':progress['duration_s']})
            _json(output/'progress.json',progress)
            log(f"epoch={epoch}/{epochs} train_loss={total/count:.9g} validation_macro_ADE={score:.9g} best_epoch={best_epoch} duration_s={progress['epoch_duration_s']:.3f}")
            if stale >= int(config.get('patience',15)): break
        if not best_epoch: raise ValueError('No epochs executed')
        result = {'status':'paused' if paused else 'completed','best_epoch':best_epoch,'validation_macro_ade':best,'epochs_executed':len(history),'selection_split':'validation','metric_units':'frame_diagonal' if 'widths' in validation else 'normalized_coordinates'}
        result['duration_s']=previous_duration+time.perf_counter()-started
        _json(output/'status.json',result)
        (output/'result.txt').write_text('\n'.join(f'{key}: {value}' for key,value in result.items())+'\n',encoding='utf-8')
        log(f"{result['status']} best_epoch={best_epoch} validation_macro_ADE={best:.9g} duration_s={result['duration_s']:.3f}")
        return result
    except Exception as error:
        log(f'Failed {type(error).__name__}: {error}')
        (output/'result.txt').write_text(f'status: failed\nerror: {error}\n',encoding='utf-8')
        _json(output/'status.json',{'status':'failed','error':str(error),'error_type':type(error).__name__})
        raise
