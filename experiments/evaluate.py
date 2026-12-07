"""Compare predictors on identical held-out histories and pixel-scaled targets."""
import argparse
import json
from pathlib import Path
import numpy as np
from App.config.settings import AppConfig
from App.predictors.transformer import TransformerPredictor
from App.predictors.imm import IMMPredictor
from App.services.metrics_service import trajectory_metrics
from experiments.data import load_manifest


def evaluate(manifest, checkpoint, output, width, height, hz=30):
    if width <= 0 or height <= 0 or hz <= 0:
        raise ValueError("Frame dimensions and Hz must be positive")
    data, _ = load_manifest(manifest)
    histories, futures = data["test"]
    config = AppConfig(history_points=histories.shape[1], forecast_points=futures.shape[1], model_hz=hz)
    predictors = {"transformer": TransformerPredictor(checkpoint, "auto", histories.shape[1], futures.shape[1], hz),
                  "imm": IMMPredictor(config)}
    results = {"units": "pixels", "width": width, "height": height, "model_hz": hz,
               "samples": len(histories), "rmse_definition": "root mean squared coordinate error"}
    target_pixels = futures * [width, height]
    for name, predictor in predictors.items():
        predicted = np.asarray([predictor.predict(history, width, height) for history in histories])
        results[name] = trajectory_metrics(target_pixels, predicted)
    Path(output).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--hz", type=float, default=30)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.manifest, args.checkpoint, args.output, args.width, args.height, args.hz), indent=2))
