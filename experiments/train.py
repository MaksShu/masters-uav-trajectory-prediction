"""python -m experiments.train manifest.json --output experiment_directory"""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from App.predictors.device import select_device
from App.predictors.transformer import TransformerTrajectoryPredictor
from experiments.data import load_manifest
from experiments.representation import encode


def train(manifest_path, output, *, epochs=100, patience=10, batch_size=64,
          representation="absolute", loss_name="mse", seed=42, device="auto", model_hz=30.0):
    if min(epochs, patience, batch_size) < 1 or model_hz <= 0:
        raise ValueError("Training counts and model_hz must be positive")
    data, manifest = load_manifest(manifest_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = select_device(device)
    train_x, train_y = data["train"]
    model = TransformerTrajectoryPredictor(train_x.shape[1], train_y.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loaders = {}
    for split in ("train", "validation"):
        x, y = encode(*data[split], representation)
        loaders[split] = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                                    batch_size=batch_size, shuffle=split == "train")
    config = {"representation": representation, "loss": loss_name, "seed": seed,
              "epochs": epochs, "patience": patience, "batch_size": batch_size,
              "device": device, "model_hz": model_hz,
              "input_len": train_x.shape[1], "pred_len": train_y.shape[1]}
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    best, stale, history = float("inf"), 0, []
    def loss_function(predicted, target):
        if loss_name == "mse":
            return torch.nn.functional.mse_loss(predicted, target)
        if loss_name == "smooth_l1":
            return torch.nn.functional.smooth_l1_loss(predicted, target)
        if loss_name != "ade_fde":
            raise ValueError("Unknown loss")
        delta = predicted - target
        if representation == "velocity":
            delta = delta.cumsum(dim=1)
        distances = torch.linalg.vector_norm(delta, dim=-1)
        return distances.mean() + distances[:, -1].mean()
    for epoch in range(epochs):
        record = {"epoch": epoch + 1}
        for split, loader in loaders.items():
            model.train(split == "train")
            total, count = 0.0, 0
            with torch.set_grad_enabled(split == "train"):
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    loss = loss_function(model(x), y)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss")
                    if split == "train":
                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    total += float(loss.detach().cpu()) * len(x)
                    count += len(x)
            record[split] = total / count
        history.append(record)
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if record["validation"] < best:
            best, stale = record["validation"], 0
            torch.save({"model_state_dict": model.state_dict(), "config": config,
                        "epoch": epoch + 1, "validation_loss": best}, output / "best.pth")
        else:
            stale += 1
        if stale >= patience:
            break
    return output / "best.pth"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--representation", choices=("absolute", "relative", "velocity"), default="absolute")
    parser.add_argument("--loss", choices=("mse", "smooth_l1", "ade_fde"), default="mse")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model-hz", type=float, default=30)
    args = parser.parse_args()
    print(train(args.manifest, args.output, epochs=args.epochs, patience=args.patience,
                representation=args.representation, loss_name=args.loss, device=args.device,
                model_hz=args.model_hz))


if __name__ == "__main__":
    main()
