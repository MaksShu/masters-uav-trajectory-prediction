"""Deterministic experiment definitions; planning performs no model training."""

import hashlib
import json
import random


BASE = dict(
    model="transformer",
    L=30,
    H=60,
    hidden_size=128,
    num_layers=3,
    num_heads=4,
    ff_ratio=2,
    dropout=0.2,
    positional_encoding="sinusoidal",
    pooling="mean",
    output_mode="nar",
    representation="absolute",
    loss="mse",
    optimizer="adamw",
    lr=1e-4,
    weight_decay=0.01,
    batch_size=64,
    epochs=150,
    patience=15,
    gradient_clip=1.0,
    scheduler="none",
    model_hz=30.0,
    augmentation={},
    seed=42,
)


def run_id(config):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[
        :12
    ]
    return f"{config['experiment']}_{config['variant']}_L{config['L']}_H{config['H']}_s{config['seed']}_{digest}"


def make_suite(name, seeds=(17, 42, 73), trials=30):
    variants = []
    if name == "baseline":
        variants = [
            (model, {"model": model})
            for model in ("transformer", "gru", "lstm", "tcn", "mlp")
        ]
    elif name == "lh":
        variants = [
            (model, {"model": model, "L": L, "H": H})
            for model in ("transformer", "gru")
            for L in (10, 20, 30, 60)
            for H in (15, 30, 60, 90)
        ]
    elif name == "ablation":
        variants = [
            ("full", {}),
            ("no_position", {"positional_encoding": "none"}),
            ("no_attention", {"attention": False}),
            ("relative", {"representation": "relative"}),
            ("velocity", {"representation": "velocity"}),
            ("last_pooling", {"pooling": "last"}),
            ("no_dropout", {"dropout": 0.0}),
            (
                "augmentation",
                {"augmentation": {"translation_std": 0.02, "noise_std": 0.001}},
            ),
            ("autoregressive", {"output_mode": "ar"}),
        ]
    elif name == "architecture":
        variants = [("reference", {})]
        for key, values in (
            ("hidden_size", (32, 64, 256)),
            ("num_layers", (1, 2, 4)),
            ("num_heads", (2, 8)),
            ("ff_ratio", (4,)),
        ):
            variants.extend((f"{key}_{value}", {key: value}) for value in values)
        variants.append(("learned_position", {"positional_encoding": "learnable"}))
    elif name == "search":
        rng = random.Random(20261023)
        # Trial randomness never uses or looks at held-out outcomes.
        for trial in range(trials):
            model = ("transformer", "gru")[trial % 2]
            loss = rng.choice(("mse", "smooth_l1", "ade_fde"))
            variants.append(
                (
                    f"trial_{trial:03d}",
                    dict(
                        model=model,
                        lr=10 ** rng.uniform(-5, -3),
                        batch_size=rng.choice((32, 64, 128)),
                        weight_decay=rng.choice((0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)),
                        dropout=rng.choice((0.0, 0.1, 0.2, 0.3)),
                        loss=loss,
                        fde_lambda=rng.choice((0.25, 0.5, 1.0, 2.0)),
                        scheduler=rng.choice(("none", "plateau", "cosine")),
                        gradient_clip=rng.choice((0.5, 1.0, 5.0)),
                    ),
                )
            )
    else:
        raise ValueError(f"Unknown suite {name}")
    return [
        dict(BASE, **{"experiment": name, "variant": label}, **updates, seed=seed)
        for label, updates in variants
        for seed in seeds
    ]


def classical_suite(grid=False):
    pairs = (
        [(L, H) for L in (10, 20, 30, 60) for H in (15, 30, 60, 90)]
        if grid
        else [(30, 60)]
    )
    return [
        dict(
            experiment="classical",
            variant=model,
            model=model,
            L=L,
            H=H,
            seed=0,
            model_hz=30.0,
        )
        for L, H in pairs
        for model in ("cv", "ca", "ctrv", "imm")
    ]
