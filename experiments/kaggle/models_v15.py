"""Residual adaptations of the original Transformer plus MLP.

Every head predicts displacement from the last observed coordinate. Optional
centering, pooling, zero-head initialization and observed-only reversible
scaling are isolated switches, not claims of exact paper reproduction.
"""

import math
import torch
from torch import nn
from .models_v14 import (
    TransformerTrajectoryPredictor,
    OriginalWindowForecast,
    build_model as previous_model,
    _integer,
)


def _boolean(config, name, default):
    value = config.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(name + " must be boolean")
    return value


class ResidualTransformerCore(TransformerTrajectoryPredictor):
    """Original sequence encoder with an anchored displacement decoder.

    RevIN-style adaptation uses standard deviation of the observed window,
    subtracts its last point instead of its mean, and reverses scale on output.
    The std floor is a fraction of frame width/height, not native pixels.
    """

    def __init__(self, config, pred_len=None):
        length = _integer(config, "L", 30)
        horizon = _integer(config, "H", 60) if pred_len is None else pred_len
        width = _integer(config, "hidden_size", 128)
        layers = _integer(config, "num_layers", 3)
        heads = _integer(config, "num_heads", 4)
        dropout = float(config.get("dropout", 0.2))
        if width % heads or width % 2:
            raise ValueError("Even hidden_size divisible by num_heads required")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must be finite in [0,1)")
        self.center_input = _boolean(config, "v15_center_input", True)
        self.zero_head = _boolean(config, "v15_zero_head", True)
        self.revin = _boolean(config, "v15_revin", False)
        self.pre_norm = _boolean(config, "v15_pre_norm", False)
        self.anchor_context = _boolean(config, "v15_anchor_context", False)
        self.pixel_scale = _boolean(config, "v15_pixel_scale", False)
        self.pooling = config.get("v15_pooling", "mean")
        if self.pooling not in ("mean", "last", "flatten"):
            raise ValueError("v15_pooling must be mean, last or flatten")
        self.std_floor = float(config.get("v15_std_floor", 1e-3))
        if not math.isfinite(self.std_floor) or self.std_floor <= 0:
            raise ValueError("v15_std_floor must be finite and positive")
        if self.revin and self.pixel_scale:
            raise ValueError(
                "Reversible and fixed-pixel scaling are separate ablations"
            )
        if self.revin and not self.center_input:
            raise ValueError("Reversible scaling requires last-position centering")
        if config.get("representation", "absolute") != "absolute":
            raise ValueError("Public input/output must be absolute normalized XY")
        if config.get("output_mode", "nar") not in ("nar", "parallel"):
            raise ValueError("Residual core emits a parallel forecast")
        super().__init__(length, horizon, width, layers, heads, dropout)
        # Preserve the original state-dict keys while moving PE with the model.
        position = self.pos_encoding
        del self.pos_encoding
        self.register_buffer("pos_encoding", position, persistent=False)
        frame = [
            float(config.get("frame_width", 1920.0)),
            float(config.get("frame_height", 1080.0)),
        ]
        if any(not math.isfinite(v) or v <= 0 for v in frame):
            raise ValueError("Reference frame dimensions must be finite and positive")
        self.register_buffer(
            "coordinate_scale", torch.tensor(frame) / 100.0, persistent=False
        )
        if self.pre_norm:
            # Same initial trainable state; only layer normalization placement
            # changes. No additional final encoder normalization is introduced.
            with torch.random.fork_rng(devices=[]):
                layer = nn.TransformerEncoderLayer(
                    width,
                    heads,
                    width * 2,
                    dropout,
                    batch_first=True,
                    activation="relu",
                    norm_first=True,
                )
                encoder = nn.TransformerEncoder(
                    layer, layers, enable_nested_tensor=False
                )
                encoder.load_state_dict(self.encoder.state_dict(), strict=True)
            self.encoder = encoder
        if self.pooling == "flatten":
            self.decoder = nn.Sequential(
                nn.LayerNorm(length * width),
                nn.Linear(length * width, width * 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(width * 2, width),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(width, horizon * 2),
            )
        self.anchor_projection = nn.Linear(2, width) if self.anchor_context else None
        if self.zero_head:
            nn.init.zeros_(self.decoder[-1].weight)
            nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.input_len, 2):
            raise ValueError("Expected observed [B,L,2] coordinates")
        anchor = x[:, -1:]
        observed = x - anchor if self.center_input else x
        if self.revin:
            scale = (
                x.var(dim=1, keepdim=True, unbiased=False)
                .clamp_min(self.std_floor**2)
                .sqrt()
            )
            observed = observed / scale
        else:
            scale = 1.0
        if self.pixel_scale:
            observed = observed * self.coordinate_scale
        tokens = self.input_proj(observed) + self.pos_encoding
        if self.anchor_context:
            tokens = tokens + self.anchor_projection(anchor - 0.5)
        memory = self.encoder(tokens)
        context = self._pool_memory(memory)
        displacement = self.decoder(context).reshape(len(x), self.pred_len, 2)
        if self.pixel_scale:
            displacement = displacement / self.coordinate_scale
        return anchor + displacement * scale

    def _pool_memory(self, memory):
        if self.pooling == "mean":
            context = memory.mean(dim=1)
        elif self.pooling == "last":
            context = memory[:, -1]
        else:
            context = memory.flatten(1)
        return context


class ResidualWindowForecast(OriginalWindowForecast):
    """Anchored original core, optionally reused in the V14 window protocol.

    Inference never accepts targets. Shared GT-prefix training is available via
    inherited methods for future matched stage ablations; one-shot is primary.
    """

    def __init__(self, config):
        # Initialize the shared core exactly once. Calling the V14 constructor
        # first would consume RNG for a discarded network and spoil matched
        # initial weights in the anchor-only ablation.
        nn.Module.__init__(self)
        self.input_len = _integer(config, "L", 30)
        self.pred_len = _integer(config, "H", 60)
        self.stages = _integer(config, "v14_stages", 1)
        if self.stages not in (1, 4, 8) or self.pred_len != 60:
            raise ValueError("V15 preserves H60 with one, four or eight stages")
        self.stage_lengths = {1: (60,), 4: (15,) * 4, 8: (8, 7) * 4}[self.stages]
        bounds = [0]
        for length in self.stage_lengths:
            bounds.append(bounds[-1] + length)
        self.boundaries = tuple(bounds)
        self.base = ResidualTransformerCore(config, pred_len=max(self.stage_lengths))
        for name in (
            "revin",
            "center_input",
            "pixel_scale",
            "anchor_context",
            "pooling",
            "zero_head",
            "pre_norm",
        ):
            setattr(self, name, getattr(self.base, name))
        policy = ["Last-observed-position plus predicted displacement output"]
        policy.append(
            "Observed input centered at last point"
            if self.center_input
            else "Absolute frame-normalized observed input"
        )
        if self.revin:
            policy.append(
                "Observed-window std scaling reversed on displacement; "
                f"std floor {self.base.std_floor:g} fraction of each frame axis"
            )
        elif self.pixel_scale:
            policy.append(
                "Fixed reference width/height divided by100 applied "
                "before embedding and inverted on displacement; not fitted"
            )
        if self.anchor_context:
            policy.append("Separate absolute last-position framing context enabled")
        self.normalization_policy = "; ".join(policy)


def build_model(config):
    if (
        config.get("architecture", config.get("model", "transformer"))
        == "residual_original_transformer"
    ):
        return ResidualWindowForecast(config)
    return previous_model(config)
