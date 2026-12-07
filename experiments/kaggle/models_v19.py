"""Observed-only multiscale motion encoder and anchored smooth displacement head.

All future points are decoded in parallel. Coefficients describe displacements,
not a velocity rollout; no future coordinates or future camera features enter.
"""

import math
import torch
from torch import nn
from .models_v15 import build_model as previous_model


def integer(c, key, default, minimum=1):
    value = c.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(key + " must be an integer >= " + str(minimum))
    return value


def interpolation_matrix(horizon, knots):
    """Linear interpolation with fixed zero displacement at t=0 and knot at H."""
    positions = torch.arange(1, horizon + 1, dtype=torch.float64) * knots / horizon
    left = positions.floor().long().clamp(max=knots - 1)
    fraction = positions - left
    result = torch.zeros(horizon, knots, dtype=torch.float64)
    for i in range(horizon):
        if left[i] > 0:
            result[i, left[i] - 1] += 1 - fraction[i]
        result[i, left[i]] += fraction[i]
    return result.float()


class MultiscaleForecast(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_len = integer(c, "L", 30, 2)
        self.pred_len = integer(c, "H", 60)
        width = integer(c, "hidden_size", 128)
        layers = integer(c, "num_layers", 2)
        heads = integer(c, "num_heads", 4)
        dropout = float(c.get("dropout", 0.1))
        self.kind = c.get("v19_kind", "transformer")
        self.velocity = c.get("v19_velocity", True)
        if not isinstance(self.velocity, bool):
            raise ValueError("v19_velocity must be boolean")
        if (
            self.kind not in ("mlp", "transformer")
            or width % 2
            or width % heads
            or not math.isfinite(dropout)
            or not 0 <= dropout < 1
        ):
            raise ValueError("Invalid architecture")
        self.knots = integer(c, "v19_knots", self.pred_len)
        if self.knots > self.pred_len:
            raise ValueError("Knots cannot exceed horizon")
        scale = [
            float(c.get("frame_width", 1920.0)) / 100.0,
            float(c.get("frame_height", 1080.0)) / 100.0,
        ]
        if any(not math.isfinite(value) or value <= 0 for value in scale):
            raise ValueError("Positive finite frame dimensions required")
        self.register_buffer("coordinate_scale", torch.tensor(scale))
        self.register_buffer("basis", interpolation_matrix(self.pred_len, self.knots))
        channels = 4 + (6 if self.velocity else 0)
        if self.kind == "mlp":
            self.encoder = nn.Sequential(
                nn.Flatten(1),
                nn.Linear(self.input_len * channels, width * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(width * 2, width),
                nn.GELU(),
            )
        else:
            self.projection = nn.Linear(channels, width)
            position = torch.zeros(1, self.input_len, width)
            positions = torch.arange(self.input_len)[:, None]
            frequencies = torch.exp(
                -math.log(10000.0) * torch.arange(0, width, 2) / width
            )
            position[0, :, 0::2] = torch.sin(positions * frequencies)
            position[0, :, 1::2] = torch.cos(positions * frequencies)
            self.register_buffer("position", position)
            layer = nn.TransformerEncoderLayer(
                width,
                heads,
                width * 2,
                dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
            )
            self.pool = nn.Sequential(
                nn.LayerNorm(self.input_len * width),
                nn.Linear(self.input_len * width, width),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        self.head = nn.Linear(width, self.knots * 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.normalization_policy = "Observed centered normalizedXY and absoluteanchor; fixed referencepixel/100 scaling; observed lag1/3/10 rates; anchored displacement output"

    def features(self, x):
        if x.ndim != 3 or x.shape[1] != self.input_len or x.shape[2] < 2:
            raise ValueError("Expected observed [B,L,2]")
        x = x[..., :2]
        anchor = x[:, -1:]
        centered = (x - anchor) * self.coordinate_scale
        parts = [centered, (anchor - 0.5).expand_as(x) * self.coordinate_scale]
        if self.velocity:
            for lag in (1, 3, 10):
                # No artificial past extrapolation: first lag entries are zero.
                delta = torch.zeros_like(centered)
                if lag < self.input_len:
                    delta[:, lag:] = (
                        (x[:, lag:, :2] - x[:, :-lag, :2]) * self.coordinate_scale / lag
                    )
                parts.append(delta)
        return torch.cat(parts, -1)

    def forward(self, x):
        features = self.features(x)
        if self.kind == "mlp":
            encoded = self.encoder(features)
        else:
            encoded = self.pool(
                self.encoder(self.projection(features) + self.position).flatten(1)
            )
        coefficients = self.head(encoded).reshape(len(x), self.knots, 2)
        displacement = (
            torch.einsum("hk,bkc->bhc", self.basis, coefficients)
            / self.coordinate_scale
        )
        return x[:, -1:, :2] + displacement


def _xy_input(module, args):
    return (args[0][..., :2],) + args[1:]


def build_model(config):
    if config.get("model") == "multiscale_v19":
        return MultiscaleForecast(config)
    model = previous_model(config)
    model.register_forward_pre_hook(_xy_input)
    return model
