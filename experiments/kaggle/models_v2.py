"""Additive fast motion-aware Transformer experiments.

The established campaign code is intentionally unchanged. Inputs and outputs use
absolute normalized image coordinates; centering and isotropic scaling happen
inside the network, so saved inference checkpoints retain the same public API.
"""
import math

import torch
from torch import nn

from .models import build_model as build_original_model


def _positive_int(config, key, default):
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value or value < 1:
        raise ValueError(f'{key} must be a positive integer')
    return int(value)


def _positive_float(config, key, default):
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{key} must be positive and finite')
    return float(value)


class MotionTransformer(nn.Module):
    """Compact parallel predictor with centered motion features and residual output.

    A recent least-squares velocity supplies an optional damped-motion prior.
    The learned head corrects that prior in one parallel pass. The last layer is
    zero initialized, giving a documented pre-training baseline, not a claim of
    improved accuracy. No future target or recurrent forecast loop is used.
    """

    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        self.input_len = _positive_int(config, 'L', 30)
        self.pred_len = _positive_int(config, 'H', 60)
        width = _positive_int(config, 'hidden_size', 64)
        heads = _positive_int(config, 'num_heads', 4)
        layers = _positive_int(config, 'num_layers', 2)
        ff_ratio = _positive_int(config, 'ff_ratio', 2)
        if width % heads:
            raise ValueError('hidden_size must be divisible by num_heads')
        if config.get('representation', 'absolute') != 'absolute':
            raise ValueError('motion_transformer requires representation=absolute')
        if config.get('output_mode', 'nar') not in ('nar', 'parallel'):
            raise ValueError('motion_transformer supports parallel output only')
        dropout = float(config.get('dropout', 0.0))
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError('dropout must be finite and in [0,1)')
        for key in ('v2_local_motion', 'v2_motion_prior'):
            if key in config and not isinstance(config[key], bool):
                raise ValueError(f'{key} must be boolean')
        self.motion_prior = config.get('v2_motion_prior', True)
        self.feature_scale = _positive_float(config, 'v2_feature_scale', .05)
        frame_width = _positive_float(config, 'frame_width', 1920)
        frame_height = _positive_float(config, 'frame_height', 1080)
        diagonal = math.hypot(frame_width, frame_height)
        self.register_buffer('coordinate_scale', torch.tensor([frame_width / diagonal, frame_height / diagonal]))

        # Least-squares velocity uses only the most recent observed positions.
        recent = min(self.input_len, _positive_int(config, 'v2_velocity_window', 10))
        centered_time = torch.arange(recent, dtype=torch.float32)
        centered_time -= centered_time.mean()
        denominator = centered_time.square().sum()
        weights = centered_time / denominator if recent > 1 else torch.zeros(1)
        self.register_buffer('velocity_weights', weights)
        tau = _positive_float(config, 'v2_prior_tau', 15.0)
        steps = torch.arange(1, self.pred_len + 1, dtype=torch.float32)
        self.register_buffer('prior_steps', (tau * -torch.expm1(-steps / tau)).view(1, -1, 1))

        self.input_proj = nn.Linear(4, width)
        positions = torch.arange(self.input_len, dtype=torch.float32)[:, None]
        rates = torch.exp(-math.log(10000) * 2 * (torch.arange(width) // 2) / width)
        angles = positions * rates
        positional = torch.where((torch.arange(width) % 2 == 0)[None], angles.sin(), angles.cos())[None]
        self.register_buffer('pos_encoding', positional, persistent=False)
        self.local_motion = None
        if config.get('v2_local_motion', True):
            # Causal depthwise convolution plus a channel mixer: small relative
            # to attention and keeps local changes in motion before pooling.
            self.local_motion = nn.Sequential(
                nn.Conv1d(width, width, 3, padding=2, groups=width),
                nn.GELU(), nn.Conv1d(width, width, 1),
            )
        block = nn.TransformerEncoderLayer(width, heads, width * ff_ratio, dropout,
                                           activation='gelu', batch_first=True)
        self.encoder = nn.TransformerEncoder(block, layers)
        self.decoder = nn.Sequential(
            nn.LayerNorm(width * 2 + 2),
            nn.Linear(width * 2 + 2, width * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(width * 2, self.pred_len * 2),
        )
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.input_len, 2):
            raise ValueError('Expected normalized coordinates with shape [N,L,2]')
        anchor = x[:, -1:]
        centered = (x - anchor) * self.coordinate_scale
        velocity = torch.diff(centered, dim=1, prepend=centered[:, :1])
        features = torch.cat([centered, velocity], dim=-1) / self.feature_scale
        memory = self.input_proj(features)
        if self.local_motion is not None:
            local = self.local_motion(memory.transpose(1, 2))[..., :self.input_len]
            memory = memory + local.transpose(1, 2)
        memory = self.encoder(memory + self.pos_encoding)
        recent_velocity = (centered[:, -len(self.velocity_weights):] * self.velocity_weights[None, :, None]).sum(1)
        context = torch.cat([memory[:, -1], memory.mean(1), recent_velocity / self.feature_scale], dim=-1)
        correction = self.decoder(context).reshape(len(x), self.pred_len, 2) * self.feature_scale
        if self.motion_prior:
            correction = correction + recent_velocity[:, None] * self.prior_steps
        return anchor + correction / self.coordinate_scale


def build_model(config):
    """Dispatch new experiments without changing the original model factory."""
    architecture = config.get('architecture', config.get('model', 'transformer'))
    if architecture == 'motion_transformer':
        return MotionTransformer(config)
    return build_original_model(config)
