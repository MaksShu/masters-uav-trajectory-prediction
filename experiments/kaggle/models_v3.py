"""Deterministic, history-only trajectory forecasts with explicit future queries.

Public inputs and outputs remain absolute frame-normalized [batch, time, 2].
Internal geometry and the training objective use isotropic pixel units. No
future labels, source IDs, target-selected modes, or clipping enter inference.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .models import build_model as original_model, trajectory_loss as original_loss
from .models_v2 import _positive_float, _positive_int


def _position(times, width):
    rates = torch.exp(-math.log(10000) * 2 * (torch.arange(width) // 2) / width)
    angles = times[:, None] * rates
    return torch.where((torch.arange(width) % 2 == 0)[None], angles.sin(), angles.cos())


class MotionGeometry(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_len = _positive_int(config, 'L', 30)
        self.pred_len = _positive_int(config, 'H', 60)
        if config.get('representation', 'absolute') != 'absolute':
            raise ValueError('V3 models require absolute representation')
        if config.get('output_mode', 'nar') not in ('nar', 'parallel'):
            raise ValueError('V3 models require parallel output')
        self.hz = _positive_float(config, 'model_hz', 30.)
        unit = _positive_float(config, 'v3_pixel_unit', 100.)
        self.register_buffer('scale', torch.tensor([
            _positive_float(config, 'frame_width', 1920.) / unit,
            _positive_float(config, 'frame_height', 1080.) / unit]))
        self.register_buffer('future_time', torch.arange(1, self.pred_len + 1) / self.hz)
        windows = sorted({min(self.input_len, n) for n in (3, 7, 15, 30)})
        weights = torch.zeros(len(windows), self.input_len)
        for i, n in enumerate(windows):
            t = torch.arange(n).float() / self.hz
            t = t - t.mean()
            if n > 1:
                weights[i, -n:] = t / t.square().sum()
        self.register_buffer('slope_weights', weights)

    def geometry(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.input_len, 2):
            raise ValueError('Expected normalized history with shape [N,L,2]')
        centered = (x - x[:, -1:]) * self.scale
        velocity = torch.diff(centered, dim=1, prepend=centered[:, :1]) * self.hz
        slopes = torch.einsum('wl,blc->bwc', self.slope_weights, centered)
        return centered, velocity, slopes


class AnchoredLinear(MotionGeometry):
    """Order-preserving linear control; forecasts displacement from the anchor."""
    def __init__(self, config):
        super().__init__(config)
        self.projection = nn.Linear(self.input_len * 2, self.pred_len * 2)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x):
        centered, _, _ = self.geometry(x)
        displacement = self.projection(centered.flatten(1)).reshape(-1, self.pred_len, 2)
        return x[:, -1:] + displacement / self.scale


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.pad = 2 * dilation
        self.norm = nn.LayerNorm(width)
        self.depthwise = nn.Conv1d(width, width, 3, dilation=dilation, groups=width)
        self.mix = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(2 * width, width))

    def forward(self, x):
        local = self.depthwise(F.pad(self.norm(x).transpose(1, 2), (self.pad, 0)))
        return x + self.mix(local.transpose(1, 2))


class MotionQueryTransformer(MotionGeometry):
    """Temporal encoder + knot queries + adaptive history-only motion prior.

    Every future knot attends to the complete observed history. Learned knot
    displacements are linearly interpolated with an explicit zero at time zero.
    The optional gate blends stationary, linear and damped-velocity experts into
    ONE deterministic trajectory; it never chooses a mode using future truth.
    """
    def __init__(self, config):
        super().__init__(config)
        width = _positive_int(config, 'hidden_size', 96)
        heads = _positive_int(config, 'num_heads', 4)
        layers = _positive_int(config, 'num_layers', 2)
        self.knots = _positive_int(config, 'v3_knots', 12)
        if self.knots > self.pred_len or width % heads:
            raise ValueError('Require knots <= H and hidden_size divisible by num_heads')
        dropout = float(config.get('dropout', .1))
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError('dropout must be finite and in [0,1)')
        self.use_prior = config.get('v3_motion_prior', True)
        if not isinstance(self.use_prior, bool):
            raise ValueError('v3_motion_prior must be boolean')
        self.input_proj = nn.Linear(4, width)
        self.local = nn.Sequential(*(TemporalBlock(width, d, dropout) for d in (1, 2, 4)))
        self.register_buffer('history_position', _position(torch.arange(self.input_len).float(), width))
        block = nn.TransformerEncoderLayer(width, heads, width * 3, dropout,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.context = nn.Linear(width * 2 + len(self.slope_weights) * 2, width)
        knot_steps = torch.linspace(0, self.pred_len, self.knots + 1)[1:]
        self.register_buffer('query_position', _position(knot_steps, width))
        self.queries = nn.Parameter(torch.randn(self.knots, width) * .02)
        decoder = nn.TransformerDecoderLayer(width, heads, width * 3, dropout,
                                             activation='gelu', batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(decoder, 2, norm=nn.LayerNorm(width))
        self.residual = nn.Linear(width, 2)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        # Linear interpolation matrix: knots include the fixed origin; H may
        # not divide the knot count. Registering it avoids runtime interpolation
        # differences and works for both dense and coarse horizon queries.
        at = torch.arange(1, self.pred_len + 1).float() * self.knots / self.pred_len
        left = at.floor().long().clamp(max=self.knots - 1)
        frac = at - left
        interpolation = torch.zeros(self.pred_len, self.knots + 1)
        interpolation[torch.arange(self.pred_len), left] = 1 - frac
        interpolation[torch.arange(self.pred_len), left + 1] = frac
        self.register_buffer('interpolation', interpolation)
        if self.use_prior:
            self.gate = nn.Linear(width, 1 + 3 * len(self.slope_weights))
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
            # Start mostly stationary: uncalibrated constant-velocity forecasts
            # were poor at two seconds. Training can retain or suppress motion.
            with torch.no_grad():
                self.gate.bias[0] = 3.

    def forward(self, x):
        centered, velocity, slopes = self.geometry(x)
        memory = self.local(self.input_proj(torch.cat([centered, velocity], dim=-1)))
        memory = self.encoder(memory + self.history_position)
        context = self.context(torch.cat([memory[:, -1], memory.mean(1), slopes.flatten(1)], dim=-1))
        queries = self.queries + self.query_position + context[:, None]
        decoded = self.decoder(queries, memory)
        zero = torch.zeros_like(x[:, :1])
        knots = torch.cat([zero, self.residual(decoded)], dim=1)
        displacement = torch.einsum('hk,bkc->bhc', self.interpolation, knots)
        if self.use_prior:
            t = self.future_time[None, :, None, None]
            linear = slopes[:, None] * t
            damped = [slopes[:, None] * (tau * -torch.expm1(-t / tau)) for tau in (.25, .75)]
            experts = torch.cat([zero[:, :, None].expand(-1, self.pred_len, -1, -1),
                                 linear, *damped], dim=2)
            gate = self.gate(decoded).softmax(-1)
            # Hold the first knot's gate from t=0; only the displacement curve
            # is anchored at zero. Interpolated gate weights still sum to one.
            gate = torch.cat([gate[:, :1], gate], dim=1)
            weights = torch.einsum('hk,bke->bhe', self.interpolation, gate)
            displacement = displacement + (weights[..., None] * experts).sum(2)
        return x[:, -1:] + displacement / self.scale


def build_model(config):
    name = config.get('architecture', config.get('model', 'transformer'))
    if name == 'motion_query_transformer':
        return MotionQueryTransformer(config)
    if name == 'anchored_linear':
        return AnchoredLinear(config)
    return original_model(config)


def trajectory_loss(prediction, target, config):
    if config.get('loss') != 'pixel_motion':
        return original_loss(prediction, target, config)
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[-1] != 2 or not prediction.shape[1]:
        raise ValueError('Expected matching [N,H,2] predictions and targets')
    unit = _positive_float(config, 'v3_pixel_unit', 100.)
    scale = prediction.new_tensor([_positive_float(config, 'frame_width', 1920.) / unit,
                                   _positive_float(config, 'frame_height', 1080.) / unit])
    error = (prediction - target) * scale
    # Smooth Euclidean norm has finite gradients at a perfect prediction.
    def distance(e):
        return torch.sqrt(e.square().sum(-1) + 1e-8) - 1e-4
    distances = distance(error)
    weights = [config.get(k, v) for k, v in [('fde_lambda', 1.), ('v3_tail_weight', .5), ('v3_velocity_weight', .25)]]
    if any(isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError('Loss weights must be finite and nonnegative')
    tail = distances[:, -(max(1, prediction.shape[1] // 4)):].mean()
    loss = distances.mean() + weights[0] * distances[:, -1].mean() + weights[1] * tail
    if prediction.shape[1] > 1:
        loss = loss + weights[2] * distance(torch.diff(error, dim=1)).mean()
    return loss
