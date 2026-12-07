"""Compact ordered-history temporal convolution with an anchored spline decoder.

Inputs and outputs are absolute frame-normalized XY. This is an accuracy
hypothesis, not a guarantee: all future points must still be evaluated. Only
observed history enters inference, with no target-dependent component choice.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .models_v2 import _positive_float, _positive_int
from .models_v4 import build_model as previous_model


class CausalTemporalBlock(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.dilation = dilation
        self.norm = nn.LayerNorm(width)
        self.temporal = nn.Conv1d(width, width, 3, dilation=dilation)
        self.channel = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        z = self.norm(x).transpose(1, 2)
        z = self.temporal(F.pad(z, (2 * self.dilation, 0))).transpose(1, 2)
        return x + self.dropout(self.channel(F.gelu(z)))


class TemporalSpline(nn.Module):
    """Multiscale causal convolutions and a small parallel displacement spline.

    Fine ordered positions remain available through a flat geometry projection
    and a low-rank linear skip. Pooling therefore does not discard the ordered
    history. Twelve learned displacement knots reduce decoder flexibility;
    piecewise linear interpolation anchors displacement to zero at time zero.
    """
    def __init__(self, config):
        super().__init__()
        self.input_len = _positive_int(config, 'L', 30)
        self.pred_len = _positive_int(config, 'H', 60)
        width = _positive_int(config, 'hidden_size', 64)
        layers = _positive_int(config, 'num_layers', 3)
        self.knot_count = _positive_int(config, 'v9_knots', 12)
        rank = _positive_int(config, 'v9_rank', 16)
        self.hz = _positive_float(config, 'model_hz', 30.)
        unit = _positive_float(config, 'v9_pixel_unit', 100.)
        if config.get('representation', 'absolute') != 'absolute':
            raise ValueError('temporal_spline requires representation=absolute')
        if config.get('output_mode', 'nar') not in ('nar', 'parallel'):
            raise ValueError('temporal_spline requires parallel output')
        dropout = config.get('dropout', .2)
        if isinstance(dropout, bool) or not isinstance(dropout, (float, int)) or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError('dropout must be finite and in [0,1)')
        self.register_buffer('coordinate_scale', torch.tensor([
            _positive_float(config, 'frame_width', 1920.) / unit,
            _positive_float(config, 'frame_height', 1080.) / unit]))
        windows = sorted({min(self.input_len, n) for n in (3, 7, 15, 30, self.input_len)})
        weights = torch.zeros(len(windows), self.input_len)
        for index, length in enumerate(windows):
            if length > 1:
                t = torch.arange(length).float() / self.hz
                t = t - t.mean()
                weights[index, -length:] = t / t.square().sum()
        self.register_buffer('slope_weights', weights)
        feature_count = self.input_len * 2 + 2 + len(windows) * 2
        self.input_projection = nn.Linear(6, width)
        self.blocks = nn.Sequential(*[CausalTemporalBlock(width, 2 ** i, dropout) for i in range(layers)])
        self.geometry = nn.Sequential(nn.Linear(feature_count, width), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(width * 3, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, self.knot_count * 2))
        self.linear_skip = nn.Sequential(nn.Linear(feature_count, rank, bias=False), nn.Linear(rank, self.knot_count * 2))
        for final in (self.head[-1], self.linear_skip[-1]):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
        # Columns 0..K include the fixed zero displacement at time zero.
        t = torch.arange(1, self.pred_len + 1).float() * self.knot_count / self.pred_len
        left = torch.floor(t).long().clamp(max=self.knot_count - 1)
        fraction = t - left
        interpolation = torch.zeros(self.pred_len, self.knot_count + 1)
        interpolation.scatter_(1, left[:, None], (1 - fraction)[:, None])
        interpolation.scatter_add_(1, (left + 1)[:, None], fraction[:, None])
        self.register_buffer('interpolation', interpolation)

    def features(self, x):
        centered = (x - x[:, -1:]) * self.coordinate_scale
        velocity = torch.diff(centered, dim=1, prepend=centered[:, :1]) * self.hz
        anchor = (x[:, -1] - .5) * self.coordinate_scale
        slopes = torch.einsum('wl,blc->bwc', self.slope_weights, centered)
        geometry = torch.cat([centered.flatten(1), anchor, slopes.flatten(1)], -1)
        tokens = torch.cat([centered, velocity, anchor[:, None].expand(-1, self.input_len, -1)], -1)
        return tokens, geometry

    def decode_knots(self, knots):
        zero = torch.zeros_like(knots[:, :1])
        return torch.einsum('hk,bkc->bhc', self.interpolation, torch.cat([zero, knots], 1))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.input_len, 2):
            raise ValueError('Expected normalized history with shape [N,L,2]')
        tokens, geometry = self.features(x)
        memory = self.blocks(self.input_projection(tokens))
        context = torch.cat([memory[:, -1], memory.mean(1), self.geometry(geometry)], -1)
        knots = (self.head(context) + self.linear_skip(geometry)).reshape(len(x), self.knot_count, 2)
        return x[:, -1:] + self.decode_knots(knots) / self.coordinate_scale


def build_model(config):
    if config.get('architecture', config.get('model', 'transformer')) == 'temporal_spline':
        return TemporalSpline(config)
    return previous_model(config)
