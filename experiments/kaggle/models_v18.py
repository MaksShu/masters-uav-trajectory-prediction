"""Observed-context trajectory models; one deterministic model-selected forecast.

Auxiliary hypotheses are never selected using a future target. Context columns
and their units are recorded in the experiment configuration, not inferred here.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def _integer(c, key, default):
    v = c.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError(key + ' must be a positive integer')
    return v


def _position(n, width):
    t = torch.arange(n)[:, None]
    rate = torch.exp(-math.log(10000.) * torch.arange(0, width, 2) / width)
    p = torch.zeros(1, n, width)
    p[0, :, 0::2] = torch.sin(t * rate)
    p[0, :, 1::2] = torch.cos(t * rate)
    return p


class ContextForecast(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_len = _integer(config, 'L', 30)
        self.pred_len = _integer(config, 'H', 60)
        self.context_dim = _integer(config, 'context_dim', 2)
        self.kind = config.get('v18_encoder', 'mlp')
        self.context_mode = config.get('v18_context', 'all')
        self.decoder_kind = config.get('v18_decoder', 'direct')
        if self.kind not in ('mlp', 'fused', 'dual') or self.context_mode not in ('xy', 'size', 'camera', 'all') or self.decoder_kind not in ('direct', 'waypoint'):
            raise ValueError('Unknown V18 variant')
        self.size_indices = tuple(config.get('size_indices', (6, 7) if self.context_dim >= 25 else (0, 1)))
        self.camera_indices = tuple(config.get('camera_indices', tuple(i for i in range(self.context_dim) if i not in self.size_indices)))
        for indices in (self.size_indices, self.camera_indices):
            if len(set(indices)) != len(indices) or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < self.context_dim for i in indices):
                raise ValueError('Invalid context indices')
        selected = {'xy': (), 'size': self.size_indices, 'camera': self.camera_indices, 'all': tuple(range(self.context_dim))}[self.context_mode]
        self.selected = selected
        mean=torch.as_tensor(config.get('context_mean',[0.]*self.context_dim),dtype=torch.float32)
        std=torch.as_tensor(config.get('context_std',[1.]*self.context_dim),dtype=torch.float32)
        if mean.shape!=(self.context_dim,) or std.shape!=(self.context_dim,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or torch.any(std<=0):
            raise ValueError('Finite context normalization with positive scale required')
        self.register_buffer('context_mean',mean)
        self.register_buffer('context_std',std)
        width = _integer(config, 'hidden_size', 128)
        heads = _integer(config, 'num_heads', 4)
        layers = _integer(config, 'num_layers', 2)
        dropout = float(config.get('dropout', .1))
        if width % 2 or width % heads or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError('Invalid width, heads or dropout')
        self.hypotheses = _integer(config, 'v18_hypotheses', 1)
        loss_scale=torch.tensor([float(config.get('frame_width',1920.))/100.,float(config.get('frame_height',1080.))/100.])
        if not torch.isfinite(loss_scale).all() or torch.any(loss_scale<=0):raise ValueError('Positive reference dimensions required')
        self.register_buffer('loss_scale',loss_scale)
        self.register_buffer('position', _position(self.input_len, width))
        # Centered XY, observed differences and absolute last-position anchor.
        feature_dim = 6 + len(selected)
        if self.kind == 'mlp':
            self.encoder = nn.Sequential(nn.Flatten(1), nn.Linear(self.input_len * feature_dim, width * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(width * 2, width), nn.GELU())
        else:
            self.projection = nn.Linear(feature_dim if self.kind == 'fused' else 6, width)
            def encoder():
                layer = nn.TransformerEncoderLayer(width, heads, width * 2, dropout, activation='gelu', batch_first=True, norm_first=True)
                return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)
            self.encoder = encoder()
            if self.kind == 'dual':
                if not selected:
                    raise ValueError('Dual stream requires context')
                self.context_projection = nn.Linear(len(selected), width)
                self.context_encoder = encoder()
                self.cross = nn.MultiheadAttention(width, heads, dropout, batch_first=True)
            self.pool = nn.Sequential(nn.Linear(self.input_len * width, width), nn.GELU())
        self.waypoint_count = _integer(config, 'v18_waypoints', 4)
        if self.waypoint_count > self.pred_len:
            raise ValueError('Too many waypoints')
        count = self.pred_len if self.decoder_kind == 'direct' else self.waypoint_count
        self.coordinate_head = nn.Linear(width, self.hypotheses * count * 2)
        self.selector = nn.Linear(width, self.hypotheses)
        if self.decoder_kind == 'waypoint':
            self.interior_head = nn.Linear(width, self.hypotheses * self.pred_len * 2)
            tau = torch.arange(1, self.pred_len + 1) / self.pred_len
            self.register_buffer('interior_envelope', (tau * (1 - tau))[None, None, :, None])
        self.normalization_policy = 'Absolute normalized XY; centered positions, observed differences, absolute anchor; supplied observed-only context'

    def forward_aux(self, x, context=None):
        if x.ndim != 3 or x.shape[1] != self.input_len:
            raise ValueError('Expected observed [B,L,2] or [B,L,2+C]')
        if x.shape[2] == 2 + self.context_dim and context is None:
            x, context = x[:, :, :2], x[:, :, 2:]
        if x.shape[2] != 2:
            raise ValueError('Invalid XY dimensions')
        if context is None:
            if self.selected:
                raise ValueError('Observed context required')
            context = x.new_zeros((len(x), self.input_len, self.context_dim))
        if context.shape != (len(x), self.input_len, self.context_dim):
            raise ValueError('Invalid observed context shape')
        anchor = x[:, -1:]
        centered = x - anchor
        motion = torch.cat((centered, torch.diff(centered, dim=1, prepend=centered[:, :1]), anchor.expand_as(x)), -1)
        ctx = ((context-self.context_mean)/self.context_std)[:, :, self.selected]
        if self.kind == 'mlp':
            encoded = self.encoder(torch.cat((motion, ctx), -1))
        else:
            tokens = self.projection(torch.cat((motion, ctx), -1) if self.kind == 'fused' else motion) + self.position
            memory = self.encoder(tokens)
            if self.kind == 'dual':
                background = self.context_encoder(self.context_projection(ctx) + self.position)
                update, _ = self.cross(memory, background, background, need_weights=False)
                memory = memory + update
            encoded = self.pool(memory.flatten(1))
        count = self.pred_len if self.decoder_kind == 'direct' else self.waypoint_count
        points = self.coordinate_head(encoded).reshape(len(x), self.hypotheses, count, 2)
        if self.decoder_kind == 'waypoint':
            # Uniform future keyframes, anchored at the actual last observation.
            knots = torch.cat((points.new_zeros((len(x), self.hypotheses, 1, 2)), points), 2)
            t = torch.arange(1, self.pred_len + 1, device=x.device, dtype=x.dtype) * self.waypoint_count / self.pred_len
            left = t.floor().long().clamp(max=self.waypoint_count - 1)
            fraction = (t - left).view(1, 1, -1, 1)
            curves = knots[:, :, left] * (1 - fraction) + knots[:, :, left + 1] * fraction
            residual = self.interior_head(encoded).reshape(len(x), self.hypotheses, self.pred_len, 2)
            curves = curves + self.interior_envelope * residual
        else:
            curves = points
        curves = curves + anchor[:, None]
        logits = self.selector(encoded)
        choice = logits.argmax(-1)
        prediction = curves[torch.arange(len(x), device=x.device), choice]
        return {'prediction': prediction, 'hypotheses': curves, 'logits': logits, 'waypoints': points + anchor[:, None], 'choice': choice}

    def forward(self, x, context=None):
        return self.forward_aux(x, context)['prediction']

    def loss_aux(self, x, target):
        if self.hypotheses == 1:
            return x.new_zeros(())
        aux=self.forward_aux(x)
        aux=dict(aux,hypotheses=aux['hypotheses']*self.loss_scale)
        return hypothesis_loss(aux, target*self.loss_scale)


def hypothesis_loss(aux, target, endpoint_weight=1., classification_weight=.1):
    """TRAIN-only mixture assignment; inference uses the learned selector.

    All hypotheses receive a soft assignment gradient; logit training uses the
    detached best training target assignment. Never use this to select test output.
    """
    distance = torch.linalg.vector_norm(aux['hypotheses'] - target[:, None], dim=-1)
    costs = distance.mean(-1) + endpoint_weight * distance[:, :, -1]
    regression = -torch.logsumexp(-costs, dim=1).mean() + math.log(costs.shape[1])
    classification = F.cross_entropy(aux['logits'], costs.detach().argmin(1))
    return regression + classification_weight * classification


class XYControl(nn.Module):
    """Exact prior MLP architecture; packed context is explicitly ignored."""
    def __init__(self, config):
        super().__init__()
        from .models_v15 import build_model as previous_model
        self.base=previous_model(dict(config,model='flat_residual_mlp'))
        self.normalization_policy=getattr(self.base,'normalization_policy','Exact prior MLP, XY only')
    def forward(self,x):
        return self.base(x[...,:2])


def build_model(config):
    if config.get('model') == 'exact_control_v18':return XYControl(config)
    if config.get('model') != 'context_forecast_v18':
        raise ValueError('Expected context_forecast_v18')
    return ContextForecast(config)
