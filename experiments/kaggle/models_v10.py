"""Observed camera/target dual-stream Transformer with parallel spline forecasts.

All inputs are observations available at the forecast origin. No future labels
or source identifiers enter inference. Train-only normalization buffers are part
of every checkpoint. Accuracy and GPU latency require measured experiments.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .models_v2 import _positive_float, _positive_int
from .models_v9 import CausalTemporalBlock, build_model as previous_model

CONTEXT_FEATURES = 25
BOX_INDICES = (6, 7, 17, 18, 21, 22, 24)
CAMERA_INDICES = tuple(i for i in range(CONTEXT_FEATURES) if i not in BOX_INDICES)


def _positions(times, width):
    frequencies = torch.exp(torch.arange(0, width, 2).float() * (-math.log(10000.) / width))
    phases = times.float()[:, None] * frequencies
    result = torch.zeros(len(times), width)
    result[:, 0::2] = phases.sin()
    result[:, 1::2] = phases[:, :result[:, 1::2].shape[1]].cos()
    return result


class ContextTransformer(nn.Module):
    """Separate observed target/camera encoders, cross-fusion and knot queries.

    Camera tokens include accumulated transforms and target-local camera flow.
    Object tokens preserve observed scale, scale rates and visibility. A direct
    ordered-history path retains details that temporal summaries may miss.
    Ablations mask context after train normalization in every input path,
    including the camera-derived stabilized target coordinates.
    """
    def __init__(self, config):
        super().__init__()
        self.input_len = _positive_int(config, 'L', 60)
        self.pred_len = _positive_int(config, 'H', 60)
        self.input_features = _positive_int(config, 'input_features', 27)
        if self.input_features != 2 + CONTEXT_FEATURES:
            raise ValueError('context_transformer requires input_features=27')
        width = _positive_int(config, 'hidden_size', 128)
        layers = _positive_int(config, 'num_layers', 3)
        heads = _positive_int(config, 'num_heads', 4)
        ff_ratio = _positive_int(config, 'v10_ff_ratio', 2)
        decoder_layers = _positive_int(config, 'v10_decoder_layers', 2)
        self.knot_count = _positive_int(config, 'v10_knots', 12)
        self.hz = _positive_float(config, 'model_hz', 30.)
        if width % heads:
            raise ValueError('hidden_size must be divisible by num_heads')
        if config.get('representation', 'absolute') != 'absolute':
            raise ValueError('context_transformer requires representation=absolute')
        if config.get('output_mode', 'nar') not in ('nar', 'parallel'):
            raise ValueError('context_transformer requires parallel output')
        dropout = config.get('dropout', .2)
        if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError('dropout must be finite and in [0,1)')
        self.context_mode = config.get('context_mode', 'full')
        if self.context_mode not in ('full', 'camera', 'box', 'none'):
            raise ValueError('Unknown context_mode')
        mask = torch.ones(self.input_features)
        if self.context_mode != 'full':
            mask[2:] = 0
            selected = CAMERA_INDICES if self.context_mode == 'camera' else BOX_INDICES if self.context_mode == 'box' else ()
            for index in selected:
                mask[index + 2] = 1
        self.register_buffer('feature_mask', mask)
        self.register_buffer('norm_mean', torch.zeros(self.input_features))
        self.register_buffer('norm_std', torch.ones(self.input_features))
        self.register_buffer('coordinate_scale', torch.tensor([
            _positive_float(config, 'frame_width', 1920.) / 100.,
            _positive_float(config, 'frame_height', 1080.) / 100.]))
        self.register_buffer('box_indices', torch.tensor([i + 2 for i in BOX_INDICES], dtype=torch.long))
        self.register_buffer('camera_indices', torch.tensor([i + 2 for i in CAMERA_INDICES], dtype=torch.long))
        self.register_buffer('history_position', _positions(torch.arange(self.input_len), width))
        self.register_buffer('query_position', _positions(torch.arange(1, self.knot_count + 1) * self.pred_len / self.knot_count, width))
        self.object_projection = nn.Linear(6 + len(BOX_INDICES), width)
        self.camera_projection = nn.Linear(len(CAMERA_INDICES), width)
        self.object_local = CausalTemporalBlock(width, 1, dropout)
        self.camera_local = CausalTemporalBlock(width, 1, dropout)
        def encoder():
            block = nn.TransformerEncoderLayer(width, heads, width * ff_ratio, dropout,
                activation='gelu', batch_first=True, norm_first=True)
            return nn.TransformerEncoder(block, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.object_encoder = encoder()
        self.camera_encoder = encoder()
        self.cross_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.cross_gate = nn.Linear(width * 2, width)
        self.cross_dropout = nn.Dropout(dropout)
        self.geometry = nn.Sequential(nn.Linear(self.input_len * self.input_features, width * 2),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(width * 2, width), nn.LayerNorm(width))
        self.context = nn.Sequential(nn.Linear(width * 4, width), nn.GELU(), nn.Dropout(dropout))
        self.queries = nn.Parameter(torch.empty(self.knot_count, width))
        nn.init.normal_(self.queries, std=.02)
        decoder_block = nn.TransformerDecoderLayer(width, heads, width * ff_ratio, dropout,
            activation='gelu', batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(decoder_block, decoder_layers, norm=nn.LayerNorm(width))
        self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2))
        self.linear_skip = nn.Sequential(nn.Linear(self.input_len * self.input_features, 32, bias=False),
            nn.Linear(32, self.knot_count * 2))
        for final in (self.head[-1], self.linear_skip[-1]):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
        t = torch.arange(1, self.pred_len + 1).float() * self.knot_count / self.pred_len
        left = torch.floor(t).long().clamp(max=self.knot_count - 1)
        fraction = t - left
        interpolation = torch.zeros(self.pred_len, self.knot_count + 1)
        interpolation.scatter_(1, left[:, None], (1 - fraction)[:, None])
        interpolation.scatter_add_(1, (left + 1)[:, None], fraction[:, None])
        self.register_buffer('interpolation', interpolation)

    def set_normalization(self, mean, std):
        """Install TRAIN-only feature statistics before fitting; retain on resume."""
        mean = torch.as_tensor(mean, dtype=self.norm_mean.dtype, device=self.norm_mean.device)
        std = torch.as_tensor(std, dtype=self.norm_std.dtype, device=self.norm_std.device)
        if mean.shape != self.norm_mean.shape or std.shape != self.norm_std.shape:
            raise ValueError('Expected normalization vectors of length27')
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std < 0).any():
            raise ValueError('Normalization must be finite with nonnegative std')
        with torch.no_grad():
            self.norm_mean.copy_(mean)
            self.norm_std.copy_(std.clamp_min(1e-3))

    def observed_features(self, x):
        normalized = ((x - self.norm_mean) / self.norm_std) * self.feature_mask
        xy = x[..., :2]
        centered = (xy - xy[:, -1:]) * self.coordinate_scale
        velocity = torch.diff(centered, dim=1, prepend=centered[:, :1]) * self.hz
        object_features = torch.cat([normalized[..., :2], centered, velocity,
                                     normalized.index_select(-1, self.box_indices)], dim=-1)
        camera_features = normalized.index_select(-1, self.camera_indices)
        return object_features, camera_features, normalized

    def decode_knots(self, knots):
        anchored = torch.cat([torch.zeros_like(knots[:, :1]), knots], dim=1)
        return torch.einsum('hk,bkc->bhc', self.interpolation, anchored)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.input_len, self.input_features):
            raise ValueError('Expected normalized coordinates plus context with shape [N,L,27]')
        observed, camera, normalized = self.observed_features(x)
        objects = self.object_encoder(self.object_local(self.object_projection(observed)) + self.history_position)
        cameras = self.camera_encoder(self.camera_local(self.camera_projection(camera)) + self.history_position)
        cross, _ = self.cross_attention(self.cross_norm(objects), cameras, cameras, need_weights=False)
        gate = torch.sigmoid(self.cross_gate(torch.cat([objects, cross], dim=-1)))
        fused = objects + self.cross_dropout(gate * cross)
        geometry = self.geometry(normalized.flatten(1))
        context = self.context(torch.cat([fused[:, -1], fused.mean(1), cameras.mean(1), geometry], dim=-1))
        queries = self.queries + self.query_position + context[:, None]
        decoded = self.decoder(queries, torch.cat([fused, cameras], dim=1))
        knots = self.head(decoded) + self.linear_skip(normalized.flatten(1)).reshape(-1, self.knot_count, 2)
        return x[:, -1:, :2] + self.decode_knots(knots) / self.coordinate_scale


def build_model(config):
    if config.get('architecture', config.get('model', 'transformer')) == 'context_transformer':
        return ContextTransformer(config)
    model = previous_model(config)
    # Preserve state_dict names for exact reference checkpoint reuse.
    model.register_forward_pre_hook(lambda module, args: (args[0][..., :2],))
    return model
