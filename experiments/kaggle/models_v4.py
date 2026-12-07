"""Fast ordered-history residual MLP candidate, with absolute image context.

Inputs and outputs are absolute frame-normalized coordinates [N,T,2]. The
network sees the ordered, last-position-centered history AND the absolute
anchor. This intentionally does not impose translation equivariance: image
position can contain information about camera framing. All H points are
decoded in one matrix projection; no attention or forecast rollout is used.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .models_v2 import _positive_float, _positive_int
from .models_v3 import build_model as previous_model


class FlatResidualMLP(nn.Module):
    """Small deterministic forecast head over a lossless ordered history.

    Pixel scaling is fixed, not estimated per window. Absolute anchor plus
    centered history retain every input coordinate, including position and
    magnitude. Optional velocity and least-squares slope features add motion
    summaries without replacing the original observations. An optional linear
    temporal skip provides a direct path from those observations to the full
    displacement forecast.

    Zero output-head initialization starts from last-observation persistence;
    it is an initialization choice, not an accuracy claim.
    """

    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        self.input_len = _positive_int(config, 'L', 30)
        self.pred_len = _positive_int(config, 'H', 60)
        width = _positive_int(config, 'hidden_size', 128)
        layers = _positive_int(config, 'num_layers', 2)
        unit = _positive_float(config, 'v4_pixel_unit', 100.)
        self.hz = _positive_float(config, 'model_hz', 30.)
        if config.get('representation', 'absolute') != 'absolute':
            raise ValueError('flat_residual_mlp requires representation=absolute')
        if config.get('output_mode', 'nar') not in ('nar', 'parallel'):
            raise ValueError('flat_residual_mlp requires parallel output')
        dropout = float(config.get('dropout', 0.))
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError('dropout must be finite and in [0,1)')
        self.motion_features = config.get('v4_motion_features', True)
        use_skip = config.get('v4_linear_skip', True)
        if not isinstance(self.motion_features, bool) or not isinstance(use_skip, bool):
            raise ValueError('v4_motion_features and v4_linear_skip must be boolean')
        self.register_buffer('coordinate_scale', torch.tensor([
            _positive_float(config, 'frame_width', 1920.) / unit,
            _positive_float(config, 'frame_height', 1080.) / unit]))
        self.register_buffer('frame_center', torch.tensor([.5, .5]))

        windows = sorted({min(self.input_len, length) for length in (3, 7, 15, 30)})
        weights = torch.zeros(len(windows), self.input_len)
        for index, length in enumerate(windows):
            times = torch.arange(length).float() / self.hz
            times = times - times.mean()
            if length > 1:
                weights[index, -length:] = times / times.square().sum()
        self.register_buffer('slope_weights', weights)

        base_features = 2 + self.input_len * 2
        self.feature_count = base_features
        if self.motion_features:
            self.feature_count += self.input_len * 2 + len(windows) * 2
        # All geometry is affine in the flattened original observations. Fuse
        # centering, pixel scaling, velocities and regression slopes into one
        # fixed projection rather than launching many small GPU operations at
        # every inference call. This is independent of all training labels.
        feature_matrix = torch.zeros(self.feature_count, self.input_len * 2)
        feature_bias = torch.zeros(self.feature_count)
        for coordinate in range(2):
            scale = self.coordinate_scale[coordinate]
            anchor_index = (self.input_len - 1) * 2 + coordinate
            feature_matrix[coordinate, anchor_index] = scale
            feature_bias[coordinate] = -.5 * scale
            for step in range(self.input_len):
                row = 2 + step * 2 + coordinate
                feature_matrix[row, step * 2 + coordinate] += scale
                feature_matrix[row, anchor_index] -= scale
                if self.motion_features and step:
                    row = base_features + step * 2 + coordinate
                    feature_matrix[row, step * 2 + coordinate] = self.hz * scale
                    feature_matrix[row, (step - 1) * 2 + coordinate] = -self.hz * scale
            if self.motion_features:
                for index in range(len(windows)):
                    row = base_features + self.input_len * 2 + index * 2 + coordinate
                    feature_matrix[row, coordinate::2] = weights[index] * scale
                    feature_matrix[row, anchor_index] -= weights[index].sum() * scale
        self.register_buffer('feature_matrix', feature_matrix)
        self.register_buffer('feature_bias', feature_bias)
        self.base_feature_count = base_features
        blocks = []
        for index in range(layers):
            blocks.extend([nn.Linear(self.feature_count if index == 0 else width, width), nn.ReLU()])
            if dropout:
                blocks.append(nn.Dropout(dropout))
        self.encoder = nn.Sequential(*blocks)
        self.head = nn.Linear(width, self.pred_len * 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.linear_skip = nn.Linear(base_features, self.pred_len * 2) if use_skip else None
        if self.linear_skip is not None:
            nn.init.zeros_(self.linear_skip.weight)
            nn.init.zeros_(self.linear_skip.bias)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.input_len, 2):
            raise ValueError('Expected normalized history with shape [N,L,2]')
        anchor = x[:, -1:]
        features = F.linear(x.flatten(1), self.feature_matrix, self.feature_bias)
        displacement = self.head(self.encoder(features))
        if self.linear_skip is not None:
            displacement = displacement + self.linear_skip(features[:, :self.base_feature_count])
        return anchor + displacement.reshape(len(x), self.pred_len, 2) / self.coordinate_scale


def build_model(config):
    architecture = config.get('architecture', config.get('model', 'transformer'))
    if architecture == 'flat_residual_mlp':
        return FlatResidualMLP(config)
    return previous_model(config)
