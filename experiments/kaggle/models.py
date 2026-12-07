"""Configurable research networks; all public representations use [N,T,2]."""
import math
import torch
from torch import nn


def encode_history(x, representation='absolute'):
    if representation == 'absolute': return x
    if representation == 'relative': return x - x[:, -1:]
    if representation == 'velocity': return torch.diff(x, dim=1, prepend=x[:, :1])
    raise ValueError(f'Unknown representation: {representation}')


def encode_target(x, y, representation='absolute'):
    if representation == 'absolute': return y
    if representation == 'relative': return y - x[:, -1:]
    if representation == 'velocity': return torch.diff(torch.cat([x[:, -1:], y], 1), dim=1)
    raise ValueError(f'Unknown representation: {representation}')


def decode_prediction(x, prediction, representation='absolute'):
    if representation == 'absolute': return prediction
    if representation == 'relative': return prediction + x[:, -1:]
    if representation == 'velocity': return prediction.cumsum(1) + x[:, -1:]
    raise ValueError(f'Unknown representation: {representation}')


def trajectory_loss(prediction, target, config):
    loss = config.get('loss', 'mse')
    if loss == 'mse': return nn.functional.mse_loss(prediction, target)
    if loss == 'smooth_l1': return nn.functional.smooth_l1_loss(prediction, target, beta=float(config.get('smooth_l1_beta', 1.0)))
    if loss == 'ade_fde':
        distances = torch.linalg.vector_norm(prediction-target, dim=-1)
        return distances.mean() + float(config.get('fde_lambda', config.get('fde_weight', 1.0)))*distances[:, -1].mean()
    raise ValueError(f'Unknown loss: {loss}')


class CausalBlock(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.padding = 2*dilation
        self.conv = nn.Conv1d(width, width, 3, padding=self.padding, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        return x + self.dropout(torch.relu(self.conv(x)[..., :-self.padding]))


class TrajectoryModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        self.input_len = int(config.get('L', config.get('input_len', 30)))
        self.pred_len = int(config.get('H', config.get('pred_len', 60)))
        width = int(config.get('hidden_size', 128))
        layers = int(config.get('num_layers', 3))
        heads = int(config.get('num_heads', 4))
        dropout = float(config.get('dropout', .2))
        self.architecture = config.get('architecture', config.get('model', 'transformer')).lower()
        if self.architecture == 'pointwise': self.architecture = 'transformer'; config = dict(config, attention=False)
        self.pooling = config.get('pooling', 'mean')
        self.output_mode = config.get('output_mode', 'nar').lower()
        self.output_mode = {'parallel':'nar', 'autoregressive':'ar'}.get(self.output_mode, self.output_mode)
        if self.pooling not in {'mean', 'last'}: raise ValueError('pooling must be mean or last')
        if self.output_mode not in {'nar', 'ar'}: raise ValueError('output_mode must be nar or ar')
        if min(self.input_len, self.pred_len, width, layers) < 1: raise ValueError('Lengths and widths must be positive')
        self.input_proj = nn.Linear(2, width)
        self.position_kind = config.get('positional_encoding', 'sinusoidal')
        if self.position_kind == 'learned': self.position_kind = 'learnable'
        position = torch.arange(self.input_len).float()[:, None]
        rates = torch.exp(-math.log(10000)*2*(torch.arange(width)//2)/width)
        angles = position*rates
        pe = torch.where((torch.arange(width)%2 == 0)[None], angles.sin(), angles.cos())[None]
        if self.position_kind == 'learnable': self.pos_encoding = nn.Parameter(torch.zeros_like(pe))
        elif self.position_kind in {'sinusoidal', 'none'}: self.register_buffer('pos_encoding', pe if self.position_kind == 'sinusoidal' else torch.zeros_like(pe), persistent=False)
        else: raise ValueError('Unknown positional_encoding')
        if self.architecture == 'transformer' and config.get('attention', True):
            block = nn.TransformerEncoderLayer(width, heads, int(width*float(config.get('ff_ratio', config.get('ff_multiplier', 2)))), dropout, batch_first=True, activation='relu')
            self.encoder = nn.TransformerEncoder(block, layers)
        elif self.architecture in {'transformer', 'mlp'}:
            self.encoder = nn.Sequential(*[nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout)) for _ in range(layers)])
        elif self.architecture in {'gru', 'lstm'}:
            cls = nn.GRU if self.architecture == 'gru' else nn.LSTM
            self.encoder = cls(width, width, layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        elif self.architecture == 'tcn':
            self.encoder = nn.Sequential(*[CausalBlock(width, 2**i, dropout) for i in range(layers)])
        else: raise ValueError(f'Unknown architecture: {self.architecture}')
        self.ar_decoder = config.get('ar_decoder','shared_window')
        if self.ar_decoder not in {'shared_window','gru'}: raise ValueError('Unknown ar_decoder')
        if self.output_mode == 'ar' and self.ar_decoder == 'gru':
            self.ar_cell=nn.GRUCell(2,width)
        self.decoder = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width*2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width*2, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, (self.pred_len if self.output_mode == 'nar' else 1)*2))
    def _context(self, x):
        memory = self.input_proj(x)
        if self.architecture in {'transformer', 'mlp'}: memory = memory + self.pos_encoding
        if self.architecture == 'tcn': memory = self.encoder(memory.transpose(1,2)).transpose(1,2)
        else:
            memory = self.encoder(memory)
            if isinstance(memory, tuple): memory = memory[0]
        return memory.mean(1) if self.pooling == 'mean' else memory[:, -1]
    def _forward(self, x):
        return self.decoder(self._context(x)).reshape(len(x), -1, 2)
    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.input_len, 2): raise ValueError('Unexpected history shape')
        if self.output_mode == 'nar': return self._forward(x)
        if self.ar_decoder == 'gru':
            state=self._context(x)
            previous=x[:, -1]
            outputs=[]
            for _ in range(self.pred_len):
                state=self.ar_cell(previous,state)
                previous=self.decoder(state)
                outputs.append(previous[:,None])
            return torch.cat(outputs,1)
        outputs, history = [], x
        # Free-running, shared one-step network; no future targets enter rollout.
        for _ in range(self.pred_len):
            if self.config.get('representation','absolute') == 'relative':
                anchor = history[:, -1:]
                step = self._forward(history-anchor)+anchor
            else:
                step = self._forward(history)
            outputs.append(step)
            history = torch.cat([history[:, 1:], step], 1)
            if self.config.get('representation','absolute') == 'velocity':
                history = torch.cat([torch.zeros_like(history[:, :1]), history[:, 1:]], 1)
        return torch.cat(outputs, 1)


def build_model(config):
    return TrajectoryModel(config)
