"""Original Transformer+MLP with explicit teacher-forced training windows.

The base architecture is copied verbatim from App/predictors/transformer.py.
forward() is always free-running; no future target argument is accepted.
"""
import torch
import torch.nn as nn
import numpy as np


class TransformerTrajectoryPredictor(nn.Module):
    def __init__(self, input_len=30, pred_len=60, hidden_size=128,
                 num_layers=3, num_heads=4, dropout=0.2):
        super().__init__()
        self.input_len = input_len
        self.pred_len = pred_len

        self.input_proj = nn.Linear(2, hidden_size)

        self.pos_encoding = self._build_positional_encoding(input_len, hidden_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 2,
            dropout=dropout,
            batch_first=True,
            activation="relu"
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.decoder = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, pred_len * 2)
        )

    def _build_positional_encoding(self, length, dim):
        """Builds sinusoidal positional encoding matrix [length, dim]."""
        pos = torch.arange(length, dtype=torch.float).unsqueeze(1)
        i = torch.arange(dim, dtype=torch.float).unsqueeze(0)
        angle_rates = 1 / torch.pow(10000, (2 * (i // 2)) / dim)
        angle_rads = pos * angle_rates
        pos_encoding = torch.zeros(length, dim)
        pos_encoding[:, 0::2] = torch.sin(angle_rads[:, 0::2])
        pos_encoding[:, 1::2] = torch.cos(angle_rads[:, 1::2])
        return pos_encoding.unsqueeze(0)

    def forward(self, x):
        batch_size = x.size(0)

        x = self.input_proj(x)

        x = x + self.pos_encoding[:, :self.input_len, :].to(x.device)

        memory = self.encoder(x)

        context = memory.mean(dim=1)

        out = self.decoder(context)
        return out.view(batch_size, self.pred_len, 2)


ORIGINAL_SOURCE_SHA256 = 'f4331f65813016f436e5e0286b9374eab7236796e5389767d978a02b01d654f4'

from .models_v13 import build_model as previous_model


def _integer(config,key,default):
    value=config.get(key,default)
    if isinstance(value,bool) or not isinstance(value,int) or value<1:
        raise ValueError(key+' must be a positive integer')
    return value


class OriginalWindowForecast(nn.Module):
    """One shared original network re-encodes a fixed-length rolling history.

    Four stages:15+15+15+15. Eight stages:8+7 repeated four times. For eight
    stages the shared network emits eight points; the last is ignored on
    seven-point stages. All60 future points are retained in the full forecast.
    """
    def __init__(self,config):
        super().__init__()
        self.normalization_policy='original_absolute_frame_normalized_xy_no_fitted_statistics'
        self.input_len=_integer(config,'L',30)
        self.pred_len=_integer(config,'H',60)
        self.stages=_integer(config,'v14_stages',1)
        if self.stages not in (1,4,8):raise ValueError('Use one, four or eight stages')
        if self.pred_len!=60:raise ValueError('V14 preserves the full H60 target')
        if config.get('representation','absolute')!='absolute':raise ValueError('Original architecture uses absolute XY')
        if config.get('output_mode','nar') not in ('nar','parallel'):raise ValueError('V14 block head must be parallel')
        if self.stages==1:self.stage_lengths=(60,)
        elif self.stages==4:self.stage_lengths=(15,)*4
        else:self.stage_lengths=(8,7)*4
        self.boundaries=tuple(np.cumsum((0,)+self.stage_lengths).tolist())
        self.base=TransformerTrajectoryPredictor(
            input_len=self.input_len,pred_len=max(self.stage_lengths),
            hidden_size=_integer(config,'hidden_size',128),
            num_layers=_integer(config,'num_layers',3),
            num_heads=_integer(config,'num_heads',4),dropout=float(config.get('dropout',.2)))

    def _check_history(self,x):
        if x.ndim!=3 or x.shape[1:]!=(self.input_len,2):raise ValueError('Expected observed [B,L,2]')
        if not torch.isfinite(x).all():raise ValueError('History must be finite')

    def _check_target(self,x,y):
        if y.ndim!=3 or y.shape!=(len(x),self.pred_len,2):raise ValueError('Expected complete [B,60,2] target')
        if not torch.isfinite(y).all():raise ValueError('Target must be finite')

    def forward_blocks(self,x):
        self._check_history(x)
        history=x;blocks=[]
        for size in self.stage_lengths:
            block=self.base(history)[:,:size]
            blocks.append(block)
            history=torch.cat([history,block],dim=1)[:,-self.input_len:]
        return tuple(blocks)

    def teacher_forced_blocks(self,x,y):
        self._check_history(x);self._check_target(x,y)
        blocks=[]
        for start,size in zip(self.boundaries[:-1],self.stage_lengths):
            history=torch.cat([x,y[:,:start]],dim=1)[:,-self.input_len:]
            blocks.append(self.base(history)[:,:size])
        return tuple(blocks)

    def forward_teacher_forced(self,x,y):
        return torch.cat(self.teacher_forced_blocks(x,y),dim=1)

    def forward(self,x):
        return torch.cat(self.forward_blocks(x),dim=1)


def build_model(config):
    if config.get('architecture',config.get('model','transformer'))=='original_window_transformer':
        return OriginalWindowForecast(config)
    return previous_model(config)
