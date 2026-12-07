"""Deterministic XY adaptations of DLinear and channel-independent PatchTST.

These are compact task adaptations, not exact paper reproductions. Only observed
XY is consumed; all H points are emitted once. No test-dependent mode selection.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .models_v2 import _positive_int, _positive_float
from .models_v12 import build_model as previous_model, _position


class _XY(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.input_len=_positive_int(config,'L',60);self.pred_len=_positive_int(config,'H',60)
        if config.get('representation','absolute')!='absolute':raise ValueError('V13 requires absolute XY representation')
        if config.get('output_mode','nar') not in ('nar','parallel'):raise ValueError('V13 requires parallel outputs')
        self.register_buffer('coordinate_scale',torch.tensor([_positive_float(config,'frame_width',1920.)/100.,_positive_float(config,'frame_height',1080.)/100.]))

    def xy(self,x):
        if x.ndim!=3 or x.shape[1]!=self.input_len or x.shape[-1] not in (2,27):raise ValueError('Expected observed [B,L,2] or [B,L,27]')
        return x[...,:2]


class DLinearXY(_XY):
    """Last-centered moving-average trend/residual with shared channel heads."""
    def __init__(self,config):
        super().__init__(config)
        self.kernel=_positive_int(config,'v13_kernel',5)
        if self.kernel%2!=1:raise ValueError('v13_kernel must be odd')
        self.trend=nn.Linear(self.input_len,self.pred_len)
        self.residual=nn.Linear(self.input_len,self.pred_len)
        # Initial predictor is an observed-history mean, as in direct linear
        # forecasting, rather than a random projection or oracle extrapolator.
        for head in (self.trend,self.residual):
            nn.init.constant_(head.weight,1./self.input_len);nn.init.zeros_(head.bias)

    def forward(self,x):
        xy=self.xy(x);anchor=xy[:,-1:];centered=((xy-anchor)*self.coordinate_scale).transpose(1,2)
        pad=(self.kernel-1)//2
        trend=F.avg_pool1d(F.pad(centered,(pad,pad),mode='replicate'),self.kernel,stride=1)
        result=self.trend(trend)+self.residual(centered-trend)
        return anchor+result.transpose(1,2)/self.coordinate_scale


class PatchTSTXY(_XY):
    """Shared univariate patch encoder; XY channels folded into batch.

    Per-window observed-only centering/scaling and shared forecasting head.
    Channel independence is intentional and differs from V12 joint XY tokens.
    """
    def __init__(self,config):
        super().__init__(config)
        self.patch=_positive_int(config,'v13_patch',5)
        self.stride=_positive_int(config,'v13_patch_stride',5)
        if self.patch>self.input_len:raise ValueError('Patch exceeds observed length')
        self.patch_count=1+(self.input_len-self.patch)//self.stride
        if (self.input_len-self.patch)%self.stride:raise ValueError('Patch grid must include final observed point')
        width=_positive_int(config,'hidden_size',64);heads=_positive_int(config,'num_heads',4);layers=_positive_int(config,'num_layers',2)
        if width%heads:raise ValueError('hidden_size must be divisible by num_heads')
        dropout=float(config.get('dropout',.1))
        if not math.isfinite(dropout) or not 0<=dropout<1:raise ValueError('Invalid dropout')
        self.std_floor=_positive_float(config,'v13_std_floor',.05)
        self.revin=bool(config.get('v13_revin',True))
        self.embed=nn.Linear(self.patch,width)
        self.register_buffer('position',_position(self.patch_count,width))
        layer=nn.TransformerEncoderLayer(width,heads,width*2,dropout,activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,layers,norm=nn.LayerNorm(width),enable_nested_tensor=False)
        self.head=nn.Linear(self.patch_count*width,self.pred_len)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def forward(self,x):
        xy=self.xy(x);pixel=xy*self.coordinate_scale;anchor=pixel[:,-1:]
        origin=pixel.mean(1,keepdim=True) if self.revin else anchor
        scale=pixel.var(1,keepdim=True,unbiased=False).clamp_min(self.std_floor**2).sqrt() if self.revin else torch.ones_like(origin)
        normalized=((pixel-origin)/scale).transpose(1,2)
        tokens=normalized.unfold(-1,self.patch,self.stride).reshape(len(xy)*2,self.patch_count,self.patch)
        encoded=self.encoder(self.embed(tokens)+self.position)
        residual=self.head(encoded.flatten(1)).reshape(len(xy),2,self.pred_len).transpose(1,2)
        # Anchor residual avoids a mean-reversion jump at initialization.
        return (anchor+residual*scale)/self.coordinate_scale


def build_model(config):
    name=config.get('architecture',config.get('model','transformer'))
    if name=='dlinear_xy':return DLinearXY(config)
    if name=='patchtst_xy':return PatchTSTXY(config)
    return previous_model(config)
