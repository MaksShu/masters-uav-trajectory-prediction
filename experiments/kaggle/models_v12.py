"""Compact joint-patch forecasting with observed-only normalization and SSL.

This adapts ideas from PatchTST, RevIN, masked trajectory modeling and geometric
motion reasoning; it is not an implementation or reproduction of those papers.
Every inference input is observed XY. Additional context channels are ignored.
"""
import math
import torch
from torch import nn
from .models_v2 import _positive_float, _positive_int
from .models_v10 import build_model as previous_model


def _position(length,width):
    times=torch.arange(length).float()[:,None]
    frequencies=torch.exp(torch.arange(0,width,2).float()*(-math.log(10000.)/width))
    result=torch.zeros(length,width)
    result[:,0::2]=torch.sin(times*frequencies)
    result[:,1::2]=torch.cos(times*frequencies[:result[:,1::2].shape[1]])
    return result


class HybridPatch(nn.Module):
    """Joint XY patches, optional per-instance scaling and invariant trend path.

    Absolute anchor/mean/std/velocity are retained through a conditioning branch
    when v12_stats is enabled. The whole hybrid is therefore not rotation
    equivariant; only geometry_forecast has that property in pixel coordinates.
    All forecast heads and the bounded geometric gain start at persistence.
    """
    def __init__(self,config):
        super().__init__()
        self.input_len=_positive_int(config,'L',60)
        self.pred_len=_positive_int(config,'H',60)
        self.patch_len=_positive_int(config,'v12_patch',5)
        if self.input_len%self.patch_len:raise ValueError('L must be divisible by nonoverlapping v12_patch')
        self.patch_count=self.input_len//self.patch_len
        width=_positive_int(config,'hidden_size',64)
        layers=_positive_int(config,'num_layers',2)
        heads=_positive_int(config,'num_heads',4)
        if width%heads:raise ValueError('hidden_size must be divisible by num_heads')
        dropout=float(config.get('dropout',.2))
        if not math.isfinite(dropout) or not 0<=dropout<1:raise ValueError('dropout must be finite in[0,1)')
        for key in ('v12_revin','v12_stats','v12_geometry'):
            if key in config and not isinstance(config[key],bool):raise ValueError(key+' must be boolean')
        self.revin=config.get('v12_revin',True)
        self.use_stats=config.get('v12_stats',True)
        self.use_geometry=config.get('v12_geometry',False)
        self.ssl_weight=float(config.get('v12_ssl_weight',0.))
        self.mask_ratio=float(config.get('v12_mask_ratio',.4))
        if not math.isfinite(self.ssl_weight) or self.ssl_weight<0:raise ValueError('v12_ssl_weight must be finite nonnegative')
        if not math.isfinite(self.mask_ratio) or not 0<self.mask_ratio<1:raise ValueError('v12_mask_ratio must be in(0,1)')
        if self.ssl_weight and self.patch_count<2:raise ValueError('SSL needs at least two patches')
        if config.get('representation','absolute')!='absolute':raise ValueError('HybridPatch requires absolute representation')
        if config.get('output_mode','nar') not in ('nar','parallel'):raise ValueError('HybridPatch requires parallel output')
        self.hz=_positive_float(config,'model_hz',30.)
        self.std_floor=_positive_float(config,'v12_std_floor',.05)
        self.register_buffer('coordinate_scale',torch.tensor([
            _positive_float(config,'frame_width',1920.)/100.,
            _positive_float(config,'frame_height',1080.)/100.]))
        self.patch_projection=nn.Linear(self.patch_len*2,width)
        self.register_buffer('patch_position',_position(self.patch_count,width))
        self.mask_token=nn.Parameter(torch.empty(width));nn.init.normal_(self.mask_token,std=.02)
        self.stats_projection=nn.Sequential(nn.Linear(8,width),nn.GELU(),nn.Linear(width,width))
        block=nn.TransformerEncoderLayer(width,heads,width*2,dropout,activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(block,layers,norm=nn.LayerNorm(width),enable_nested_tensor=False)
        self.head=nn.Sequential(nn.Linear(self.patch_count*width,width*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(width*2,self.pred_len*2))
        self.linear_skip=nn.Linear(self.input_len*2,self.pred_len*2)
        for layer in (self.head[-1],self.linear_skip):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        self.reconstruction_head=nn.Linear(width,self.patch_len*2)
        windows=sorted({min(self.input_len,n) for n in (3,7,15,30,self.input_len)})
        slopes=torch.zeros(len(windows),self.input_len)
        for index,n in enumerate(windows):
            if n>1:
                times=torch.arange(n).float()/self.hz;times-=times.mean()
                slopes[index,-n:]=times/times.square().sum()
        self.register_buffer('slope_weights',slopes)
        future=torch.arange(1,self.pred_len+1).float()/self.hz
        basis=torch.stack([future,*[tau*(-torch.expm1(-future/tau)) for tau in (.25,.75,2.)]],dim=-1)
        self.register_buffer('future_basis',basis)
        count=1+4*len(windows)
        self.geometry_head=nn.Sequential(nn.Linear(len(windows)**2,width),nn.GELU(),nn.Linear(width,self.pred_len*count))
        nn.init.zeros_(self.geometry_head[-1].weight);nn.init.zeros_(self.geometry_head[-1].bias)
        with torch.no_grad():self.geometry_head[-1].bias.reshape(self.pred_len,count)[:,0]=3.
        self.geometry_gain=nn.Parameter(torch.zeros(()))

    def _xy(self,x):
        if x.ndim!=3 or x.shape[1]!=self.input_len or x.shape[2] not in (2,27):
            raise ValueError('Expected observed [B,L,2] or[B,L,27] inputs')
        return x[...,:2]

    def normalize_observed(self,x,visible=None):
        """Visible-only statistics; masked values cannot reach any encoder path."""
        xy=self._xy(x)*self.coordinate_scale
        if visible is None:visible=torch.ones(xy.shape[:2],dtype=torch.bool,device=xy.device)
        if visible.shape!=xy.shape[:2] or visible.dtype!=torch.bool or not visible[:,-1].all():
            raise ValueError('Visible mask must keep the anchor point observed')
        safe=torch.where(visible[...,None],xy,torch.zeros_like(xy))
        count=visible.sum(1).clamp_min(1).to(xy.dtype)[:,None,None]
        mean=safe.sum(1,keepdim=True)/count
        difference=torch.where(visible[...,None],xy-mean,torch.zeros_like(xy))
        std=torch.sqrt((difference.square().sum(1,keepdim=True)/count).clamp_min(self.std_floor**2))
        anchor=xy[:,-1:]
        origin=mean if self.revin else anchor
        scale=std if self.revin else torch.ones_like(std)
        normalized=torch.where(visible[...,None],(safe-origin)/scale,torch.zeros_like(safe))
        indices=torch.arange(self.input_len,device=xy.device).expand(len(xy),-1)
        previous=torch.where(visible&(indices<self.input_len-1),indices,torch.zeros_like(indices)).max(1).values
        # If only the anchor is visible, this vector is zero, without consulting hidden XY.
        prior=safe[torch.arange(len(xy),device=xy.device),previous]
        has_prior=visible[:,:-1].any(1) if self.input_len>1 else torch.zeros(len(xy),dtype=torch.bool,device=xy.device)
        duration=((self.input_len-1-previous).clamp_min(1)/self.hz).to(xy.dtype)[:,None]
        velocity=torch.where(has_prior[:,None],(anchor[:,0]-prior)/duration,torch.zeros_like(prior))
        stats=torch.cat([anchor[:,0]-self.coordinate_scale*.5,mean[:,0]-self.coordinate_scale*.5,std[:,0].log(),velocity],-1)
        return normalized,origin,scale,stats

    def _encode(self,normalized,stats,patch_mask=None):
        patch=normalized.reshape(len(normalized),self.patch_count,self.patch_len*2)
        tokens=self.patch_projection(patch)
        if patch_mask is not None:tokens=torch.where(patch_mask[...,None],self.mask_token,tokens)
        tokens=tokens+self.patch_position
        if self.use_stats:tokens=tokens+self.stats_projection(stats)[:,None]
        return self.encoder(tokens)

    def geometry_forecast(self,x):
        """Return normalized-XY displacement; isolated branch is Euclidean equivariant."""
        xy=self._xy(x)*self.coordinate_scale
        centered=xy-xy[:,-1:]
        slopes=torch.einsum('wl,blc->bwc',self.slope_weights,centered)
        dot=torch.einsum('bwc,bvc->bwv',slopes,slopes)
        invariant=(dot/(1.+dot.diagonal(dim1=-2,dim2=-1).mean(-1)[:,None,None])).flatten(1)
        expert=slopes[:,None,:,None,:]*self.future_basis[None,:,None,:,None]
        expert=expert.flatten(2,3)
        expert=torch.cat([torch.zeros_like(expert[:,:,:1]),expert],2)
        weights=self.geometry_head(invariant).reshape(len(xy),self.pred_len,-1).softmax(-1)
        displacement=(weights[...,None]*expert).sum(2)*self.geometry_gain.tanh()
        return displacement/self.coordinate_scale

    def forward(self,x):
        xy=self._xy(x)
        normalized,origin,scale,stats=self.normalize_observed(x)
        memory=self._encode(normalized,stats)
        residual=(self.head(memory.flatten(1))+self.linear_skip(normalized.flatten(1))).reshape(len(xy),self.pred_len,2)
        prediction=xy[:,-1:]+residual*scale/self.coordinate_scale
        if self.use_geometry:prediction=prediction+self.geometry_forecast(x)
        return prediction

    def masked_reconstruct(self,x,patch_mask):
        """Reconstruct observed history, never forecast targets; True means hidden."""
        self._xy(x)
        if patch_mask.shape!=(len(x),self.patch_count) or patch_mask.dtype!=torch.bool or patch_mask[:,-1].any():
            raise ValueError('Expected boolean patch mask with final anchor patch visible')
        point_mask=patch_mask.repeat_interleave(self.patch_len,dim=1)
        normalized,origin,scale,stats=self.normalize_observed(x,visible=~point_mask)
        memory=self._encode(normalized,stats,patch_mask)
        reconstruction=self.reconstruction_head(memory).reshape(len(x),self.input_len,2)
        return (reconstruction*scale+origin)/self.coordinate_scale,point_mask

    def auxiliary_loss(self,x):
        """Already-weighted masked-history loss. No Y argument or future context."""
        if not self.ssl_weight:return x.new_zeros(())
        count=max(1,min(self.patch_count-1,int(round(self.patch_count*self.mask_ratio))))
        # Whole contiguous patches are removed in both coordinate channels.
        start=torch.randint(0,self.patch_count-count,(len(x),),device=x.device)
        index=torch.arange(self.patch_count,device=x.device)[None]
        mask=(index>=start[:,None])&(index<start[:,None]+count)
        prediction,points=self.masked_reconstruct(x,mask)
        error=(prediction-self._xy(x))*self.coordinate_scale
        return self.ssl_weight*error.square()[points].mean()


def build_model(config):
    if config.get('architecture',config.get('model','transformer'))=='hybrid_patch':return HybridPatch(config)
    return previous_model(config)
