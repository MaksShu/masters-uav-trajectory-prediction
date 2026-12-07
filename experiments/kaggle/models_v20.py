"""Pinned official architectures with explicit UAV coordinate adapters.

Vendor modules retain the official model computation. The wrappers adapt input
units, horizons and public absolute-XY outputs to the common UAV benchmark.
"""
from types import SimpleNamespace
import torch
from torch import nn
from .models_v19 import build_model as previous_model
from .vendor_v20.dlinear.models.DLinear import Model as DLinear
from .vendor_v20.patchtst.models.PatchTST import Model as PatchTST
from .vendor_v20.trajectory.individual_TF import IndividualTF
from .vendor_v20.trajectory.transformer.functional import subsequent_mask


def dimensions(config):
    length, horizon = config.get('L', 30), config.get('H', 60)
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 2 for v in (length, horizon)):
        raise ValueError('Positive integer L/H >=2 required')
    return length, horizon


class OfficialDLinear(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_len, self.pred_len = dimensions(config)
        self.model = DLinear(SimpleNamespace(seq_len=self.input_len,
            pred_len=self.pred_len, enc_in=2, individual=config.get('v20_individual', False)))
        self.normalization_policy = 'Frame-normalized absolute XY; official DLinear kernel25, no added centering or residual'

    def forward(self, x):
        if x.shape[1:] != (self.input_len, 2):
            raise ValueError('Expected observed XY')
        return self.model(x)


class OfficialPatchTST(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_len, self.pred_len = dimensions(config)
        patch = int(config.get('v20_patch_len', 16))
        if not 1 <= patch <= self.input_len:
            raise ValueError('Patch must fit observed history')
        args = SimpleNamespace(enc_in=2, seq_len=self.input_len, pred_len=self.pred_len,
            e_layers=int(config.get('num_layers', 3)), n_heads=int(config.get('num_heads', 4)),
            d_model=int(config.get('hidden_size', 16)), d_ff=int(config.get('v20_d_ff', 128)),
            dropout=float(config.get('dropout', .3)), fc_dropout=float(config.get('v20_fc_dropout', .3)),
            head_dropout=float(config.get('v20_head_dropout', 0.)), individual=False,
            patch_len=patch, stride=int(config.get('v20_stride', 8)), padding_patch='end',
            revin=True, affine=True, subtract_last=False, decomposition=False, kernel_size=25)
        self.model = PatchTST(args)
        self.normalization_policy = 'Official PatchTST RevIN mean/std with affine, official denormalization; absolute frame-normalized XY'

    def forward(self, x):
        if x.shape[1:] != (self.input_len, 2):
            raise ValueError('Expected observed XY')
        return self.model(x)


class OfficialGiuliari(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_len, self.pred_len = dimensions(config)
        self.model = IndividualTF(2, 3, 3, N=int(config.get('num_layers', 6)),
            d_model=int(config.get('hidden_size', 512)), d_ff=int(config.get('v20_d_ff', 2048)),
            h=int(config.get('num_heads', 8)), dropout=float(config.get('dropout', .1)))
        mean = torch.tensor(config.get('v20_velocity_mean', [0., 0.]), dtype=torch.float32)
        std = torch.tensor(config.get('v20_velocity_std', [1., 1.]), dtype=torch.float32)
        if mean.shape != (2,) or std.shape != (2,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
            raise ValueError('Finite train-fitted velocity mean/std required')
        self.register_buffer('velocity_mean', mean)
        self.register_buffer('velocity_std', std)
        self.flag_weight = float(config.get('v20_flag_loss_weight', 1.))
        self._teacher_flags = None
        self.stage_lengths = [self.pred_len]
        self.normalization_policy = 'Observed L-1 velocities normalized by frozen TRAIN-only mean/std; outputs denormalized and cumulatively summed from last observed XY'

    def source(self, x):
        if x.shape[1:] != (self.input_len, 2):
            raise ValueError('Expected observed XY')
        return (torch.diff(x, dim=1) - self.velocity_mean) / self.velocity_std

    def start(self, x):
        result = x.new_zeros((len(x), 1, 3))
        result[..., 2] = 1.
        return result

    def masks(self, source, length):
        src_mask = torch.ones((len(source), 1, source.shape[1]), dtype=torch.bool, device=source.device)
        tgt_mask = subsequent_mask(length).to(source.device).expand(len(source), -1, -1)
        return src_mask, tgt_mask

    def positions(self, x, velocities):
        delta = velocities * self.velocity_std + self.velocity_mean
        return x[:, -1:] + delta.cumsum(1)

    def forward_teacher_forced(self, x, target):
        if target.shape != (len(x), self.pred_len, 2):
            raise ValueError('Expected matching future XY targets')
        source = self.source(x)
        previous = torch.cat((x[:, -1:], target[:, :-1]), 1)
        velocity = (target - previous - self.velocity_mean) / self.velocity_std
        prefix = torch.cat((velocity[:, :-1], target.new_zeros((len(x), self.pred_len-1, 1))), -1)
        decoder = torch.cat((self.start(x), prefix), 1)
        src_mask, tgt_mask = self.masks(source, self.pred_len)
        output = self.model(source, decoder, src_mask, tgt_mask)
        self._teacher_flags = output[..., 2]
        return self.positions(x, output[..., :2])

    def auxiliary_loss(self, x):
        if self._teacher_flags is None:
            return x.new_zeros(())
        return self.flag_weight * self._teacher_flags.abs().mean()

    def forward(self, x):
        self._teacher_flags = None
        source = self.source(x)
        src_mask, _ = self.masks(source, 1)
        # Encode observed history once. Eval outputs match the official loop
        # which recomputes the identical source memory at every decoder step.
        memory = self.model.model.encode(source, src_mask)
        decoder = self.start(x)
        for _ in range(self.pred_len):
            _, tgt_mask = self.masks(source, decoder.shape[1])
            decoded = self.model.model.decode(memory, src_mask, decoder, tgt_mask)
            output = self.model.model.generator(decoded[:, -1:])
            decoder = torch.cat((decoder, output), 1)
        return self.positions(x, decoder[:, 1:, :2])


def build_model(config):
    constructors = {'official_giuliari': OfficialGiuliari,
                    'official_patchtst': OfficialPatchTST,
                    'official_dlinear': OfficialDLinear}
    constructor = constructors.get(config.get('model'))
    return constructor(config) if constructor else previous_model(config)
