"""Frozen feature encoders for the drifting loss"""

import timm
import torch
import torch.nn.functional as F
from torch import nn


class TimmEncoder(nn.Module):
    def __init__(self, name='convnextv2_atto.fcmae_ft_in1k', size=128, pretrained=True, out_indices=None):
        super().__init__()
        kwargs = {} if out_indices is None else {'out_indices': out_indices}
        self.model = timm.create_model(name, pretrained=pretrained, features_only=True, **kwargs)
        config = self.model.pretrained_cfg
        self.register_buffer('mean', torch.tensor(config['mean']).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(config['std']).view(1, 3, 1, 1), persistent=False)
        self.size = size
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, images):
        x = (images + 1) / 2
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
        return self.model((x - self.mean) / self.std)
