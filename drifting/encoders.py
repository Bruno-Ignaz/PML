"""Frozen feature encoders for the drifting loss"""

import timm
import torch
import torch.nn.functional as F
from torch import nn


def random_shift(x, pad):
    # Independent random translation per image (reflect padding), so the patch grid of a ViT never lines up
    b, c, h, w = x.shape
    x = F.pad(x, (pad, pad, pad, pad), mode='reflect')
    dy = torch.randint(0, 2 * pad + 1, (b, 1), device=x.device)
    dx = torch.randint(0, 2 * pad + 1, (b, 1), device=x.device)
    rows = (dy + torch.arange(h, device=x.device))[:, None, :, None]
    cols = (dx + torch.arange(w, device=x.device))[:, None, None, :]
    batch = torch.arange(b, device=x.device)[:, None, None, None]
    channel = torch.arange(c, device=x.device)[None, :, None, None]
    return x[batch, channel, rows, cols]


class TimmEncoder(nn.Module):
    def __init__(self, name='convnextv2_atto.fcmae_ft_in1k', size=128, pretrained=True, out_indices=None, shift=0):
        super().__init__()
        kwargs = {} if out_indices is None else {'out_indices': out_indices}
        self.model = timm.create_model(name, pretrained=pretrained, features_only=True, **kwargs)
        config = self.model.pretrained_cfg
        self.register_buffer('mean', torch.tensor(config['mean']).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(config['std']).view(1, 3, 1, 1), persistent=False)
        self.size = size
        self.shift = shift
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, images):
        x = (images + 1) / 2
        if self.shift:
            x = random_shift(x, self.shift)
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
        return self.model((x - self.mean) / self.std)
