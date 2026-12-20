import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


def _sincos_2d(dim, size):
    quarter = dim // 4
    freqs = torch.exp(-math.log(10000) * torch.arange(quarter) / quarter)
    rows, cols = torch.meshgrid(torch.arange(size).float(), torch.arange(size).float(), indexing='ij')
    parts = [f(c.flatten()[:, None] * freqs) for c in (rows, cols) for f in (torch.sin, torch.cos)]
    return torch.cat(parts, dim=1)


def _modulate(x, shift, scale):
    return x * (1 + scale) + shift


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        hidden = 64 * round(dim * 8 / 3 / 64)
        self.norm1 = nn.RMSNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.RMSNorm(dim // heads)
        self.k_norm = nn.RMSNorm(dim // heads)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.RMSNorm(dim, elementwise_affine=False)
        self.gate_up = nn.Linear(dim, 2 * hidden)
        self.down = nn.Linear(hidden, dim)
        self.ada = nn.Linear(dim, 6 * dim)

    def forward(self, x, cond):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(F.silu(cond)).unsqueeze(1).chunk(6, dim=-1)
        b, n, d = x.shape
        h = _modulate(self.norm1(x), shift1, scale1)
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v)
        x = x + gate1 * self.proj(h.transpose(1, 2).reshape(b, n, d))
        gate, up = self.gate_up(_modulate(self.norm2(x), shift2, scale2)).chunk(2, dim=-1)
        return x + gate2 * self.down(F.silu(gate) * up)


class Generator(nn.Module):
    def __init__(self, num_classes=10, image_size=32, channels=3, patch=2, dim=384, depth=12, heads=6,
                 register_tokens=16, style_tokens=32, style_codebook=64, checkpointing=False):
        super().__init__()
        self.checkpointing = checkpointing
        self.image_size, self.channels, self.patch = image_size, channels, patch
        self.style_tokens, self.style_codebook = style_tokens, style_codebook
        self.grid = image_size // patch

        self.embed = nn.Linear(channels * patch * patch, dim)
        self.register_buffer('position', _sincos_2d(dim, self.grid).unsqueeze(0), persistent=False)
        self.class_embed = nn.Embedding(num_classes, dim)
        self.style_embed = nn.Embedding(style_codebook, dim)
        self.registers = nn.Parameter(torch.zeros(1, register_tokens, dim))
        self.register_cond = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.RMSNorm(dim, elementwise_affine=False)
        self.ada = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, channels * patch * patch)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        for embedding in (self.class_embed, self.style_embed):
            nn.init.normal_(embedding.weight, std=0.02)
        nn.init.normal_(self.registers, std=0.02)
        for ada in [block.ada for block in self.blocks] + [self.ada]:
            nn.init.zeros_(ada.weight)
            nn.init.zeros_(ada.bias)

    def sample_inputs(self, count, device=None, generator=None):
        noise = torch.randn(count, self.channels, self.image_size, self.image_size, device=device, generator=generator)
        style = torch.randint(self.style_codebook, (count, self.style_tokens), device=device, generator=generator)
        return noise, style

    def forward(self, noise, labels, style):
        b, c, g, p = noise.shape[0], self.channels, self.grid, self.patch
        x = noise.view(b, c, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(b, g * g, c * p * p)
        x = self.embed(x) + self.position

        cond = self.class_embed(labels) + self.style_embed(style).sum(dim=1)
        registers = self.registers + self.register_cond(cond).unsqueeze(1)
        x = torch.cat([registers, x], dim=1)
        for block in self.blocks:
            if self.checkpointing and torch.is_grad_enabled():
                x = checkpoint(block, x, cond, use_reentrant=False)
            else:
                x = block(x, cond)
        x = x[:, registers.shape[1]:]

        shift, scale = self.ada(F.silu(cond)).unsqueeze(1).chunk(2, dim=-1)
        x = self.out(_modulate(self.norm(x), shift, scale))
        return x.view(b, g, g, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c, g * p, g * p)


def build_generator(args, checkpointing=False):
    # args: the 'generator' dict stored in every checkpoint
    return Generator(**args, checkpointing=checkpointing)
