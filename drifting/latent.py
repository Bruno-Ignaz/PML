"""Generator in the latent space of a frozen VAE (paper Sec. 3.4, tokenizer)"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .generator import Generator

_VAES = {}


def load_vae(name, device):
    key = (name, str(device))
    if key not in _VAES:
        from diffusers import AutoencoderKL
        _VAES[key] = AutoencoderKL.from_pretrained(name).to(device).eval().requires_grad_(False)
    return _VAES[key]


class LatentGenerator(nn.Module):
    def __init__(self, vae='stabilityai/sd-vae-ft-ema', vae_size=128, vae_chunk=16, image_size=32,
                 checkpointing=False, **generator_args):
        super().__init__()
        self.vae, self.vae_size, self.vae_chunk, self.image_size = vae, vae_size, vae_chunk, image_size
        self.net = Generator(image_size=vae_size // 8, channels=4, checkpointing=checkpointing, **generator_args)

    def sample_inputs(self, count, device=None, generator=None):
        return self.net.sample_inputs(count, device, generator)

    def decode(self, latents):
        vae = load_vae(self.vae, latents.device)
        images = vae.decode(latents / vae.config.scaling_factor).sample
        return F.interpolate(images, size=self.image_size, mode='area')

    def forward(self, noise, labels, style):
        latents = self.net(noise, labels, style)
        if not torch.is_grad_enabled():
            return torch.cat([self.decode(part) for part in latents.split(self.vae_chunk)])
        return torch.cat([checkpoint(self.decode, part, use_reentrant=False) for part in latents.split(self.vae_chunk)])


def build_generator(args, checkpointing=False):
    if args.get('vae'):
        return LatentGenerator(**args, checkpointing=checkpointing)
    return Generator(**args, checkpointing=checkpointing)
