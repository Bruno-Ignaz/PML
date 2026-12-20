"""Count the cost of one generator forward pass (one image) for the three models in the baseline table.

All counts use PyTorch's FlopCounterMode, which counts matmuls, convolutions and attention.
It counts one multiply-add as 2 FLOPs. The script prints both conventions:
  FLOPs = PyTorch's count (2 per multiply-add)
  MACs  = FLOPs / 2 (1 per multiply-add), the convention of DiT, thop, fvcore and ptflops ("GFLOPs" in most papers)

Usage (each model is optional, give the path of the code it needs):
  python count_gflops.py --drifting /path/to/PML              # our repo (drifting/generator.py)
  python count_gflops.py --stylegan /path/to/stylegan2-ada-pytorch [--stylegan-pkl network-snapshot.pkl]
  python count_gflops.py --ddpm /path/to/Diffusion            # FutureXiang/Diffusion
Runs on the CPU and needs no GPU.
"""
import argparse
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode


def count(fn):
    # the math backend of scaled_dot_product_attention runs as bmm, so FlopCounterMode also counts the attention
    with FlopCounterMode(display=False) as counter, torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        fn()
    return counter.get_total_flops() / 1e9


def report(name, model, gflops, nfe=1):
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'{name}: {params:.1f}M params | per forward {gflops:.2f} GFLOPs = {gflops / 2:.2f} GMACs'
          f' | NFE {nfe} | per image {nfe * gflops:.1f} GFLOPs = {nfe * gflops / 2:.1f} GMACs')


def drifting(repo):
    sys.path.insert(0, repo)
    from drifting.generator import Generator
    g = Generator().eval()  # defaults = DiT-S/2 of all runs: dim 384, depth 12, 6 heads, patch 2, 16 register and 32 style tokens
    noise, style = g.sample_inputs(1)
    report('Drifting (DiT-S/2)', g, count(lambda: g(noise, torch.zeros(1, dtype=torch.long), style)))


def stylegan(repo, pkl=None):
    sys.path.insert(0, repo)
    if pkl:  # count the trained G_ema from a snapshot (unpickling runs code, only use your own snapshots)
        import legacy
        with open(pkl, 'rb') as f:
            g = legacy.load_network_pkl(f)['G_ema'].eval().float()
    else:  # the cifar configuration of train.py (--cfg=cifar), as in the trained snapshots
        from training.networks import Generator
        g = Generator(z_dim=512, w_dim=512, c_dim=10, img_resolution=32, img_channels=3,
                      mapping_kwargs=dict(num_layers=2),
                      synthesis_kwargs=dict(channel_base=32768, channel_max=512, num_fp16_res=4, conv_clamp=256)).eval()
    z = torch.randn(1, g.z_dim)
    c = torch.nn.functional.one_hot(torch.tensor([3]), g.c_dim).float()
    report('StyleGAN2-ADA generator (mapping + synthesis)', g, count(lambda: g(z, c, noise_mode='const', force_fp32=True)))


def ddpm(repo):
    sys.path.insert(0, repo)
    import yaml
    from model.unet_guide import UNet_guide
    cfg = yaml.safe_load(open(f'{repo}/config/cifar_conditional.yaml'))
    net = UNet_guide(**cfg['network']).eval()
    x, t = torch.randn(1, 3, 32, 32), torch.full((1,), 0.5)
    c, mask = torch.zeros(1, dtype=torch.long), torch.zeros(1)
    # DDIM with 100 steps and classifier-free guidance: two forward passes per step (with and without the class)
    report('DDPM UNet (DDIM 100 steps, CFG)', net, count(lambda: net(x, t, c, mask)), nfe=200)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--drifting')
    ap.add_argument('--stylegan')
    ap.add_argument('--stylegan-pkl')
    ap.add_argument('--ddpm')
    args = ap.parse_args()
    if args.drifting:
        drifting(args.drifting)
    if args.stylegan:
        stylegan(args.stylegan, args.stylegan_pkl)
    if args.ddpm:
        ddpm(args.ddpm)
