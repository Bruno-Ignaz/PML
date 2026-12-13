import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torchvision.utils import save_image

from .cifar import ClassSampler, load_cifar10
from .encoders import TimmEncoder
from .evaluate_images import Evaluator, generate
from .feature_loss import FeatureDriftLoss
from .latent import build_generator


@dataclass
class ImageConfig:
    # Drifting loss
    encoder: str = 'convnextv2_atto.fcmae_ft_in1k'  # timm name, several joined by ',', or 'none' for pixel space
    pretrained: bool = True
    encoder_size: int = 128
    encoder_shift: int = 0  # random translation by up to this many pixels before the encoder (against ViT grid artifacts)
    pixel_term: bool = True
    temperatures: str = '0.02,0.05,0.2'
    gen_per_class: int = 64  # N_neg, all 10 classes per step
    pos_per_class: int = 64  # N_pos
    groups_per_class: int = 1  # split each class into independent drift groups, N_pos and N_neg per group = per_class / groups (paper Table 2)
    kernel_norm: str = 'xy'  # experimental: xy (paper default), y, none or sinkhorn
    sinkhorn_iterations: int = 5
    attraction_scale: float = 1.0  # anti-symmetry ablation (paper Table 1): 1, 1 is anti-symmetric
    repulsion_scale: float = 1.0

    # Generator
    dim: int = 384
    depth: int = 12
    heads: int = 6
    patch: int = 2
    register_tokens: int = 16
    style_tokens: int = 32
    vae: str = ''  # experimental, e.g. 'stabilityai/sd-vae-ft-ema': generate VAE latents, decode before the loss
    vae_size: int = 128  # decoder output size; latents are vae_size / 8
    vae_chunk: int = 16  # images per checkpointed decoder call

    # Optimization
    steps: int = 20_000
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup: int = 1_000
    decay_start: int = 0  # step where the lr starts a linear decay to zero
    decay_steps: int = 0  # 0 keeps the lr constant
    grad_clip: float = 2.0
    ema: float = 0.999
    extra_ema: str = ''  # more decays kept alongside, e.g. '0.9995,0.9998,0.9999'
    flip: bool = True

    # Logging, eval and hw settings
    log_every: int = 50
    eval_every: int = 2_000
    eval_samples: int = 10_000  # with 50_000 the first 10k also give the 10k FID
    fid_detector: str = ''  # path to inception-2015-12-05.pt: adds the reference FID next to torchvision's
    keep_eval_weights: bool = False  # save the EMA weights at every evaluation in weights/
    checkpoint_every: int = 1_000
    seed: int = 0
    data_root: str = 'data'
    device: str = 'cuda'
    bf16: bool = False
    compile: bool = False
    checkpointing: bool = False


def train(c: ImageConfig, out, resume=False):
    out = Path(out)
    checkpoint_path = out / 'checkpoint.pt'
    resuming = resume and checkpoint_path.exists()
    out.mkdir(parents=True, exist_ok=resume)
    (out / 'samples').mkdir(exist_ok=True)
    device = torch.device(c.device)
    torch.manual_seed(c.seed)

    images, labels = load_cifar10(c.data_root, train=True)
    sampler = ClassSampler(images, labels, c.flip, device)
    generator_args = dict(dim=c.dim, depth=c.depth, heads=c.heads, patch=c.patch,
                          register_tokens=c.register_tokens, style_tokens=c.style_tokens)
    if c.vae:
        generator_args.update(vae=c.vae, vae_size=c.vae_size, vae_chunk=c.vae_chunk)
    model = build_generator(generator_args, checkpointing=c.checkpointing).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    extra_ema = {d: copy.deepcopy(model).requires_grad_(False) for d in c.extra_ema.split(',') if d}
    forward = torch.compile(model) if c.compile else model

    encoder = None if c.encoder == 'none' else [
        TimmEncoder(name, c.encoder_size, c.pretrained, shift=c.encoder_shift) for name in c.encoder.split(',')]
    temperatures = [float(t) for t in c.temperatures.split(',')]
    loss_fn = FeatureDriftLoss(encoder, temperatures, pixel_term=c.pixel_term,
                               kernel_norm=c.kernel_norm, sinkhorn_iterations=c.sinkhorn_iterations,
                               attraction_scale=c.attraction_scale, repulsion_scale=c.repulsion_scale).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=c.lr, betas=(0.9, 0.95), weight_decay=c.weight_decay)
    def lr_factor(s):
        decay = 1.0 if c.decay_steps == 0 else min(1.0, max(0.0, 1 - (s - c.decay_start) / c.decay_steps))
        return min(1.0, (s + 1) / c.warmup) * decay
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    evaluator = Evaluator(images, device, cache=Path(c.data_root) / 'cifar10_train_inception.npz',
                          standard=c.fid_detector or None)

    step = 0
    if resuming:
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        for decay, averaged in extra_ema.items():
            if decay in state.get('extra_ema', {}):
                averaged.load_state_dict(state['extra_ema'][decay])
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        step = state['step']
        (out / f'config_resume_{step:06d}.json').write_text(json.dumps(asdict(c), indent=2))
    else:
        metadata = {
            'config': asdict(c),
            'generator': generator_args,
            'parameters': sum(p.numel() for p in model.parameters()),
            'torch': torch.__version__,
            'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
        }
        (out / 'config.json').write_text(json.dumps(metadata, indent=2))

    def save_checkpoint():
        state = {
            'model': model.state_dict(), 'ema': ema.state_dict(),
            'extra_ema': {decay: averaged.state_dict() for decay, averaged in extra_ema.items()},
            'optimizer': optimizer.state_dict(), 'schedule': schedule.state_dict(),
            'step': step, 'config': asdict(c), 'generator': generator_args,
        }
        torch.save(state, out / 'checkpoint.tmp')
        (out / 'checkpoint.tmp').replace(checkpoint_path)

    def evaluate():
        samples, _ = generate(ema, c.eval_samples, device, seed=c.seed)
        metrics = {'step': step, **evaluator(samples)}
        if c.keep_eval_weights:
            (out / 'weights').mkdir(exist_ok=True)
            torch.save({'ema': ema.state_dict(), 'step': step, 'config': asdict(c), 'generator': generator_args},
                       out / 'weights' / f'ema_step_{step:06d}.pt')
        grid, _ = generate(ema, 100, device, seed=1234)
        save_image(grid.float() / 255, out / 'samples' / f'step_{step:06d}.png', nrow=10)
        with open(out / 'eval.jsonl', 'a') as file:
            file.write(json.dumps(metrics) + '\n')
        extra = ''.join(f", {k} {metrics[k]:.2f}" for k in ('fid_10k', 'fid_standard', 'fid_standard_10k') if k in metrics)
        print(f"step {step}: FID {metrics['fid']:.2f}, KID {metrics['kid']:.4f}{extra}", flush=True)

    classes = torch.arange(10, device=device)
    groups = len(classes) * c.groups_per_class
    if c.gen_per_class % c.groups_per_class or c.pos_per_class % c.groups_per_class:
        raise ValueError('gen_per_class and pos_per_class must be divisible by groups_per_class')
    labels_step = classes.repeat_interleave(c.gen_per_class)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=c.bf16 and device.type == 'cuda')

    if step == 0:
        evaluate()
    timer, timed_steps = time.perf_counter(), 0
    with open(out / 'log.jsonl', 'a') as log:
        while step < c.steps:
            positive = sampler.sample(classes, c.pos_per_class).unflatten(1, (c.groups_per_class, -1)).flatten(0, 1)
            noise, style = model.sample_inputs(len(labels_step), device)
            with autocast:
                generated = forward(noise, labels_step, style).float().unflatten(0, (groups, -1))
                loss, logs = loss_fn(generated, positive)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip)
            optimizer.step()
            schedule.step()
            with torch.no_grad():
                for decay, target in [(c.ema, ema)] + [(float(d), m) for d, m in extra_ema.items()]:
                    torch._foreach_lerp_(list(target.parameters()), list(model.parameters()), 1 - decay)
            step += 1
            timed_steps += 1

            if step % c.log_every == 0:
                seconds = (time.perf_counter() - timer) / timed_steps
                row = {'step': step, 'loss': loss.item(), 'grad_norm': grad_norm.item(),
                       'lr': schedule.get_last_lr()[0], 'seconds_per_step': seconds}
                row.update({name: value.tolist() for name, value in logs.items()})
                log.write(json.dumps(row) + '\n')
                log.flush()
                print(f'step {step}: loss {row["loss"]:.4f}, {seconds:.3f} s/step', flush=True)
            if step % c.checkpoint_every == 0 or step == c.steps:
                save_checkpoint()
            if step % c.eval_every == 0 or step == c.steps:
                evaluate()
                timer, timed_steps = time.perf_counter(), 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in asdict(ImageConfig()).items():
        argument = '--' + name.replace('_', '-')
        if isinstance(default, bool):
            parser.add_argument(argument, action=argparse.BooleanOptionalAction, default=default)
        else:
            parser.add_argument(argument, type=type(default), default=default)
    parser.add_argument('--out', required=True, help='Directory for this run')
    parser.add_argument('--resume', action='store_true', help='Continue from out/checkpoint.pt')
    arguments = vars(parser.parse_args())
    out, resume = arguments.pop('out'), arguments.pop('resume')
    train(ImageConfig(**arguments), out, resume)


if __name__ == '__main__':
    main()
