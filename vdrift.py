"""Drift magnitude of saved EMA weights against real data, next to the real-vs-real noise floor.

python vdrift.py --run RUN_DIR --data-root data --out vdrift.jsonl [--per-class 32,128] [--repeats 4]
python vdrift.py --checkpoint NAME=PATH ... --fixed --data-root data --out vdrift_fixed.jsonl

--run measures every weights/ema_step_*.pt of one run in the run's own feature space (encoder, temperatures, shift).
--checkpoint measures single checkpoints (EMA weights). With --fixed every checkpoint is measured in the same feature
space (DINOv3 ConvNeXt-T at 128 px, no shift, temperatures 0.02/0.05/0.2), so that the values
are comparable across runs with different encoders or temperatures, like FID with its fixed Inception network.

The training loss is normalized (feature scale and drift scale), so it stays flat while FID falls. Here the raw drift
scale lambda (RMS of V per feature group and temperature, before the drift normalization) is measured for every
weights/ema_step_*.pt of a run: once for generated vs real samples, once for two disjoint real batches. The real-vs-real
value is what a perfect generator would get with the same number of samples; the excess over it is the part of
||V||^2 that can still shrink. Appends one line per checkpoint and sample count; finished lines are skipped.
"""

import argparse
import json
from pathlib import Path

import torch

from drifting.cifar import ClassSampler, load_cifar10
from drifting.encoders import TimmEncoder
from drifting.feature_loss import FeatureDriftLoss
from drifting.generator import build_generator


def squared_lambdas(logs):
    # mean over feature groups of lambda^2, one value per temperature
    values = torch.stack([v for k, v in logs.items() if k.endswith('/lambda')])
    return values.pow(2).mean(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run')
    parser.add_argument('--checkpoint', action='append', default=[], help='NAME=path/to/checkpoint.pt')
    parser.add_argument('--fixed', action='store_true', help='measure in the fixed reference feature space')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--per-class', default='32,128')
    parser.add_argument('--repeats', type=int, default=4)
    args = parser.parse_args()
    device = torch.device('cuda')
    FIXED = {'encoder': 'convnext_tiny.dinov3_lvd1689m', 'encoder_size': 128, 'pretrained': True, 'encoder_shift': 0,
             'temperatures': '0.02,0.05,0.2', 'pixel_term': True, 'flip': True}
    if args.run:
        run = Path(args.run)
        c = json.loads((run / 'config.json').read_text())['config']
        items = [(run.name, p) for p in sorted((run / 'weights').glob('ema_step_*.pt'))]
    else:
        c = dict(FIXED)
        items = [tuple(e.split('=', 1)) for e in args.checkpoint]
    if args.fixed:
        c = {**c, **FIXED}
    out = Path(args.out)
    done = {(r['run'], r['step'], r['per_class']) for r in map(json.loads, out.read_text().splitlines())} \
        if out.exists() else set()

    images, labels = load_cifar10(args.data_root, train=True)
    sampler = ClassSampler(images, labels, c['flip'], device)
    encoder = None if c['encoder'] == 'none' else [
        TimmEncoder(name, c['encoder_size'], c['pretrained'], shift=c.get('encoder_shift', 0))
        for name in c['encoder'].split(',')]
    temperatures = [float(t) for t in c['temperatures'].split(',')]
    loss_fn = FeatureDriftLoss(encoder, temperatures, pixel_term=c['pixel_term']).to(device)
    classes = torch.arange(10, device=device)
    autocast = torch.autocast('cuda', dtype=torch.bfloat16)

    space = 'fixed' if args.fixed else 'own'
    for name, path in items:
        state = torch.load(path, map_location=device, weights_only=False)
        model = build_generator(state['generator']).to(device).eval()
        model.load_state_dict(state['ema'])
        for n in map(int, args.per_class.split(',')):
            if (name, state['step'], n) in done:
                continue
            gen_sq, real_sq = [], []
            for r in range(args.repeats):
                rng = torch.Generator(device).manual_seed(1000 * r + n)
                with torch.no_grad(), autocast:
                    y = classes.repeat_interleave(n)
                    noise, style = model.sample_inputs(len(y), device, rng)
                    generated = model(noise, y, style).float().unflatten(0, (10, -1))
                    positive = sampler.sample(classes, n, generator=rng)
                    other = sampler.sample(classes, n, generator=rng)
                    gen_sq.append(squared_lambdas(loss_fn(generated, positive)[1]))
                    real_sq.append(squared_lambdas(loss_fn(other, positive)[1]))
            gen, real = torch.stack(gen_sq).mean(0), torch.stack(real_sq).mean(0)
            row = {'run': name, 'space': space, 'step': state['step'], 'per_class': n, 'temperatures': temperatures,
                   'gen': gen.tolist(), 'real': real.tolist(), 'excess': (gen - real).tolist(),
                   'gen_mean': gen.mean().item(), 'real_mean': real.mean().item(),
                   'excess_mean': (gen - real).mean().item()}
            with out.open('a') as file:
                file.write(json.dumps(row) + '\n')
            print(json.dumps({k: row[k] for k in ('run', 'step', 'per_class', 'gen_mean', 'real_mean', 'excess_mean')}),
                  flush=True)
    print('VDRIFT DONE', flush=True)


if __name__ == '__main__':
    main()
