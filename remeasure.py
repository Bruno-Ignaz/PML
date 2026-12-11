"""Re-measure FID of saved checkpoints with torchvision's and the reference Inception, 10k and 50k samples.

python remeasure.py --detector inception-2015-12-05.pt --data-root data --out remeasure.json name=run/checkpoint.pt ...
Appends to --out, so finished entries are skipped when the script is restarted.
"""

import argparse
import json
from pathlib import Path

import torch

from drifting.cifar import load_cifar10
from drifting.evaluate_images import Evaluator, generate
from drifting.latent import build_generator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detector', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--samples', type=int, default=50_000)
    parser.add_argument('entries', nargs='+', help='name=path/to/checkpoint.pt, optionally :ema decay')
    args = parser.parse_args()
    device = torch.device('cuda')
    out = Path(args.out)
    done = {json.loads(line)['name'] for line in out.read_text().splitlines()} if out.exists() else set()

    train_images, _ = load_cifar10(args.data_root, train=True)
    evaluator = Evaluator(train_images, device, cache=Path(args.data_root) / 'cifar10_train_inception.npz',
                          standard=args.detector)
    if 'test_vs_train' not in done:
        test_images, _ = load_cifar10(args.data_root, train=False)
        with out.open('a') as file:
            file.write(json.dumps({'name': 'test_vs_train', **evaluator(test_images)}) + '\n')

    for entry in args.entries:
        name, path = entry.split('=', 1)
        if name in done:
            continue
        path, _, ema = path.partition(':')
        if not Path(path).exists():
            print(f'skip {name}: {path} missing', flush=True)
            continue
        state = torch.load(path, map_location=device)
        model = build_generator(state['generator']).to(device)
        model.load_state_dict(state['extra_ema'][ema] if ema else state['ema'])
        images, _ = generate(model, args.samples, device, seed=0)
        result = {'name': name, 'checkpoint': path, 'step': state['step'], 'ema': ema or None, **evaluator(images)}
        with out.open('a') as file:
            file.write(json.dumps(result) + '\n')
        print(json.dumps(result), flush=True)
    print('REMEASURE DONE', flush=True)


if __name__ == '__main__':
    main()
