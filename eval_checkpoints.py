"""Evaluate checkpoints with torchvision's Inception on 50k generated images.

python eval_checkpoints.py --data-root data --cache feature_cache --out eval.jsonl name=path.pt ...

For every entry (name=path to a checkpoint, its EMA weights are used) 50k images are generated with seed 0 and
passed through torchvision's Inception. Reported (keys with prefix tv_): FID with all 50k images,
KID (first 10k vs. a fixed random 10k of the training set) and precision/recall (k=3, first 10k vs. the first 10k
training images), as in drifting.evaluate_images. The first line evaluates the test set against the training set.
Appends to --out and skips names already there, so it can be stopped and restarted at any time.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from drifting.cifar import UnitBatches, load_cifar10
from drifting.evaluate_images import generate
from drifting.image_metrics import (InceptionFeatureExtractor, _kth_nn_distance, _mmd2_poly, _nearest,
                                    _stats_from_features, extract_features, frechet_distance)
from drifting.generator import build_generator


def precision_recall(gen, real, k=3):
    real_radii = _kth_nn_distance(real, real, k=k, exclude_self=True)
    gen_radii = _kth_nn_distance(gen, gen, k=k, exclude_self=True)
    d_g2r, i_g2r = _nearest(gen, real)
    d_r2g, i_r2g = _nearest(real, gen)
    return float(np.mean(d_g2r <= real_radii[i_g2r])), float(np.mean(d_r2g <= gen_radii[i_r2g]))


class Network:
    def __init__(self, name, features, train_images, cache):
        self.name, self.features = name, features
        path = Path(cache) / f'cifar10_train_{name}.npy'
        if path.exists():
            train = np.load(path)
        else:
            train = np.asarray(features(train_images), dtype=np.float32)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, train)
        self.mu, self.sigma = _stats_from_features(train.astype(np.float64))
        self.kid_reference = train[np.random.default_rng(0).permutation(len(train))[:10_000]].astype(np.float64)
        self.pr_reference = train[:10_000].astype(np.float32)

    def __call__(self, images):
        f = np.asarray(self.features(images), dtype=np.float64)
        precision, recall = precision_recall(f[:10_000].astype(np.float32), self.pr_reference)
        n = self.name
        return {f'{n}_fid': frechet_distance(*_stats_from_features(f), self.mu, self.sigma),
                f'{n}_kid': _mmd2_poly(f[:10_000], self.kid_reference),
                f'{n}_precision': precision, f'{n}_recall': recall}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--cache', required=True, help='folder for the training-set Inception features')
    parser.add_argument('--out', required=True)
    parser.add_argument('--samples', type=int, default=50_000)
    parser.add_argument('entries', nargs='+')
    args = parser.parse_args()
    device = torch.device('cuda')
    out = Path(args.out)
    done = {json.loads(line)['name'] for line in out.read_text().splitlines()} if out.exists() else set()

    train_images, _ = load_cifar10(args.data_root, train=True)
    extractor = InceptionFeatureExtractor(device)
    network = Network('tv', lambda x: extract_features(UnitBatches(x, 250), extractor), train_images, args.cache)
    if 'test_vs_train' not in done:
        test_images, _ = load_cifar10(args.data_root, train=False)
        result = {'name': 'test_vs_train', 'samples': len(test_images), **network(test_images)}
        with out.open('a') as file:
            file.write(json.dumps(result) + '\n')
        print(json.dumps(result), flush=True)

    for entry in args.entries:
        name, path = entry.split('=', 1)
        if name in done:
            continue
        if not Path(path).exists():
            print(f'skip {name}: {path} missing', flush=True)
            continue
        state = torch.load(path, map_location=device, weights_only=False)
        model = build_generator(state['generator']).to(device)
        model.load_state_dict(state['ema'])
        step = state.get('step')
        images, _ = generate(model, args.samples, device, seed=0)
        del model, state
        result = {'name': name, 'checkpoint': path, 'step': step, 'samples': len(images), **network(images)}
        with out.open('a') as file:
            file.write(json.dumps(result) + '\n')
        print(json.dumps(result), flush=True)
    print('EVAL CHECKPOINTS DONE', flush=True)


if __name__ == '__main__':
    main()
