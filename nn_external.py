"""Nearest-neighbour memorization of external CIFAR-10 sample sets, with the protocol of
drifting.evaluate_images.evaluate_run (used for the drifting runs): 10k generated images with 1000 per class in cyclic
class order (= the first 10k of arange % 10), all 50k training images, the first 10k test images, L2 distances in
pixel space ([0, 1]) and in torchvision Inception pool features, cutoff = 5th percentile of test->train distances.

python nn_external.py --data-root DATA --out nn.jsonl name=samples.npz ...   (npz: uint8 images (N,3,32,32), labels)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from drifting.cifar import UnitBatches, load_cifar10
from drifting.image_metrics import InceptionFeatureExtractor, compute_nn_memorization


def balanced_cyclic(images, labels, per_class=1000, classes=10):
    idx = [np.flatnonzero(labels == c)[:per_class] for c in range(classes)]
    assert all(len(i) == per_class for i in idx)
    return images[np.stack(idx, 1).reshape(-1)]  # classes 0..9, 0..9, ...


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('entries', nargs='+')
    args = ap.parse_args()
    train_images, _ = load_cifar10(args.data_root, train=True, download=False)
    test_images, _ = load_cifar10(args.data_root, train=False, download=False)
    extractor = InceptionFeatureExtractor(torch.device('cuda'))
    for entry in args.entries:
        name, path = entry.split('=', 1)
        with np.load(path, allow_pickle=False) as d:
            images = balanced_cyclic(d['images'], d['labels'])
        gen = torch.from_numpy(np.ascontiguousarray(images))
        result = {'name': name, 'source': path, 'gen_samples': len(gen)}
        result.update(compute_nn_memorization(UnitBatches(gen), UnitBatches(train_images), UnitBatches(test_images),
                                              extractor))
        with Path(args.out).open('a') as f:
            f.write(json.dumps(result) + '\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
