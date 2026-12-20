"""Evaluate externally generated CIFAR-10 samples exactly like eval_checkpoints.py evaluates our checkpoints.

python eval_external.py --data-root data --cache feature_cache --out external.jsonl name=samples.npz ...

Each samples.npz holds one uint8 array 'images' of shape (N, 3, 32, 32) (see pack_samples.py). The images are shuffled
with a fixed seed first, because external sample sets are often sorted by class and the 10k subsets (KID and
precision/recall) take the first 10k images. Then the same metrics with torchvision's Inception as in eval_checkpoints.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from drifting.cifar import UnitBatches, load_cifar10
from drifting.image_metrics import InceptionFeatureExtractor, extract_features
from eval_checkpoints import Network


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--cache', required=True, help='folder for the training-set Inception features')
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', type=int, default=0, help='seed of the shuffle before the 10k subsets')
    parser.add_argument('entries', nargs='+', help='name=path/to/samples.npz')
    args = parser.parse_args()
    device = torch.device('cuda')
    out = Path(args.out)
    done = {json.loads(line)['name'] for line in out.read_text().splitlines()} if out.exists() else set()

    train_images, _ = load_cifar10(args.data_root, train=True)
    extractor = InceptionFeatureExtractor(device)
    network = Network('tv', lambda x: extract_features(UnitBatches(x, 250), extractor), train_images, args.cache)
    for entry in args.entries:
        name, path = entry.split('=', 1)
        if name in done:
            continue
        with np.load(path, allow_pickle=False) as data:
            array = data['images']
        if array.dtype != np.uint8 or array.shape[1:] != (3, 32, 32):
            raise ValueError(f'{path}: expected uint8 (N, 3, 32, 32), got {array.dtype} {array.shape}')
        order = np.random.default_rng(args.seed).permutation(len(array))
        images = torch.from_numpy(np.ascontiguousarray(array[order]))
        result = {'name': name, 'source': path, 'samples': len(images), **network(images)}
        with out.open('a') as file:
            file.write(json.dumps(result) + '\n')
        print(json.dumps(result), flush=True)
    print('EVAL EXTERNAL DONE', flush=True)


if __name__ == '__main__':
    main()
