"""Pack a folder of 32x32 RGB images (searched recursively, e.g. one subfolder per class) into one .npz for eval_external.py.

python pack_samples.py path/to/folder out.npz [--expect 50000]

Writes 'images' (uint8, N x 3 x 32 x 32) and 'labels' (index of the subfolder in sorted order, -1 if flat).
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder')
    parser.add_argument('out')
    parser.add_argument('--expect', type=int, default=None, help='fail unless exactly this many images are found')
    args = parser.parse_args()
    root = Path(args.folder)
    files = sorted(f for f in root.rglob('*') if f.is_file() and f.suffix.lower() in ('.png', '.jpg', '.jpeg')
                   and not f.name.startswith('.'))
    if args.expect is not None and len(files) != args.expect:
        raise SystemExit(f'{root}: found {len(files)} images, expected {args.expect}')
    dirs = sorted({f.parent for f in files})
    label_of = {d: (i if len(dirs) > 1 else -1) for i, d in enumerate(dirs)}
    images = np.empty((len(files), 3, 32, 32), dtype=np.uint8)
    labels = np.empty(len(files), dtype=np.int64)
    for i, f in enumerate(files):
        with Image.open(f) as image:
            if image.size != (32, 32):
                raise SystemExit(f'{f}: size {image.size}, expected 32x32')
            images[i] = np.asarray(image.convert('RGB')).transpose(2, 0, 1)
        labels[i] = label_of[f.parent]
    np.savez(args.out, images=images, labels=labels)
    counts = np.bincount(labels[labels >= 0]) if (labels >= 0).any() else [len(files)]
    print(f'{len(files)} images from {len(dirs)} folders ({", ".join(map(str, counts))}) -> {args.out}')


if __name__ == '__main__':
    main()
