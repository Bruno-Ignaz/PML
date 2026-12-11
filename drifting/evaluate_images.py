import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from .cifar import UnitBatches, load_cifar10, to_unit
from .latent import build_generator
from .image_metrics import (
    InceptionFeatureExtractor,
    _mmd2_poly,
    _stats_from_features,
    compute_nn_memorization,
    compute_precision_recall,
    extract_features,
    frechet_distance,
)


def to_uint8(x):
    return to_unit(x).mul(255).round().to(torch.uint8)


@torch.no_grad()
def generate(model, count, device, seed=0, batch_size=1000, num_classes=10):
    rng = torch.Generator(device).manual_seed(seed)
    labels = torch.arange(count, device=device) % num_classes
    images = []
    for start in range(0, count, batch_size):
        y = labels[start:start + batch_size]
        noise, style = model.sample_inputs(len(y), device, rng)
        images.append(to_uint8(model(noise, y, style).float()).cpu())
    return torch.cat(images), labels.cpu()


class Evaluator:
    def __init__(self, train_images, device, cache=None, kid_reference=10_000, batch_size=250):
        self.extractor = InceptionFeatureExtractor(device)
        self.batch_size = batch_size
        if cache is not None and Path(cache).exists():
            saved = np.load(cache)
            self.mu, self.sigma, self.kid_features = saved['mu'], saved['sigma'], saved['kid']
            return
        features = self.features(train_images)
        self.mu, self.sigma = _stats_from_features(features)
        self.kid_features = features[np.random.default_rng(0).permutation(len(features))[:kid_reference]]
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, mu=self.mu, sigma=self.sigma, kid=self.kid_features)

    def features(self, images):
        return extract_features(UnitBatches(images, self.batch_size), self.extractor)

    def __call__(self, images):
        features = self.features(images)
        fid = frechet_distance(*_stats_from_features(features), self.mu, self.sigma)
        kid = _mmd2_poly(features[:len(self.kid_features)].astype(np.float64), self.kid_features.astype(np.float64))
        return {'fid': fid, 'kid': kid, 'samples': len(images)}


def evaluate_run(run, checkpoint='checkpoint.pt', samples=50_000, seed=0, device='cuda', data_root=None, ema=None):
    run, device = Path(run), torch.device(device)
    state = torch.load(run / checkpoint, map_location=device)
    data_root = data_root or state['config']['data_root']
    model = build_generator(state['generator']).to(device)
    model.load_state_dict(state['ema'] if ema is None else state['extra_ema'][ema])
    tag = '' if ema is None else f'_ema{ema}'

    train_images, _ = load_cifar10(data_root, train=True)
    test_images, _ = load_cifar10(data_root, train=False)
    images, _ = generate(model, samples, device, seed)
    save_image(images[:100].float() / 255, run / f'samples_step_{state["step"]:06d}{tag}.png', nrow=10)

    evaluator = Evaluator(train_images, device, cache=Path(data_root) / 'cifar10_train_inception.npz')
    result = {'step': state['step'], **evaluator(images)}
    result.update(compute_precision_recall(
        UnitBatches(images), UnitBatches(train_images), evaluator.extractor,
        num_gen_samples=10_000, num_real_samples=10_000,
    ))
    result.update(compute_nn_memorization(
        UnitBatches(images), UnitBatches(train_images), UnitBatches(test_images), evaluator.extractor,
    ))
    (run / f'eval_step_{state["step"]:06d}_{samples}{tag}.json').write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', help='Directory of a training run')
    parser.add_argument('--checkpoint', default='checkpoint.pt')
    parser.add_argument('--samples', type=int, default=50_000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--ema', default=None, help='Decay of an extra EMA, e.g. 0.9999')
    arguments = parser.parse_args()
    result = evaluate_run(arguments.run, arguments.checkpoint, arguments.samples, arguments.seed,
                          arguments.device, arguments.data_root, arguments.ema)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
