"""Drifting loss in the feature space of a frozen encoder (paper A.5, A.6)"""

import torch
import torch.nn.functional as F
from torch import nn


@torch.no_grad()
def drift_from_distances(
    dist_pos, dist_neg, pos, neg, temperature, mask_self,
    attraction_scale=1.0, repulsion_scale=1.0,
):
    """Attraction/repulsion scales weight the displacement sums V+ and V- (Table 1)."""
    count = dist_pos.shape[-1]
    logits = torch.cat([dist_pos, dist_neg], dim=-1).div_(-temperature)
    if mask_self:
        logits[..., count:].diagonal(dim1=-2, dim2=-1).fill_(float('-inf'))

    log_rows = logits.logsumexp(dim=-1, keepdim=True)
    log_columns = logits.logsumexp(dim=-2, keepdim=True)
    weights = logits.sub_(0.5 * (log_rows + log_columns)).exp_()
    positive_weights, negative_weights = weights.split([count, weights.shape[-1] - count], dim=-1)

    positive_total = positive_weights.sum(dim=-1, keepdim=True)
    negative_total = negative_weights.sum(dim=-1, keepdim=True)
    attraction = negative_total * (positive_weights @ pos)
    repulsion = positive_total * (negative_weights @ neg)
    # Displacements (y - x) and (x_k - x): the -(x) terms cancel only at equal scales.
    offset = positive_total * negative_total * neg
    return attraction_scale * attraction - repulsion_scale * repulsion - (attraction_scale - repulsion_scale) * offset


def _full(t):
    return t.to(torch.promote_types(t.dtype, torch.float32))


def _std(t, dim):
    return t.var(dim=dim, correction=0).add(1e-6).sqrt()


def feature_groups(fmap, name, patch_sizes=(2, 4)):
    b, c, h, w = fmap.shape
    groups = {
        f'{name}/loc': fmap.flatten(2).transpose(1, 2),
        f'{name}/mean': fmap.mean(dim=(2, 3)).unsqueeze(1),
        f'{name}/std': _std(fmap, (2, 3)).unsqueeze(1),
    }
    for p in patch_sizes:
        if h % p or w % p:
            continue
        patches = fmap.reshape(b, c, h // p, p, w // p, p)
        groups[f'{name}/mean{p}'] = patches.mean(dim=(3, 5)).flatten(2).transpose(1, 2)
        groups[f'{name}/std{p}'] = _std(patches, (3, 5)).flatten(2).transpose(1, 2)
    return groups


@torch.no_grad()
def feature_drift(x, pos, temperatures, attraction_scale=1.0, repulsion_scale=1.0):
    dim, count = x.shape[-1], x.shape[-2]
    # V is translation invariant; centering keeps cdist accurate
    center = pos.mean(dim=-2, keepdim=True)
    x, pos = x - center, pos - center

    dist_pos, dist_neg = torch.cdist(x, pos), torch.cdist(x, x)
    self_dist = dist_neg.diagonal(dim1=-2, dim2=-1)
    total = dist_pos.sum() + dist_neg.sum() - self_dist.sum()
    pairs = dist_pos.numel() + dist_neg.numel() - self_dist.numel()
    scale = (total / pairs / dim ** 0.5).clamp_min(1e-12)

    x, pos, dist_pos, dist_neg = x / scale, pos / scale, dist_pos / scale, dist_neg / scale
    drift, lambdas = torch.zeros_like(x), []
    for t in temperatures:
        v = drift_from_distances(
            dist_pos, dist_neg, pos, x, t * dim ** 0.5, mask_self=True,
            attraction_scale=attraction_scale, repulsion_scale=repulsion_scale,
        )
        lam = v.pow(2).mean().sqrt().clamp_min(1e-12)
        drift += v / lam
        lambdas.append(lam)
    return drift, scale, torch.stack(lambdas)


def _by_class(t, classes):
    return t.unflatten(0, (classes, -1)).transpose(1, 2).flatten(0, 1)


class FeatureDriftLoss(nn.Module):
    def __init__(self, encoder=None, temperatures=(0.02, 0.05, 0.2), patch_sizes=(2, 4), pixel_term=True,
                 attraction_scale=1.0, repulsion_scale=1.0):
        super().__init__()
        self.encoder = encoder
        self.temperatures = tuple(temperatures)
        self.patch_sizes = tuple(patch_sizes)
        self.pixel_term = pixel_term
        self.attraction_scale = attraction_scale
        self.repulsion_scale = repulsion_scale

    def features(self, images):
        groups = {}
        if self.pixel_term:
            groups['pixel'] = _full(images).flatten(1).unsqueeze(1)
        if self.encoder is not None:
            groups['x2'] = _full(images).pow(2).mean(dim=(2, 3)).unsqueeze(1)
            for i, fmap in enumerate(self.encoder(images)):
                groups.update(feature_groups(_full(fmap), f's{i}', self.patch_sizes))
        return groups

    def forward(self, generated, positive):
        classes = generated.shape[0]
        generated_features = self.features(generated.flatten(0, 1))
        with torch.no_grad():
            positive_features = self.features(positive.flatten(0, 1))

        losses, logs = [], {}
        for name, x in generated_features.items():
            locations = x.shape[1]
            x = _by_class(x, classes)
            y = _by_class(positive_features[name], classes)

            with torch.autocast(x.device.type, enabled=False):
                drift, scale, lambdas = feature_drift(
                    x.detach(), y, self.temperatures, self.attraction_scale, self.repulsion_scale,
                )
            x = x / scale
            losses.append(locations * F.mse_loss(x, (x + drift).detach()))
            logs[f'{name}/scale'] = scale
            logs[f'{name}/lambda'] = lambdas
        return torch.stack(losses).sum(), logs
