"""Drifting loss in the feature space of a frozen encoder (paper A.5, A.6)"""

import torch
import torch.nn.functional as F
from torch import nn

"""Drifting field and loss"""

import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_field(generated, real, temperature, attraction_scale=1.0, repulsion_scale=1.0):
    """Compute one drift vector per generated point.

    attraction_scale, repulsion_scale: weights of V+ and V- (paper Table 1).
    Only the default 1, 1 is anti-symmetric.
    """
    count = len(generated)

    references = torch.cat([generated, real], dim=0)
    distances = torch.cdist(generated, references)

    distances[:, :count].fill_diagonal_(1e6)

    kernel = torch.exp(-distances / temperature)

    # Normalize using both row and column sums
    row_sums = kernel.sum(dim=1, keepdim=True)
    column_sums = kernel.sum(dim=0, keepdim=True)
    denominator = (row_sums * column_sums).clamp_min(1e-12).sqrt()
    weights = kernel / denominator

    negative_weights = weights[:, :count]
    positive_weights = weights[:, count:]
    positive_total = positive_weights.sum(dim=1, keepdim=True)
    negative_total = negative_weights.sum(dim=1, keepdim=True)

    # Balance attraction and repulsion using the opposite group's total weight.
    # Written with displacements (y - x): with equal scales the -x terms cancel,
    # with unequal scales (Table 1 ablation) they do not.
    offset = positive_total * negative_total * generated
    attraction = (positive_weights * negative_total) @ real - offset
    repulsion = (negative_weights * positive_total) @ generated - offset

    return attraction_scale * attraction - repulsion_scale * repulsion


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


@torch.no_grad()
def drift_field(x, pos, temperature, neg=None):
    mask_self = neg is None
    neg = x if mask_self else neg
    return drift_from_distances(torch.cdist(x, pos), torch.cdist(x, neg), pos, neg, temperature, mask_self)


def compute_loss(generated, real, temperature, attraction_scale=1.0, repulsion_scale=1.0):
    """Train generated points toward their detached, drifted positions."""
    drift = compute_field(generated, real, temperature, attraction_scale, repulsion_scale)

    # Treat the drifted positions as fixed targets during backpropagation
    target = (generated + drift).detach()

    loss = F.mse_loss(generated, target)

    return loss, drift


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
