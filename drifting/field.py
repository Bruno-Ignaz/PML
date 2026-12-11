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


def normalize_kernel(logits, norm='xy', iterations=5):
    if norm == 'xy':
        log_rows = logits.logsumexp(dim=-1, keepdim=True)
        log_columns = logits.logsumexp(dim=-2, keepdim=True)
        return logits.sub_(0.5 * (log_rows + log_columns)).exp_()
    if norm == 'y':
        return logits.sub_(logits.logsumexp(dim=-1, keepdim=True)).exp_()
    if norm == 'none':
        return logits.sub_(logits.amax(dim=(-2, -1), keepdim=True)).exp_()
    if norm == 'sinkhorn':
        for _ in range(iterations):
            logits = logits - logits.logsumexp(dim=-2, keepdim=True)
            logits = logits - logits.logsumexp(dim=-1, keepdim=True)
        return logits.exp_()
    raise ValueError(f'unknown kernel normalization {norm}')


@torch.no_grad()
def drift_from_distances(dist_pos, dist_neg, pos, neg, temperature, mask_self, norm='xy', iterations=5,
                         attraction=1.0, repulsion=1.0, anchor=None):
    count = dist_pos.shape[-1]
    logits = torch.cat([dist_pos, dist_neg], dim=-1).div_(-temperature)
    if mask_self:
        logits[..., count:].diagonal(dim1=-2, dim2=-1).fill_(float('-inf'))

    weights = normalize_kernel(logits, norm, iterations)
    positive_weights, negative_weights = weights.split([count, weights.shape[-1] - count], dim=-1)

    positive_total = positive_weights.sum(dim=-1, keepdim=True)
    negative_total = negative_weights.sum(dim=-1, keepdim=True)
    attract = negative_total * (positive_weights @ pos)
    repel = positive_total * (negative_weights @ neg)
    if attraction == repulsion:
        return attraction * (attract - repel)
    # Unequal scales (paper Table 1): the -x terms of the displacements no longer cancel
    if anchor is None:
        if not mask_self:
            raise ValueError('unequal attraction and repulsion need the anchor points')
        anchor = neg
    offset = positive_total * negative_total * anchor
    return attraction * (attract - offset) - repulsion * (repel - offset)


@torch.no_grad()
def drift_field(x, pos, temperature, neg=None, attraction=1.0, repulsion=1.0):
    mask_self = neg is None
    neg = x if mask_self else neg
    return drift_from_distances(torch.cdist(x, pos), torch.cdist(x, neg), pos, neg, temperature, mask_self,
                                attraction=attraction, repulsion=repulsion, anchor=x)


def compute_loss(generated, real, temperature, attraction_scale=1.0, repulsion_scale=1.0):
    """Train generated points toward their detached, drifted positions."""
    drift = compute_field(generated, real, temperature, attraction_scale, repulsion_scale)

    # Treat the drifted positions as fixed targets during backpropagation
    target = (generated + drift).detach()

    loss = F.mse_loss(generated, target)

    return loss, drift