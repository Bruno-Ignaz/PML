"""
image_metrics.py
================

Standard image-generation evaluation metrics in PyTorch, adapted for the
"Generative Modeling via Drifting" milestone on CIFAR-10

What is implemented
-------------------
- FID          : Frechet Inception Distance
- KID          : Kernel Inception Distance, unbiased MMD^2 with the cubic
                 polynomial kernel
- Prec/Recall  : Improved precision & recall on Inception features
                 This is the standard fidelity/coverage diagnostic 
                 used alongside FID
- Class counts : Predicted-class histogram of generated samples given a
                 pretrained CIFAR-10 classifier. Complements PR for
                 missing-class / mode-collapse analysis.
- NN mem.      : Nearest-neighbor distances from generated to training
                 images, with a real test->train baseline for calibration.

Reproduction
-------------------
The Inception backbone is torchvision's InceptionV3 with IMAGENET1K_V1
weights, truncated at the pool3 layer (2048-d), resized to 299x299 and
normalized with the standard ImageNet mean/std. This is the same convention
used by `pytorch-fid` and `torch-fidelity` and yields numbers numerically
close to reference implementations. Bit-exact agreement with other specific
paper's own evaluation code is not guaranteed due to
Inception-weight, resize, and dtype differences.

FID uses the paper's stated protocol: 50,000 generated images vs. 50,000
real images. For CIFAR-10, use the 50,000-image training split as the real
reference. KID is more stable when your sample budget is smaller.

Input convention
----------------
Every compute_* function accepts EITHER

  1. a torch.Tensor of shape [N, 3, H, W] with values in [0, 1], OR
  2. any iterable that yields either a tensor [B, 3, H, W] in [0, 1] or a
     tuple whose first element is such a tensor (e.g. a DataLoader
     returning (images, labels)).

Iterables are preferred for large N because Inception features are
extracted batch-by-batch and all images are never held in memory at once.
Tensors are better for small experiments (e.g. CIFAR-10 with a few
thousand samples). Both forms are converted to a DataLoader internally.

Example
-------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = InceptionFeatureExtractor(device)

    # 50K generated images vs 50K CIFAR-10 train images
    fid = compute_fid(gen_loader, train_loader, extractor, device,
                      num_gen_samples=50_000, num_real_samples=50_000)

    # Stable companion on smaller budgets
    kid = compute_kid(gen_loader, train_loader, extractor, device,
                      num_gen_samples=10_000, num_real_samples=10_000)

    # Coverage diagnostics
    pr  = compute_precision_recall(gen_loader, train_loader, extractor, device,
                                   num_gen_samples=10_000, num_real_samples=10_000)

    # Memorization: generated -> train, calibrated by test -> train
    mem = compute_nn_memorization(gen_loader, train_loader, test_loader,
                                  extractor, device,
                                  num_gen_samples=10_000,
                                  num_train_samples=50_000,
                                  num_test_samples=10_000)

    # Optional: per-class histogram, needs a pretrained CIFAR-10 classifier
    cls = compute_class_counts(gen_loader, cifar10_classifier, device,
                               num_classes=10, num_gen_samples=10_000)
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy.linalg import sqrtm as _scipy_sqrtm
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False


# ---------------------------------------------------------------------------
# Input handling: tensors or iterables
# ---------------------------------------------------------------------------
InputLike = Union[torch.Tensor, Iterable]


def _as_loader(data: InputLike, batch_size: int = 64) -> Iterable:
    """Normalize a tensor or an existing iterable into a DataLoader.

    - If `data` is a `torch.Tensor` of shape [N, ...], it is wrapped in a
      `TensorDataset` and a `DataLoader`.
    - Otherwise `data` is returned unchanged. This lets callers pass any
      iterable (including a DataLoader that returns (images, labels)).
    """
    if isinstance(data, torch.Tensor):
        ds = torch.utils.data.TensorDataset(data)
        return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
    return data


def _unpack_batch(batch) -> torch.Tensor:
    """Extract the image tensor from a batch.

    Accepts either a raw tensor or a tuple/list whose first element is the
    image tensor (e.g. `(images, labels)` from a DataLoader).
    """
    if isinstance(batch, (list, tuple)):
        return batch[0]
    return batch


# ---------------------------------------------------------------------------
# Inception feature extractor
# ---------------------------------------------------------------------------
class InceptionFeatureExtractor(nn.Module):
    """InceptionV3 pool3 feature extractor used by FID / KID / PR.

    Parameters
    ----------
    device : torch.device
        Device the network and buffers live on.
    resize_input : bool
        If True (default), bilinearly resize inputs to 299x299. This is the
        standard FID protocol.
    antialias : bool
        Passed to `F.interpolate`. Slightly improves downsampling quality;
        irrelevant for CIFAR-10 (upsampling). Defaults to True.

    Input
    -----
    x : torch.Tensor
        Float tensor of shape [B, 3, H, W] with values in [0, 1].

    Output
    ------
    feats : torch.Tensor
        Float32 tensor of shape [B, 2048] (InceptionV3 pool3 features).
    """

    def __init__(
        self,
        device: torch.device,
        resize_input: bool = True,
        antialias: bool = True,
    ):
        super().__init__()
        from torchvision.models import inception_v3

        self.device = device
        self.resize_input = resize_input
        self.antialias = antialias

        # Standard FID backbone: InceptionV3 with ImageNet weights, pool3.
        self.model = inception_v3(
            weights="IMAGENET1K_V1",
            transform_input=False,  # we apply our own normalization
            aux_logits=True,
        )
        self.model.fc = nn.Identity()
        self.model.eval().to(device)

        # ImageNet normalization used by pytorch-fid / torch-fidelity.
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device).float()
        if x.min() < -0.01 or x.max() > 1.01:
            raise ValueError(
                "Expected images in [0, 1]; got range "
                f"[{x.min().item():.3f}, {x.max().item():.3f}]. "
                "Rescale before passing to the feature extractor."
            )
        if self.resize_input and (x.shape[-2] != 299 or x.shape[-1] != 299):
            x = F.interpolate(
                x, size=(299, 299), mode="bilinear",
                align_corners=False, antialias=self.antialias,
            )
        x = (x - self.mean) / self.std
        feats = self.model(x)
        return feats


@torch.no_grad()
def extract_features(
    data: InputLike,
    extractor: InceptionFeatureExtractor,
    max_samples: Optional[int] = None,
    batch_size: int = 64,
) -> np.ndarray:
    """Extract Inception pool3 features as a float32 numpy array [N, 2048].

    Parameters
    ----------
    data : tensor or iterable
        See module docstring. Must yield images in [0, 1].
    extractor : InceptionFeatureExtractor
    max_samples : int or None
        Stop after this many samples. Use `None` to read everything.
    batch_size : int
        Only used when `data` is a raw tensor.
    """
    loader = _as_loader(data, batch_size=batch_size)
    feats = []
    n = 0
    for batch in loader:
        images = _unpack_batch(batch).to(extractor.device, non_blocking=True)
        f = extractor(images)
        feats.append(f.cpu().numpy())
        n += f.shape[0]
        if max_samples is not None and n >= max_samples:
            break
    if not feats:
        raise RuntimeError("No samples were read from the provided data.")
    feats = np.concatenate(feats, axis=0)
    if max_samples is not None:
        feats = feats[:max_samples]
    return feats


# ---------------------------------------------------------------------------
# FID
# ---------------------------------------------------------------------------
def _stats_from_features(feats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and covariance (float64) used by FID."""
    feats64 = feats.astype(np.float64)
    mu = feats64.mean(axis=0)
    sigma = np.cov(feats64, rowvar=False)
    return mu, sigma


def _sqrtm_psd(A: np.ndarray, num_iters: int = 50) -> np.ndarray:
    """Stable matrix square root via scipy, falling back to Newton-Schulz."""
    if _HAS_SCIPY:
        A = A.astype(np.float64)
        # Numerical symmetrization and a small PSD correction for round-off.
        A = (A + A.T) / 2.0
        try:
            res = _scipy_sqrtm(A)
            if np.iscomplexobj(res):
                # If the imaginary part is negligible, keep the real part.
                if np.max(np.abs(res.imag)) > 1e-6:
                    raise RuntimeError("sqrtm returned a non-negligible imaginary part.")
                res = res.real
            return res
        except Exception:
            pass
    # Fallback: Newton-Schulz
    A = A.astype(np.float64)
    d = A.shape[0]
    norm = np.linalg.norm(A, ord="fro")
    if norm == 0:
        return np.zeros_like(A)
    Y = A / norm
    I = np.eye(d)
    Z = np.eye(d)
    for _ in range(num_iters):
        T = 0.5 * (3.0 * I - Z @ Y)
        Y = Y @ T
        Z = T @ Z
    return Y * math.sqrt(norm)


def frechet_distance(
    mu_g: np.ndarray,
    sigma_g: np.ndarray,
    mu_r: np.ndarray,
    sigma_r: np.ndarray,
) -> float:
    """Frechet distance between two Gaussians fitted to features."""
    diff = mu_g - mu_r
    # sigma_g @ sigma_r is not symmetric; tr sqrt(sigma_g sigma_r) = tr sqrt(R sigma_g R) with R = sqrt(sigma_r)
    eigenvalues, eigenvectors = np.linalg.eigh(sigma_r)
    root = (eigenvectors * np.sqrt(np.clip(eigenvalues, 0, None))) @ eigenvectors.T
    trace_covmean = np.sqrt(np.clip(np.linalg.eigvalsh(root @ sigma_g @ root), 0, None)).sum()
    return float(diff @ diff + np.trace(sigma_g) + np.trace(sigma_r) - 2.0 * trace_covmean)


def compute_fid(
    gen_data: InputLike,
    real_data: InputLike,
    extractor: InceptionFeatureExtractor,
    device: Optional[torch.device] = None,
    num_gen_samples: int = 50_000,
    num_real_samples: int = 50_000,
    real_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    batch_size: int = 64,
) -> Dict[str, float]:
    """Frechet Inception Distance.

    Computes FID between generated images and the real reference set, using
    the standard 50,000 vs 50,000 protocol. All images must be float tensors
    in [0, 1] (the extractor handles resizing and ImageNet normalization).

    Parameters
    ----------
    gen_data, real_data : tensor or iterable
    extractor : InceptionFeatureExtractor
    device : optional, unused (kept for interface symmetry)
    num_gen_samples, num_real_samples : int
        Sample counts. Default 50,000 matches the paper's stated protocol.
    real_stats : optional (mu, sigma)
        Precomputed real statistics for reuse. If provided, `real_data` is
        ignored. Useful when evaluating many generators against the same
        reference set.

    Returns
    -------
    dict with key:
        "fid" : float, lower is better.
    """
    if real_stats is None:
        real_feats = extract_features(
            real_data, extractor, max_samples=num_real_samples, batch_size=batch_size
        )
        mu_r, sigma_r = _stats_from_features(real_feats)
    else:
        mu_r, sigma_r = real_stats

    gen_feats = extract_features(
        gen_data, extractor, max_samples=num_gen_samples, batch_size=batch_size
    )
    mu_g, sigma_g = _stats_from_features(gen_feats)

    return {"fid": frechet_distance(mu_g, sigma_g, mu_r, sigma_r)}


def compute_real_stats(
    real_data: InputLike,
    extractor: InceptionFeatureExtractor,
    num_real_samples: int = 50_000,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (mu, sigma) of the real reference set once for reuse with FID."""
    feats = extract_features(real_data, extractor, num_real_samples, batch_size=batch_size)
    return _stats_from_features(feats)


# ---------------------------------------------------------------------------
# KID
# ---------------------------------------------------------------------------
def _poly_kernel_sum(
    a: np.ndarray,
    b: np.ndarray,
    degree: int = 3,
    chunk: int = 1024,
) -> Tuple[float, float]:
    """Return (S_ab, S_ab_diag_self) for the cubic polynomial kernel.

    k(x, y) = (x . y / d + 1)^degree, where d is the feature dimension.
    S_ab is sum_{i,j} k(a_i, b_j); the diag term is sum_{i} k(a_i, a_i)
    when a is b (used only to remove the diagonal for the unbiased estimator).
    """
    d = a.shape[1]
    S_ab = 0.0
    for i in range(0, a.shape[0], chunk):
        aa = a[i : i + chunk]
        dots = aa @ b.T  # [chunk, m]
        S_ab += float(np.sum((dots / d + 1.0) ** degree))
    if a is b:
        diag = float(np.sum((np.sum(a * a, axis=1) / d + 1.0) ** degree))
    else:
        diag = 0.0
    return S_ab, diag


def _mmd2_poly(x: np.ndarray, y: np.ndarray, degree: int = 3, chunk: int = 1024) -> float:
    """Unbiased MMD^2 between x and y under the cubic polynomial kernel."""
    n, m = x.shape[0], y.shape[0]
    if n < 2 or m < 2:
        raise ValueError("KID requires at least two samples per set.")
    S_xx, diag_x = _poly_kernel_sum(x, x, degree=degree, chunk=chunk)
    S_yy, diag_y = _poly_kernel_sum(y, y, degree=degree, chunk=chunk)
    S_xy, _ = _poly_kernel_sum(x, y, degree=degree, chunk=chunk)
    xx = (S_xx - diag_x) / (n * (n - 1))
    yy = (S_yy - diag_y) / (m * (m - 1))
    xy = S_xy / (n * m)
    return float(xx + yy - 2.0 * xy)


def compute_kid(
    gen_data: InputLike,
    real_data: InputLike,
    extractor: InceptionFeatureExtractor,
    device: Optional[torch.device] = None,
    num_gen_samples: int = 10_000,
    num_real_samples: int = 10_000,
    num_subsets: int = 1,
    degree: int = 3,
    seed: int = 0,
    batch_size: int = 64,
) -> Dict[str, float]:
    """Kernel Inception Distance, unbiased MMD^2 with the cubic polynomial kernel.

    Parameters
    ----------
    gen_data, real_data : tensor or iterable
    extractor : InceptionFeatureExtractor
    device : optional, unused (kept for interface symmetry)
    num_gen_samples, num_real_samples : int
        Sample counts. 10,000 each is standard when the FID budget is tight.
    num_subsets : int
        If 1 (default), returns the full-set KID as a point estimate.
        If >= 2, splits both sets into `num_subsets` disjoint chunks of size
        `min(n, m) // num_subsets` and returns mean/std across subsets.
    degree : int
        Polynomial kernel degree (3 is the standard KID choice).
    seed : int
        Only used when `num_subsets >= 2` (for subset shuffling).

    Returns
    -------
    dict with keys:
        "kid_mean" : float, lower is better.
        "kid_std"  : float, NaN when num_subsets == 1.
        "kid_n"    : int, the per-subset sample size.
    """
    x = extract_features(
        gen_data, extractor, max_samples=num_gen_samples, batch_size=batch_size
    ).astype(np.float64)
    y = extract_features(
        real_data, extractor, max_samples=num_real_samples, batch_size=batch_size
    ).astype(np.float64)

    if num_subsets <= 1:
        return {
            "kid_mean": _mmd2_poly(x, y, degree=degree),
            "kid_std": float("nan"),
            "kid_n": int(min(x.shape[0], y.shape[0])),
        }

    n = min(x.shape[0], y.shape[0]) // num_subsets
    rng = np.random.default_rng(seed)
    x = x[rng.permutation(x.shape[0])][: n * num_subsets]
    y = y[rng.permutation(y.shape[0])][: n * num_subsets]
    values = [
        _mmd2_poly(x[i * n : (i + 1) * n], y[i * n : (i + 1) * n], degree=degree)
        for i in range(num_subsets)
    ]
    return {
        "kid_mean": float(np.mean(values)),
        "kid_std": float(np.std(values, ddof=1)) if num_subsets > 1 else float("nan"),
        "kid_n": int(n),
    }


# ---------------------------------------------------------------------------
# Improved precision & recall
# ---------------------------------------------------------------------------
def _kth_nn_distance(
    a: np.ndarray,
    b: np.ndarray,
    k: int = 3,
    exclude_self: bool = False,
    chunk: int = 1024,
) -> np.ndarray:
    """For each row of `a`, the distance to its k-th nearest row of `b`.

    If `exclude_self` is True, `a` and `b` must be the same array; the
    diagonal is set to +inf so a point is never its own neighbor.
    """
    n = a.shape[0]
    out = np.empty(n, dtype=np.float32)
    for i in range(0, n, chunk):
        aa = a[i : i + chunk]
        d = torch.cdist(
            torch.from_numpy(aa).float(), torch.from_numpy(b).float(), p=2
        ).numpy()
        if exclude_self:
            for j in range(d.shape[0]):
                d[j, i + j] = np.inf
        kth = np.partition(d, k - 1, axis=1)[:, k - 1]
        out[i : i + chunk] = kth
    return out


def _nearest(
    a: np.ndarray, b: np.ndarray, chunk: int = 1024
) -> Tuple[np.ndarray, np.ndarray]:
    """For each row of `a`, return (nearest distance to `b`, index in `b`)."""
    n = a.shape[0]
    dist = np.empty(n, dtype=np.float32)
    idx = np.empty(n, dtype=np.int64)
    for i in range(0, n, chunk):
        aa = a[i : i + chunk]
        d = torch.cdist(
            torch.from_numpy(aa).float(), torch.from_numpy(b).float(), p=2
        ).numpy()
        j = d.argmin(axis=1)
        dist[i : i + chunk] = d[np.arange(d.shape[0]), j]
        idx[i : i + chunk] = j
    return dist, idx


def compute_precision_recall(
    gen_data: InputLike,
    real_data: InputLike,
    extractor: InceptionFeatureExtractor,
    device: Optional[torch.device] = None,
    num_gen_samples: int = 10_000,
    num_real_samples: int = 10_000,
    k: int = 3,
    batch_size: int = 64,
) -> Dict[str, float]:
    """Improved precision & recall on Inception features.

    This is the Kynkäänniemi et al. (2019) formulation, which is the
    standard fidelity/coverage diagnostic reported alongside FID.

    - Precision: fraction of generated samples that fall inside the real
      manifold (union of k-NN balls around real samples).
    - Recall: fraction of real samples that fall inside the generated
      manifold (union of k-NN balls around generated samples).

    Both are in [0, 1], higher is better. They are complementary: a
    generator that copies a few modes can have high precision and low
    recall, and the reverse for a generator that covers modes with poor
    fidelity.

    Parameters
    ----------
    gen_data, real_data : tensor or iterable
    extractor : InceptionFeatureExtractor
    device : optional, unused (kept for interface symmetry)
    num_gen_samples, num_real_samples : int
        10,000 is the standard sample budget for CIFAR-10 PR.
    k : int
        Neighborhood size used to define manifold radii (default 3).

    Returns
    -------
    dict with keys:
        "precision" : float
        "recall"    : float
    """
    g = extract_features(gen_data, extractor, num_gen_samples, batch_size=batch_size)
    r = extract_features(real_data, extractor, num_real_samples, batch_size=batch_size)

    real_radii = _kth_nn_distance(r, r, k=k, exclude_self=True)
    fake_radii = _kth_nn_distance(g, g, k=k, exclude_self=True)

    # Precision: each fake is inside the ball around its nearest real.
    d_g2r, idx_g2r = _nearest(g, r)
    precision = float(np.mean(d_g2r <= real_radii[idx_g2r]))

    # Recall: each real is inside the ball around its nearest fake.
    d_r2g, idx_r2g = _nearest(r, g)
    recall = float(np.mean(d_r2g <= fake_radii[idx_r2g]))

    return {"precision": precision, "recall": recall}


# ---------------------------------------------------------------------------
# Per-class histogram / coverage
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_class_counts(
    gen_data: InputLike,
    classifier: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
    num_classes: int = 10,
    num_gen_samples: Optional[int] = None,
    real_class_counts: Optional[np.ndarray] = None,
    batch_size: int = 64,
) -> Dict[str, float]:
    """Predicted-class histogram of generated samples.

    Requires a pretrained classifier (e.g. a small CIFAR-10 CNN) that maps
    images in [0, 1] of shape [B, 3, 32, 32] to logits [B, num_classes].
    This is a diagnostic for missing classes / mode collapse, not a
    replacement for FID or PR.

    Parameters
    ----------
    gen_data : tensor or iterable
    classifier : callable
        `classifier(images) -> logits`. Must be on `device`.
    device : torch.device
    num_classes : int
    num_gen_samples : int or None
    real_class_counts : optional np.ndarray of shape [num_classes]
        If provided, the target distribution is real_class_counts / sum
        instead of uniform. This is the recommended usage since CIFAR-10
        is exactly balanced but real pipelines may not be.
    batch_size : int
        Only used when `gen_data` is a raw tensor.

    Returns
    -------
    dict with keys:
        "class_{i}_freq"        : generated frequency of class i
        "class_tv"              : total variation vs the target distribution
        "class_chi2_from_target": chi-square vs the target distribution
        "class_min_freq",
        "class_max_freq"
    """
    loader = _as_loader(gen_data, batch_size=batch_size)
    counts = torch.zeros(num_classes, dtype=torch.long)
    n = 0
    for batch in loader:
        images = _unpack_batch(batch).to(device)
        logits = classifier(images)
        preds = logits.argmax(dim=1).cpu()
        counts += torch.bincount(preds, minlength=num_classes)
        n += images.shape[0]
        if num_gen_samples is not None and n >= num_gen_samples:
            break
    if n == 0:
        raise RuntimeError("No samples were read from the provided data.")

    freq = counts.float() / counts.sum()
    if real_class_counts is not None:
        target = torch.as_tensor(real_class_counts, dtype=torch.float32)
        target = target / target.sum()
    else:
        target = torch.ones(num_classes) / num_classes

    tv = 0.5 * (freq - target).abs().sum().item()
    chi2 = ((freq - target) ** 2 / target.clamp_min(1e-12)).sum().item()

    out = {f"class_{i}_freq": float(freq[i]) for i in range(num_classes)}
    out["class_tv"] = float(tv)
    out["class_chi2_from_target"] = float(chi2)
    out["class_min_freq"] = float(freq.min())
    out["class_max_freq"] = float(freq.max())
    return out


# ---------------------------------------------------------------------------
# Nearest-neighbor memorization
# ---------------------------------------------------------------------------
def _collect_images(
    data: InputLike, max_samples: int, batch_size: int = 64
) -> torch.Tensor:
    """Concatenate images from a tensor or iterable into a single CPU tensor."""
    loader = _as_loader(data, batch_size=batch_size)
    imgs = []
    n = 0
    for batch in loader:
        images = _unpack_batch(batch).detach().cpu()
        imgs.append(images)
        n += images.shape[0]
        if n >= max_samples:
            break
    if not imgs:
        raise RuntimeError("No samples were read from the provided data.")
    return torch.cat(imgs, dim=0)[:max_samples]


def _nn_distances(
    a: torch.Tensor, b: torch.Tensor, chunk: int = 1024
) -> torch.Tensor:
    """For each row of `a`, the L2 distance to its nearest row of `b`."""
    a_flat = a.reshape(a.shape[0], -1).float()
    b_flat = b.reshape(b.shape[0], -1).float()
    dists = []
    for i in range(0, a_flat.shape[0], chunk):
        d = torch.cdist(a_flat[i : i + chunk], b_flat, p=2)
        dists.append(d.min(dim=1).values)
    return torch.cat(dists)


def _add_nn_stats(
    results: Dict[str, float], prefix: str,
    gen_nn: torch.Tensor, real_nn: torch.Tensor,
) -> None:
    """Report percentiles and the memorization fraction calibrated on real->train."""
    # A conservative cutoff: 5th percentile of real test->train NN distances.
    # Any generated sample closer to train than this is flagged as suspicious.
    cutoff = float(torch.quantile(real_nn, 0.05))
    results[f"{prefix}_nn_memorized_frac"] = float((gen_nn < cutoff).float().mean())
    results[f"{prefix}_nn_p5"] = float(torch.quantile(gen_nn, 0.05))
    results[f"{prefix}_nn_p50"] = float(torch.quantile(gen_nn, 0.50))
    results[f"{prefix}_nn_p95"] = float(torch.quantile(gen_nn, 0.95))
    results[f"{prefix}_real_nn_p5"] = float(torch.quantile(real_nn, 0.05))
    results[f"{prefix}_real_nn_p50"] = float(torch.quantile(real_nn, 0.50))
    results[f"{prefix}_real_nn_p95"] = float(torch.quantile(real_nn, 0.95))


def compute_nn_memorization(
    gen_data: InputLike,
    train_data: InputLike,
    test_data: InputLike,
    extractor: InceptionFeatureExtractor,
    device: Optional[torch.device] = None,
    num_gen_samples: int = 10_000,
    num_train_samples: int = 50_000,
    num_test_samples: int = 10_000,
    pixel_space: bool = True,
    feature_space: bool = True,
    batch_size: int = 64,
) -> Dict[str, float]:
    """Nearest-neighbor memorization check.

    For each generated sample, computes the L2 distance to its nearest
    training image. The distribution of these distances is compared to the
    same statistic computed from the held-out test split (real->train),
    which serves as the "expected" baseline for non-memorized data.

    A generated sample is flagged as "memorized" if its NN distance is
    below the 5th percentile of real test->train NN distances. This is a
    conservative, well-justified calibration: real held-out data at that
    distance is already unusually close to training data.

    Parameters
    ----------
    gen_data, train_data, test_data : tensor or iterable
        All yield images in [0, 1] of shape [B, 3, H, W].
    extractor : InceptionFeatureExtractor
    device : optional, unused (kept for interface symmetry)
    num_*_samples : int
        Sample budgets.
    pixel_space : bool
        If True, computes NN in raw pixel space (sensitive to low-level
        copying). Recommended for CIFAR-10.
    feature_space : bool
        If True, computes NN in Inception pool3 feature space (more
        semantic, and more expensive).

    Returns
    -------
    dict with keys of the form, for prefix in {"pixel", "feat"}:
        {prefix}_nn_memorized_frac  : fraction of generated samples flagged
        {prefix}_nn_p5, p50, p95    : percentiles of gen->train distances
        {prefix}_real_nn_p5, p50, p95 : percentiles of test->train distances
    """
    results: Dict[str, float] = {}

    if pixel_space:
        gen_imgs = _collect_images(gen_data, num_gen_samples, batch_size=batch_size)
        train_imgs = _collect_images(train_data, num_train_samples, batch_size=batch_size)
        test_imgs = _collect_images(test_data, num_test_samples, batch_size=batch_size)
        gen_nn = _nn_distances(gen_imgs, train_imgs)
        real_nn = _nn_distances(test_imgs, train_imgs)
        _add_nn_stats(results, "pixel", gen_nn, real_nn)

    if feature_space:
        gen_feats = extract_features(gen_data, extractor, num_gen_samples, batch_size=batch_size)
        train_feats = extract_features(train_data, extractor, num_train_samples, batch_size=batch_size)
        test_feats = extract_features(test_data, extractor, num_test_samples, batch_size=batch_size)

        def _nn_feat(a: np.ndarray, b: np.ndarray, chunk: int = 1024) -> torch.Tensor:
            a_t = torch.from_numpy(a).float()
            b_t = torch.from_numpy(b).float()
            dists = []
            for i in range(0, a_t.shape[0], chunk):
                d = torch.cdist(a_t[i : i + chunk], b_t, p=2)
                dists.append(d.min(dim=1).values)
            return torch.cat(dists)

        gen_nn_f = _nn_feat(gen_feats, train_feats)
        real_nn_f = _nn_feat(test_feats, train_feats)
        _add_nn_stats(results, "feat", gen_nn_f, real_nn_f)

    return results