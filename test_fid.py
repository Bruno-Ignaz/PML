import torch
from torch.utils.data import DataLoader, TensorDataset
from drifting.image_metrics import InceptionFeatureExtractor, compute_fid, compute_real_stats
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def make_synthetic_32x32(num_samples: int, shift: float = 0.0, seed: int = 42) -> torch.Tensor:
    """Create dummy [N, 3, 32, 32] images in [0, 1] with smooth spatial structure."""
    g = torch.Generator().manual_seed(seed)
    # Low-frequency blobs + slight noise so Inception features aren't pure white noise
    low_res = torch.rand(num_samples, 3, 8, 8, generator=g)
    imgs = torch.nn.functional.interpolate(low_res, size=(32, 32), mode="bilinear", align_corners=False)
    imgs = (imgs + shift).clamp(0.0, 1.0)
    return imgs


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    # 1. Initialize the InceptionV3 extractor (handles 32x32 -> 299x299 resizing automatically)
    extractor = InceptionFeatureExtractor(device=device)

    # 2. Generate small local test sets (2,000 samples runs in seconds on CPU/GPU)
    n_samples = 50_000
    real_imgs = make_synthetic_32x32(n_samples, shift=0.0, seed=1)
    same_dist_gen = make_synthetic_32x32(n_samples, shift=0.0, seed=2)
    shifted_gen = make_synthetic_32x32(n_samples, shift=0.25, seed=3)

    # Wrap in DataLoaders (or pass tensors directly; DataLoaders test the iterable path)
    real_loader = DataLoader(TensorDataset(real_imgs), batch_size=128)
    same_loader = DataLoader(TensorDataset(same_dist_gen), batch_size=128)
    shifted_loader = DataLoader(TensorDataset(shifted_gen), batch_size=128)

    # 3. Precompute real stats once (recommended workflow when evaluating multiple checkpoints)
    real_stats = compute_real_stats(real_loader, extractor, num_real_samples=n_samples)

    # 4. Evaluate both generators
    fid_same = compute_fid(
        same_loader,
        real_data=None,
        extractor=extractor,
        num_gen_samples=n_samples,
        real_stats=real_stats,
    )
    fid_shifted = compute_fid(
        shifted_loader,
        real_data=None,
        extractor=extractor,
        num_gen_samples=n_samples,
        real_stats=real_stats,
    )

    print(f"FID (same distribution, N={n_samples}):    {fid_same['fid']:.4f}")
    print(f"FID (shifted distribution, N={n_samples}): {fid_shifted['fid']:.4f}")

    assert fid_same["fid"] < fid_shifted["fid"], "Expected same-distribution FID to be lower!"
    print("Verification passed.")


if __name__ == "__main__":
    main()