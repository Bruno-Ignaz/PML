"""Prepare data, pretrained encoders, and FID reference caches for the anti-symmetry ablation.

Run on a machine or login node with internet access before launching compute jobs:
    python prepare_antisymmetry.py [--device cuda|cpu] [--data-root data]
"""

import argparse
from pathlib import Path
import ssl
import sys
import urllib.request

import torch

INCEPTION_URL = "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt"
INCEPTION_FILE = "inception-2015-12-05.pt"
ENCODER_NAME = "convnext_tiny.dinov3_lvd1689m"


def configure_ssl():
    """Ensure SSL certificates can be verified across diverse Linux distributions."""
    for cert_path in [
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/ssl/ca-bundle.pem",
    ]:
        if Path(cert_path).is_file():
            import os
            os.environ.setdefault("SSL_CERT_FILE", cert_path)
            break


def download_inception(target_path: Path):
    if target_path.is_file() and target_path.stat().st_size > 90 * 1024 * 1024:
        print(f"[OK] Reference Inception weights exist at {target_path}")
        return

    print(f"Downloading reference Inception network from {INCEPTION_URL} ...")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_suffix(".tmp")
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(INCEPTION_URL, context=ctx) as response, open(temp_path, "wb") as f:
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                print(f"  {downloaded / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB", end="\r", flush=True)
        print()
    temp_path.replace(target_path)
    print(f"[OK] Inception weights saved to {target_path}")


def prepare_dataset(data_root: Path):
    from drifting.cifar import load_cifar10
    print(f"Preparing CIFAR-10 under {data_root} ...")
    load_cifar10(str(data_root), train=True)
    load_cifar10(str(data_root), train=False)
    print(f"[OK] CIFAR-10 ready at {data_root}")


def prepare_encoder():
    import timm
    print(f"Pre-caching encoder weights for {ENCODER_NAME} ...")
    timm.create_model(ENCODER_NAME, pretrained=True)
    print(f"[OK] Encoder {ENCODER_NAME} cached successfully")


def prepare_inception_stats(data_root: Path, detector_path: Path, device: torch.device):
    from drifting.cifar import load_cifar10
    from drifting.evaluate_images import Evaluator

    cache_path = data_root / "cifar10_train_inception.npz"
    standard_cache = data_root / "cifar10_train_inception_standard.npz"

    if cache_path.is_file() and standard_cache.is_file():
        print(f"[OK] Precomputed FID reference caches exist in {data_root}")
        return

    print(f"Computing FID reference statistics on {device} (this takes ~1-2 min) ...")
    train_images, _ = load_cifar10(str(data_root), train=True)
    Evaluator(
        train_images=train_images,
        device=device,
        cache=cache_path,
        standard=str(detector_path),
    )
    print(f"[OK] Inception reference stats cached to {cache_path} and {standard_cache}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data", help="Directory for CIFAR-10 and stats caches")
    parser.add_argument("--fid-detector", default=INCEPTION_FILE, help="Path to reference Inception weights")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for computing reference stats (cuda or cpu)",
    )
    args = parser.parse_args()

    configure_ssl()
    data_root = Path(args.data_root)
    detector_path = Path(args.fid_detector)
    device = torch.device(args.device)

    print("=== Anti-Symmetrie Ablation: Cluster Preparation ===")
    download_inception(detector_path)
    prepare_dataset(data_root)
    prepare_encoder()
    prepare_inception_stats(data_root, detector_path, device)
    print("=== Preparation Complete: Ready for HPC Compute Nodes ===")


if __name__ == "__main__":
    main()
