"""
"""

import re
import sys
from pathlib import Path

import lightning
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image as PILImage
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from anti_symmetry import DriftingModel
from drifting import loss
from drifting.image_metrics import InceptionFeatureExtractor, compute_fid, compute_real_stats
from tqdm import tqdm

DATA = Path(__file__).resolve().parent / "data"
TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
TRAIN_SET = datasets.CIFAR10(root=DATA, train=True, download=True, transform=TRANSFORM)
TEST_SET = datasets.CIFAR10(root=DATA, train=False, download=True, transform=TRANSFORM)
CHUNK = 512 # encoder inference batch
BLOCK = 64 # drifting neighborhoods are batch-local, so the loss keeps training's block size
TRAIN_LOADER = DataLoader(TRAIN_SET, batch_size=CHUNK, shuffle=False, num_workers=0)
TEST_LOADER = DataLoader(TEST_SET, batch_size=CHUNK, shuffle=False, num_workers=0)
PIXEL_LOADER = DataLoader( # FID reference in [0, 1], the convention of image_metrics
    datasets.CIFAR10(root=DATA, train=True, download=True, transform=transforms.ToTensor()),
    batch_size=64, shuffle=False,
)
REAL_FEATURES = {} # split -> normalized features of real images; frozen encoder makes them checkpoint-independent


def benchmark_loss(model: DriftingModel, split: str = "train") -> float:
    """
    model: initialized from checkpoint
    split: CIFAR-10 split, "train" or "test"

    returns: mean drifting loss over the split
    """
    dataset, loader = (TRAIN_SET, TRAIN_LOADER) if split == "train" else (TEST_SET, TEST_LOADER)
    device = next(model.parameters()).device

    if split not in REAL_FEATURES:
        with torch.inference_mode():
            REAL_FEATURES[split] = torch.cat(
                [F.normalize(model.encoder(images.to(device)), dim=-1).cpu() for images, _ in loader]
            )
    real_features = REAL_FEATURES[split]

    generator = torch.Generator(device=device).manual_seed(0) # image-sized latents, drawn per chunk

    total = 0.0 # sum of per-sample losses, so blocks of any size recombine exactly
    with torch.inference_mode():
        for start in range(0, len(dataset), CHUNK):
            noise = torch.randn(min(CHUNK, len(dataset) - start), model.noise_dim, device=device, generator=generator)
            generated = F.normalize(model.encoder(model(noise)), dim=-1)
            for offset in range(0, len(generated), BLOCK):
                block = generated[offset : offset + BLOCK]
                value, _ = loss(
                    block,
                    real_features[start + offset : start + offset + BLOCK].to(device),
                    model.temperature,
                    attraction_scale=model.attraction,
                    repulsion_scale=model.repulsion,
                )
                total += float(value) * len(block)
    return total / len(dataset)


def benchmark_fid(model: DriftingModel) -> float:
    """
    model: initialized from checkpoint

    returns: FID of 10,000 generated images against the CIFAR-10 training split
    """
    device = next(model.parameters()).device
    if "extractor" not in benchmark_fid.__dict__:
        benchmark_fid.extractor = InceptionFeatureExtractor(device)
        cache = DATA / "fid_reference.npz"
        if cache.exists():
            state = np.load(cache)
            benchmark_fid.real_stats = (state["mu"], state["sigma"])
        else:
            benchmark_fid.real_stats = compute_real_stats(PIXEL_LOADER, benchmark_fid.extractor)
            np.savez(cache, mu=benchmark_fid.real_stats[0], sigma=benchmark_fid.real_stats[1])
    extractor = benchmark_fid.extractor

    generator = torch.Generator(device=device).manual_seed(0)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    with torch.inference_mode():
        generated = torch.cat([
            model(torch.randn(CHUNK, model.noise_dim, device=device, generator=generator))
            for _ in range(10_000 // CHUNK)
        ])
    images = (generated * std + mean).clamp(0, 1).cpu() # image_metrics expects [0, 1]

    return compute_fid(
        images, None, extractor, real_stats=benchmark_fid.real_stats, num_gen_samples=len(images)
    )["fid"]


if __name__ == '__main__':
    runs = [Path(p) for p in sys.argv[1:]]

    lightning.seed_everything(0, workers=True)
    torch.set_float32_matmul_precision("medium")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for run in runs:
        print(f"evaluating '{run}'")
        if not run.is_dir():
            raise NotADirectoryError(run)

        encoder = (
            timm.create_model(
                "convnext_small.dinov3_lvd1689m", pretrained=True, num_classes=0
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        paths = list(run.glob("step*.ckpt")) or list(run.glob("*.ckpt"))
        keyed = [
            (
                int(match.group(1))
                if (match := re.search(r"step(\d+)", path.stem)) is not None
                else 1 << 60,
                path,
            )
            for path in paths
        ]
        keyed.sort()
        paths = [path for _, path in keyed]

        rows = []
        trajectory = []

        for checkpoint in tqdm(paths):
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            hyperparameters = state.get("hyper_parameters", {})
            model = DriftingModel(
                attraction=float(hyperparameters.get("attraction", 1.0)),
                repulsion=float(hyperparameters.get("repulsion", 1.0)),
                encoder=encoder,
            )
            missing, unexpected = model.load_state_dict(state["state_dict"], strict=False)
            if unexpected or any(not key.startswith("encoder.") for key in missing):
                raise ValueError(f"{checkpoint} does not match {type(model).__name__}")
            model.to(device).eval()

            # identical noise for every checkpoint: trajectories stay comparable
            noise = torch.randn(
                1,
                model.noise_dim,
                device=device,
                generator=torch.Generator(device=device).manual_seed(0),
            )
            fid = benchmark_fid(model)
            loss_train = benchmark_loss(model)
            loss_val = benchmark_loss(model, "test")
            images = model(noise)

            unit = (
                images[0].detach().cpu()
                * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            ).clamp(0, 1)
            trajectory.append(
                PILImage.fromarray(
                    unit.mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
                )
            )
            rows.append(
                {
                    "checkpoint_path": str(checkpoint),
                    "FID": fid,
                    "testing loss": loss_val,
                    "training loss": loss_train,
                }
            )
            del model

        df = pd.DataFrame(rows)
        output = run / "eval"
        output.mkdir(parents=True, exist_ok=True)
        df.to_csv(output / "metrics.csv", index=False)

        if trajectory:
            strip = PILImage.new(
                "RGB",
                (
                    sum(image.width for image in trajectory),
                    max(image.height for image in trajectory),
                ),
            )
            x = 0
            for image in trajectory:
                strip.paste(image, (x, 0))
                x += image.width
            strip.save(output / "trajectory.png")

        del encoder
        if device.type == "cuda":
            torch.cuda.empty_cache()
