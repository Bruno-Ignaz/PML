"""
"""

import re
import sys
from pathlib import Path

import lightning
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image as PILImage
from torch.utils.data import DataLoader
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision import datasets, transforms

from anti_symmetry import DriftingModel
from drifting import loss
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
TRAIN_IMAGES = torch.from_numpy(TRAIN_SET.data).permute(0, 3, 1, 2).contiguous()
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

    generator = torch.Generator(device=device).manual_seed(0)
    noise = torch.randn(len(dataset), model.noise_dim, device=device, generator=generator)

    total = 0.0 # sum of per-sample losses, so blocks of any size recombine exactly
    with torch.inference_mode():
        for start in range(0, len(dataset), CHUNK):
            generated = F.normalize(model.encoder(model(noise[start : start + CHUNK])), dim=-1)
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

    returns: DataFrame with columns (checkpoint_path, FID)
    """
    device = next(model.parameters()).device
    if "reference" not in benchmark_fid.__dict__:
        metric = FrechetInceptionDistance(
            feature=2048,
            normalize=False,
            reset_real_features=False,
        ).to(device)
        cache = DATA / "fid_reference.pt"
        if cache.exists():
            state = torch.load(cache, map_location=device)
            metric.real_features_sum = state["sum"]
            metric.real_features_cov_sum = state["cov"]
            metric.real_features_num_samples = state["count"]
        else:
            for start in range(0, len(TRAIN_IMAGES), 64):
                metric.update(TRAIN_IMAGES[start : start + 64].to(device), real=True)
            torch.save(
                {
                    "sum": metric.real_features_sum.cpu(),
                    "cov": metric.real_features_cov_sum.cpu(),
                    "count": metric.real_features_num_samples.cpu(),
                },
                cache,
            )
        benchmark_fid.reference = metric
    metric = benchmark_fid.reference
    metric.reset()

    generator = torch.Generator(device=device).manual_seed(0)
    noise = torch.randn(10_000, model.noise_dim, device=device, generator=generator)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    with torch.inference_mode():
        for start in range(0, len(noise), CHUNK):
            generated = model(noise[start : start + CHUNK])
            images = (
                (generated * std + mean).clamp(0, 1).mul(255).round().to(torch.uint8)
            )
            for index in range(0, len(images), 64):
                metric.update(images[index : index + 64], real=False)
    return float(metric.compute())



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
            model.load_state_dict(state["state_dict"], strict=False)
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
