"""
Run anti-symmetry abelation from project root via 
```
uv run ./experiments/anti_symmetry.py
```

"""
import timm
import torch
import torch.nn.functional as F
from drifting.diffusion_transformer import Generator
from drifting.feature_drifting_loss import FeatureDriftLoss
from lightning.pytorch import LightningModule, Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint



class DriftingModel(LightningModule):
    """Encapsulates generator optimization, frozen feature extraction, and drifting loss."""

    def __init__(self, attraction: float, repulsion: float, encoder: torch.nn.Module) -> None:
        super().__init__()

        self.save_hyperparameters(ignore=['encoder']) # no checkpoints for frozen encoder
        self.encoder = torch.nn.Sequential(
            torch.nn.Upsample(size=128, mode="bilinear", align_corners=False),
            encoder.requires_grad_(False),
        ) 
        self.strict_loading = False

        self.temperature = [0.02, 0.05, 0.2]
        self.loss_fn = FeatureDriftLoss(
            temperatures=self.temperature,
            attraction_scale=attraction,
            repulsion_scale=repulsion,
        )
        self.attraction = attraction
        self.repulsion = repulsion
        self.name = f'{attraction}-{repulsion}'
        self.noise_dim = 3 * 32 * 32
        # Unconditional: the anti-symmetry ablation varies only attraction/repulsion,
        # so labels and style collapse to a single learned constant.
        self.model = Generator(num_classes=1, style_codebook=1, image_size=32, channels=3, patch=2, dim=384, depth=12, heads=6, checkpointing=False)

    def forward(self, eps: torch.Tensor) -> torch.Tensor:
        """Map noise to images: the generator is the module's forward pass."""
        noise = eps.view(-1, 3, 32, 32)
        labels = torch.zeros(len(noise), dtype=torch.long, device=noise.device)
        style = torch.zeros(len(noise), self.model.style_tokens, dtype=torch.long, device=noise.device)
        return self.model(noise, labels, style)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        real, _ = batch
        noise = torch.randn(real.size(0), self.noise_dim, device=self.device)
        generated = self(noise)

        # Unit norm: the kernel exp(-dist / temperature) assumes ||x|| = 1.
        gen_features = F.normalize(self.encoder(generated), dim=-1)
        with torch.no_grad():
            real_features = F.normalize(self.encoder(real), dim=-1)

        # One class, batch = drifting neighborhood: shape (classes, samples, dim).
        step_loss, _ = self.loss_fn(gen_features[None], real_features[None])
        self.log("train_loss", step_loss, prog_bar=True)
        return step_loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.model.parameters(), lr=1e-4)
    
    def on_fit_start(self):
        self.encoder = self.encoder.to(self.device).eval()

    def on_save_checkpoint(self, checkpoint: dict[str, dict]) -> None:
        checkpoint["state_dict"] = {
            k: v for k, v in checkpoint["state_dict"].items() if not k.startswith("encoder.")
        }


if __name__ == '__main__':
    import sys

    seed_everything(42, workers=True)
    torch.set_float32_matmul_precision('medium') # slightly faster

    OUT_DIR = sys.argv[1]
    print(f'{OUT_DIR=}')

    # load data set

    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_dataset = datasets.CIFAR10(root="./experiments/data", train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root="./experiments/data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=15, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # run experiments
    encoder = timm.create_model(
        'convnext_small.dinov3_lvd1689m', pretrained=True, num_classes=0,
    )

    experiments: list[DriftingModel] = [
        DriftingModel(attraction=1, repulsion=1, encoder=encoder),

        DriftingModel(attraction=1.0, repulsion=1.5, encoder=encoder),
        DriftingModel(attraction=1.5, repulsion=1.0, encoder=encoder),

        DriftingModel(attraction=1, repulsion=2, encoder=encoder),
        DriftingModel(attraction=2, repulsion=1, encoder=encoder),

        DriftingModel(attraction=1, repulsion=0, encoder=encoder),
    ]

    for model in experiments:
        checkpoint_cb = ModelCheckpoint(
            dirpath=f"{OUT_DIR}/{model.name}",
            filename=f"step{{step}}",
            save_last=True,
            every_n_train_steps=2_000,
            save_top_k=-1,
            auto_insert_metric_name=False,
        )
        trainer = Trainer(
            deterministic=True,
            max_steps=20_000,
            precision='bf16-mixed', # 0.20 s/step instead of 0.31 s/step at 1.34 GiB peak
            callbacks=[checkpoint_cb],
            enable_model_summary=True,
            fast_dev_run=False,
            enable_progress_bar=True,
        )
        trainer.fit(model, train_loader, test_loader, ckpt_path='last')


