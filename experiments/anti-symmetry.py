"""
Run anti-symmetry abelation from project root via 
```
uv run ./experiments/anti-symmetry.py
```

"""


import timm
import torch
import torch.nn.functional as F
from drifting import Model, loss
from lightning.pytorch import LightningModule, Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint, ModelSummary


class DriftingModel(LightningModule):
    """Encapsulates generator optimization, frozen feature extraction, and drifting loss."""

    encoder: list[torch.nn.Module]

    def __init__(self, attraction: float, repulsion: float, encoder: torch.nn.Module=torch.nn.Identity()) -> None:
        super().__init__()

        self.save_hyperparameters(ignore=['encoder']) # no checkpoints for frozen encoder
        self.encoder = [encoder.requires_grad_(False)] # frozen 

        self.temperature = [0.02, 0.05, 0.2]
        self.attraction = attraction
        self.repulsion = repulsion
        self.name = f'anti-symmetry_{attraction}-{repulsion}'
        self.model = Model(noise_dim=32, hidden=1024, depth=3, out_shape=(3, 32, 32))

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        real, _ = batch
        noise_dim = getattr(self.model, "noise_dim", 32)
        noise = torch.randn(real.size(0), noise_dim, device=self.device)
        generated = self.model(noise)

        # Unit norm: the kernel exp(-dist / temperature) assumes ||x|| = 1.
        gen_features = F.normalize(self.encoder[0](generated), dim=-1)
        with torch.no_grad():
            real_features = F.normalize(self.encoder[0](real), dim=-1)

        breakpoint()
        step_loss, _ = loss(
            gen_features,
            real_features,
            self.temperature,
            attraction_scale=self.attraction,
            repulsion_scale=self.repulsion,
        )
        self.log("train_loss", step_loss, prog_bar=True)
        return step_loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.model.parameters(), lr=1e-4)
    
    def on_fit_start(self):
        self.encoder[0] = self.encoder[0].to(self.device).eval()


if __name__ == '__main__':
    seed_everything(42, workers=True)

    OUT_DIR = "./output"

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
        DriftingModel(attraction=1, repulsion=1),

        DriftingModel(attraction=1.0, repulsion=1.5),
        DriftingModel(attraction=1.5, repulsion=1.0),

        DriftingModel(attraction=1, repulsion=2),
        DriftingModel(attraction=2, repulsion=1),

        DriftingModel(attraction=1, repulsion=0),
    ]

    for model in experiments:
        checkpoint_cb = ModelCheckpoint(
                dirpath=f"{OUT_DIR}",
                filename=f"{model.name}-step{{step}}",
                every_n_train_steps=2_000,
                save_top_k=-1,
                auto_insert_metric_name=False,
                )
        trainer = Trainer(
            deterministic=True,
            max_steps=20_000,
            callbacks=[checkpoint_cb],
            enable_model_summary=True,
            fast_dev_run=True,
            enable_progress_bar=False,
        )
        trainer.fit(model, train_loader, test_loader, ckpt_path='last')


