from math import exp
import torch
from drifting import Model, loss
from transformers import AutoModel
from lightning.pytorch import LightningModule, Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint


class DriftingModule(LightningModule):
    """Encapsulates generator optimization, frozen feature extraction, and drifting loss."""

    def __init__(self, attraction: float, repulsion: float) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.temperature = [0.02, 0.05, 0.2]
        self.attraction = attraction
        self.repulsion = repulsion
        self.name = f'anti-symmetry_{attraction}-{repulsion}'
        self.model = Model(noise_dim=32, hidden=512, depth=12)
        self.extractor = AutoModel\
                .from_pretrained('facebook/dinov3-convnext-small-pretrain-lvd1689m')\
                .eval()\
                .requires_grad_(False)

    def train(self, mode: bool = True) -> "DriftingModule":
        super().train(mode)
        self.extractor.eval()
        return self

    def training_step(self, real: torch.Tensor, batch_idx: int) -> torch.Tensor:
        noise_dim = getattr(self.model, "noise_dim", 32)
        noise = torch.randn(real.size(0), noise_dim, device=self.device)
        generated = self.model(noise)

        gen_features = self.extractor(generated).pooler_output
        with torch.no_grad():
            real_features = self.extractor(real).pooler_output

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


if __name__ == '__main__':
    seed_everything(42, workers=True)

    OUT_DIR = "./output"

    # load data set

    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    transform = transforms.ToTensor()
    train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # run experiments
    experiments: list[DriftingModule] = [
        DriftingModule(attraction=1, repulsion=1),

        DriftingModule(attraction=1.0, repulsion=1.5),
        DriftingModule(attraction=1.5, repulsion=1.0),

        DriftingModule(attraction=1, repulsion=2),
        DriftingModule(attraction=2, repulsion=1),

        DriftingModule(attraction=1, repulsion=0),
    ]

    trainer = Trainer(deterministic=True, min_steps=20_000)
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
            min_steps=20_000,
            callbacks=[checkpoint_cb],
        )
        trainer.fit(model, train_loader, test_loader)

