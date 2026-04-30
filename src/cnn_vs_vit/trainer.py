"""PyTorch Lightning training wrappers."""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

from .vit import VisionTransformer
from .cnn import ResNet18


class ViTClassifier(pl.LightningModule):
    """LightningModule for VisionTransformer."""

    def __init__(
        self,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        num_classes: int = 10,
        patch_size: int = 4,
        dropout: float = 0.2,
        learning_rate: float = 3e-4,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = VisionTransformer(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            num_classes=num_classes,
            patch_size=patch_size,
            dropout=dropout,
        )
        self.learning_rate = learning_rate

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = nn.functional.cross_entropy(logits, y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = nn.functional.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = nn.functional.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("test_loss", loss)
        self.log("test_acc", acc)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=0.05)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=180)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


class ResNetClassifier(pl.LightningModule):
    """LightningModule for ResNet18."""

    def __init__(self, num_classes: int = 10, learning_rate: float = 3e-4):
        super().__init__()
        self.save_hyperparameters()
        self.model = ResNet18(num_classes=num_classes)
        self.learning_rate = learning_rate

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = nn.functional.cross_entropy(logits, y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = nn.functional.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = nn.functional.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("test_loss", loss)
        self.log("test_acc", acc)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=180)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


def train_model(
    model: pl.LightningModule,
    train_loader,
    val_loader,
    name: str,
    max_epochs: int = 180,
    devices: int = 1,
):
    """Train model with Lightning, logging to TensorBoard.

    Args:
        model: LightningModule instance
        train_loader: training data loader
        val_loader: validation data loader
        name: experiment name for logging/checkpointing
        max_epochs: maximum training epochs
        devices: number of devices (1 for CPU)
    """
    checkpoint_callback = ModelCheckpoint(
        dirpath=f"saved_models/{name}",
        save_top_k=1,
        monitor="val_acc",
        mode="max",
    )

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        devices=devices,
        accelerator="auto",
        callbacks=[checkpoint_callback],
        logger=pl.loggers.TensorBoardLogger("saved_models/tensorboards", name=name),
    )

    trainer.fit(model, train_loader, val_loader)
    return trainer
