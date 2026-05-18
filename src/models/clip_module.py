from typing import Any

import torch
import torch.nn as nn
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from torchmetrics.classification.accuracy import Accuracy

from src.models.components.image_encoder.base import ImageEncoderBase
from src.models.components.text_encoder.base import TextEncoderBase


class CLIPModule(LightningModule):
    """`LightningModule` for CLIP-style contrastive image-text learning.

    image_encoder and text_encoder are plug-and-play: any nn.Module that accepts
    its native input and returns [B, embed_dim] L2-normalized embeddings works.
    """

    def __init__(
        self,
        image_encoder: ImageEncoderBase,
        text_encoder: TextEncoderBase,
        loss: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        num_classes: int = 10,
        compile: bool = False,  # noqa: A002
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["image_encoder", "text_encoder", "loss"])

        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.loss = loss

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_acc_best = MaxMetric()

        self._class_embeds: torch.Tensor | None = None

    def forward(self, images: torch.Tensor, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        return self.image_encoder(images), self.text_encoder(texts)

    def on_train_start(self) -> None:
        self.val_loss.reset()
        self.val_acc.reset()
        self.val_acc_best.reset()

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        images, captions, labels = batch
        image_embeds, text_embeds = self(images, captions)
        loss = self.loss(image_embeds, text_embeds, labels)
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def _cache_class_embeddings(self) -> None:
        prompts = self._zero_shot_prompts()
        if prompts is None:
            self._class_embeds = None
            return
        with torch.no_grad():
            self._class_embeds = self.text_encoder(prompts)  # [C, D]

    def on_validation_epoch_start(self) -> None:
        self._cache_class_embeddings()

    def on_test_epoch_start(self) -> None:
        self._cache_class_embeddings()

    def validation_step(self, batch: tuple, batch_idx: int) -> None:
        images, captions, labels = batch
        image_embeds, text_embeds = self(images, captions)
        loss = self.loss(image_embeds, text_embeds, labels)
        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)

        if self._class_embeds is not None:
            preds = (image_embeds @ self._class_embeds.T).argmax(dim=-1)  # [B]
            self.val_acc(preds, labels)
            self.log(
                "val/zero_shot_acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True
            )

    def on_validation_epoch_end(self) -> None:
        if self._class_embeds is not None:
            self.val_acc_best(self.val_acc.compute())
            self.log(
                "val/zero_shot_acc_best",
                self.val_acc_best.compute(),
                sync_dist=True,
                prog_bar=True,
            )
        self._class_embeds = None

    def test_step(self, batch: tuple, batch_idx: int) -> None:
        images, captions, labels = batch
        image_embeds, text_embeds = self(images, captions)
        loss = self.loss(image_embeds, text_embeds, labels)
        self.test_loss(loss)
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True)

        if self._class_embeds is not None:
            preds = (image_embeds @ self._class_embeds.T).argmax(dim=-1)
            self.test_acc(preds, labels)
            self.log(
                "test/zero_shot_acc", self.test_acc, on_step=False, on_epoch=True, prog_bar=True
            )

    def on_test_epoch_end(self) -> None:
        self._class_embeds = None

    def _zero_shot_prompts(self) -> list[str] | None:
        try:
            return self.trainer.datamodule.zero_shot_prompts
        except AttributeError:
            return None

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.image_encoder = torch.compile(self.image_encoder)
            self.text_encoder = torch.compile(self.text_encoder)

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}
