from typing import Any

import albumentations as A
import torch
from albumentations.pytorch import ToTensorV2
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision.datasets import CIFAR10

# rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
from src.data.components.cifar_clip_dataset import (
    CIFAR10_CLASSES,
    CIFAR10_MEAN,
    CIFAR10_STD,
    CIFARCLIPDataset,
)


class CIFARCLIPDataModule(LightningDataModule):
    """`LightningDataModule` for CIFAR-10 image-text contrastive learning.

    Each sample is a (image_tensor, caption_string, class_idx) triple.
    Text stays as raw strings so the model's text encoder handles tokenisation.
    """

    def __init__(
        self,
        data_dir: str = "data/",
        train_val_split: tuple[int, int] = (45_000, 5_000),
        batch_size: int = 256,
        num_workers: int = 0,
        pin_memory: bool = False,
        max_train_samples: int | None = None,
        text_template: str = "a photo of a {}",
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.train_transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.PadIfNeeded(min_height=40, min_width=40, border_mode=0, fill=0, p=1.0),
                A.RandomCrop(height=32, width=32, p=1.0),
                A.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
                ToTensorV2(),
            ]
        )
        self.eval_transform = A.Compose(
            [
                A.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
                ToTensorV2(),
            ]
        )

        self.data_train: Dataset | None = None
        self.data_val: Dataset | None = None
        self.data_test: Dataset | None = None
        self.batch_size_per_device = batch_size

    @property
    def num_classes(self) -> int:
        return len(CIFAR10_CLASSES)

    @property
    def class_names(self) -> list[str]:
        return CIFAR10_CLASSES

    @property
    def zero_shot_prompts(self) -> list[str]:
        """One prompt per class — used for zero-shot classification at eval time."""
        return [self.hparams.text_template.format(c) for c in CIFAR10_CLASSES]

    def prepare_data(self) -> None:
        CIFAR10(self.hparams.data_dir, train=True, download=True)
        CIFAR10(self.hparams.data_dir, train=False, download=True)

    def setup(self, stage: str | None = None) -> None:
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by "
                    f"the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        if self.data_train is not None:
            return

        raw_train = CIFAR10(self.hparams.data_dir, train=True)
        raw_test = CIFAR10(self.hparams.data_dir, train=False)

        train_split, val_split = random_split(
            raw_train,
            lengths=list(self.hparams.train_val_split),
            generator=torch.Generator().manual_seed(42),
        )

        # optionally subsample train for fast demo runs
        if self.hparams.max_train_samples is not None:
            n = min(self.hparams.max_train_samples, len(train_split))
            train_split = Subset(train_split, list(range(n)))

        self.data_train = CIFARCLIPDataset(
            train_split, self.hparams.text_template, self.train_transform
        )
        self.data_val = CIFARCLIPDataset(
            val_split, self.hparams.text_template, self.eval_transform
        )
        self.data_test = CIFARCLIPDataset(
            raw_test, self.hparams.text_template, self.eval_transform
        )

    def train_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            drop_last=True,  # keeps batch size fixed — important for InfoNCE
        )

    def val_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def teardown(self, stage: str | None = None) -> None:
        pass

    def state_dict(self) -> dict[Any, Any]:
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        pass


# todo[@gsoykan]: maybe move to somewhere else
def visualize_batch(
    images: torch.Tensor,
    captions: list[str],
    labels: torch.Tensor,
    n_cols: int = 4,
    n_rows: int = 4,
) -> None:
    import matplotlib.pyplot as plt

    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)

    n = min(n_cols * n_rows, len(images))
    _, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    axes = axes.flatten()

    for i in range(n):
        img = images[i].cpu() * std + mean  # denormalize
        img = img.permute(1, 2, 0).clamp(0, 1).numpy()
        axes[i].imshow(img)
        axes[i].axis("off")
        axes[i].set_title(f"{captions[i]}\n(label={labels[i].item()})", fontsize=7)

    for i in range(n, len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig("batch_preview.png", dpi=120)
    print("saved batch_preview.png")
    plt.show()


if __name__ == "__main__":
    dm = CIFARCLIPDataModule(max_train_samples=1000)
    dm.prepare_data()
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    images, captions, labels = batch
    print(f"images: {images.shape}, labels: {labels[:4]}, captions: {captions[:2]}")
    print(f"zero-shot prompts: {dm.zero_shot_prompts}")
    visualize_batch(images, captions, labels)
