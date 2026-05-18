from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


class CIFARCLIPDataset(Dataset):
    """Wraps a CIFAR-10 split to return (image, caption, label) triples for contrastive training."""

    def __init__(
        self,
        cifar_dataset: Dataset,
        template: str = "a photo of a {}",
        transform: Callable | None = None,
    ) -> None:
        self.dataset = cifar_dataset
        self.template = template
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str, int]:
        image, label = self.dataset[idx]
        if self.transform is not None:
            image = self.transform(image=np.array(image))["image"]
        caption = self.template.format(CIFAR10_CLASSES[label])
        return image, caption, label


if __name__ == "__main__":
    from torchvision.transforms import transforms

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
    )
    raw = CIFAR10("data/", train=True, download=True, transform=transform)
    ds = CIFARCLIPDataset(raw)
    image, caption, label = ds[0]
    print(f"image: {image.shape}, label: {label}, caption: {caption!r}")
