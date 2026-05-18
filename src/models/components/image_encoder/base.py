from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class ImageEncoderBase(nn.Module, ABC):
    """Interface for all image encoders.

    Input:  images [B, C, H, W]
    Output: embeddings [B, embed_dim], L2-normalized
    """

    @abstractmethod
    def forward(self, images: torch.Tensor) -> torch.Tensor: ...

    @property
    @abstractmethod
    def embed_dim(self) -> int: ...
