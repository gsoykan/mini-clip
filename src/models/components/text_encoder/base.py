from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class TextEncoderBase(nn.Module, ABC):
    """Interface for all text encoders.

    Input:  texts list[str]  (raw strings — tokenisation lives inside the encoder)
    Output: embeddings [B, embed_dim], L2-normalized
    """

    @abstractmethod
    def forward(self, texts: list[str]) -> torch.Tensor: ...

    @property
    @abstractmethod
    def embed_dim(self) -> int: ...
