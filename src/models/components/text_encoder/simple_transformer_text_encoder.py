import torch
import torch.nn as nn

from src.models.components.projection_head import ProjectionHead
from src.models.components.text_encoder.base import TextEncoderBase
from src.models.components.text_encoder.simple_tokenizer import SimpleTokenizer


class SimpleTransformerTextEncoder(TextEncoderBase):
    """Small from-scratch transformer text encoder.

    Takes raw strings, tokenizes internally, and returns [B, embed_dim] L2-normalized
    embeddings — same interface as any other TextEncoderBase subclass (e.g. DistilBERT).

    The [CLS] token at position 0 is used as the sequence representation.
    """

    def __init__(
        self,
        vocab: list[str],
        max_length: int = 16,
        embed_dim: int = 256,
        transformer_width: int = 128,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        projection_hidden_dim: int | None = 256,
    ) -> None:
        super().__init__()
        self.tokenizer = SimpleTokenizer(vocab, max_length)

        self.token_embedding = nn.Embedding(
            self.tokenizer.vocab_size,
            transformer_width,
            padding_idx=SimpleTokenizer.PAD_ID,
        )
        self.position_embedding = nn.Embedding(max_length, transformer_width)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_width,
            nhead=transformer_heads,
            dim_feedforward=transformer_width * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,  # pre-LN: more stable for small models
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=transformer_layers, enable_nested_tensor=False
        )
        self.ln = nn.LayerNorm(transformer_width)
        self.projection = ProjectionHead(transformer_width, embed_dim, projection_hidden_dim)
        self._embed_dim = embed_dim

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def forward(self, texts: list[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        tokens = self.tokenizer(texts, device=device)  # [B, L]

        positions = torch.arange(tokens.size(1), device=device).unsqueeze(0)
        x = self.token_embedding(tokens) + self.position_embedding(positions)  # [B, L, D]

        pad_mask = tokens == SimpleTokenizer.PAD_ID  # [B, L], True = ignore
        x = self.transformer(x, src_key_padding_mask=pad_mask)
        x = self.ln(x)

        cls_repr = x[:, 0, :]  # [B, D]
        return self.projection(cls_repr)  # [B, embed_dim], L2-normalized


if __name__ == "__main__":
    vocab = ["a", "photo", "of", "cat", "dog", "airplane"]
    enc = SimpleTransformerTextEncoder(vocab=vocab, embed_dim=256)
    out = enc(["a photo of a cat", "a photo of a dog"])
    print(f"out: {out.shape}, norm: {out.norm(dim=-1)}")
