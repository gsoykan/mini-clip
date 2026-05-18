import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# TODO[@gsoykan]: check this and match with info nce formula
#  and show in the lecture, make derivation...
class InfoNCELoss(nn.Module):
    """Symmetric InfoNCE loss with optional multi-positive (soft-label) support.

    When labels are provided, any two samples sharing the same label are treated
    as mutual positives and their weight is split equally across all positives in
    the row. This avoids the false-negative problem that arises when a batch
    contains multiple samples of the same class (e.g. CIFAR-10 with 10 classes).

    Without labels, falls back to standard InfoNCE (diagonal = only positive).

    Embeddings must be L2-normalized before being passed in.
    Temperature is learnable and clamped to [0.01, 100] following the CLIP paper.
    """

    def __init__(
        self,
        init_temperature: float = 0.07,
        learnable_temperature: bool = True,
    ) -> None:
        super().__init__()
        log_temp = torch.tensor(math.log(init_temperature))
        if learnable_temperature:
            self.log_temperature = nn.Parameter(log_temp)
        else:
            self.register_buffer("log_temperature", log_temp)

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp().clamp(0.01, 100.0)

    def forward(
        self,
        image_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # ── Similarity matrix ────────────────────────────────────────────────
        # Dot product of L2-normalized vectors = cosine similarity ∈ [-1, 1].
        # Dividing by temperature sharpens the distribution: low τ → peaked
        # (confident), high τ → flat (uncertain). Result shape: [B, B].
        # Row i = how similar image_i is to every text in the batch.
        # Col j = how similar text_j is to every image in the batch.
        logits = (image_embeds @ text_embeds.T) / self.temperature  # [B, B]

        if labels is not None:
            # ── Multi-positive targets (soft labels) ──────────────────────────
            # Broadcasting trick: unsqueeze creates [1, B] vs [B, 1] → [B, B].
            # same_class[i, j] = True when image_i and image_j share the same
            # class label, meaning (image_i, text_j) is a valid positive pair.
            same_class = labels.unsqueeze(0) == labels.unsqueeze(1)  # [B, B] bool

            # Convert to float and normalize each row so all positives in that
            # row sum to 1. This is the target probability distribution we want
            # the model to assign: spread credit equally across same-class pairs.
            targets = same_class.float()
            targets = targets / targets.sum(dim=1, keepdim=True)  # [B, B]

            # ── Soft cross-entropy ────────────────────────────────────────────
            # Standard cross-entropy only places probability mass on one target.
            # Here we use the manual form: H(p, q) = -Σ p * log(q), where p is
            # our soft target distribution and q is the model's softmax output.
            log_probs_i2t = F.log_softmax(logits, dim=-1)  # image → text direction
            log_probs_t2i = F.log_softmax(logits.T, dim=-1)  # text → image direction
            loss_i2t = -(targets * log_probs_i2t).sum(dim=-1).mean()
            loss_t2i = -(targets * log_probs_t2i).sum(dim=-1).mean()
        else:
            # ── Standard InfoNCE (hard labels) ───────────────────────────────
            # Assumes every sample is unique: only the diagonal pair (image_i,
            # text_i) is positive. This is equivalent to a B-way classification
            # where the "correct class" is always index i.
            diag = torch.arange(len(logits), device=logits.device)
            loss_i2t = F.cross_entropy(logits, diag)  # each image picks its text
            loss_t2i = F.cross_entropy(logits.T, diag)  # each text picks its image

        # ── Symmetric loss ────────────────────────────────────────────────────
        # Average both directions so the model learns a consistent embedding
        # space from both the image-retrieval and text-retrieval perspectives.
        return (loss_i2t + loss_t2i) / 2
