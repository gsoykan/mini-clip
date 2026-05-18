"""Validates InfoNCELoss against reference implementations derived from the formula.

The InfoNCE loss for a single anchor i (image→text direction) is:

    L_i = -log [ exp(sim(i,i) / τ) / Σ_j exp(sim(i,j) / τ) ]

which is exactly the negative log-probability of the correct pair under a
softmax over all in-batch texts.

The symmetric version averages the image→text and text→image directions:

    L = (L_i2t + L_t2i) / 2

The multi-positive (soft-label) variant generalises this to multiple positives.
For anchor i with positive set P(i):

    L_i = -(1/|P(i)|) * Σ_{p ∈ P(i)} log [ exp(sim(i,p) / τ) / Σ_j exp(sim(i,j) / τ) ]
"""

import math

import torch
import torch.nn.functional as F

from src.models.components.info_nce_loss import InfoNCELoss

# ── Reference implementations (straight from the formula) ────────────────────


def _reference_hard(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Standard InfoNCE: diagonal pair (i, i) is the only positive for anchor i."""
    B = image_embeds.shape[0]
    logits = (image_embeds @ text_embeds.T) / temperature  # [B, B]

    loss_i2t = sum(-(logits[i, i] - torch.logsumexp(logits[i], dim=0)) for i in range(B)) / B

    loss_t2i = sum(-(logits[j, j] - torch.logsumexp(logits[:, j], dim=0)) for j in range(B)) / B

    return (loss_i2t + loss_t2i) / 2


def _reference_soft(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    temperature: float,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Multi-positive InfoNCE: all same-class pairs share the positive credit."""
    B = image_embeds.shape[0]
    logits = (image_embeds @ text_embeds.T) / temperature  # [B, B]

    # image → text: for each image i, positives are all texts j with same label
    loss_i2t = 0.0
    for i in range(B):
        positives = [j for j in range(B) if labels[j] == labels[i]]
        log_denom = torch.logsumexp(logits[i], dim=0)
        per_pos = [-(logits[i, j] - log_denom) for j in positives]
        loss_i2t += sum(per_pos) / len(positives)
    loss_i2t = loss_i2t / B

    # text → text: for each text j, positives are all images i with same label
    loss_t2i = 0.0
    for j in range(B):
        positives = [i for i in range(B) if labels[i] == labels[j]]
        log_denom = torch.logsumexp(logits[:, j], dim=0)
        per_pos = [-(logits[i, j] - log_denom) for i in positives]
        loss_t2i += sum(per_pos) / len(positives)
    loss_t2i = loss_t2i / B

    return (loss_i2t + loss_t2i) / 2


# ── Helpers ───────────────────────────────────────────────────────────────────


def _rand_embeds(B: int, D: int = 64) -> torch.Tensor:
    x = torch.randn(B, D)
    return F.normalize(x, dim=-1)


# ── Tests ─────────────────────────────────────────────────────────────────────


class TestInfoNCEHard:
    def test_matches_reference_random(self):
        torch.manual_seed(0)
        image_embeds = _rand_embeds(8)
        text_embeds = _rand_embeds(8)
        temperature = 0.07

        loss_fn = InfoNCELoss(init_temperature=temperature, learnable_temperature=False)
        got = loss_fn(image_embeds, text_embeds)
        expected = _reference_hard(image_embeds, text_embeds, temperature)

        assert torch.allclose(got, expected, atol=1e-5), f"{got} != {expected}"

    def test_perfect_alignment_gives_low_loss(self):
        """If image and text embeddings are identical the loss should be near log(B)/τ."""
        torch.manual_seed(1)
        B, D, tau = 16, 64, 0.07
        embeds = _rand_embeds(B, D)

        loss_fn = InfoNCELoss(init_temperature=tau, learnable_temperature=False)
        loss = loss_fn(embeds, embeds)

        # With identical embeddings, diagonal logits = 1/τ and off-diagonals
        # are cosine sims < 1/τ, so the loss should be well below log(B)/τ.
        assert loss.item() < math.log(B) / tau

    def test_random_embeddings_near_max_entropy(self):
        """Random orthogonal-ish embeddings → loss ≈ log(B) (uniform distribution)."""
        torch.manual_seed(2)
        B, D, tau = 32, 512, 1.0  # τ=1 so temperature doesn't distort
        image_embeds = _rand_embeds(B, D)
        text_embeds = _rand_embeds(B, D)

        loss_fn = InfoNCELoss(init_temperature=tau, learnable_temperature=False)
        loss = loss_fn(image_embeds, text_embeds)

        assert abs(loss.item() - math.log(B)) < 0.3


class TestInfoNCESoft:
    def test_matches_reference_multi_positive(self):
        torch.manual_seed(3)
        B, D, tau = 8, 64, 0.07
        image_embeds = _rand_embeds(B, D)
        text_embeds = _rand_embeds(B, D)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])  # 2 positives per class

        loss_fn = InfoNCELoss(init_temperature=tau, learnable_temperature=False)
        got = loss_fn(image_embeds, text_embeds, labels)
        expected = _reference_soft(image_embeds, text_embeds, tau, labels)

        assert torch.allclose(got, expected, atol=1e-5), f"{got} != {expected}"

    def test_all_unique_labels_matches_hard(self):
        """Soft loss with all-unique labels must equal hard loss (1 positive per row)."""
        torch.manual_seed(4)
        B, D, tau = 8, 64, 0.07
        image_embeds = _rand_embeds(B, D)
        text_embeds = _rand_embeds(B, D)
        labels = torch.arange(B)  # each sample has a unique label

        loss_fn = InfoNCELoss(init_temperature=tau, learnable_temperature=False)
        hard = loss_fn(image_embeds, text_embeds)
        soft = loss_fn(image_embeds, text_embeds, labels)

        assert torch.allclose(hard, soft, atol=1e-5), f"hard={hard} soft={soft}"

    def test_soft_lower_when_false_negative_has_higher_similarity(self):
        """Soft loss < hard loss when a same-class off-diagonal pair has higher
        similarity than the diagonal pair.

        Similarity matrix (before /τ):
            txt_0  txt_1
        img_0 [ 0.0   1.0 ]   ← hard loss must rank sim=0 above sim=1 (wrong!)
        img_1 [ 0.6   0.8 ]   ← diagonal is highest, but same-class off-diag is close

        Hard InfoNCE: diagonal (img_i, txt_i) is the only positive.
          Row 0 loss is huge — forced to maximise sim=0 over sim=1.
        Soft InfoNCE: (img_0, txt_1) is also a valid positive (same class).
          Loss is lower because the high-sim false negative is now rewarded.

        Note on the symmetry trap: if both rows have identical logits the per-row
        savings and penalties cancel exactly (mathematical identity). Asymmetric
        rows (different angles for img_0 and img_1) are needed to break this.
        """
        tau = 0.07
        img = torch.tensor([[1.0, 0.0], [0.8, 0.6]])  # unit norm; different angles
        txt = torch.tensor([[0.0, 1.0], [1.0, 0.0]])  # unit norm
        labels = torch.tensor([0, 0])  # both same class

        loss_fn = InfoNCELoss(init_temperature=tau, learnable_temperature=False)
        hard = loss_fn(img, txt)
        soft = loss_fn(img, txt, labels)

        assert soft.item() < hard.item(), f"expected soft < hard, got {soft:.4f} >= {hard:.4f}"
