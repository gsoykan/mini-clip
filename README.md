<div align="center">

# miniCLIP

A **dual-encoder contrastive** vision-language model trained from scratch on CIFAR-10.

<a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
<a href="https://pytorchlightning.ai/"><img alt="Lightning" src="https://img.shields.io/badge/-Lightning-792ee5?logo=pytorchlightning&logoColor=white"></a>
<a href="https://hydra.cc/"><img alt="Config: Hydra" src="https://img.shields.io/badge/Config-Hydra-89b8cd"></a>
<a href="https://docs.astral.sh/uv/"><img alt="uv" src="https://img.shields.io/badge/uv-package%20manager-blueviolet"></a>

</div>

<br>

## What This Is

The smallest code path that still implements the real CLIP recipe:

> *two encoders, a shared embedding space, InfoNCE.*

```
image    → ResNet-18  → ProjectionHead → img_e [B, 256]
                                              ↘
                                  logits = img_e @ txt_e.T / τ
                                              ↗
caption  → Transformer → ProjectionHead → txt_e [B, 256]
```

Both encoders trained **from scratch** on CIFAR-10. No pretrained weights, no 400M web pairs — just 50k images, a tiny vocab, and ~2 min on a MacBook (MPS) for the demo run.

Companion project to the [inzva Applied AI Study Group 10 presentation](https://drive.google.com/file/d/1_19yDdZogyrrHMA_cb9ZiFtd8d_KmYsP/view?usp=sharing), Block 3.

<br>

## Architecture

| Component | Module | Notes |
|---|---|---|
| Image encoder | `ResNetImageEncoder` (ResNet-18 backbone) | Trained from scratch by default — flip `pretrained: true` to see the scale effect |
| Text encoder | `SimpleTransformerTextEncoder` | 2 layers, width 128, 4 heads, pre-LN |
| Tokenizer | `SimpleTokenizer` | **13-token vocab** — only the words in `"a photo of a {CIFAR class}"` |
| Projection heads | `Linear → ReLU → Linear → L2-norm` | Outputs 256-d embeddings into the shared space |
| Loss | `InfoNCELoss` | Symmetric, learnable temperature τ ∈ [0.01, 100], **multi-positive soft labels** |

### The false-negative fix

Standard InfoNCE assumes each anchor has exactly one positive (the diagonal of the similarity matrix). On CIFAR-10 with 10 classes and batch 256, every batch contains **multiple images of the same class** — and standard InfoNCE pushes them apart as negatives. The loss stalls.

`InfoNCELoss` solves this by accepting an optional `labels` tensor: any two batch elements sharing a label become mutual positives, and the credit is split equally across them.

```python
# standard InfoNCE: only diagonal is positive
loss = cross_entropy(logits, torch.arange(B))

# multi-positive: all same-class pairs share the row's positive mass
same_class = labels[:, None] == labels[None, :]
targets = same_class.float() / same_class.sum(dim=1, keepdim=True)
loss = -(targets * log_softmax(logits)).sum(-1).mean()
```

OpenAI CLIP doesn't need this — at batch 32,768 over 400M random pairs, two identical concepts in one batch is statistically vanishing. At CIFAR scale it's guaranteed every batch. See [`tests/test_info_nce_loss.py`](tests/test_info_nce_loss.py) for the reference implementations and equivalence checks.

<br>

## Quick Start

### Install

```bash
# Install uv if you don't have it: https://docs.astral.sh/uv/getting-started/installation/
uv sync --all-extras
```

### Train

```bash
# Default demo run: 10k samples, 10 epochs, MPS (~2 min on M-series)
uv run python src/train.py experiment=clip_cifar10

# Common overrides
uv run python src/train.py experiment=clip_cifar10 data.max_train_samples=null  # full 45k train
uv run python src/train.py experiment=clip_cifar10 trainer.max_epochs=30
uv run python src/train.py experiment=clip_cifar10 trainer=gpu                   # CUDA
uv run python src/train.py experiment=clip_cifar10 model.image_encoder.pretrained=true  # ImageNet init
```

Logs land in `logs/train/runs/<timestamp>/` with checkpoints under `checkpoints/`.

The `EmbeddingVizCallback` (enabled by default in the experiment config) periodically projects a fixed probe of validation embeddings via t-SNE and assembles a GIF — you can literally watch the embedding space form.

### Inference

| Notebook | Purpose |
|---|---|
| `notebooks/clip_inference.ipynb` | Load a trained miniCLIP checkpoint, run zero-shot classification, text-to-image retrieval, image-to-image retrieval, and t-SNE on the CIFAR-10 test gallery |
| `notebooks/hf_clip_inference.ipynb` | Same exact tasks with `openai/clip-vit-base-patch32` for side-by-side comparison |

Both notebooks share the same pipeline (encode gallery once, compute similarities, plot). Different model, identical evaluation — the quality gap is the lesson: **what 400M web pairs and 12 days on 256 V100s actually buys you over a from-scratch run on CIFAR-10**.

<br>

## Project Structure

```
mini-clip/
├── configs/                              <- Hydra configs
│   ├── data/cifar_clip.yaml
│   ├── model/clip.yaml
│   ├── experiment/clip_cifar10.yaml
│   ├── callbacks/embedding_viz.yaml
│   └── trainer/mps.yaml                  <- Apple Silicon (default for this project)
│
├── src/
│   ├── data/
│   │   ├── cifar_clip_datamodule.py      <- LightningDataModule
│   │   └── components/cifar_clip_dataset.py
│   ├── models/
│   │   ├── clip_module.py                <- LightningModule: encoders → loss → metrics
│   │   └── components/
│   │       ├── image_encoder/            <- ResNetImageEncoder + abstract base
│   │       ├── text_encoder/             <- SimpleTransformerTextEncoder + SimpleTokenizer
│   │       ├── projection_head.py        <- shared MLP projection + L2-norm
│   │       └── info_nce_loss.py          <- symmetric InfoNCE with soft multi-positive labels
│   ├── callbacks/
│   │   └── embedding_viz_callback.py     <- t-SNE GIF of the shared space, frame per N steps
│   └── train.py
│
├── notebooks/                            <- inference demos
├── tests/test_info_nce_loss.py           <- equivalence + boundary checks for InfoNCE
└── pyproject.toml                        <- uv + ruff + pytest config
```

<br>

## Design Choices Worth Knowing

| Choice | Why |
|---|---|
| Two encoders trained **from scratch** | The whole point is to see CLIP working end-to-end at minimal scale. Pretrained encoders hide the contribution of each piece. Toggle `model.image_encoder.pretrained=true` to see how much an ImageNet-initialised backbone changes things. |
| Tiny 13-token vocab | Locked to exactly the words in `"a photo of a {CIFAR class}"`. The text encoder cannot generalise to unseen language — and doesn't need to. Compare with OpenAI CLIP's 49,152-token BPE vocab. |
| Learnable temperature τ (init 0.07) | Same as the CLIP paper. Clamped to [0.01, 100] inside the loss to keep gradients sane. |
| Batch size 256 | Big enough for InfoNCE to have meaningful negatives, small enough to fit in MPS without thrash. |
| MPS first, CUDA optional | Most students run this on a laptop. `trainer=gpu` flips to CUDA. |
| `precision: 32-true` | 16-mixed is unreliable on MPS — silent NaNs are not fun. |

<br>

## Related

- [Learning Transferable Visual Models From Natural Language Supervision — Radford et al., 2021](https://arxiv.org/abs/2103.00020) — the original CLIP paper
- [Representation Learning with Contrastive Predictive Coding — Oord et al., 2018](https://arxiv.org/abs/1807.03748) — InfoNCE
- [Supervised Contrastive Learning — Khosla et al., 2020](https://arxiv.org/abs/2004.11362) — same multi-positive idea, classification setting
- [Demystifying CLIP Data — Xu et al., 2024 (MetaCLIP)](https://arxiv.org/abs/2309.16671) — what changes when you curate web data instead of just scraping more of it

<br>

## Acknowledgements

Built on [`ai-lightning-hydra-template`](https://github.com/gsoykan/ai-lightning-hydra-template), itself adapted from [`ashleve/lightning-hydra-template`](https://github.com/ashleve/lightning-hydra-template).

<br>

## License

MIT — see [LICENSE](LICENSE).
