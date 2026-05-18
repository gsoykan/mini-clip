from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from lightning import Callback


class EmbeddingVizCallback(Callback):
    """Two-panel visualisation of embedding quality during training.

    Left panel — t-SNE of image embeddings only (N probe images, coloured by
    class).  Shows whether the image encoder is learning to separate classes.

    Right panel — cosine similarity heatmap between per-class image centroids
    and the C class-text anchors.  Rows = image classes, columns = text anchors.
    The ideal end-state is a bright diagonal and dark off-diagonal, showing that
    each image cluster is closest to its matching text prompt.

    Keeping the two questions separate avoids the artefacts that arise from
    mixing two modalities in one t-SNE: image-image cosine similarities are
    typically much higher than cross-modal ones early in training, so a joint
    t-SNE pushes text anchors to a separate region regardless of actual alignment.

    Args:
        probe_size:     Number of validation images (balanced across classes).
        every_n_steps:  Capture a frame every N global training steps.
                        None = epoch boundaries only.
        tsne_max_iter:  t-SNE iteration budget per frame.
        fps:            GIF playback speed (frames-per-second).
        output_subdir:  Sub-directory inside the Lightning log dir.
    """

    def __init__(
        self,
        probe_size: int = 200,
        every_n_steps: int | None = 10,
        tsne_max_iter: int = 500,
        fps: int = 4,
        output_subdir: str = "embedding_viz",
    ) -> None:
        super().__init__()
        self.probe_size = probe_size
        self.every_n_steps = every_n_steps
        self.tsne_max_iter = tsne_max_iter
        self.fps = fps
        self.output_subdir = output_subdir

        self._probe_images: torch.Tensor | None = None
        self._probe_labels: torch.Tensor | None = None
        self._class_prompts: list[str] | None = None
        self._class_names: list[str] | None = None
        self._frame_paths: list[Path] = []
        self._out_dir: Path | None = None

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def setup(self, trainer, pl_module, stage: str) -> None:
        if stage != "fit":
            return
        log_dir = Path(trainer.log_dir or trainer.default_root_dir)
        self._out_dir = log_dir / self.output_subdir
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._collect_probe(trainer)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if self.every_n_steps is None:
            return
        step = trainer.global_step
        if step > 0 and step % self.every_n_steps == 0:
            self._capture_frame(pl_module, step, trainer.current_epoch)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        self._capture_frame(pl_module, trainer.global_step, trainer.current_epoch)

    def on_train_end(self, trainer, pl_module) -> None:
        if len(self._frame_paths) >= 2:
            self._save_gif()

    # ── Probe collection ───────────────────────────────────────────────────────

    def _collect_probe(self, trainer) -> None:
        dm = trainer.datamodule
        self._class_prompts = dm.zero_shot_prompts  # ["a photo of a airplane", …]
        self._class_names = dm.class_names

        all_images, all_labels = [], []
        for imgs, _txts, lbls in dm.val_dataloader():
            all_images.append(imgs)
            all_labels.append(lbls)
            if sum(len(x) for x in all_images) >= self.probe_size:
                break

        images = torch.cat(all_images)
        labels = torch.cat(all_labels)

        n = min(self.probe_size, len(images))
        per_class = max(1, n // len(labels.unique()))
        idx = torch.cat(
            [(labels == c).nonzero(as_tuple=True)[0][:per_class] for c in labels.unique()]
        )[:n]

        self._probe_images = images[idx]
        self._probe_labels = labels[idx]

    # ── Embedding computation ──────────────────────────────────────────────────

    @torch.no_grad()
    def _get_embeddings(self, pl_module) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns img_emb [N, D] and txt_emb [C, D], model kept in eval mode."""
        was_training = pl_module.training
        pl_module.eval()
        try:
            device = pl_module.device
            img_emb = pl_module.image_encoder(self._probe_images.to(device)).cpu()
            txt_emb = pl_module.text_encoder(self._class_prompts).cpu()
        finally:
            pl_module.train(was_training)
        return img_emb, txt_emb

    # ── Frame rendering ────────────────────────────────────────────────────────

    def _capture_frame(self, pl_module, global_step: int, epoch: int) -> None:
        from sklearn.manifold import TSNE

        img_emb, txt_emb = self._get_embeddings(pl_module)
        img_labels = self._probe_labels.numpy()
        n_cls = len(self._class_names)

        # ── Left panel: t-SNE on image embeddings only ────────────────────────
        # No mixing with text — avoids the modality-separation artefact where
        # cross-modal similarities are lower than within-modal ones early in
        # training, causing text and image to end up in opposite corners.
        perplexity = min(30, len(img_emb) // 3 - 1)
        img_xy = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=42,
            init="pca",
            max_iter=self.tsne_max_iter,
        ).fit_transform(img_emb.numpy())  # [N, 2]

        # ── Right panel: cosine similarity heatmap ────────────────────────────
        # Per-class image centroid in embedding space (L2-normalised).
        img_centroids = torch.stack(
            [
                F.normalize(img_emb[self._probe_labels == c].mean(dim=0), dim=0)
                for c in range(n_cls)
            ]
        )  # [C, D]
        # sim[i, j] = cosine similarity between image centroid i and text anchor j
        sim = (img_centroids @ txt_emb.T).numpy()  # [C, C]

        # ── Figure ────────────────────────────────────────────────────────────
        cmap_cls = plt.get_cmap("tab10")
        fig, (ax_tsne, ax_heat) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(
            f"Embedding space — epoch {epoch}  |  step {global_step}",
            fontsize=11,
        )

        # t-SNE panel
        for cls_id, name in enumerate(self._class_names):
            mask = img_labels == cls_id
            if mask.any():
                ax_tsne.scatter(
                    img_xy[mask, 0],
                    img_xy[mask, 1],
                    s=22,
                    alpha=0.70,
                    color=cmap_cls(cls_id),
                    label=name,
                )
        ax_tsne.set_title("Image embeddings (t-SNE)", fontsize=10)
        ax_tsne.legend(markerscale=1.6, fontsize=7, loc="best", framealpha=0.6)
        ax_tsne.axis("off")

        # Similarity heatmap panel
        im = ax_heat.imshow(sim, vmin=-1, vmax=1, cmap="RdYlGn", aspect="equal")
        ax_heat.set_xticks(range(n_cls))
        ax_heat.set_yticks(range(n_cls))
        ax_heat.set_xticklabels(self._class_names, rotation=45, ha="right", fontsize=7)
        ax_heat.set_yticklabels(self._class_names, fontsize=7)
        ax_heat.set_xlabel("Text anchor", fontsize=8)
        ax_heat.set_ylabel("Image centroid", fontsize=8)
        ax_heat.set_title(
            "Cosine sim: image centroids ↔ text anchors\n(bright diagonal = aligned modalities)",
            fontsize=9,
        )
        # Annotate each cell with the similarity value
        for i in range(n_cls):
            for j in range(n_cls):
                ax_heat.text(
                    j,
                    i,
                    f"{sim[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="black" if abs(sim[i, j]) < 0.6 else "white",
                )
        fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)

        plt.tight_layout()
        frame_path = self._out_dir / f"frame_s{global_step:06d}_e{epoch:03d}.png"
        fig.savefig(frame_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        self._frame_paths.append(frame_path)

    # ── GIF creation ──────────────────────────────────────────────────────────

    def _save_gif(self) -> None:
        try:
            import imageio.v2 as iio
        except ImportError:
            print("imageio not found — skipping GIF. Run: uv add 'imageio[ffmpeg]'")
            return

        frames = [iio.imread(str(p)) for p in sorted(self._frame_paths)]
        gif_path = self._out_dir / "embedding_evolution.gif"
        iio.mimsave(str(gif_path), frames, fps=self.fps, loop=0)
        print(f"\nEmbedding evolution GIF → {gif_path}")
