import torch
import torch.nn as nn
import torchvision.models as models

from src.models.components.image_encoder.base import ImageEncoderBase
from src.models.components.projection_head import ProjectionHead


class ResNetImageEncoder(ImageEncoderBase):
    """ResNet-18 backbone with a projection head mapping into the shared embedding space.

    Drop-in replacement: any subclass of ImageEncoderBase that accepts [B, C, H, W]
    and returns [B, embed_dim] L2-normalized embeddings works with CLIPModule.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        pretrained: bool = False,
        freeze_backbone: bool = False,
        projection_hidden_dim: int | None = 512,
    ) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        in_features = backbone.fc.in_features  # 512 for ResNet-18
        backbone.fc = nn.Identity()
        self.backbone = backbone

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.projection = ProjectionHead(in_features, embed_dim, projection_hidden_dim)
        self._embed_dim = embed_dim

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.backbone(images)  # [B, 512]
        return self.projection(features)  # [B, embed_dim], L2-normalized


if __name__ == "__main__":
    import rootutils

    rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
    enc = ResNetImageEncoder(embed_dim=256, pretrained=False)
    x = torch.randn(4, 3, 32, 32)
    out = enc(x)
    print(f"out: {out.shape}, norm: {out.norm(dim=-1)}")
