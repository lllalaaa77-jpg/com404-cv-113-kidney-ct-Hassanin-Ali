"""Model definitions for Baseline and Pretrained CNN Fine-Tuning."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class BaselineLinearClassifier(nn.Module):
    """Regularized multinomial logistic regression on handcrafted CV features."""

    def __init__(self, in_features: int, num_classes: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


SUPPORTED_BACKBONES = ("resnet18", "mobilenet_v3_small", "efficientnet_b0")


def build_cnn_model(
    backbone: str = "resnet18",
    num_classes: int = 4,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> tuple[nn.Module, list[nn.Parameter], list[nn.Parameter]]:
    """Build a pretrained CNN backbone with a custom classification head.

    Returns:
        (model, backbone_params, head_params) so training can apply differential
        learning rates and optionally freeze the backbone during warmup.
    """
    backbone = backbone.lower()
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported backbone '{backbone}'. Choose from {SUPPORTED_BACKBONES}."
        )

    if backbone == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        head_module = model.fc

    elif backbone == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        head_module = model.classifier[-1]

    else:  # efficientnet_b0
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        head_module = model.classifier[-1]

    head_param_ids = {id(p) for p in head_module.parameters()}
    head_params = list(head_module.parameters())
    backbone_params = [p for p in model.parameters() if id(p) not in head_param_ids]
    return model, backbone_params, head_params


def set_requires_grad(params: list[nn.Parameter], flag: bool) -> None:
    """Enable or disable gradient computation for a list of parameters."""
    for p in params:
        p.requires_grad = flag
