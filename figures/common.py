"""Inference helpers shared by the figure and analysis scripts.

They mirror the model, pose features and Grad-CAM of distracted_driver.ipynb so that its saved
checkpoints load and give the same outputs. Written with Claude (AI-generated) and checked by
the authors.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

IMG_SIZE = 224
POSE_SCORE_THRESH = 0.5
MIN_SHOULDER_WIDTH = 0.05
COCO_IDX: list[int] = [0, 3, 4, 5, 6, 7, 8, 9, 10]  # nose, ears, shoulders, elbows, wrists
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class InferenceNet(nn.Module):
    """Inference-only copy of ``DriverNet`` in distracted_driver.ipynb (no driver head).

    Module names match the notebook so its saved state dict loads directly.
    """

    def __init__(self, use_pose: bool) -> None:
        """Build the ResNet-18 trunk, optional pose MLP, and the classifier.

        Args:
            use_pose: Whether the pose stream is fused into the classifier.
        """
        super().__init__()
        self.use_pose = use_pose
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        resnet = models.resnet18(weights=None)
        self.features = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
        )  # fmt: skip
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        if use_pose:
            self.pose_mlp = nn.Sequential(
                nn.Linear(19, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU()
            )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.30), nn.Linear(512 + (64 if use_pose else 0), 10)
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the last conv map [B,512,7,7] and the pooled feature [B,512]."""
        fmap = self.features((x - self.mean) / self.std)
        return fmap, self.pool(fmap)

    def classify(self, f_vis: torch.Tensor, pose_f: torch.Tensor) -> torch.Tensor:
        """Return class logits [B,10] from the (optionally pose-fused) features."""
        if self.use_pose:
            f_vis = torch.cat([f_vis, self.pose_mlp(pose_f)], dim=1)
        return self.classifier(f_vis)


def pose_features(kp: torch.Tensor, det: torch.Tensor) -> torch.Tensor:
    """Body-centered, shoulder-width-normalized pose vector [B,19] (as in the notebook)."""
    mid = 0.5 * (kp[:, 3:4] + kp[:, 4:5])
    width = (kp[:, 3] - kp[:, 4]).norm(dim=-1).clamp(min=MIN_SHOULDER_WIDTH)
    coords = ((kp - mid) / width[:, None, None]).flatten(1)
    return torch.cat([coords * det[:, None], det[:, None]], dim=1)


def grad_cam(net: InferenceNet, x: torch.Tensor, pf: torch.Tensor, target: int) -> np.ndarray:
    """Grad-CAM heat-map [224,224] in [0,1] for one image (same method as the notebook)."""
    with torch.enable_grad():
        fmap, _ = net.encode(x)
        fmap.retain_grad()
        logits = net.classify(net.pool(fmap), pf)
        net.zero_grad()
        logits[0, target].backward()
        w = fmap.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    arr = cam[0, 0].detach().cpu().numpy()
    return (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
