# -*- coding: utf-8 -*-
"""Multi-backbone PatchCore feature extractor (WRN50-2, ResNet-18, ConvNeXt-Tiny, Swin-Tiny) and exact L2 NN scoring."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import models

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


class MultiBackboneExtractor:
    """Extract 28x28 locally pooled intermediate patch embeddings from WRN50-2, ResNet-18, ConvNeXt-Tiny, or Swin-Tiny."""

    def __init__(self, backbone_name: str, device: str = "cpu"):
        self.name = backbone_name
        self.device = torch.device(device)
        self._nhwc_stages = False
        if backbone_name == "wrn50_2":
            net = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
            self.stage2 = net.layer2
            self.stage3 = net.layer3
            self.out_dim = 1024
        elif backbone_name == "resnet18":
            net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
            self.stage2 = net.layer2
            self.stage3 = net.layer3
            self.out_dim = 384
        elif backbone_name == "convnext_tiny":
            net = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            self.stem = nn.Sequential(net.features[0], net.features[1])
            self.stage2 = nn.Sequential(net.features[2], net.features[3])
            self.stage3 = nn.Sequential(net.features[4], net.features[5])
            self.out_dim = 576
        elif backbone_name == "swin_tiny":
            net = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)
            self.stem = nn.Sequential(net.features[0], net.features[1])
            self.stage2 = nn.Sequential(net.features[2], net.features[3])
            self.stage3 = nn.Sequential(net.features[4], net.features[5])
            self.out_dim = 576
            self._nhwc_stages = True
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.model = nn.ModuleList([self.stem, self.stage2, self.stage3]).eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def extract(self, imgs_rgb_u8: list[np.ndarray], batch: int = 16) -> torch.Tensor:
        """Return [N, 784, D] float32 patch embeddings for 224x224 RGB uint8 images."""
        mean = IMAGENET_MEAN.to(self.device)
        std = IMAGENET_STD.to(self.device)
        out = []
        for i in range(0, len(imgs_rgb_u8), batch):
            arr = np.stack(imgs_rgb_u8[i : i + batch], axis=0).astype(np.float32) / 255.0
            x = (torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.device) - mean) / std
            h1 = self.stem(x)
            f2 = self.stage2(h1)
            f3 = self.stage3(f2)
            if self._nhwc_stages:
                f2 = f2.permute(0, 3, 1, 2).contiguous()
                f3 = f3.permute(0, 3, 1, 2).contiguous()
            f2p = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1)
            f3p = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1)
            f3u = F.interpolate(f3p, size=f2p.shape[-2:], mode="bilinear", align_corners=False)
            cat = torch.cat([f2p, f3u], dim=1)
            b, c, h, w = cat.shape
            if c != self.out_dim:
                tok = cat.permute(0, 2, 3, 1).reshape(b * h * w, 1, c)
                emb = F.adaptive_avg_pool1d(tok, self.out_dim).reshape(b, h * w, self.out_dim)
            else:
                emb = cat.permute(0, 2, 3, 1).reshape(b, h * w, c)
            out.append(emb.cpu())
        return torch.cat(out, dim=0)


def subsample_bank(bank: torch.Tensor, frac: float = 0.25, seed: int = 11) -> torch.Tensor:
    if frac >= 0.999:
        return bank
    rng = np.random.default_rng(seed)
    m = max(1000, int(round(bank.shape[0] * frac)))
    idx = np.sort(rng.choice(bank.shape[0], size=m, replace=False))
    return bank[idx].contiguous()


@torch.inference_mode()
def exact_nn_l2(queries: torch.Tensor, bank: torch.Tensor) -> np.ndarray:
    """Compute exact 1-NN Euclidean patch distances [N, P] against memory bank [M, D]."""
    b2 = (bank * bank).sum(dim=1)
    out = np.empty((queries.shape[0], queries.shape[1]), dtype=np.float32)
    for i in range(queries.shape[0]):
        q = queries[i]
        q2 = (q * q).sum(dim=1, keepdim=True)
        d2 = (q2 + b2.unsqueeze(0) - 2.0 * (q @ bank.T)).clamp_min_(0.0)
        out[i] = torch.sqrt(d2.min(dim=1).values).numpy()
    return out


def upsample_smooth_maps(patch_dists: np.ndarray, grid: int = 28, out_size: int = 224, sigma: float = 4.0) -> np.ndarray:
    n = patch_dists.shape[0]
    maps = np.empty((n, out_size, out_size), dtype=np.float32)
    for i in range(n):
        up = np.asarray(
            Image.fromarray(patch_dists[i].reshape(grid, grid), mode="F").resize((out_size, out_size), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        maps[i] = gaussian_filter(up, sigma=sigma)
    return maps
