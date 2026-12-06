# -*- coding: utf-8 -*-
"""Turnkey Google Colab T4/L4 GPU Script for VisA PCB Matched-Domain Memory Bank (2x2 or 3x3).

Extends the PCB matched-domain evaluation to full native multi-tile VisA pcb2:
  - Evaluates Clean and Bicubic-x4 matched memory banks on VisA pcb2 (721 normal-fit parents,
    native 224x224 tiled patches, 262,144 x 1024 float32 subsampled bank, WRN50 layer2+3).
  - Optionally includes pre-generated SwinIR-x4 board images when `--swinir-dir` is supplied
    (mirroring the `Data/Images/{Normal,Anomaly}` filenames or a flat folder of matching stems).
  - Evaluates all 380 calibration+test boards (180 cal normal, 100 test normal, 100 test anomaly)
    using batched GPU exact L2 (torch.cdist / matmul on CUDA -> ~15-25 min on T4).
  - Computes BOTH raw_score (tile max) AND frozen map_p999 (top-0.1% spatial quantile)
    for strict calibration-only threshold and 3-way triage analysis.

Usage in Google Colab (T4 / L4 / A100 runtime):
  1. Upload VisA pcb2 dataset (and optionally pre-generated SwinIR-x4 images) or mount Google Drive.
  2. Run Clean + Bicubic-x4 2x2:
       !python VisA_PCB_MatchedBank_Colab.py --visa-pcb2 /content/VisA/pcb2 --out /content/out
  3. Run Clean + Bicubic-x4 + SwinIR-x4 3x3:
       !python VisA_PCB_MatchedBank_Colab.py --visa-pcb2 /content/VisA/pcb2 --swinir-dir /content/swinir_pcb2 --out /content/out
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2


class WRN50PatchExtractor(torch.nn.Module):
    """Exact PatchCore WideResNet50 layer2+layer3 1024-d 3x3 neighborhood extractor."""

    def __init__(self, device: str):
        super().__init__()
        backbone = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).to(device).eval()
        self.stem = torch.nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3, 224, 224] in [0, 1]
        x = (x - self.mean) / self.std
        x = self.layer1(self.stem(x))
        f2 = self.layer2(x)  # [B, 512, 28, 28]
        f3 = self.layer3(f2)  # [B, 1024, 14, 14]
        f2p = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1)
        f3p = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1)
        f3u = F.interpolate(f3p, size=f2p.shape[-2:], mode="bilinear", align_corners=False)
        # Project 1536 -> 1024 using adaptive avg pool along channel dim (PatchCore standard)
        cat = torch.cat([f2p, f3u], dim=1)  # [B, 1536, 28, 28]
        b, _, h, w = cat.shape
        tok = cat.permute(0, 2, 3, 1).reshape(b * h * w, 1, 1536)
        emb = F.adaptive_avg_pool1d(tok, 1024).reshape(b, h * w, 1024)
        return emb  # [B, 784, 1024]


def tile_coords(h: int, w: int, tile: int = 224, stride: int = 168) -> list[tuple[int, int]]:
    ys = list(range(0, max(h - tile, 0), stride)) + [max(h - tile, 0)]
    xs = list(range(0, max(w - tile, 0), stride)) + [max(w - tile, 0)]
    ys = sorted(set(ys))
    xs = sorted(set(xs))
    return [(y, x) for y in ys for x in xs]


@torch.inference_mode()
def exact_l2_min_gpu(queries: torch.Tensor, bank: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
    """Exact squared-L2 k=1 NN distance on CUDA in chunks (avoids OOM on 262k x 1024 bank)."""
    q2 = (queries * queries).sum(dim=1, keepdim=True)
    best = torch.full((queries.shape[0],), float("inf"), device=queries.device, dtype=torch.float32)
    for s in range(0, bank.shape[0], chunk):
        b = bank[s : s + chunk]
        b2 = (b * b).sum(dim=1)
        d2 = (q2 + b2.unsqueeze(0) - 2.0 * (queries @ b.T)).clamp_min_(0.0)
        best = torch.minimum(best, d2.min(dim=1).values)
    return torch.sqrt(best)


def degrade_bicubic_x4(img: Image.Image) -> Image.Image:
    w, h = img.size
    lr = img.resize((max(1, w // 4), max(1, h // 4)), Image.Resampling.BICUBIC)
    return lr.resize((w, h), Image.Resampling.BICUBIC)


def resolve_swinir_path(orig_path: Path, visa_root: Path, swinir_dir: Path) -> Path:
    """Locate pre-generated SwinIR-x4 image matching `orig_path` under `swinir_dir`."""
    rel = orig_path.relative_to(visa_root)
    for cand in (
        swinir_dir / rel,
        swinir_dir / rel.with_suffix(".png"),
        swinir_dir / orig_path.name,
        swinir_dir / f"{orig_path.stem}.png",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"SwinIR-x4 image for {orig_path.name} not found under {swinir_dir}")


def main():
    ap = argparse.ArgumentParser(description="Colab T4/L4 GPU VisA PCB Matched-Bank Runner")
    ap.add_argument("--visa-pcb2", type=Path, required=True, help="Path to VisA/pcb2 folder")
    ap.add_argument("--swinir-dir", type=Path, default=None, help="Optional folder of pre-generated SwinIR-x4 board images")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bank-size", type=int, default=262144)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    domains = ["clean", "bicubic_x4"]
    if args.swinir_dir is not None:
        domains.append("swinir_x4")
    print(f"Device: {args.device} | VisA pcb2: {args.visa_pcb2} | Domains: {domains}")
    norm_dir = args.visa_pcb2 / "Data" / "Images" / "Normal"
    anom_dir = args.visa_pcb2 / "Data" / "Images" / "Anomaly"
    normals = sorted(norm_dir.glob("*.JPG"))
    anoms = sorted(anom_dir.glob("*.JPG"))
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(normals))
    fit_imgs = [normals[i] for i in sorted(perm[:721])]
    cal_imgs = [normals[i] for i in sorted(perm[721:901])]
    tst_norm = [normals[i] for i in sorted(perm[901:1001])]
    tst_anom = anoms[:100]
    print(f"Split: fit={len(fit_imgs)}, cal={len(cal_imgs)}, test_norm={len(tst_norm)}, test_anom={len(tst_anom)}")

    extractor = WRN50PatchExtractor(args.device)

    def extract_board_tiles(path: Path, variant: str) -> tuple[torch.Tensor, tuple[int, int], list[tuple[int, int]]]:
        if variant == "swinir_x4":
            assert args.swinir_dir is not None
            im = Image.open(resolve_swinir_path(path, args.visa_pcb2, args.swinir_dir)).convert("RGB")
        else:
            im = Image.open(path).convert("RGB")
            if variant == "bicubic_x4":
                im = degrade_bicubic_x4(im)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        h, w = arr.shape[:2]
        coords = tile_coords(h, w, 224, 168)
        crops = np.stack([arr[y : y + 224, x : x + 224] for y, x in coords], axis=0)
        ten = torch.from_numpy(crops).permute(0, 3, 1, 2).to(args.device)
        return ten, (h, w), coords

    for bank_dom in domains:
        t0 = time.perf_counter()
        # Reservoir / uniform subsample to args.bank_size vectors across fit_imgs
        per_board = max(1, args.bank_size // len(fit_imgs))
        bank_chunks = []
        for idx, p in enumerate(fit_imgs):
            tiles, _, _ = extract_board_tiles(p, bank_dom)
            feats = extractor(tiles).reshape(-1, 1024)
            sel = torch.randperm(feats.shape[0], device=args.device)[:per_board]
            bank_chunks.append(feats[sel].cpu())
            if (idx + 1) % 100 == 0:
                print(f"  [bank={bank_dom}] fit {idx+1}/{len(fit_imgs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        bank = torch.cat(bank_chunks, dim=0).to(args.device)
        print(f"Built bank={bank_dom} shape={tuple(bank.shape)} in {time.perf_counter()-t0:.1f}s", flush=True)

        for q_dom in domains:
            rows = []
            for split_name, plist, lbl in [("calibration", cal_imgs, 0), ("test", tst_norm, 0), ("test", tst_anom, 1)]:
                for p in plist:
                    tiles, (h, w), coords = extract_board_tiles(p, q_dom)
                    feats = extractor(tiles)  # [T, 784, 1024]
                    dists = exact_l2_min_gpu(feats.reshape(-1, 1024), bank).reshape(len(coords), 28, 28).cpu().numpy()
                    raw_score = float(dists.max())
                    # Overlap-mean board anomaly map
                    acc = np.zeros((h, w), np.float32)
                    cnt = np.zeros((h, w), np.float32)
                    for ti, (y, x) in enumerate(coords):
                        up = np.asarray(Image.fromarray(dists[ti], mode="F").resize((224, 224), Image.Resampling.BILINEAR), np.float32)
                        up = gaussian_filter(up, sigma=4.0)
                        acc[y : y + 224, x : x + 224] += up
                        cnt[y : y + 224, x : x + 224] += 1.0
                    bmap = acc / np.maximum(cnt, 1.0)
                    rows.append({
                        "sample": p.name, "split": split_name, "label": lbl,
                        "bank_domain": bank_dom, "query_domain": q_dom,
                        "raw_score": raw_score,
                        "map_max": float(bmap.max()),
                        "map_p999": float(np.quantile(bmap, 0.999)),
                        "map_mean": float(bmap.mean()),
                    })
            out_csv = args.out / f"visa_pcb2_bank-{bank_dom}_query-{q_dom}.csv"
            with out_csv.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"  Saved {out_csv}", flush=True)


if __name__ == "__main__":
    main()
