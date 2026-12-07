# -*- coding: utf-8 -*-
"""Unified Colab T4 GPU Verification Suite for SoftReel v5.2.1 & PCB v5.1.

Runs three self-contained GPU experiments designed to fit cleanly within a single
free Google Colab T4 (15 GB VRAM) session (~15-20 min total):

  exp1: SoftReel 270p/480p/720p/1080p CUDA real-time benchmark
        (CM-TEP-KKT FP32, SafeNet-DiffCMTEP v5 FP32 & FP16 AMP + 5 Hz compliance check)
  exp2: PCB 5th Backbone Family -- Non-hierarchical Vision Transformer (DINOv2 ViT-S/14)
        across 6 VisA categories (pcb1, pcb2, pcb3, pcb4, capsules, candle),
        evaluating Clean Ref, Clean Bank (none), Unlabeled FSA-CORAL (lam=0.1),
        Disjoint 50/50 OOS shift gate, and Matched Bank (0 SR).
  exp3: PCB VisA pcb2 Full 262k Native Multi-Tile Matched-Domain Bank (2x2: Clean x Bicubic-x4),
        721 normal fit / 180 normal cal / 100 normal test / 100 anomaly test,
        exact GPU chunked L2 + GPU Gaussian map assembly + AUROC, map_p999, frozen-q99 F1,
        empirical 3-way triage, rho_shift, and Pooled AU-PRO@0.3.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata, wilcoxon
from skimage.measure import label as cc_label
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2


# ---------------------------------------------------------------------------
# Shared Metrics (exact match to paper_pcb definitions)
# ---------------------------------------------------------------------------
def fast_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pooled_aupro(maps: np.ndarray, masks: np.ndarray, max_fpr: float = 0.30, n_steps: int = 200) -> float:
    """Exact connected-component Pooled AU-PRO@0.3 across all test images (normals + anomalies)."""
    maps = np.asarray(maps, dtype=np.float32)
    masks = (np.asarray(masks) > 0)
    bg_scores = maps[~masks]
    if bg_scores.size == 0:
        return float("nan")

    # Pre-extract connected-component pixel score arrays for every defective region
    comp_scores: list[np.ndarray] = []
    for i in range(maps.shape[0]):
        if not masks[i].any():
            continue
        lbl, n_cc = cc_label(masks[i], connectivity=2, return_num=True)
        for c in range(1, n_cc + 1):
            pts = maps[i][lbl == c]
            if pts.size > 0:
                comp_scores.append(pts)
    if not comp_scores:
        return float("nan")

    # Threshold grid spanning background [1-max_fpr, 1.0] plus high tail
    qs = np.linspace(1.0 - max_fpr, 1.0, n_steps)
    thrs = np.unique(np.quantile(bg_scores, qs))
    thrs = np.concatenate([[float(bg_scores.min()) - 1e-6], thrs, [float(maps.max()) + 1e-6]])

    bg_sorted = np.sort(bg_scores)
    n_bg = float(bg_sorted.size)
    fprs = (n_bg - np.searchsorted(bg_sorted, thrs, side="left")) / n_bg

    # Vectorized per-component overlap via sorted component scores
    pros = np.zeros_like(thrs, dtype=np.float64)
    for cs in comp_scores:
        cs_s = np.sort(cs)
        pros += (cs_s.size - np.searchsorted(cs_s, thrs, side="left")) / float(cs_s.size)
    pros /= float(len(comp_scores))

    # Sort by increasing FPR and integrate up to max_fpr
    order = np.argsort(fprs)
    fprs, pros = fprs[order], pros[order]
    keep = fprs <= max_fpr
    f_sub = fprs[keep]
    p_sub = pros[keep]
    if f_sub.size == 0 or f_sub[-1] < max_fpr:
        p_at_max = float(np.interp(max_fpr, fprs, pros))
        f_sub = np.append(f_sub, max_fpr)
        p_sub = np.append(p_sub, p_at_max)
    if f_sub[0] > 0.0:
        f_sub = np.insert(f_sub, 0, 0.0)
        p_sub = np.insert(p_sub, 0, p_sub[0])
    area = float(np.trapezoid(p_sub, f_sub)) if hasattr(np, "trapezoid") else float(np.trapz(p_sub, f_sub))
    return float(area / max_fpr)


def fit_fsa_coral_gpu(
    clean_bank: torch.Tensor,
    cal_query_feats: torch.Tensor,
    lam: float = 0.1,
    max_samples: int = 20000,
    seed: int = 11,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact shrinkage-CORAL matching pcb_tworegime/core.py (float64 eigendecomposition)."""
    B = clean_bank.detach().cpu().double()
    Q = cal_query_feats.detach().cpu().reshape(-1, clean_bank.shape[1]).double()
    rng = np.random.default_rng(seed)
    if B.shape[0] > max_samples:
        B = B[rng.choice(B.shape[0], size=max_samples, replace=False)]
    if Q.shape[0] > max_samples:
        Q = Q[rng.choice(Q.shape[0], size=max_samples, replace=False)]
    mu_b = B.mean(dim=0)
    mu_q = Q.mean(dim=0)
    Bc = B - mu_b
    Qc = Q - mu_q
    eye = torch.eye(B.shape[1], dtype=torch.float64)
    cov_b = (Bc.T @ Bc) / max(B.shape[0] - 1, 1) + lam * eye
    cov_q = (Qc.T @ Qc) / max(Q.shape[0] - 1, 1) + lam * eye
    eb, vb = torch.linalg.eigh(cov_b)
    eq, vq = torch.linalg.eigh(cov_q)
    sqrt_b = (vb * eb.clamp_min(1e-6).sqrt().unsqueeze(0)) @ vb.T
    inv_sqrt_q = (vq * eq.clamp_min(1e-6).rsqrt().unsqueeze(0)) @ vq.T
    W = (inv_sqrt_q @ sqrt_b).float()
    return mu_b.float(), mu_q.float(), W


@torch.inference_mode()
def exact_l2_nn_gpu(
    queries: torch.Tensor,
    bank: torch.Tensor,
    q_chunk: int = 8192,
    b_chunk: int = 32768,
    use_fp16_matmul: bool = False,
) -> torch.Tensor:
    """Chunked exact 1-NN L2 on CUDA or CPU (OOM-safe for 262k x 1024 banks)."""
    dev = bank.device
    n_q = queries.shape[0]
    m_b = bank.shape[0]
    out = torch.empty((n_q,), device=dev, dtype=torch.float32)

    if use_fp16_matmul and dev.type == "cuda":
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        b_f16 = bank.half()
        b2_all = (bank * bank).sum(dim=1)
        for qs in range(0, n_q, q_chunk):
            q = queries[qs : qs + q_chunk].to(dev, non_blocking=True)
            q2 = (q * q).sum(dim=1, keepdim=True)
            q_f16 = q.half()
            best = torch.full((q.shape[0],), float("inf"), device=dev, dtype=torch.float32)
            for bs in range(0, m_b, b_chunk):
                dot = torch.matmul(q_f16, b_f16[bs : bs + b_chunk].T).float()
                d2 = (q2 + b2_all[bs : bs + b_chunk].unsqueeze(0) - 2.0 * dot).clamp_min_(0.0)
                best = torch.minimum(best, d2.min(dim=1).values)
            out[qs : qs + q_chunk] = torch.sqrt(best)
    else:
        b2_all = (bank * bank).sum(dim=1)
        for qs in range(0, n_q, q_chunk):
            q = queries[qs : qs + q_chunk].to(dev, non_blocking=True)
            q2 = (q * q).sum(dim=1, keepdim=True)
            best = torch.full((q.shape[0],), float("inf"), device=dev, dtype=torch.float32)
            for bs in range(0, m_b, b_chunk):
                b = bank[bs : bs + b_chunk]
                d2 = (q2 + b2_all[bs : bs + b_chunk].unsqueeze(0) - 2.0 * (q @ b.T)).clamp_min_(0.0)
                best = torch.minimum(best, d2.min(dim=1).values)
            out[qs : qs + q_chunk] = torch.sqrt(best)
    return out


def make_gpu_gaussian_kernel(sigma: float = 4.0, radius: int = 12, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    xs = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (xs / sigma) ** 2)
    k = k / k.sum()
    return k.view(1, 1, 1, -1), k.view(1, 1, -1, 1)


@torch.inference_mode()
def gpu_gaussian_blur_2d(x: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor) -> torch.Tensor:
    """Separable reflect-padded 2D Gaussian blur matching scipy.ndimage.gaussian_filter."""
    r = kx.shape[-1] // 2
    x = F.pad(x, (r, r, r, r), mode="reflect")
    x = F.conv2d(x, kx)
    x = F.conv2d(x, ky)
    return x


def degrade_bicubic_x4_pil(img: Image.Image) -> Image.Image:
    w, h = img.size
    lr = img.resize((max(1, w // 4), max(1, h // 4)), Image.Resampling.BICUBIC)
    return lr.resize((w, h), Image.Resampling.BICUBIC)


def load_visa_image_224(path: Path, degraded: bool = False) -> np.ndarray:
    im = Image.open(path).convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
    im = im.crop((16, 16, 240, 240))
    if degraded:
        im = degrade_bicubic_x4_pil(im)
    return np.asarray(im, dtype=np.uint8)


def find_visa_root(base_dir: Path) -> Path:
    for cand in [base_dir, *sorted(base_dir.rglob("pcb2"))]:
        if cand.name == "pcb2" and (cand / "Data" / "Images" / "Normal").exists():
            return cand.parent
        if (cand / "pcb2" / "Data" / "Images" / "Normal").exists():
            return cand
    raise FileNotFoundError(f"Could not locate VisA pcb2 under {base_dir}")


# ---------------------------------------------------------------------------
# EXP 1: SoftReel 270p-1080p CUDA Real-Time Benchmark
# ---------------------------------------------------------------------------
def run_exp1_softreel_gpu(sr_repo: Path, out_dir: Path, device: str, n_warmup: int = 10, n_iters: int = 60) -> dict:
    print("\n================ EXP 1: SoftReel CUDA Real-Time Benchmark ================", flush=True)
    sys.path.insert(0, str(sr_repo))
    from softreel_cmtep.core import DifferentiableCMTEPLayer, SafeNetRefiner

    def rgb_to_y(x: torch.Tensor) -> torch.Tensor:
        return DifferentiableCMTEPLayer.lum(x)

    def red_excess(x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(DifferentiableCMTEPLayer.ered_signed(x), min=0.0)

    delta_y = 18.0 / 200.0
    delta_r = 15.0 / 320.0
    ckpt_path = sr_repo / "checkpoints" / "safenet_diffcmtep_v5_gated.pt"
    refiner = SafeNetRefiner(ch=28, residual_gate=True).to(device).eval()
    if ckpt_path.exists():
        sd = torch.load(ckpt_path, map_location=device, weights_only=False)
        refiner.load_state_dict(sd, strict=True)
        ckpt_loaded = True
    else:
        ckpt_loaded = False
    layer = DifferentiableCMTEPLayer(duv_step=0.16 / 3.0, delta_r=delta_r, cliff_ratio=4.6).to(device).eval()

    dev_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    resolutions = [
        ("270p", 270, 480),
        ("480p", 480, 854),
        ("720p", 720, 1280),
        ("1080p", 1080, 1920),
    ]
    W = 5
    rows = []

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    for label, h, w in resolutions:
        # Realistic textured + high-contrast 5 Hz flashing stream on GPU
        torch.manual_seed(2026)
        base = torch.rand((1, 3, h, w), device=device, dtype=torch.float32) * 0.45 + 0.05
        hi = torch.clamp(base + 0.50, 0.0, 1.0)
        lo = torch.clamp(base * 0.25, 0.0, 1.0)
        frames = [hi if (t // 3) % 2 == 0 else lo for t in range(n_warmup + n_iters)]

        for mode in ("cmtep_kkt_fp32", "safenet_v5_fp32", "safenet_v5_fp16_amp"):
            if mode == "safenet_v5_fp16_amp" and device != "cuda":
                continue
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            # Preallocated circular ring buffers on GPU (zero host-device transfer per frame)
            y_ring = torch.empty((W, 1, h, w), device=device, dtype=torch.float32)
            er_ring = torch.empty((W, 1, h, w), device=device, dtype=torch.float32)
            P = frames[0].clone()
            y0 = rgb_to_y(P)[0]
            er0 = red_excess(P)[0]
            y_ring.copy_(y0.unsqueeze(0).expand(W, -1, -1, -1))
            er_ring.copy_(er0.unsqueeze(0).expand(W, -1, -1, -1))
            ring_ptr = 0

            times_ms = []
            max_y_viol = 0.0
            with torch.inference_mode():
                for idx, x_in in enumerate(frames):
                    sync()
                    t0 = time.perf_counter()
                    # Ring interval [max - delta, min + delta]
                    y_hi = (y_ring.amin(dim=0, keepdim=True) + delta_y).clamp(0.0, 1.0)
                    y_lo = (y_ring.amax(dim=0, keepdim=True) - delta_y).clamp(0.0, 1.0)
                    er_hi = (er_ring.amin(dim=0, keepdim=True) + delta_r).clamp(0.0, 1.0)
                    er_lo = (er_ring.amax(dim=0, keepdim=True) - delta_r).clamp(0.0, 1.0)

                    if mode == "cmtep_kkt_fp32":
                        out = layer(x_in, P, y_lo, y_hi, er_lo, er_hi, enable_kkt=True)
                    elif mode == "safenet_v5_fp32":
                        out, _ = refiner(x_in, P, y_lo, y_hi, er_lo, er_hi, hard_safety=True)
                    else:
                        # Hybrid FP16 CNN + exact FP32 DifferentiableCMTEPLayer
                        b_kkt = refiner.safety_layer(x_in, P, y_lo, y_hi, er_lo, er_hi, enable_kkt=True)
                        inp = torch.cat([x_in, b_kkt, x_in - b_kkt, y_hi - y_lo], dim=1)
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            delta = 0.5 * torch.tanh(refiner.tail(refiner.body(refiner.head(inp))))
                        delta = delta.float()
                        act = ((x_in - b_kkt).abs().mean(dim=1, keepdim=True) / 0.015).clamp(0.0, 1.0)
                        cand = torch.clamp(b_kkt + delta * act, 0.0, 1.0)
                        out = refiner.safety_layer(cand, P, y_lo, y_hi, er_lo, er_hi, enable_kkt=True)

                    # Update GPU ring in-place
                    y_out = rgb_to_y(out)
                    er_out = red_excess(out)
                    y_ring[ring_ptr].copy_(y_out[0])
                    er_ring[ring_ptr].copy_(er_out[0])
                    ring_ptr = (ring_ptr + 1) % W
                    P = out

                    sync()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if idx >= n_warmup:
                        times_ms.append(dt_ms)
                        v = float(torch.maximum(y_lo - y_out, y_out - y_hi).clamp_min(0.0).max().item())
                        if v > max_y_viol:
                            max_y_viol = v

            peak_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1) if device == "cuda" else 0.0
            mean_ms = float(np.mean(times_ms))
            p50_ms = float(np.percentile(times_ms, 50))
            p95_ms = float(np.percentile(times_ms, 95))
            fps = 1000.0 / max(mean_ms, 1e-6)
            row = {
                "resolution": label,
                "height": h,
                "width": w,
                "mode": mode,
                "mean_ms": round(mean_ms, 3),
                "p50_ms": round(p50_ms, 3),
                "p95_ms": round(p95_ms, 3),
                "fps": round(fps, 2),
                "realtime_30fps": bool(fps >= 30.0),
                "realtime_60fps": bool(fps >= 60.0),
                "peak_vram_mb": peak_mb,
                "max_y_viol": round(max_y_viol, 7),
            }
            rows.append(row)
            print(
                f"  [{label:5s} | {mode:20s}] {mean_ms:6.2f} ms ({fps:6.1f} fps, p95={p95_ms:6.2f} ms, "
                f"VRAM={peak_mb:6.1f} MB, max_y_viol={max_y_viol:.2e})",
                flush=True,
            )

    summary = {
        "device": dev_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "checkpoint_loaded": ckpt_loaded,
        "n_warmup": n_warmup,
        "n_iters": n_iters,
        "rows": rows,
    }
    (out_dir / "softreel_gpu_latency.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# EXP 2: PCB 5th Backbone Family -- Non-Hierarchical ViT (DINOv2 ViT-S/14)
# ---------------------------------------------------------------------------
class DINOv2PatchExtractor(torch.nn.Module):
    """Non-hierarchical ViT (DINOv2 ViT-S/14): mid+deep blocks [7, 11] with 3x3 spatial avg-pool."""

    def __init__(self, device: str):
        super().__init__()
        import timm

        self.device = device
        self.model = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=True,
            dynamic_img_size=True,
            num_classes=0,
        ).to(device).eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))
        self.grid_size = 16  # 224 / 14 = 16
        self.out_dim = 768   # concat(block 7 [384], block 11 [384])

    @torch.inference_mode()
    def extract(self, imgs_rgb_u8: list[np.ndarray], batch: int = 32) -> torch.Tensor:
        outs = []
        for i in range(0, len(imgs_rgb_u8), batch):
            arr = np.stack(imgs_rgb_u8[i : i + batch], axis=0).astype(np.float32) / 255.0
            x = (torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.device) - self.mean) / self.std
            if hasattr(self.model, "forward_intermediates"):
                feats = self.model.forward_intermediates(
                    x,
                    indices=[7, 11],
                    return_prefix_tokens=False,
                    norm=True,
                    output_fmt="NCHW",
                    intermediates_only=True,
                )
            else:
                feats = self.model.get_intermediate_layers(x, n=[7, 11], reshape=True, norm=True)
            f_mid = F.avg_pool2d(feats[0], kernel_size=3, stride=1, padding=1)
            f_deep = F.avg_pool2d(feats[1], kernel_size=3, stride=1, padding=1)
            cat = torch.cat([f_mid, f_deep], dim=1)  # [B, 768, 16, 16]
            b, c, h, w = cat.shape
            outs.append(cat.permute(0, 2, 3, 1).reshape(b, h * w, c).cpu())
        return torch.cat(outs, dim=0)  # [N, 256, 768]


def load_visa_1cls_split(visa_root: Path, cat: str, seed: int = 11, n_fit: int = 180, n_cal: int = 60):
    """Load official VisA 1cls split from split_csv/1cls.csv (identical to paper_pcb)."""
    csv_path = visa_root / "split_csv" / "1cls.csv"
    tr_paths, tst_norm, tst_anom, tst_masks = [], [], [], []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["object"] != cat:
                    continue
                img_p = visa_root / row["image"]
                if row["split"] == "train" and row["label"] == "normal":
                    tr_paths.append(img_p)
                elif row["split"] == "test" and row["label"] == "normal":
                    tst_norm.append(img_p)
                elif row["split"] == "test" and row["label"] == "anomaly":
                    tst_anom.append(img_p)
                    tst_masks.append(visa_root / row["mask"])
    else:
        norms = sorted((visa_root / cat / "Data" / "Images" / "Normal").glob("*"))
        anoms = sorted((visa_root / cat / "Data" / "Images" / "Anomaly").glob("*"))
        tr_paths = norms[:-100]
        tst_norm = norms[-100:]
        tst_anom = anoms
        tst_masks = [visa_root / cat / "Data" / "Masks" / "Anomaly" / f"{p.stem}.png" for p in tst_anom]

    tr_paths = sorted(tr_paths)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tr_paths))
    fit_p = [tr_paths[i] for i in sorted(perm[: min(n_fit, len(tr_paths) - n_cal)])]
    cal_p = [tr_paths[i] for i in sorted(perm[len(fit_p) : len(fit_p) + n_cal])]

    tst_p = sorted(tst_norm) + sorted(tst_anom)
    tst_y = np.array([0] * len(tst_norm) + [1] * len(tst_anom), dtype=int)
    mask_map = {p.stem: m for p, m in zip(tst_anom, tst_masks)}
    masks_arr = []
    for p in sorted(tst_norm):
        masks_arr.append(np.zeros((224, 224), dtype=np.uint8))
    for p in sorted(tst_anom):
        m = Image.open(mask_map[p.stem]).convert("L").resize((256, 256), Image.Resampling.NEAREST).crop((16, 16, 240, 240))
        masks_arr.append((np.asarray(m) > 0).astype(np.uint8))
    return fit_p, cal_p, tst_p, tst_y, np.stack(masks_arr, axis=0)


def score_maps_from_dists(dists_np: np.ndarray, grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Raw max image scores + upsampled sigma=4 smoothed anomaly maps [N, 224, 224]."""
    n = dists_np.shape[0]
    raw = dists_np.max(axis=1).astype(np.float64)
    maps = np.empty((n, 224, 224), dtype=np.float32)
    for i in range(n):
        d2d = dists_np[i].reshape(grid, grid)
        up = np.asarray(Image.fromarray(d2d, mode="F").resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
        maps[i] = gaussian_filter(up, sigma=4.0)
    return raw, maps


def run_exp2_dinov2_vit(visa_root: Path, out_dir: Path, device: str, seed: int = 11) -> dict:
    print("\n================ EXP 2: PCB 5th Backbone (DINOv2 ViT-S/14) ================", flush=True)
    extractor = DINOv2PatchExtractor(device=device)
    cats = ["pcb1", "pcb2", "pcb3", "pcb4", "capsules", "candle"]
    rows = []
    pairs = []

    for cat in cats:
        t0 = time.perf_counter()
        fit_p, cal_p, tst_p, tst_y, tst_m = load_visa_1cls_split(visa_root, cat, seed=seed, n_fit=180, n_cal=60)
        fit_clean = extractor.extract([load_visa_image_224(p, False) for p in fit_p])
        cal_clean = extractor.extract([load_visa_image_224(p, False) for p in cal_p])
        tst_clean = extractor.extract([load_visa_image_224(p, False) for p in tst_p])

        fit_bic = extractor.extract([load_visa_image_224(p, True) for p in fit_p])
        cal_bic = extractor.extract([load_visa_image_224(p, True) for p in cal_p])
        tst_bic = extractor.extract([load_visa_image_224(p, True) for p in tst_p])

        # Deterministic 25% subsampled bank on 256 tokens/image (~11,520 vectors x 768)
        rng = np.random.default_rng(seed)
        flat_clean = fit_clean.reshape(-1, extractor.out_dim)
        flat_bic = fit_bic.reshape(-1, extractor.out_dim)
        m_bank = max(1, int(round(flat_clean.shape[0] * 0.25)))
        sel_c = rng.choice(flat_clean.shape[0], size=m_bank, replace=False)
        sel_b = rng.choice(flat_bic.shape[0], size=m_bank, replace=False)
        bank_clean = flat_clean[sel_c].to(device)
        bank_bic = flat_bic[sel_b].to(device)

        def eval_cell(cal_f: torch.Tensor, tst_f: torch.Tensor, bank_t: torch.Tensor) -> tuple[float, float, float]:
            d_cal = exact_l2_nn_gpu(cal_f.reshape(-1, extractor.out_dim), bank_t).reshape(cal_f.shape[0], -1).cpu().numpy()
            d_tst = exact_l2_nn_gpu(tst_f.reshape(-1, extractor.out_dim), bank_t).reshape(tst_f.shape[0], -1).cpu().numpy()
            cal_raw = d_cal.max(axis=1)
            tst_raw, tst_maps = score_maps_from_dists(d_tst, extractor.grid_size)
            auroc = fast_auroc(tst_y, tst_raw)
            aupro = pooled_aupro(tst_maps, tst_m, max_fpr=0.30)
            return float(np.median(cal_raw)), auroc, aupro

        cal_med_ref, ref_auroc, ref_aupro = eval_cell(cal_clean, tst_clean, bank_clean)
        cal_med_none, none_auroc, none_aupro = eval_cell(cal_bic, tst_bic, bank_clean)
        rho_before = cal_med_none / max(cal_med_ref, 1e-9)

        # Full-cal FSA-CORAL (lam=0.1, zero training images)
        mu_b, mu_q, W_mat = fit_fsa_coral_gpu(bank_clean, cal_bic, lam=0.1, max_samples=20000, seed=seed)
        cal_coral = (cal_bic - mu_q) @ W_mat + mu_b
        tst_coral = (tst_bic - mu_q) @ W_mat + mu_b
        cal_med_coral, coral_auroc, coral_aupro = eval_cell(cal_coral, tst_coral, bank_clean)
        rho_after = cal_med_coral / max(cal_med_ref, 1e-9)

        # Disjoint 50/50 out-of-sample split-half gate check
        rng_split = np.random.default_rng(20261207)
        perm_c = rng_split.permutation(cal_bic.shape[0])
        mid = cal_bic.shape[0] // 2
        idx_fit, idx_gate = perm_c[:mid], perm_c[mid:]
        mu_bh, mu_qh, W_h = fit_fsa_coral_gpu(bank_clean, cal_bic[idx_fit], lam=0.1, max_samples=20000, seed=seed)
        d_ref_gate = exact_l2_nn_gpu(cal_clean[idx_gate].reshape(-1, extractor.out_dim), bank_clean).reshape(len(idx_gate), -1).cpu().numpy().max(axis=1)
        d_bef_gate = exact_l2_nn_gpu(cal_bic[idx_gate].reshape(-1, extractor.out_dim), bank_clean).reshape(len(idx_gate), -1).cpu().numpy().max(axis=1)
        d_aft_gate = exact_l2_nn_gpu(((cal_bic[idx_gate] - mu_qh) @ W_h + mu_bh).reshape(-1, extractor.out_dim), bank_clean).reshape(len(idx_gate), -1).cpu().numpy().max(axis=1)
        rho_oos_before = float(np.median(d_bef_gate) / max(np.median(d_ref_gate), 1e-9))
        rho_oos_after = float(np.median(d_aft_gate) / max(np.median(d_ref_gate), 1e-9))

        # Matched Bank (0 SR)
        cal_med_match, match_auroc, match_aupro = eval_cell(cal_bic, tst_bic, bank_bic)
        rho_match = cal_med_match / max(cal_med_ref, 1e-9)

        dt = time.perf_counter() - t0
        p_rec = {
            "category": cat,
            "n_fit": len(fit_p),
            "n_cal": len(cal_p),
            "n_test": len(tst_p),
            "bank_size": int(m_bank),
            "ref_auroc": round(ref_auroc, 4),
            "ref_aupro": round(ref_aupro, 4),
            "none_auroc": round(none_auroc, 4),
            "none_aupro": round(none_aupro, 4),
            "coral_auroc": round(coral_auroc, 4),
            "coral_aupro": round(coral_aupro, 4),
            "match_auroc": round(match_auroc, 4),
            "match_aupro": round(match_aupro, 4),
            "d_auroc": round(coral_auroc - none_auroc, 4),
            "d_aupro": round(coral_aupro - none_aupro, 4),
            "rho_before": round(rho_before, 4),
            "rho_after": round(rho_after, 4),
            "gate_accept": bool(rho_after < rho_before),
            "rho_oos_before": round(rho_oos_before, 4),
            "rho_oos_after": round(rho_oos_after, 4),
            "gate_oos_accept": bool(rho_oos_after < rho_oos_before),
            "rho_match": round(rho_match, 4),
            "elapsed_s": round(dt, 1),
        }
        pairs.append(p_rec)
        for mname, a, p_val, r_val in [
            ("clean_ref", ref_auroc, ref_aupro, 1.0),
            ("none", none_auroc, none_aupro, rho_before),
            ("fsa_coral", coral_auroc, coral_aupro, rho_after),
            ("matched_bank", match_auroc, match_aupro, rho_match),
        ]:
            rows.append({
                "category": cat,
                "backbone": "dinov2_vits14",
                "method": mname,
                "auroc": round(a, 4),
                "aupro": round(p_val, 4),
                "rho_shift": round(r_val, 4),
            })
        print(
            f"  [DINOv2 | {cat:8s}] ref={ref_auroc:.3f}/{ref_aupro:.3f} | none={none_auroc:.3f}/{none_aupro:.3f} (rho={rho_before:.2f}) | "
            f"CORAL={coral_auroc:.3f}/{coral_aupro:.3f} (rho={rho_after:.2f}, OOS={rho_oos_before:.2f}->{rho_oos_after:.2f}) | "
            f"Match={match_auroc:.3f}/{match_aupro:.3f} ({dt:.1f}s)",
            flush=True,
        )
        del bank_clean, bank_bic
        if device == "cuda":
            torch.cuda.empty_cache()

    d_aucs = np.array([p["d_auroc"] for p in pairs])
    d_pros = np.array([p["d_aupro"] for p in pairs])
    p_auc = float(wilcoxon(d_aucs).pvalue) if np.any(d_aucs != 0) else 1.0
    p_pro = float(wilcoxon(d_pros).pvalue) if np.any(d_pros != 0) else 1.0

    summary = {
        "backbone": "vit_small_patch14_dinov2.lvd142m",
        "layers": [7, 11],
        "out_dim": extractor.out_dim,
        "grid_size": extractor.grid_size,
        "bank_frac": 0.25,
        "n_categories": len(pairs),
        "auroc_wins": int(sum(p["d_auroc"] > 0 for p in pairs)),
        "aupro_wins": int(sum(p["d_aupro"] > 0 for p in pairs)),
        "gate_accepts": int(sum(p["gate_accept"] for p in pairs)),
        "gate_oos_accepts": int(sum(p["gate_oos_accept"] for p in pairs)),
        "mean_ref_auroc": round(float(np.mean([p["ref_auroc"] for p in pairs])), 4),
        "mean_ref_aupro": round(float(np.mean([p["ref_aupro"] for p in pairs])), 4),
        "mean_none_auroc": round(float(np.mean([p["none_auroc"] for p in pairs])), 4),
        "mean_coral_auroc": round(float(np.mean([p["coral_auroc"] for p in pairs])), 4),
        "mean_match_auroc": round(float(np.mean([p["match_auroc"] for p in pairs])), 4),
        "mean_d_auroc": round(float(d_aucs.mean()), 4),
        "wilcoxon_p_auroc": round(p_auc, 6),
        "mean_none_aupro": round(float(np.mean([p["none_aupro"] for p in pairs])), 4),
        "mean_coral_aupro": round(float(np.mean([p["coral_aupro"] for p in pairs])), 4),
        "mean_match_aupro": round(float(np.mean([p["match_aupro"] for p in pairs])), 4),
        "mean_d_aupro": round(float(d_pros.mean()), 4),
        "wilcoxon_p_aupro": round(p_pro, 6),
        "mean_rho_before": round(float(np.mean([p["rho_before"] for p in pairs])), 4),
        "mean_rho_after": round(float(np.mean([p["rho_after"] for p in pairs])), 4),
        "pairs": pairs,
    }
    (out_dir / "v6_dinov2_vit_6cats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "v6_dinov2_vit_6cats.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return summary


# ---------------------------------------------------------------------------
# EXP 3: PCB VisA pcb2 Full 262k Native Multi-Tile Matched-Domain Bank (2x2)
# ---------------------------------------------------------------------------
class WRN50TileExtractor(torch.nn.Module):
    def __init__(self, device: str):
        super().__init__()
        self.device = device
        bb = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).to(device).eval()
        self.stem = torch.nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
        self.layer1 = bb.layer1
        self.layer2 = bb.layer2
        self.layer3 = bb.layer3
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    @torch.inference_mode()
    def forward_tiles(self, tiles: torch.Tensor, batch: int = 32) -> torch.Tensor:
        outs = []
        for i in range(0, tiles.shape[0], batch):
            x = (tiles[i : i + batch].to(self.device, non_blocking=True) - self.mean) / self.std
            x = self.layer1(self.stem(x))
            f2 = self.layer2(x)
            f3 = self.layer3(f2)
            f2p = F.avg_pool2d(f2, 3, stride=1, padding=1)
            f3p = F.avg_pool2d(f3, 3, stride=1, padding=1)
            f3u = F.interpolate(f3p, size=f2p.shape[-2:], mode="bilinear", align_corners=False)
            cat = torch.cat([f2p, f3u], dim=1)  # [b, 1536, 28, 28]
            b, _, h, w = cat.shape
            tok = cat.permute(0, 2, 3, 1).reshape(b * h * w, 1, 1536)
            emb = F.adaptive_avg_pool1d(tok, 1024).reshape(b, h * w, 1024)
            outs.append(emb)
        return torch.cat(outs, dim=0)  # [T, 784, 1024] on device


def tile_coords(h: int, w: int, tile: int = 224, stride: int = 168) -> list[tuple[int, int]]:
    ys = sorted(set(list(range(0, max(h - tile, 0), stride)) + [max(h - tile, 0)]))
    xs = sorted(set(list(range(0, max(w - tile, 0), stride)) + [max(w - tile, 0)]))
    return [(y, x) for y in ys for x in xs]


def compute_operating_metrics(cal_s: np.ndarray, tst_s: np.ndarray, tst_y: np.ndarray) -> dict:
    med = float(np.median(cal_s))
    iqr = max(float(np.quantile(cal_s, 0.75) - np.quantile(cal_s, 0.25)), 1e-9)
    cn = (cal_s - med) / iqr
    tn = (tst_s - med) / iqr
    tau_90 = float(np.quantile(cn, 0.90))
    tau_99 = float(np.quantile(cn, 0.99))
    pred = (tn > tau_99).astype(int)
    tp = int(((pred == 1) & (tst_y == 1)).sum())
    fp = int(((pred == 1) & (tst_y == 0)).sum())
    fn = int(((pred == 0) & (tst_y == 1)).sum())
    f1 = float(2 * tp / max(2 * tp + fp + fn, 1))
    ok = tn <= tau_90
    ng = tn > tau_99
    rev = (~ok) & (~ng)
    auto_fn = int((ok & (tst_y == 1)).sum())
    auto_fp = int((ng & (tst_y == 0)).sum())
    return {
        "auroc": round(fast_auroc(tst_y, tst_s), 4),
        "f1_q99": round(f1, 4),
        "fn_q99": fn,
        "fp_q99": fp,
        "review_count": int(rev.sum()),
        "review_rate": round(float(rev.mean()), 4),
        "auto_fn": auto_fn,
        "auto_fp": auto_fp,
    }


def run_exp3_visa_pcb2_262k(visa_root: Path, out_dir: Path, device: str, bank_size: int = 262144, seed: int = 11) -> dict:
    print("\n================ EXP 3: VisA pcb2 Full 262k Multi-Tile Matched Bank ================", flush=True)
    pcb2 = visa_root / "pcb2"
    norms = sorted((pcb2 / "Data" / "Images" / "Normal").glob("*"))
    anoms = sorted((pcb2 / "Data" / "Images" / "Anomaly").glob("*"))
    mask_dir = pcb2 / "Data" / "Masks" / "Anomaly"

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(norms))
    fit_imgs = [norms[i] for i in sorted(perm[:721])]
    cal_imgs = [norms[i] for i in sorted(perm[721:901])]
    tst_norm = [norms[i] for i in sorted(perm[901:1001])]
    tst_anom = anoms[:100]
    print(f"  Split: fit={len(fit_imgs)}, cal={len(cal_imgs)}, tst_norm={len(tst_norm)}, tst_anom={len(tst_anom)}", flush=True)

    extractor = WRN50TileExtractor(device=device)
    kx, ky = make_gpu_gaussian_kernel(sigma=4.0, radius=12, device=device)

    # Preload 1/4-scale GT masks (268x351) for fast exact AU-PRO@0.3 across all 200 test boards
    sample_im = Image.open(tst_norm[0]).convert("RGB")
    w0, h0 = sample_im.size
    pro_h, pro_w = h0 // 4, w0 // 4
    tst_masks_q = []
    for _ in tst_norm:
        tst_masks_q.append(np.zeros((pro_h, pro_w), dtype=np.uint8))
    for p in tst_anom:
        mp = mask_dir / f"{p.stem}.png"
        m = Image.open(mp).convert("L").resize((pro_w, pro_h), Image.Resampling.NEAREST)
        tst_masks_q.append((np.asarray(m) > 0).astype(np.uint8))
    tst_masks_q = np.stack(tst_masks_q, axis=0)
    tst_y = np.array([0] * len(tst_norm) + [1] * len(tst_anom), dtype=int)

    def load_tiles(path: Path, dom: str) -> tuple[torch.Tensor, tuple[int, int], list[tuple[int, int]]]:
        im = Image.open(path).convert("RGB")
        if dom == "bicubic_x4":
            im = degrade_bicubic_x4_pil(im)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        h, w = arr.shape[:2]
        coords = tile_coords(h, w, 224, 168)
        crops = np.stack([arr[y : y + 224, x : x + 224] for y, x in coords], axis=0)
        return torch.from_numpy(crops).permute(0, 3, 1, 2), (h, w), coords

    domains = ["clean", "bicubic_x4"]
    cells = []
    clean_ref_cal_med = None

    for bank_dom in domains:
        t0 = time.perf_counter()
        per_board = max(1, int(math.ceil(bank_size / len(fit_imgs))))
        bank_parts = []
        g_rng = torch.Generator(device=device).manual_seed(seed)
        for idx, p in enumerate(fit_imgs):
            tiles, _, _ = load_tiles(p, bank_dom)
            feats = extractor.forward_tiles(tiles).reshape(-1, 1024)
            sel = torch.randperm(feats.shape[0], generator=g_rng, device=device)[:per_board]
            bank_parts.append(feats[sel].cpu())
            if (idx + 1) % 180 == 0 or (idx + 1) == len(fit_imgs):
                print(f"  [bank={bank_dom}] fit {idx+1}/{len(fit_imgs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        bank = torch.cat(bank_parts, dim=0)[:bank_size].to(device)
        del bank_parts
        print(f"  Built bank={bank_dom} shape={tuple(bank.shape)} in {time.perf_counter()-t0:.1f}s", flush=True)

        for q_dom in domains:
            tc = time.perf_counter()
            eval_list = (
                [("calibration", p, 0) for p in cal_imgs]
                + [("test", p, 0) for p in tst_norm]
                + [("test", p, 1) for p in tst_anom]
            )
            board_rows = []
            cal_raw, cal_max, cal_p999 = [], [], []
            tst_raw, tst_max, tst_p999 = [], [], []
            tst_maps_q = []

            for ei, (split_name, p, lbl) in enumerate(eval_list):
                tiles, (h, w), coords = load_tiles(p, q_dom)
                feats = extractor.forward_tiles(tiles)  # [T, 784, 1024]
                dists = exact_l2_nn_gpu(
                    feats.reshape(-1, 1024),
                    bank,
                    q_chunk=8192,
                    b_chunk=32768,
                    use_fp16_matmul=(device == "cuda"),
                ).reshape(len(coords), 1, 28, 28)
                raw_score = float(dists.max().item())

                # Exact GPU bilinear upsample + sigma=4 Gaussian blur + overlap-mean board assembly
                up = F.interpolate(dists, size=(224, 224), mode="bilinear", align_corners=False)
                up = gpu_gaussian_blur_2d(up, kx, ky).squeeze(1)  # [T, 224, 224]
                acc = torch.zeros((h, w), device=device, dtype=torch.float32)
                cnt = torch.zeros((h, w), device=device, dtype=torch.float32)
                for ti, (y, x) in enumerate(coords):
                    acc[y : y + 224, x : x + 224] += up[ti]
                    cnt[y : y + 224, x : x + 224] += 1.0
                bmap = acc / cnt.clamp_min_(1.0)
                m_max = float(bmap.max().item())
                m_p999 = float(torch.quantile(bmap.reshape(-1), 0.999).item())

                board_rows.append({
                    "sample": p.name, "split": split_name, "label": lbl,
                    "bank_domain": bank_dom, "query_domain": q_dom,
                    "raw_score": round(raw_score, 6),
                    "map_max": round(m_max, 6),
                    "map_p999": round(m_p999, 6),
                })
                if split_name == "calibration":
                    cal_raw.append(raw_score)
                    cal_max.append(m_max)
                    cal_p999.append(m_p999)
                else:
                    tst_raw.append(raw_score)
                    tst_max.append(m_max)
                    tst_p999.append(m_p999)
                    bm_q = F.interpolate(bmap.unsqueeze(0).unsqueeze(0), size=(pro_h, pro_w), mode="bilinear", align_corners=False)
                    tst_maps_q.append(bm_q.squeeze().cpu().numpy())

                if (ei + 1) % 95 == 0 or (ei + 1) == len(eval_list):
                    print(f"    [{bank_dom}->{q_dom}] {ei+1}/{len(eval_list)} ({time.perf_counter()-tc:.1f}s)", flush=True)

            cal_raw_a = np.array(cal_raw, dtype=np.float64)
            if bank_dom == "clean" and q_dom == "clean":
                clean_ref_cal_med = float(np.median(cal_raw_a))
            rho = float(np.median(cal_raw_a) / max(clean_ref_cal_med or 1.0, 1e-9))

            m_raw_ops = compute_operating_metrics(cal_raw_a, np.array(tst_raw), tst_y)
            m_max_ops = compute_operating_metrics(np.array(cal_max), np.array(tst_max), tst_y)
            m_p999_ops = compute_operating_metrics(np.array(cal_p999), np.array(tst_p999), tst_y)
            aupro = pooled_aupro(np.stack(tst_maps_q, axis=0), tst_masks_q, max_fpr=0.30)

            cell = {
                "bank_domain": bank_dom,
                "query_domain": q_dom,
                "bank_vectors": int(bank.shape[0]),
                "rho_shift": round(rho, 4),
                "pooled_aupro_03": round(aupro, 4),
                "raw": m_raw_ops,
                "map_max": m_max_ops,
                "map_p999": m_p999_ops,
                "elapsed_s": round(time.perf_counter() - tc, 1),
            }
            cells.append(cell)
            print(
                f"  ==> [{bank_dom:10s}->{q_dom:10s}] rho={rho:.3f} | "
                f"raw AUROC={m_raw_ops['auroc']:.4f} F1={m_raw_ops['f1_q99']:.4f} | "
                f"p999 AUROC={m_p999_ops['auroc']:.4f} F1={m_p999_ops['f1_q99']:.4f} "
                f"(rev={m_p999_ops['review_rate']*100:.1f}%, autoFN={m_p999_ops['auto_fn']}) | "
                f"AU-PRO={aupro:.4f}",
                flush=True,
            )

            csv_out = out_dir / f"v6_visa_pcb2_262k_{bank_dom}_to_{q_dom}.csv"
            with csv_out.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(board_rows[0].keys()))
                w.writeheader()
                w.writerows(board_rows)

        del bank
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    summary = {
        "dataset": "VisA pcb2 native 1404x1070 multi-tile (224x224, stride 168, 63 tiles/board)",
        "backbone": "wide_resnet50_2_layer2_3_1024d",
        "bank_size": bank_size,
        "seed": seed,
        "split": {"fit": len(fit_imgs), "cal": len(cal_imgs), "test_normal": len(tst_norm), "test_anomaly": len(tst_anom)},
        "pro_eval_resolution": [pro_h, pro_w],
        "cells": cells,
    }
    (out_dir / "v6_visa_pcb2_262k_matched_bank.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Colab T4 GPU Verification Suite for SoftReel & PCB")
    ap.add_argument("--only", choices=["exp1", "exp2", "exp3", "all"], default="all")
    ap.add_argument("--sr-repo", type=Path, default=Path("/content/sr_repo"))
    ap.add_argument("--visa-root", type=Path, default=Path("/content/visa_data"))
    ap.add_argument("--out", type=Path, default=Path("/content/gpu_results"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bank-size", type=int, default=262144)
    ap.add_argument("--n-iters", type=int, default=60)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Device={args.device} | Only={args.only} | Out={args.out}", flush=True)

    if args.only in ("exp1", "all"):
        res1 = run_exp1_softreel_gpu(args.sr_repo, args.out, args.device, n_warmup=10, n_iters=args.n_iters)
        print("JSON_EXP1_BEGIN")
        print(json.dumps(res1, indent=2))
        print("JSON_EXP1_END", flush=True)

    if args.only in ("exp2", "all"):
        vr = find_visa_root(args.visa_root)
        res2 = run_exp2_dinov2_vit(vr, args.out, args.device)
        print("JSON_EXP2_BEGIN")
        print(json.dumps(res2, indent=2))
        print("JSON_EXP2_END", flush=True)

    if args.only in ("exp3", "all"):
        vr = find_visa_root(args.visa_root)
        res3 = run_exp3_visa_pcb2_262k(vr, args.out, args.device, bank_size=args.bank_size)
        print("JSON_EXP3_BEGIN")
        print(json.dumps(res3, indent=2))
        print("JSON_EXP3_END", flush=True)


if __name__ == "__main__":
    main()
