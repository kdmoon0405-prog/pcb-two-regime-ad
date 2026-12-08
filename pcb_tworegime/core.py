# -*- coding: utf-8 -*-
"""Standalone Core Implementation of PCB Two-Regime Diagnostics, Conformal Triage, and Feature-Space Alignment."""
from __future__ import annotations

import math
import warnings
import numpy as np
import torch


def compute_rho_shift(cal_query_raw: np.ndarray, cal_clean_raw: np.ndarray) -> float:
    """Label-free normal shift ratio computed strictly from unlabeled normal calibration scores."""
    return float(np.median(cal_query_raw) / max(float(np.median(cal_clean_raw)), 1e-9))


def spatial_quantile_score(anomaly_maps: np.ndarray, q: float = 0.999) -> np.ndarray:
    """Compute per-image spatial quantile Q_q over smoothed anomaly maps [N, H, W]."""
    flat = anomaly_maps.reshape(anomaly_maps.shape[0], -1)
    return np.quantile(flat, q, axis=1).astype(np.float64)


def robust_standardize(cal_scores: np.ndarray, test_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median-IQR standardization fitted strictly on calibration normals."""
    med = float(np.median(cal_scores))
    iqr = float(np.quantile(cal_scores, 0.75) - np.quantile(cal_scores, 0.25))
    denom = max(iqr, 1e-9)
    return (cal_scores - med) / denom, (test_scores - med) / denom


def conformal_upper_threshold(cal_scores: np.ndarray, alpha: float = 0.01) -> float:
    """Finite-sample split-conformal upper threshold at miscoverage level alpha."""
    n = len(cal_scores)
    if (n + 1) * alpha < 1.0:
        warnings.warn(
            f"Calibration size n={n} satisfies (n+1)*alpha={(n + 1) * alpha:.3f} < 1; "
            f"returning sample max achieves finite-sample miscoverage bound 1/(n+1)={1.0 / (n + 1):.4f} > alpha={alpha}.",
            UserWarning,
            stacklevel=2,
        )
    k = min(n, max(1, int(math.ceil((n + 1) * (1.0 - alpha)))))
    return float(np.sort(cal_scores)[k - 1])


def three_way_triage(
    cal_scores: np.ndarray,
    test_scores: np.ndarray,
    q_lo: float = 0.90,
    q_hi: float = 0.99,
) -> dict[str, np.ndarray | float]:
    """Route test items into OK (<= tau_lo), REVIEW ((tau_lo, tau_hi]), or NG (> tau_hi)."""
    cn, tn = robust_standardize(cal_scores, test_scores)
    tau_lo = float(np.quantile(cn, q_lo))
    tau_hi = float(np.quantile(cn, q_hi))
    ok = tn <= tau_lo
    ng = tn > tau_hi
    review = (~ok) & (~ng)
    return {"ok": ok, "review": review, "ng": ng, "tau_lo": tau_lo, "tau_hi": tau_hi}


def fit_fsa_coral(
    clean_bank: torch.Tensor,
    cal_query_feats: torch.Tensor,
    lam: float = 0.1,
    max_samples: int | None = 20000,
    seed: int = 11,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit unlabeled second-order shrinkage-CORAL feature adapter strictly from clean bank and normal calibration split."""
    B = clean_bank.double()
    Q = cal_query_feats.reshape(-1, clean_bank.shape[1]).double()
    if max_samples is not None:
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


def apply_fsa_coral(feats: torch.Tensor, mu_b: torch.Tensor, mu_q: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    return (feats - mu_q) @ W + mu_b


def fit_fsa_diag(
    clean_bank: torch.Tensor,
    cal_query_feats: torch.Tensor,
    lam: float = 0.1,
    max_samples: int | None = 20000,
    seed: int = 11,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit diagonal per-channel variance alignment (AdaBN-style, zero off-diagonal rotation)."""
    B = clean_bank.double()
    Q = cal_query_feats.reshape(-1, clean_bank.shape[1]).double()
    if max_samples is not None:
        rng = np.random.default_rng(seed)
        if B.shape[0] > max_samples:
            B = B[rng.choice(B.shape[0], size=max_samples, replace=False)]
        if Q.shape[0] > max_samples:
            Q = Q[rng.choice(Q.shape[0], size=max_samples, replace=False)]
    mu_b = B.mean(dim=0)
    mu_q = Q.mean(dim=0)
    var_b = B.var(dim=0, unbiased=True) + lam
    var_q = Q.var(dim=0, unbiased=True) + lam
    scale = torch.sqrt(var_b / var_q.clamp_min(1e-6))
    return mu_b.float(), mu_q.float(), scale.float()


def apply_fsa_diag(feats: torch.Tensor, mu_b: torch.Tensor, mu_q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (feats - mu_q) * scale + mu_b
