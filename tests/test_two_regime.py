# -*- coding: utf-8 -*-
"""Unit tests for PCB Two-Regime diagnostics, conformal triage, and unlabeled FSA-CORAL."""
from __future__ import annotations

import numpy as np
import torch

from pcb_tworegime import (
    apply_fsa_coral,
    compute_rho_shift,
    conformal_upper_threshold,
    fit_fsa_coral,
    spatial_quantile_score,
    three_way_triage,
)


def test_rho_shift_and_spatial_quantile():
    cal_clean = np.array([2.0, 2.1, 1.9, 2.0, 2.0])
    cal_query = np.array([5.0, 5.2, 4.8, 5.0, 5.0])
    assert abs(compute_rho_shift(cal_query, cal_clean) - 2.5) < 1e-6

    # Single-pixel outlier spike should inflate max but barely affect p999
    maps = np.ones((2, 100, 100), dtype=np.float32)
    maps[0, 0, 0] = 50.0  # 1/10000 = 0.01% outlier
    q999 = spatial_quantile_score(maps, 0.999)
    assert q999[0] < 1.1 and maps[0].max() == 50.0


def test_conformal_threshold_and_three_way_partition():
    rng = np.random.default_rng(7)
    cal = rng.normal(0.0, 1.0, size=180)
    tst = rng.normal(0.5, 1.5, size=200)
    tau_c = conformal_upper_threshold(cal, alpha=0.01)
    assert tau_c >= float(np.quantile(cal, 0.99))

    tri = three_way_triage(cal, tst, q_lo=0.90, q_hi=0.99)
    total = int(tri["ok"].sum() + tri["review"].sum() + tri["ng"].sum())
    assert total == len(tst)
    assert not np.any(tri["ok"] & tri["review"])
    assert not np.any(tri["review"] & tri["ng"])
    assert not np.any(tri["ok"] & tri["ng"])


def test_fsa_coral_recovers_mean_and_covariance():
    torch.manual_seed(0)
    D = 16
    bank = torch.randn(2000, D)
    # Apply linear distortion + shift to degraded calibration features
    A = torch.eye(D) * 1.8 + 0.25 * torch.randn(D, D)
    shift = torch.full((D,), 3.5)
    cal_q = bank @ A + shift
    mu_b, mu_q, W = fit_fsa_coral(bank, cal_q, lam=1e-3)
    aligned = apply_fsa_coral(cal_q, mu_b, mu_q, W)
    assert float((aligned.mean(dim=0) - bank.mean(dim=0)).abs().max()) < 1e-4
    cov_b = torch.cov(bank.T)
    cov_a = torch.cov(aligned.T)
    assert float((cov_a - cov_b).abs().mean()) < 0.05


def test_clahe_sift_registration_under_illumination_and_perspective_shift():
    import cv2
    from pcb_tworegime import register_pcb_clahe_sift

    rng = np.random.default_rng(42)
    h, w = 320, 320
    # Rich synthetic PCB-like trace & pad texture
    ref = np.full((h, w, 3), (35, 90, 30), dtype=np.uint8)
    for _ in range(90):
        x1, y1 = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
        x2, y2 = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
        cv2.line(ref, (x1, y1), (x2, y2), (180, 210, 175), int(rng.integers(1, 3)))
        cv2.circle(ref, (x1, y1), int(rng.integers(3, 8)), (215, 220, 210), -1)

    # Apply known rotation + translation + severe cross-lighting brightness/contrast shift
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 4.5, 0.96)
    M[0, 2] += 8.0
    M[1, 2] -= 6.0
    qry = cv2.warpAffine(ref, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    # Non-uniform directional lighting gradient simulating L0 -> L1 shift
    grad_light = np.linspace(0.45, 1.35, w, dtype=np.float32)[None, :, None]
    qry_lit = np.clip(qry.astype(np.float32) * grad_light + 12.0, 0, 255).astype(np.uint8)

    res = register_pcb_clahe_sift(ref, qry_lit)
    assert res.accepted is True
    assert res.inliers >= 30
    assert res.reproj_median_px <= 1.5
    assert res.grad_ncc >= 0.70


def test_conformal_small_n_warning_and_coral_subsample():
    import pytest

    small_cal = np.linspace(0.0, 1.0, 20)
    with pytest.warns(UserWarning):
        tau = conformal_upper_threshold(small_cal, alpha=0.01)
    assert tau == 1.0

    torch.manual_seed(1)
    big_bank = torch.randn(250, 8)
    big_cal = big_bank * 1.5 + 1.0
    mu_b, mu_q, W = fit_fsa_coral(big_bank, big_cal, lam=0.1, max_samples=100, seed=11)
    assert mu_b.shape == (8,) and mu_q.shape == (8,) and W.shape == (8, 8)


def test_fsa_diag_matches_marginal_variance_but_not_off_diagonal():
    from pcb_tworegime import apply_fsa_diag, fit_fsa_diag

    torch.manual_seed(3)
    D = 12
    bank = torch.randn(1500, D)
    # Apply correlated rotation + scaling + shift
    A = torch.eye(D) * 1.5 + 0.35 * torch.randn(D, D)
    cal_q = bank @ A + 2.0
    mu_bd, mu_qd, sc = fit_fsa_diag(bank, cal_q, lam=1e-4)
    aligned_d = apply_fsa_diag(cal_q, mu_bd, mu_qd, sc)
    assert float((aligned_d.mean(dim=0) - bank.mean(dim=0)).abs().max()) < 1e-4
    assert float((aligned_d.var(dim=0, unbiased=True) - bank.var(dim=0, unbiased=True)).abs().max()) < 1e-3
    # Full CORAL should beat diagonal AdaBN on off-diagonal covariance error
    mu_bc, mu_qc, W = fit_fsa_coral(bank, cal_q, lam=1e-4)
    aligned_c = apply_fsa_coral(cal_q, mu_bc, mu_qc, W)
    cov_b = torch.cov(bank.T)
    err_d = float((torch.cov(aligned_d.T) - cov_b).abs().mean())
    err_c = float((torch.cov(aligned_c.T) - cov_b).abs().mean())
    assert err_c < err_d * 0.25
