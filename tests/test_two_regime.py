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
