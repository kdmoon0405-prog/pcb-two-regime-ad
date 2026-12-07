# -*- coding: utf-8 -*-
"""Illumination-invariant PCB registration (Stage 1 CLAHE-SIFT + Stage 2 Sobel-SIFT fallback) under strict 3-criterion gate.

Note: In the 46-photo physical smartphone audit, Stage 1 (CLAHE-SIFT) alone resolved 46/46 captures
(0/46 Stage 2 or Stage 3 ECC fallbacks needed).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RegistrationResult:
    accepted: bool
    stage: str
    inliers: int
    inlier_ratio: float
    reproj_median_px: float
    grad_ncc: float
    homography: np.ndarray | None
    warped: np.ndarray | None


def interior_gradient_ncc(ref_gray: np.ndarray, warped_gray: np.ndarray, border_frac: float = 0.10) -> float:
    h, w = ref_gray.shape[:2]
    y0, y1 = int(h * border_frac), int(h * (1.0 - border_frac))
    x0, x1 = int(w * border_frac), int(w * (1.0 - border_frac))

    def _grad(g: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(gx, gy)[y0:y1, x0:x1]

    a, b = _grad(ref_gray), _grad(warped_gray)
    sa, sb = float(a.std()), float(b.std())
    if sa < 1e-6 or sb < 1e-6:
        return 0.0
    return float(np.mean(((a - a.mean()) / sa) * ((b - b.mean()) / sb)))


def _match_sift_homography(
    ref_img: np.ndarray,
    qry_img: np.ndarray,
    nfeatures: int = 2500,
    lowe_ratio: float = 0.78,
    ransac_px: float = 2.0,
) -> tuple[np.ndarray | None, int, float, float]:
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    k1, d1 = sift.detectAndCompute(ref_img, None)
    k2, d2 = sift.detectAndCompute(qry_img, None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None, 0, 0.0, 999.0
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw = bf.knnMatch(d2, d1, k=2)
    good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < lowe_ratio * n.distance]
    if len(good) < 8:
        return None, 0, 0.0, 999.0
    src = np.float32([k2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    if H is None or mask is None:
        return None, 0, 0.0, 999.0
    inl = mask.ravel().astype(bool)
    n_inl = int(inl.sum())
    ratio = n_inl / float(len(good))
    if n_inl < 4:
        return None, n_inl, ratio, 999.0
    proj = cv2.perspectiveTransform(src[inl], H)
    errs = np.linalg.norm(proj[:, 0, :] - dst[inl, 0, :], axis=1)
    reproj_med = float(np.median(errs))
    return H, n_inl, ratio, reproj_med


def register_pcb_clahe_sift(
    ref_bgr: np.ndarray,
    qry_bgr: np.ndarray,
    min_inliers: int = 30,
    min_ratio: float = 0.25,
    max_reproj_px: float = 1.5,
) -> RegistrationResult:
    """Register query PCB image to reference under pure 3-criterion phone_capture geometric gate."""
    ref_g = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    qry_g = cv2.cvtColor(qry_bgr, cv2.COLOR_BGR2GRAY)
    h, w = ref_g.shape[:2]

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    ref_c, qry_c = clahe.apply(ref_g), clahe.apply(qry_g)

    # Stage 1: CLAHE-SIFT
    H, n_inl, ratio, reproj = _match_sift_homography(ref_c, qry_c)
    stage = "clahe_sift"

    # Stage 2: Normalized Sobel Gradient-Magnitude SIFT fallback
    if H is None or not (n_inl >= min_inliers and ratio >= min_ratio and reproj <= max_reproj_px):
        def _grad_u8(g: np.ndarray) -> np.ndarray:
            mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
            return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        H2, n2, r2, rp2 = _match_sift_homography(_grad_u8(ref_g), _grad_u8(qry_g))
        if H2 is not None and (n2 > n_inl):
            H, n_inl, ratio, reproj, stage = H2, n2, r2, rp2, "sobel_sift"

    accepted = bool(H is not None and n_inl >= min_inliers and ratio >= min_ratio and reproj <= max_reproj_px)
    if H is None:
        return RegistrationResult(False, stage, n_inl, ratio, reproj, 0.0, None, None)

    warped = cv2.warpPerspective(qry_bgr, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gncc = interior_gradient_ncc(ref_g, cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))
    return RegistrationResult(accepted, stage, n_inl, ratio, reproj, gncc, H, warped)
