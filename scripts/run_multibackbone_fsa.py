# -*- coding: utf-8 -*-
"""Portable CLI reproducing multi-backbone PatchCore + unlabeled FSA-CORAL + Matched Bank benchmarks.

Example:
    python scripts/run_multibackbone_fsa.py --dataset mvtec --root /path/to/MVTecAD --category transistor --backbones wrn50_2 resnet18 convnext_tiny swin_tiny
    python scripts/run_multibackbone_fsa.py --dataset visa --root /path/to/VisA/visa_pytorch --category pcb1 --subsample-frac 0.10 --backbones wrn50_2 convnext_tiny swin_tiny
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image
from scipy.stats import rankdata

from pcb_tworegime import (
    MultiBackboneExtractor,
    apply_fsa_coral,
    compute_rho_shift,
    exact_nn_l2,
    fit_fsa_coral,
    robust_standardize,
    spatial_quantile_score,
    subsample_bank,
    upsample_smooth_maps,
)


def binary_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(scores)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_rgb_224(path: Path) -> Image.Image:
    im = Image.open(path).convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
    return im.crop((16, 16, 240, 240))


def make_bicubic_x4(imgs: list[Image.Image]) -> list[np.ndarray]:
    out = []
    for im in imgs:
        lr = im.resize((56, 56), Image.Resampling.BICUBIC)
        out.append(np.asarray(lr.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8))
    return out


def eval_scores(cal_raw: np.ndarray, tst_raw: np.ndarray, y_test: np.ndarray, clean_cal_med: float) -> dict:
    cal_maps = upsample_smooth_maps(cal_raw)
    tst_maps = upsample_smooth_maps(tst_raw)
    sc_cal = {"raw_score": cal_raw.max(axis=1), "map_max": cal_maps.reshape(len(cal_maps), -1).max(axis=1), "map_p999": spatial_quantile_score(cal_maps, 0.999)}
    sc_tst = {"raw_score": tst_raw.max(axis=1), "map_max": tst_maps.reshape(len(tst_maps), -1).max(axis=1), "map_p999": spatial_quantile_score(tst_maps, 0.999)}
    res = {"rho_shift": round(compute_rho_shift(sc_cal["raw_score"], np.array([clean_cal_med])), 4)}
    for sn in ("raw_score", "map_max", "map_p999"):
        cn, tn = robust_standardize(sc_cal[sn], sc_tst[sn])
        thr = float(np.quantile(cn, 0.99))
        pred = (tn > thr).astype(int)
        tp = int(((pred == 1) & (y_test == 1)).sum())
        fp = int(((pred == 1) & (y_test == 0)).sum())
        fn = int(((pred == 0) & (y_test == 1)).sum())
        res[f"auroc_{sn}"] = round(binary_roc_auc(y_test, sc_tst[sn]), 4)
        res[f"f1_q99_{sn}"] = round(2 * tp / max(2 * tp + fp + fn, 1), 4)
        res[f"fn_q99_{sn}"] = fn
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Reproduce multi-backbone PatchCore + FSA-CORAL benchmark.")
    p.add_argument("--dataset", choices=["mvtec", "visa"], required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--category", type=str, required=True)
    p.add_argument("--backbones", nargs="+", default=["wrn50_2", "resnet18", "convnext_tiny"], help="Choices: wrn50_2, resnet18, convnext_tiny, swin_tiny")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--subsample-frac", type=float, default=0.25)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out-csv", type=Path, default=Path("multibackbone_out.csv"))
    args = p.parse_args()

    cat_dir = args.root / args.category
    tr_paths = sorted((cat_dir / "train" / "good").glob("*"))
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(tr_paths))
    if args.dataset == "mvtec":
        n_fit = int(round(len(tr_paths) * 0.80))
        fit_p = [tr_paths[i] for i in sorted(perm[:n_fit])]
        cal_p = [tr_paths[i] for i in sorted(perm[n_fit:])]
        tst_p, tst_y = [], []
        for sub in sorted((cat_dir / "test").iterdir()):
            if not sub.is_dir():
                continue
            for fp in sorted(sub.glob("*")):
                tst_p.append(fp)
                tst_y.append(0 if sub.name == "good" else 1)
    else:
        fit_p = [tr_paths[i] for i in sorted(perm[:180])]
        cal_p = [tr_paths[i] for i in sorted(perm[180:240])]
        tst_p = sorted((cat_dir / "test" / "good").glob("*")) + sorted((cat_dir / "test" / "bad").glob("*"))
        n_good = len(list((cat_dir / "test" / "good").glob("*")))
        tst_y = [0] * n_good + [1] * (len(tst_p) - n_good)

    y_test = np.array(tst_y, dtype=int)
    clean_pil = [load_rgb_224(fp) for fp in (fit_p + cal_p + tst_p)]
    clean_u8 = [np.asarray(im, dtype=np.uint8) for im in clean_pil]
    bic_u8 = make_bicubic_x4(clean_pil)
    n_fit, n_cal = len(fit_p), len(cal_p)

    rows = []
    for bb in args.backbones:
        ext = MultiBackboneExtractor(bb, device=args.device)
        f_cl = ext.extract(clean_u8)
        f_bi = ext.extract(bic_u8)
        cbank = subsample_bank(f_cl[:n_fit].reshape(-1, ext.out_dim), frac=args.subsample_frac, seed=args.seed)
        mbank = subsample_bank(f_bi[:n_fit].reshape(-1, ext.out_dim), frac=args.subsample_frac, seed=args.seed)

        d_cc_cal = exact_nn_l2(f_cl[n_fit : n_fit + n_cal], cbank)
        d_cc_tst = exact_nn_l2(f_cl[n_fit + n_cal :], cbank)
        clean_med = float(np.median(d_cc_cal.max(axis=1)))
        rows.append({"category": args.category, "backbone": bb, "seed": args.seed, "adapter": "clean_ref", **eval_scores(d_cc_cal, d_cc_tst, y_test, clean_med)})

        qcal, qtst = f_bi[n_fit : n_fit + n_cal], f_bi[n_fit + n_cal :]
        rows.append({"category": args.category, "backbone": bb, "seed": args.seed, "adapter": "none", **eval_scores(exact_nn_l2(qcal, cbank), exact_nn_l2(qtst, cbank), y_test, clean_med)})

        mu_b, mu_q, W = fit_fsa_coral(cbank, qcal, lam=args.lam)
        rows.append({"category": args.category, "backbone": bb, "seed": args.seed, "adapter": "fsa_coral", **eval_scores(exact_nn_l2(apply_fsa_coral(qcal, mu_b, mu_q, W), cbank), exact_nn_l2(apply_fsa_coral(qtst, mu_b, mu_q, W), cbank), y_test, clean_med)})

        rows.append({"category": args.category, "backbone": bb, "seed": args.seed, "adapter": "matched_bank", **eval_scores(exact_nn_l2(qcal, mbank), exact_nn_l2(qtst, mbank), y_test, clean_med)})

    with args.out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
