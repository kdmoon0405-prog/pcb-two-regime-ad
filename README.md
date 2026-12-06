# PCB Two-Regime AD: Label-Free Shift Diagnostics, Unlabeled FSA-CORAL Alignment, and Real-Board Capture Audit

[![CI](https://github.com/kdmoon0405-prog/pcb-two-regime-ad/actions/workflows/ci.yml/badge.svg)](https://github.com/kdmoon0405-prog/pcb-two-regime-ad/actions/workflows/ci.yml)

Standalone reproducible Python package, portable multi-backbone CLI, illumination-invariant CLAHE-SIFT PCB registration module, unit tests, blinded human evaluation kit, Colab GPU script, and compiled IEEEtran LaTeX manuscript accompanying:

> **When Does Super-Resolution Help Visual PCB Anomaly Inspection? A Two-Regime Domain-Shift Diagnostic, Unlabeled Feature-Space Alignment, and Real-Board Capture Audit**  
> Kyungdon Moon

## Key Verified Findings

1. **Label-Free Shift Risk Diagnostic ($\rho_{\text{shift}}$):** Computed strictly from unlabeled normal calibration boards (`median(query) / median(clean)`), $\rho_{\text{shift}}$ tracks clean-bank collapse across 56 pooled realistic degradation runs on MVTec AD Hazelnut and Screw (Spearman $r = -0.9272$ with Image AUROC, $r = -0.9209$ with frozen-$q_{0.99}$ F1), defining an exploratory transition band $[1.5, 2.5]$.
2. **Tier 1 — Low-Shift Regime A (Multi-Tile VisA `pcb2`, $\rho_{\text{shift}} = 1.23$–$1.25$):** 10,000-resample 3-stage decomposition (`raw_score -> map_max -> map_p999`) shows map smoothing drives AUROC gains while `map_p999` suppresses calibration-tail outliers, raising SwinIR frozen-$q_{0.99}$ F1 from `0.6968` (`0.8457` at `map_max`) to `0.9479` (FN `46 -> 9`), small-defect recall from `47.1%` to `79.4%`, and 3-way `OK/REVIEW/NG` auto-decided FN down to `2/100` at `9.5%` review.
3. **Tier 2 — Frozen Clean Bank (`FSA-CORAL`, Zero Training Images, Zero Defective Labels):** Across **28 distinct `(category, query-domain, backbone)` conditions spanning 11 categories** (32 seed-level pairs: 22 development conditions + 6 strictly prospective hold-out conditions on untouched `metal_nut`, `pill`, and `zipper`), unlabeled shrinkage CORAL ($\lambda=0.1$) improves localization AU-PRO@0.3 on **`28/28` (`100%`)** cells (mean `+0.2068`, median `+0.1186`, Wilcoxon $p=7.45 \times 10^{-9}$) and Image AUROC on `22/28` cells (mean `+0.1001`, gated mean `+0.1071`, `0/22` false gate rejections). On the 6 strictly prospective hold-out cells (`metal_nut`, `pill`, `zipper` $\times$ `WRN50-2`, `ConvNeXt-Tiny`), frozen `FSA-CORAL` + $\rho_{\text{shift}}$ gate achieves **`6/6` AU-PRO wins** (mean `+0.3641`) and **`6/6` Image AUROC wins** (mean `+0.2410`, e.g., `pill ConvNeXt-Tiny` `0.302 -> 0.791`, AU-PRO `0.030 -> 0.818`). On 3-seed `Transistor`: `WRN50-2` AUROC `0.8369 ± 0.0241 -> 0.9744 ± 0.0036`; `ConvNeXt-Tiny` `0.6215 ± 0.0010 -> 0.8583 ± 0.0277`.
4. **Tier 3 — Severe Regime B (Domain-Matched Banks, Zero SR Required):** On untouched `MVTec AD capsule` (full 137,200-vector WRN50-2 bank), query-only SwinIR gains `+4.55 dB` PSNR (`36.185 -> 40.733 dB`) yet *degrades* AU-PRO@0.3 by `-0.1300` (`0.7202 -> 0.5902`), whereas zero-SR matched banks (`bicubic -> bicubic`) deliver the strongest Image AUROC across all 4 VisA PCBs (`pcb1` `0.940`, `pcb2` `0.829`, `pcb3` `0.839`, `pcb4` `0.981`), `Cable` (`0.961`), `Capsule` (`0.913`), and `Screw` (`0.824`).
5. **Physical Smartphone PCB Audit ($N_{\text{board}}=1$, 46 Held-Out Photos):** Under the exact pure 3-criterion `phone_capture` gate (`inliers >= 30`, `ratio >= 0.25`, `reproj_med <= 1.5 px`), CLAHE-SIFT passes `46/46` against a single `L0` reference (`2.48×` tighter cross-light reprojection error than OpenCV ORB, `0.817 -> 0.330 px`), while an inter-rater audit exposes a `22:0` unblinded severity bias ($p = 4.77 \times 10^{-7}$, $\kappa = 0.2368$).

## Quick Start & Reproducibility

```bash
pip install -r requirements.txt
pytest -q tests

# Reproduce bicubic x4 multi-backbone + FSA-CORAL + Matched Bank benchmark on MVTec AD or VisA (SwinIR & full multi-suite runners archived in results/):
python scripts/run_multibackbone_fsa.py --dataset mvtec --root /path/to/MVTecAD --category transistor --backbones wrn50_2 resnet18 convnext_tiny
python scripts/run_multibackbone_fsa.py --dataset visa --root /path/to/VisA/visa_pytorch --category pcb1 --backbones wrn50_2 convnext_tiny
```

## Repository Structure

```text
pcb-two-regime-ad/
├── pcb_tworegime/
│   ├── __init__.py
│   ├── core.py                 # rho_shift, spatial_quantile_score, 3-way conformal triage, FSA-CORAL
│   ├── backbone.py             # WRN50-2 / ResNet-18 / ConvNeXt-Tiny extractor & exact L2 NN
│   └── registration.py         # Pure 3-criterion CLAHE-SIFT + Sobel-SIFT illumination-invariant registration
├── scripts/
│   └── run_multibackbone_fsa.py
├── tests/
│   └── test_two_regime.py      # 4 pytest tests (diagnostics, conformal triage, CORAL, CLAHE-SIFT registration)
├── paper/
│   ├── main.tex                # Zero-overflow IEEEtran LaTeX manuscript
│   ├── main.pdf                # Compiled IEEEtran PDF (visually audited)
│   ├── references.bib          # Cross-verified DOI BibTeX entries
│   └── figures/                # 300-DPI PDF & PNG figures (fig1..fig6)
├── results/                    # Archived CSV/JSON metrics (56-run, Capsule, 51-row multi-backbone, 76-run VisA/Cable/3-seed/Screw, 24-row Prospective Hold-Out, Real PCB)
├── colab/
│   └── VisA_PCB_MatchedBank_Colab.py
├── blinded_eval/
│   └── blinded_eval_viewer.html
├── .github/workflows/ci.yml
├── pyproject.toml
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## License

MIT License. See [LICENSE](LICENSE).
