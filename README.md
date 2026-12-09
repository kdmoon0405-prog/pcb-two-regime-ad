# PCB Two-Regime AD: Label-Free Shift Diagnostics, Unlabeled FSA-CORAL Alignment, and Real-Board Capture Audit

[![CI](https://github.com/kdmoon0405-prog/pcb-two-regime-ad/actions/workflows/ci.yml/badge.svg)](https://github.com/kdmoon0405-prog/pcb-two-regime-ad/actions/workflows/ci.yml)

Standalone reproducible Python package, portable five-backbone benchmark suite (`WRN50-2`, `ResNet-18`, `ConvNeXt-Tiny`, `Swin-Tiny` ViT, `DINOv2 ViT-S/14`), illumination-invariant CLAHE-SIFT PCB registration module, unit tests, blinded human evaluation kit, Colab/Kaggle GPU script, and compiled IEEEtran LaTeX manuscript (with GUM JCGM 100:2008 uncertainty budget) accompanying:

> **When Does Super-Resolution Help Visual PCB Anomaly Inspection? A Two-Regime Domain-Shift Diagnostic, Unlabeled Feature-Space Alignment, and Real-Board Capture Audit**  
> Kyungdon Moon

![Visual PCB Optical Inspection Measurement Chain](paper/figures/fig0_measurement_architecture.png)

![Qualitative PatchCore Anomaly Localization Heatmaps](paper/figures/fig8_qualitative_anomaly_heatmaps.png)

![Visual Failure-Mode Diagnosis (OOS Gate Rejection) and Cross-Category Rescue](paper/figures/fig10_failure_and_cross_category_gallery.png)

![Physical Smartphone PCB Cross-Light Registration Visuals](paper/figures/fig9_real_pcb_smartphone_visuals.png)

## Key Verified Findings

1. **Label-Free Shift Risk Diagnostic ($\rho_{\text{shift}}$):** Computed strictly from unlabeled normal calibration boards (`median(query) / median(clean)`), $\rho_{\text{shift}}$ tracks clean-bank collapse across 56 pooled realistic degradation runs on MVTec AD Hazelnut and Screw (Spearman $r = -0.9272$ with Image AUROC, $r = -0.9209$ with frozen-$q_{0.99}$ F1), defining an exploratory transition band $[1.5, 2.5]$.
2. **Tier 1 — Low-Shift Regime A (Multi-Tile VisA `pcb2`, $\rho_{\text{shift}} = 1.14$–$1.25$):** 10,000-resample 3-stage paired AUROC decomposition (`raw_score -> map_max -> map_p999`) raises SwinIR frozen-$q_{0.99}$ F1 from `0.6968` (`0.8457` at `map_max`) to `0.9479` (FN `46 -> 9`), small-defect recall from `47.1%` to `79.4%`, and empirical 3-way `OK/REVIEW/NG` auto-decided FN down to `2/100` at `9.5%` review. A GPU-executed **262,144-vector native multi-tile VisA `pcb2` 2×2 factorial** (`results/v6_visa_pcb2_262k_matched_bank.json`, 63 tiles/board) confirms that while a 262k matched `bicubic_x4` bank lifts localization AU-PRO (`0.9140 -> 0.9306`), clean-bank Tier-1 `map_p999` already achieves higher frozen-$q_{0.99}$ F1 (`0.9305` vs `0.8901`, `13` vs `19` FN at `6.0%` vs `9.5%` review).
3. **Tier 2 — Frozen Clean Bank (`FSA-CORAL`, Zero Training Images, Zero Defective Labels):** Across **40 distinct `(category, query-domain, backbone)` conditions spanning 13 categories and 5 backbone families** (3 CNNs: 28 conditions = 22 development + 6 strictly prospective hold-out on untouched `metal_nut`, `pill`, `zipper`; hierarchical ViT `Swin-Tiny`: 6 categories; plus self-supervised non-hierarchical ViT `DINOv2 ViT-S/14`: 6 VisA categories including `pcb1`–`pcb4`, `capsules`, `candle`), unlabeled shrinkage CORAL ($\lambda=0.1$) improves localization AU-PRO@0.3 on **`36/40` (`90.0%`)** conditions (mean `+0.1641`; `11/13` categories exact $p=1.22 \times 10^{-3}$; `28/28` across CNNs) and Image AUROC on **`32/40` (`80.0%`)** conditions (mean `+0.1008`; **`12/13` categories** exact $p=1.71 \times 10^{-3}$; `6/6` prospective hold-out; `6/6` `Swin-Tiny`; `4/6` `DINOv2` `+0.0704`). A 126-row sensitivity sweep shows just **5–10 unlabeled normal boards** recover `>99%` of full-split AU-PRO (`0.7925–0.7947` vs. `0.7956`) across a stable two-order-of-magnitude plateau $\lambda \in [10^{-3}, 0.1]$, and a 12-cell strictly disjoint 50/50 split-half calibration check confirms out-of-sample gating catches **3/6** AUROC losses (including `pcb2/ConvNeXt`, where in-sample gating overfit `1.89->1.49` while OOS caught `1.91->1.96`) with **0/6** false rejections (12-cell mean $\Delta$AUROC `+0.0550 -> +0.0789`, `12/12` AU-PRO wins `+0.2422`).
4. **Tier 3 — Severe Regime B (Domain-Matched Banks, Zero SR Required):** On untouched `MVTec AD capsule` (full 137,200-vector WRN50-2 bank), query-only SwinIR gains `+4.55 dB` PSNR (`36.185 -> 40.733 dB`) yet lowers AU-PRO@0.3 by `0.1300` (`0.7202 -> 0.5902`), whereas zero-SR matched banks (`bicubic -> bicubic`) deliver the strongest Image AUROC across all 4 VisA PCBs (`pcb1` `0.940`, `pcb2` `0.829`, `pcb3` `0.839`, `pcb4` `0.981`), `Cable` (`0.961`), `Capsule` (`0.913`), and `Screw` (`0.824`).
5. **Cross-Detector Generalization to Parametric `PaDiM` (`WRN50-2`, $d=100$, 6 categories, `results/v63_padim_cross_detector_6cats.json`):** Beyond nearest-neighbor PatchCore, $\rho_{\text{shift}}$ tracks clean-model Mahalanobis collapse on PaDiM ($\bar{\rho}=1.95$, peaking at `2.84` on `pcb4`), unlabeled `FSA-CORAL` improves localization AU-PRO@0.3 on **`5/6`** categories (`0.630 -> 0.711`, `+0.080`) and AUROC on **`4/6`** (`transistor` `+0.142`, `cable` `+0.077`, `pcb4` `+0.044`, `pill` `+0.035`), and zero-SR **Matched PaDiM** recovers near-clean accuracy across all 6 categories (`0.742 -> 0.881` AUROC, `0.630 -> 0.783` AU-PRO).
6. **Physical Smartphone PCB Audit ($N_{\text{board}}=1$, 46 Held-Out Photos):** Under the exact pure 3-criterion `phone_capture` gate (`inliers >= 30`, `ratio >= 0.25`, `reproj_med <= 1.5 px`), Stage-1 CLAHE-SIFT alone passes `46/46` against a single `L0` reference (`23/23` cross-light vs. `22/23` OpenCV ORB; fitted inlier median reprojection residual `0.817 -> 0.330 px`, `2.47×` lower), while an inter-rater audit exposes a `22:0` unblinded severity asymmetry ($p = 4.77 \times 10^{-7}$, $\kappa = 0.2368$).

## Quick Start & Reproducibility

```bash
pip install -r requirements.txt
pytest -q tests

# Reproduce bicubic x4 multi-backbone (CNN + Swin-Tiny ViT) + FSA-CORAL + Matched Bank benchmark:
python scripts/run_multibackbone_fsa.py --dataset mvtec --root /path/to/MVTecAD --category transistor --backbones wrn50_2 resnet18 convnext_tiny swin_tiny
python scripts/run_multibackbone_fsa.py --dataset visa --root /path/to/VisA/visa_pytorch --category pcb1 --subsample-frac 0.10 --backbones wrn50_2 convnext_tiny swin_tiny
```

> **Note on Blinded Evaluation Kit (`blinded_eval/`):** When conducting human ratings, administrators should distribute *only* the standalone `blinded_eval/blinded_eval_viewer.html` file to raters and keep `blind_key_DO_NOT_OPEN_DURING_RATING.csv` private until scoring is complete.

## Repository Structure

```text
pcb-two-regime-ad/
├── pcb_tworegime/
│   ├── __init__.py
│   ├── core.py                 # rho_shift, spatial_quantile_score, 3-way triage, split-conformal, FSA-Diag (AdaBN), FSA-CORAL
│   ├── backbone.py             # WRN50-2 / ResNet-18 / ConvNeXt-Tiny / Swin-Tiny ViT extractor & exact L2 NN
│   └── registration.py         # Pure 3-criterion CLAHE-SIFT + Sobel-SIFT illumination-invariant registration
├── scripts/
│   └── run_multibackbone_fsa.py
├── tests/
│   └── test_two_regime.py      # 6 pytest tests (diagnostics, conformal warning, FSA-Diag vs CORAL, CLAHE-SIFT registration)
├── paper/
│   ├── main.tex                # Zero-overflow IEEEtran LaTeX manuscript (incl. GUM uncertainty budget & Discussion)
│   ├── main.pdf                # Compiled IEEEtran PDF (visually audited)
│   ├── references.bib          # Cross-verified DOI BibTeX entries (27 references)
│   └── figures/                # 300-DPI PDF & PNG figures (fig0..fig10 incl. architecture, heatmaps, OOS gate failure gallery, real PCB photos)
├── results/                    # Archived CSV/JSON metrics (56-run, Capsule, 51-row 3-CNN, 76-run VisA/Cable/3-seed/Screw, 24-row Prospective, 24-row Swin-Tiny ViT, 24-row DINOv2 ViT-S/14, 262k VisA pcb2 Matched Bank, 126-row n_cal/lambda sweep, 12-cell OOS split-half gate, 6-cat PaDiM cross-detector, Supplemental Audit, Real PCB)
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
