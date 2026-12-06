# PCB Two-Regime AD: Label-Free Shift Diagnostics, Unlabeled FSA-CORAL Alignment, and Real-Board Capture Audit

Standalone research code, archived results, LaTeX manuscript, blinded human evaluation kit, and GPU scaling script accompanying:

> **When Does Super-Resolution Help Visual PCB Anomaly Inspection? A Two-Regime Domain-Shift Diagnostic, Unlabeled Feature-Space Alignment, and Real-Board Capture Audit**  
> Kyungdon Moon

## Key Findings

1. **Label-Free Shift Risk Diagnostic ($\rho_{\text{shift}}$):** Computed strictly from unlabeled normal calibration boards (`median(query) / median(clean)`), $\rho_{\text{shift}}$ tracks clean-bank collapse across 56 pooled realistic degradation runs on MVTec AD Hazelnut and Screw (Spearman $r = -0.9272$ with Image AUROC, $r = -0.9209$ with frozen-$q_{0.99}$ F1), defining an exploratory transition band $[1.5, 2.5]$.
2. **Tier 1 — Low-Shift Regime A (VisA PCB, $\rho_{\text{shift}} = 1.23$–$1.25$):** 10,000-resample 3-stage decomposition (`raw_score -> map_max -> map_p999`) shows map smoothing drives AUROC gains while `map_p999` suppresses calibration-tail outliers, raising SwinIR frozen-$q_{0.99}$ F1 from `0.6968` (`0.8457` at `map_max`) to `0.9479` (FN `46 -> 9`), small-defect recall from `47.1%` to `79.4%`, and 3-way `OK/REVIEW/NG` auto-decided FN down to `2/100` at `9.5%` review.
3. **Tier 2 — Frozen Clean Bank (`FSA-CORAL`, Zero Training Images, Zero Defective Labels):** Whitening-and-recoloring query patch descriptors via shrinkage CORAL fitted strictly on unlabeled calibration boards improves **both** Image AUROC and Pooled AU-PRO@0.3 on **`9/9` (`100%`)** cross-architecture cells (`WideResNet-50-2`, `ResNet-18`, `ConvNeXt-Tiny`) across untouched electronic `MVTec AD transistor` and `capsule` (e.g., `WRN50-2` Transistor bicubic AUROC `0.810 -> 0.974`, closing 88% of the gap to matched-bank `0.996`; `ConvNeXt-Tiny` Transistor bicubic AUROC `0.620 -> 0.870`, AU-PRO `0.428 -> 0.698`).
4. **Tier 3 — Severe Regime B (Domain-Matched Banks, Zero SR Required):** On untouched `MVTec AD capsule` (full 137,200-vector WRN50-2 bank), query-only SwinIR gains `+4.55 dB` PSNR (`36.185 -> 40.733 dB`) yet *degrades* AU-PRO@0.3 by `-0.1300` (`0.7202 -> 0.5902`), whereas matching the bank without SR (`bicubic -> bicubic`) raises AUROC by `+0.2309` (`0.6817 -> 0.9126`; `+0.4532` on Screw; `+0.3788` on `ConvNeXt-Tiny` Transistor).
5. **Physical Smartphone PCB Audit ($N_{\text{board}}=1$, 46 Held-Out Photos):** Under the exact pure 3-criterion `phone_capture` gate (`inliers >= 30`, `ratio >= 0.25`, `reproj_med <= 1.5 px`), CLAHE-SIFT passes `46/46` against a single `L0` reference (`2.48×` tighter cross-light reprojection error than OpenCV ORB, `0.817 -> 0.330 px`), while an inter-rater audit exposes a `22:0` unblinded severity bias ($p = 4.77 \times 10^{-7}$, $\kappa = 0.2368$).

## Repository Structure

```text
pcb-two-regime-ad/
├── pcb_tworegime/
│   ├── __init__.py
│   └── core.py                 # rho_shift, map_p999, 3-way conformal triage, FSA-CORAL
├── tests/
│   └── test_two_regime.py      # Unit tests (pytest)
├── paper/
│   ├── main.tex                # Compile-ready IEEEtran journal manuscript
│   ├── references.bib          # Cross-verified DOI BibTeX entries
│   └── figures/                # 300-DPI PDF & PNG figures (fig1..fig5)
├── results/                    # Archived CSV/JSON metrics (56-run, Capsule, 54-run multi-backbone, Real PCB)
├── colab/
│   └── VisA_PCB_MatchedBank_Colab.py
├── blinded_eval/
│   └── blinded_eval_viewer.html
├── pyproject.toml
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Quick Start

```bash
pip install -r requirements.txt
pytest -q tests
```

Minimal Python usage:

```python
import torch
from pcb_tworegime import compute_rho_shift, spatial_quantile_score, fit_fsa_coral, apply_fsa_coral

rho = compute_rho_shift(cal_scores_query, cal_scores_clean)
scores_p999 = spatial_quantile_score(smoothed_maps, q=0.999)
mu_b, mu_q, W = fit_fsa_coral(clean_bank_feats, cal_query_feats, lam=0.1)
aligned_feats = apply_fsa_coral(test_query_feats, mu_b, mu_q, W)
```

## Compiling the Manuscript

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## License

MIT License. See [LICENSE](LICENSE).
