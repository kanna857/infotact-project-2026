# AeroTwin — Revised Final Reproducibility Checklist

| # | Reproducibility Item | Status | Verification Evidence |
|---:|---|:---:|---|
| 1 | Raw ANSYS Fluent 16.2 `.cas` & `.dat` archived with SHA-256 | **PASS** | `.cas` `6904fb70...` (`31,098,827` B), `.dat` `db48e2c1...` (`100,231,100` B). |
| 2 | Dual CSV export provenance audited & reconciled | **PASS** | Training `18bfdf51...` (`118,684,396` B) vs archival `3d37a19d...` (`118,683,398` B): `0.0` flow-field diff, `≤2.84e-14 m` centroid diff. |
| 3 | P6 `10 → [128]×6 → 4` Fourier encoding verified vs checkpoint | **PASS** | Both `x̃` & `ỹ` encoded at `(0.5, 1.0)`; `net.0.weight` shape `(128, 10)` in `best_model.pth`. |
| 4 | Total energy `H*`, `H_T`, `k_eff*`, and `τ*·u*` verified vs code | **PASS** | Product-rule autograd in `train_p6_full.py` matches Eq. (4)–(6) term-for-term (`H_T = 27.847367`). |
| 5 | Deterministic random seeds (`42`) and software/hardware archived | **PASS** | Python `3.13.3`, PyTorch `2.10.0+cpu`, NumPy `2.4.2`, Pandas `3.0.1`, CPU-only. |
| 6 | Spatial `6 × 12` polar partition & Ring-4 wake reconciled | **PASS** | Mid-chord `(0.5, 0.0)`: `417,074 / 91,748 / 84,386`; Ring-4 `53,722 = 49,502 ([0,30)) + 4,220 ([-180,-150))`. |
| 7 | Zero test-data leakage in scaling, surrogate, LR, early stop | **PASS** | Live loop inspection (`0` `m_te` refs inside training loop). |
| 8 | Fluent `.dat` section `3302` convergence disclosed honestly | **PASS** | `1,210` iters (`cont=0.2464`, `energy=0.0698`, empty `cl-1/cd-1` monitor lists). |
| 9 | Unfavorable metrics & negative findings preserved unmodified | **PASS** | Stage 2 `u* R²=0.9051` > Full P6 `0.2569`; high PDE tail RMS residuals disclosed. |
| 10 | Revised PDF visually inspected page-by-page & Excel formulas active | **PASS** | All pages rendered & verified; `=SUM`, `=IF`, and physical constant formulas live in XLSX. |
