# AeroTwin — Final Reproducibility Checklist

| # | Reproducibility Item | Status | Verification Evidence |
|---:|---|:---:|---|
| 1 | Raw ANSYS Fluent 16.2 `.cas` & `.dat` archived with SHA-256 checksums | **PASS** | `AeroTwin_Complete_Dataset/metadata/sha256_checksums.json` (live re-hash matched 6/6 files). |
| 2 | Exact 593,208-cell CSV & Parquet datasets bit-exact vs Fluent binary | **PASS** | `0.000e+00` max abs error with `float_precision="round_trip"`; `0` NaN/Inf/duplicates. |
| 3 | Nondimensionalization constants & formulas fully documented | **PASS** | `reports/pinn_mathematical_formulation.md` & `AeroTwin_Complete_Dataset/metadata/variable_definitions.json`. |
| 4 | Deterministic random seeds recorded across Python/NumPy/PyTorch | **PASS** | `SEED = 42` in all training configs (`outputs/*/logs/training_config.json`). |
| 5 | Software & hardware versions archived | **PASS** | Python `3.13.3`, PyTorch `2.10.0+cpu`, NumPy `2.4.2`, Pandas `3.0.1`, scikit-learn `1.9.0`, Matplotlib `3.10.8`, 4 CPU cores, no CUDA GPU. |
| 6 | Spatially separated partition manifest frozen & reused identically | **PASS** | `outputs/baseline/logs/training_config.json` (`6×12` polar blocks: `417,074` / `91,748` / `84,386`, 0 overlap). |
| 7 | Zero test-data leakage (scalers, surrogate, LR, early stop, best ckpt) | **PASS** | Verified by live code audit (`[]` test-mask references in training loops). |
| 8 | All scalers & normalization stats stored inside model checkpoints | **PASS** | Stored in `best_model.pth` for Stage 2, Phase B, `mut_surrogate.pth`, and Full Phase B.2 P6. |
| 9 | Independent collocation points verified outside airfoil polygon | **PASS** | `matplotlib.path.Path.contains_points` = `0` interior points (`60k` train bank, `20k` eval bank). |
| 10 | Full epoch-by-epoch training histories saved as CSV | **PASS** | `training_history.csv` saved for Stage 2 (`80` rows), Phase B (`75`), P1–P6 (`20` each), Full P6 (`57`). |
| 11 | Best checkpoints & intermediate snapshots preserved without overwrites | **PASS** | Separate directories: `outputs/baseline/`, `outputs/pinn/`, `outputs/pinn_b2/`, `outputs/pinn_b2_full/`. |
| 12 | All cited references independently verified (no fabricated citations) | **PASS** | All 9 references verified via web search for authors, venue, year, volume/pages, and DOI/arXiv ID. |
| 13 | Negative/trade-off results and CFD limitations honestly disclosed | **PASS** | Stage 2 > Full P6 on Test accuracy; high PDE tail RMS residuals; omitted SA transport & curvature correction; DAT residual ratios reported. |
| 14 | No automatic submission performed | **PASS** | Manuscript generated locally for author review only. |
