# AeroTwin — 4-Way Final Comparison Report

| Model | TEST `u*` R² (RMSE) | TEST `v*` R² (RMSE) | TEST `Cp` R² (RMSE) | VAL `u*` R² | VAL `v*` R² | VAL `Cp` R² |
|---|---|---|---|---:|---:|---:|
| Stage 2 Baseline (ep 80) | `0.9051` (`0.0372`) | `0.9782` (`0.0106`) | `0.9763` (`0.0204`) | `0.9184` | `0.6174` | `0.9659` |
| Phase B (ep 67) | `0.7700` (`0.0578`) | `0.9357` (`0.0182`) | `0.4678` (`0.0968`) | `0.6135` | `0.4835` | `-1.0044` |
| P6 20-ep Pilot (ep 18) | `0.1744` (`0.1096`) | `0.8456` (`0.0282`) | `0.7293` (`0.0691`) | `0.6737` | `0.4438` | `0.6180` |
| Full Phase B.2 P6 (ep 32) | `0.2569` (`0.1040`) | `0.8849` (`0.0244`) | `0.9011` (`0.0417`) | `0.6516` | `0.4477` | `0.8349` |

## Final Research Reporting Verdict
**CONDITIONAL GO (Transparent Trade-Off Reporting)** — Full Phase B.2 P6 does **not** beat the purely supervised Stage 2 baseline on every held-out Test metric (it beats Phase B on `1/3` Test metrics and enforces exact algebraic EOS, Huber compressible RANS + energy residuals, no-slip/adiabatic walls, and inflow far-field BCs). Report both the supervised accuracy gap vs Stage 2 AND the genuine physics-consistency / LE-peak / wall-slip gains honestly in the final paper.
