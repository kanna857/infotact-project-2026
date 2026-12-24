# AeroTwin — Final Figure Catalog

All figures listed below were generated directly from verified scripts and visually inspected. File paths are relative to `C:\Users\dhanu\OneDrive\Desktop\dataset area\`.

| ID | File Path | Stage | Description & Purpose in Manuscript |
|---|---|---|---|
| F1 | `AeroTwin_Complete_Dataset/visualizations/airfoil_geometry.png` | Stage 1 | 3-panel domain (~150c radius), near-field mesh topology, and NACA 0012 wall geometry (`extrados` zone 12, `intrados` zone 13, `AoA=10°`). |
| F2 | `AeroTwin_Complete_Dataset/visualizations/pressure_contour.png` | Stage 1 | Exact CAS quad-mesh near-field & close-up static pressure contours (Pa). |
| F3 | `AeroTwin_Complete_Dataset/visualizations/u_velocity_contour.png` | Stage 1 | Exact CAS quad-mesh horizontal velocity `u` (m/s) showing LE deceleration & upper suction acceleration. |
| F4 | `AeroTwin_Complete_Dataset/visualizations/v_velocity_contour.png` | Stage 1 | Exact CAS quad-mesh vertical velocity `v` (m/s) revealing LE upwash spike (`v_max = 265.96 m/s`). |
| F5 | `AeroTwin_Complete_Dataset/visualizations/temperature_contour.png` | Stage 1 | Static temperature `T` (K) showing suction expansion cooling and thermal wake. |
| F6 | `AeroTwin_Complete_Dataset/visualizations/density_contour.png` | Stage 1 | Compressible density `ρ` (kg/m³) contours around airfoil. |
| F7 | `AeroTwin_Complete_Dataset/visualizations/turbulent_viscosity_contour.png` | Stage 1 | Log₁₀ turbulent dynamic viscosity `μ_t` (Pa·s) highlighting boundary layer and wake. |
| F8 | `outputs/baseline/figures/spatial_split_map.png` | Stage 2 | `6 × 12` polar-block spatially separated Train/Validation/Test partition (48/12/12 blocks, 0 overlap). |
| F9 | `outputs/baseline/figures/training_curves.png` | Stage 2 | Supervised baseline MLP train/val MSE and `ReduceLROnPlateau` LR curves (80 epochs). |
| F10 | `outputs/baseline/figures/prediction_comparison.png` | Stage 2 | Test parity hexbin plots for `u*`, `v*`, `Cp` (revealing `Tanh` wall-boundary smoothing). |
| F11 | `outputs/baseline/figures/spatial_error_maps.png` | Stage 2 | Full near-field and held-out test-block absolute error maps (`|Δu*|`, `|Δv*|`, `|ΔCp|`). |
| F12 | `outputs/pinn/figures/mut_surrogate_validation.png` | Stage 3B | Train-only frozen `μ_t*` surrogate validation on Val (`R²=0.9813`) and Test (`R²=0.8150`, Ring-4 wake). |
| F13 | `outputs/pinn/figures/individual_loss_curves.png` | Stage 3B | Phase B individual loss curves showing epoch 40→41 PDE transition jump and `grad_norm` spike. |
| F14 | `outputs/pinn/figures/cfd_vs_pinn_pressure.png` | Stage 3B | Phase B CFD vs PINN `Cp` showing LE pressure peak flattening (`|ΔCp|` 99%-clip = `2.917`). |
| F15 | `outputs/pinn/figures/cfd_vs_pinn_velocity.png` | Stage 3B | Phase B CFD vs PINN velocity fields (`u*`, `v*`). |
| F16 | `outputs/pinn/figures/physics_residual_maps.png` | Stage 3B | Phase B independent collocation PDE residual maps (`n = 20,000`). |
| F17 | `outputs/pinn/figures/spatial_error_maps.png` | Stage 3B | Phase B spatial error maps. |
| F18 | `outputs/pinn/figures/baseline_vs_pinn_comparison.png` | Stage 3B | Stage 2 vs Phase B metric comparison chart. |
| F19 | `outputs/pinn_b2/phase_b2_loss_curves.png` | Phase B.2 | P1–P4 controlled pilot validation MSE, `y`-momentum, and wall no-slip loss curves. |
| F20 | `outputs/pinn_b2/phase_b2_pressure_comparison.png` | Phase B.2 | LE `Cp` peak preservation across CFD and controlled pilots P1–P4. |
| F21 | `outputs/pinn_b2/phase_b2_wall_residuals.png` | Phase B.2 | Chordwise wall no-slip slip and summary bar chart (Phase B vs P1–P4). |
| F22 | `outputs/pinn_b2/phase_b2_p5_p6_comparison.png` | Phase B.2 | P5 (no Fourier) vs P6 (`freqs=(0.5, 1.0)`) validation curves, grad norms, `Cp R²` bar chart, LE zoom. |
| F23 | `outputs/pinn_b2_full/figures/loss_curves.png` | B.2 Full | Full P6 training/val data, Huber PDE, Val Ring-4 wake/wall monitors, grad norm & LR schedule. |
| F24 | `outputs/pinn_b2_full/figures/cfd_vs_pinn_pressure.png` | B.2 Full | Full P6 CFD vs PINN `Cp` (`|ΔCp|` 99%-clip improved from `2.917 → 1.021`). |
| F25 | `outputs/pinn_b2_full/figures/cfd_vs_pinn_velocity.png` | B.2 Full | Full P6 CFD vs PINN `u*`, `v*` fields. |
| F26 | `outputs/pinn_b2_full/figures/spatial_error_maps.png` | B.2 Full | Full P6 near-field and held-out test-block absolute error maps. |
| F27 | `outputs/pinn_b2_full/figures/physics_residual_maps.png` | B.2 Full | Full P6 independent collocation residual maps (`n = 20,000`, exact algebraic `R_EOS = 0`). |
| F28 | `outputs/pinn_b2_full/figures/four_way_comparison.png` | B.2 Full | 4-way comparison: Stage 2 Baseline vs Phase B vs P6 20-ep Pilot vs Full Phase B.2 P6. |

*Embedded directly inside `aerotwin_research_paper.docx` / `.pdf`:* F1, F8, F12, F20, F23, F24, F25, F27, and F28.
