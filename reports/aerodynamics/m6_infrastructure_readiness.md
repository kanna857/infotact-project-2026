# AeroTwin M6 — Infrastructure Readiness Gate Report

**Project:** AeroTwin — Unified Aerodynamic and Thermal Digital Twin Platform  
**Active Workspace:** `c:\Users\dhanu\Downloads\infotact-project-2026-main\infotact-project-2026-main` *(requested path `C:\Users\padma\OneDrive\Desktop\INFOTECH` absent on host)*  
**Assessment Date:** `2026-12-14` (`NO TRAINING`, `NO CODE EDITS`, `NO TEST-PARTITION ACCESS`)  
**Overall M6 Training Readiness Gate:** **`BLOCKED`** *(Missing raw `.cas`/`.dat` & processed CSV on disk, CPU-only `torch==2.10.0+cpu`, and no NVIDIA CUDA GPU on this host.)*

---

## 1. Readiness Gate Matrix (Requirements 1–9)

| # | Requirement | Observed Evidence | Gate Result |
|---:|---|---|---|
| **1** | **Original Fluent `.cas` & `.dat` Files** | `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` (`False`) and `.dat` (`False`) absent in workspace (gitignored); recursive search of `%USERPROFILE%\Downloads` and `%USERPROFILE%\Desktop` returned `0` matches. | **`BLOCKED`** |
| **2** | **CSV Restoration Pipeline (`src/data/extract_naca0012.py`)** | `extract_naca0012.py` + pure-Python `fluent_reader.py` intact and require no ANSYS Fluent/`vtk`; `build_baseline_pipeline()` also requires `.cas` (section `3013`, zone `11`) for cell adjacency edges. Blocked solely by missing raw `.cas`/`.dat`. | **`BLOCKED`** *(Code ready; raw inputs missing)* |
| **3** | **CSV Schema, Row Count, Missing Values & Provenance** | `datasets/processed/naca0012_cell_data.csv` absent on disk (`False`). Tracked metadata (`dataset_summary.json`, `naca0012_m03_aoa10_metadata.json`) documents `593,208` rows, `10` SI columns (`x, y, p, u, v, T, rho, mu_lam, nut, mu_t`), `0` NaNs/Infs/duplicates, and SHA-256 checksums (`3D37A19D...` for CSV; `6904FB70...` `.cas`; `DB48E2C1...` `.dat`). | **`BLOCKED`** *(Metadata verified; CSV missing on disk)* |
| **4** | **Python, PyTorch & CUDA Environment** | Python `3.13.3` (`C:\Users\dhanu\AppData\Local\Programs\Python\Python313\python.exe`), `torch==2.10.0+cpu` (`torch.version.cuda=None`, `cuda_available=False`, `device_count=0`). | **`BLOCKED`** *(CPU-only PyTorch build)* |
| **5** | **Compatible NVIDIA GPU Availability** | `Win32_VideoController` detects `Intel(R) UHD Graphics` only (`128 MiB` adapter RAM, driver `31.0.101.5186`); `nvidia-smi` not found (`False`). | **`BLOCKED`** *(No NVIDIA GPU hardware)* |
| **6** | **M6 Experiment Config Train/Val Paths** | All 5 configs (`m6_00`–`m6_04`) specify `allowed_splits=["train", "val"]` and valid `reference_checkpoint` (`m6_00` -> `exp_19B_data_weight_w20/best_val_model.pt` exists, SHA-256 `CA4CC547...`). Config structure is valid, while target CFD data files in `datasets/` are currently absent. | **`PARTIAL`** *(Config & ckpt paths `PASS`; CFD data files `BLOCKED`)* |
| **7** | **Sealed Task 18 Test-Partition Protection** | All 5 M6 configs/manifests enforce `allowed_splits=["train", "val"]`, `test_partition_sealed=True`, `test_partition_accessed=False`; `SealedTestBundleProxy` raises `PermissionError` on any non-`train`/`val` access. | **`PASS`** |
| **8** | **Disk Space & Checkpoint Storage Requirements** | `C:\` has **`156.5 GB` free** (`319.1 GB` used). Restoring raw `.cas`/`.dat` (`~131.3 MB`) + CSV (`~118.7 MB`) + 5 M6 runs (`~2.05 MB` × 2 checkpoints/run + logs/plots $\approx 30\text{–}50\text{ MB}$) needs **`< 0.35 GB`**. | **`PASS`** |
| **9** | **Dependency Audit (`requirements.txt` & Optional)** | Core installed: `torch==2.10.0`, `numpy==2.4.2`, `pandas==3.0.1` *(exceeds `<3.0.0` pin)*, `scipy==1.17.1`, `sympy==1.14.0`, `matplotlib==3.10.8`, `fastapi==0.132.0`, `uvicorn==0.41.0`, `pydantic==2.12.5`, `httpx==0.28.1`, `pytest==9.1.1`. Missing: `pyvista`, `plotly`, `vtk`, `meshio`, `trimesh`, `jupyterlab`, `notebook`, `ipykernel`, `deepxde`, CUDA `torch`. | **`PARTIAL / BLOCKED`** *(No CUDA wheel; optional 3D/notebook pkgs missing; `pandas` `3.0.1` vs `<3.0.0`)* |

---

## 2. Detailed Environment & Data Verification

### 2.1 Raw CFD & CSV Provenance Details (From `datasets/processed/dataset_summary.json`)
- **Required Raw Inputs (Currently Missing from `datasets/raw/`):**
  - `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` (`31,098,827` bytes, SHA-256 `6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163`)
  - `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat` (`100,231,100` bytes, SHA-256 `DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD`)
- **Restorable Output Target:**
  - `datasets/processed/naca0012_cell_data.csv` (`118,683,398` bytes, `593,208` rows × `10` columns `["x", "y", "p", "u", "v", "T", "rho", "mu_lam", "nut", "mu_t"]`, SHA-256 `3D37A19DBD85F4426E1AEA4E36E4961DABBDB228B685F39CA209795955E27328`).
- **Restoration Capability:** `src/data/extract_naca0012.py` invokes `src/data/fluent_reader.py` directly on the `.cas`/`.dat` pair using pure Python/NumPy without requiring ANSYS Fluent, `vtk`, or `meshio`. Both `.cas` and `.dat` are required because `src/data/spatial_split.py` (`read_interior_cell_edges`) parses cell-connectivity edges from `.cas` section `3013` (zone `11`).

### 2.2 M6 Experiment Configuration & Sealed-Test Verification
All five directories under `results/experiments/` (`m6_00_baseline_w20`, `m6_01_balanced_field_scaling`, `m6_02_multiregion_collocation`, `m6_03_pde_reweight_cosine_lr`, `m6_04_extended_gpu_schedule`) were verified:
- `allowed_splits == ["train", "val"]`
- `test_partition_sealed == True`, `test_partition_accessed == False`
- `require_cuda == True`
- `m6_00_baseline_w20` references existing `results/experiments/task19_training_improvement/checkpoints/exp_19B_data_weight_w20/best_val_model.pt` (`CA4CC5479132673D8EEE02DB1E6147FEE641C1091DE20193E5D6C2C1CF5BE2D7`).

---

## 3. Exact Steps Required to Make M6 Training Executable

1. **Provision a CUDA-Capable Host (or GPU Environment):**
   - Run on a machine with a compatible NVIDIA GPU (`nvidia-smi` functional) and install a CUDA-enabled PyTorch wheel matching the host CUDA driver (e.g., `pip install torch --index-url https://download.pytorch.org/whl/cu12x`), confirming:
     ```powershell
     python -c "import torch; assert torch.cuda.is_available(), 'CUDA required'"
     ```
2. **Align Python Data Dependencies:**
   - Install/pin `pandas<3.0.0` (per `requirements.txt`, since the current host has `pandas==3.0.1`), and optionally install `pyvista`, `plotly`, `vtk`, `meshio`, `jupyterlab`, `notebook`, `ipykernel` if interactive 3D/notebook inspection is needed:
     ```powershell
     pip install -r requirements.txt
     ```
3. **Restore the Raw Fluent `.cas` and `.dat` Files:**
   - Copy the original `NACA_0012_M03_AoA10_static_C0435.cas` and `NACA_0012_M03_AoA10_static_C0435.dat` from `NACA 0012_M03_AoA10.zip` (or the original `INFOTECH/datasets/raw/` workspace) into `datasets/raw/` and verify their SHA-256 checksums (`6904FB70...` and `DB48E2C1...`).
4. **Restore `datasets/processed/naca0012_cell_data.csv` Using the Existing Pipeline:**
   - Run the existing extraction script from the repository root and verify the output SHA-256 (`3D37A19DBD85F4426E1AEA4E36E4961DABBDB228B685F39CA209795955E27328`) and `593,208` row count:
     ```powershell
     python -m src.data.extract_naca0012
     ```
5. **Verify Baseline Data Split & Dry-Run Safeguards (Still Zero Training):**
   - Run `tests/data/` and `tests/training/test_dry_run_integration.py` (using `train` only / `SealedTestBundleProxy`) to confirm `train` (`491,506`), `val` (`39,290`), `buffer` (`11,507`), and sealed `test` (`50,905`, `labels_sha256 = B328716168FCB59C02730F465B34061C9E086A12C44D8E40B22FEC8B69EC6F3B`) reconstruct bit-identically.
6. **Execute M6 Controlled Runs (`m6_00` $\rightarrow$ `m6_04`) Strictly on `train` / `val`:**
   - Once steps 1–5 pass, implement/invoke a `SealedTestBundleProxy`-guarded runner reading `results/experiments/m6_*/experiment_config.json` (plus GPU `float64`/`float32` Task 10 precision audit) without touching the sealed Task 18 `test` partition or overwriting Task 17/19 checkpoints.
