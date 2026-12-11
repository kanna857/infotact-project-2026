# AeroTwin — Verification Task 10: GPU Environment and Reproducibility Audit

**Project Root:** `INFOTECH`  
**Audit Date:** December 10, 2026  
**Scope:** Complete environment, GPU/CUDA compatibility, deterministic execution, float32/float64 AD sensitivity, memory/runtime smoke benchmarks, and verification test-suite execution. No neural-network architectures were created, no packages were modified or silently installed, and no PINN training was started.

---

## 1. System Configuration

| Component | Verified Value |
|---|---|
| Operating System | `Windows-11-10.0.26300-SP0` (`AMD64`, Release `11`) |
| Logical CPU Cores | `12` |
| Total Physical RAM | `16,876,888,064` bytes (`15.72 GiB`) |
| Python Version | `3.14.0` (`MSC v.1944 64 bit (AMD64)`) |
| Python Executable | `C:\Python314\python.exe` |
| Display / Integrated Graphics | `Intel(R) Iris(R) Xe Graphics` (`AdapterRAM = 2.0 GiB`, driver `32.0.101.6790`) |
| NVIDIA GPU / Driver | **None detected** (`nvidia-smi` failed with `[WinError 2] The system cannot find the file specified`) |

---

## 2. Python & Package Versions vs. [`requirements.txt`](../requirements.txt)

Auditing the active environment (`310` frozen packages via `pip list --format=freeze`) against [`requirements.txt`](../requirements.txt) and [`project_scope.md`](../project_scope.md):

| Package | Required (`requirements.txt` / Scope) | Active Environment Status | Notes |
|---|---|---|---|
| `torch` | `>=2.6.0` | **`2.13.0+cpu`** | CPU-only build (no CUDA toolkit bundled) |
| `numpy` | `>=2.0.0` | **`2.4.4`** | Satisfied |
| `scipy` | `>=1.14.0` | **`1.17.1`** | Satisfied |
| `sympy` | *(used in MMS verification)* | **`1.14.0`** | Installed and verified |
| `pytest` | *(used in automated test suites)* | **`9.1.1`** | Installed (`pytest-asyncio==1.4.0`) |
| `pandas` | `>=2.2.0,<3.0.0` | **`2.3.3`** | Satisfied |
| `matplotlib` | `>=3.9.0` | **`3.11.0`** | Satisfied |
| `psutil` | *(system memory audit)* | **`7.2.2`** | Installed |
| `jupyterlab` / `notebook` / `ipykernel` | `>=4.0` / `>=7.0` / `>=6.29` | **`4.5.5` / `7.5.4` / `7.2.0`** | Satisfied |
| `pyvista` | `>=0.44.0` | **NOT INSTALLED** | `pyvista-validation==0.2.2` present without `pyvista` |
| `vtk` | `>=9.4.0` | **NOT INSTALLED** | Optional for Fluent VTK reader (custom NumPy reader is used instead) |
| `plotly` | `>=5.20.0` | **NOT INSTALLED** | Required only when interactive HTML/Plotly 3D dashboards are built |
| `meshio` | `>=5.3.5` | **NOT INSTALLED** | Optional; `.cas/.dat` parser in `src/data/` does not depend on it |
| `mlflow` | *(proposed in `project_scope.md`)* | **NOT INSTALLED** | Missing if experiment tracking via MLflow is desired later |

- **Python Version Note:** [`project_scope.md`](../project_scope.md) originally proposed Python `3.11`, while this workstation uses Python `3.14.0` (consistent with the note inside [`requirements.txt`](../requirements.txt)).
- **Missing Dependencies Summary:** All packages required for `src/physics/`, `src/data/`, and core `pytest` workflows are installed; 3D interactive visualization (`pyvista`, `plotly`, `vtk`) and `mlflow` remain uninstalled.

---

## 3. GPU, CUDA, and cuDNN Status

| Check | Result |
|---|---|
| `torch.cuda.is_available()` | **`False`** |
| `torch.version.cuda` | **`None`** |
| `torch.backends.cudnn.is_available()` | **`False`** (`version = None`) |
| `torch.cuda.device_count()` | **`0`** |
| **Distinction: CPU vs. GPU Readiness** | **CPU compute/AD readiness PASSES**; **NVIDIA GPU / CUDA acceleration is NOT AVAILABLE** on this machine (no discrete NVIDIA hardware and `torch==2.13.0+cpu` wheel installed). |

### PyTorch GPU-Specific Tests
Because CUDA is unavailable (`device_count == 0`), **all GPU-specific tests are marked `NOT VERIFIED`**:
- CUDA tensor allocation: **NOT VERIFIED**
- CUDA float32 / float64 operations & matrix multiplication: **NOT VERIFIED**
- CUDA automatic differentiation (1st/2nd derivatives, backpropagation): **NOT VERIFIED**
- CUDA synchronization & GPU peak memory allocation/release: **NOT VERIFIED**

---

## 4. Determinism & Reproducibility Audit (CPU)

Executed with fixed seeds across Python `random`, `numpy.random`, `torch.manual_seed(123)`, and `torch.use_deterministic_algorithms(True)` evaluating identical analytical `src/physics/` PDE operators (`N = 2,048` points) and `128×64 @ 64×128` matrix multiplication twice independently:

| Precision | Deterministic Mode Enabled | Continuity Bitwise Equal | X-Mom Bitwise Equal | Y-Mom Bitwise Equal | Energy Bitwise Equal | MatMul Bitwise Equal | Max Diff |
|---|---|---|---|---|---|---|---|
| **`float64` (CPU)** | `True` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | `0.0` |
| **`float32` (CPU)** | `True` | **`True`** | **`True`** | **`True`** | **`True`** | **`True`** | `0.0` |

- **Caveats / Nondeterministic Boundary:**
  - Single-machine CPU execution under `torch.use_deterministic_algorithms(True)` achieved bitwise equality for these operators.
  - GPU `cuDNN` benchmarking, CUDA `atomicAdd` reductions, cross-architecture CPU-vs-GPU bitwise determinism, and multi-worker `DataLoader` non-determinism are **NOT VERIFIED** here.

---

## 5. Float32 vs. Float64 Sensitivity & AD Checks (CPU)

Evaluating normalized dimensionless PDE residuals (`scale_si_to_nondim=True`) on `N = 4,096` analytical interior points (`y in [1e-4, 0.35] m`, smooth fields, fixed seed `42`):

| PDE Operator | `max_abs_diff` (`f32` vs `f64`) | `mean_abs_diff` | `rel_l2_diff` | Finite AD `coords` Gradients? |
|---|---:|---:|---:|---|
| Continuity | `4.439e-08` | `8.338e-09` | `7.409e-08` | **Yes** |
| X-Momentum | `6.336e-08` | `1.193e-08` | `9.800e-08` | **Yes** |
| Y-Momentum | `5.636e-08` | `1.097e-08` | `8.566e-08` | **Yes** |
| Total Energy | `6.597e-08` | `1.311e-08` | `1.053e-07` | **Yes** |

- **Precision Recommendation:** On smooth $y \ge 10^{-4}\ \text{m}$ interior points, normalized `float32` second-order AD residuals match `float64` within `~10⁻⁷`. However, near sub-nanometer airfoil walls ($d \in [1.78\times 10^{-10}, 10^{-6}]\ \text{m}$) or stiff boundary-layer gradients, `float32` truncation can degrade second derivatives; keeping `float64` validation runs (or mixed/L-BFGS `float64` refinement if moved to GPU with full FP64 support) is recommended.

---

## 6. Memory & Computational Smoke Benchmarks (CPU, No NN / No Optimizer)

Evaluated forward PDE residual computation (`continuity`, `mom_x`, `mom_y`, `energy`, Sutherland, SA closure) plus backward AD gradient propagation (`torch.autograd.grad` back to `coords`) across three batch sizes:

| Batch Size ($N$) | Precision | Runtime [`s`] | Coords Tensor [`KB`] | Process RSS Before [`MB`] | Process RSS After [`MB`] | RSS Delta [`MB`] | Finite Grads | OOM Errors |
|---:|---|---:|---:|---:|---:|---:|---|---|
| `4,096` | `float32` | `0.220` | `32.0` | `315.86` | `296.46` | `-19.39` | `True` | `0` |
| `4,096` | `float64` | `0.220` | `64.0` | `296.60` | `301.11` | `+4.51` | `True` | `0` |
| `16,384` | `float32` | `0.253` | `128.0` | `301.11` | `322.73` | `+21.62` | `True` | `0` |
| `16,384` | `float64` | `0.420` | `256.0` | `322.75` | `333.04` | `+10.29` | `True` | `0` |
| `65,536` | `float32` | `0.966` | `512.0` | `333.04` | `306.30` | `-26.74` | `True` | `0` |
| `65,536` | `float64` | `1.344` | `1024.0` | `306.55` | `339.17` | `+32.61` | `True` | `0` |

*(Negative RSS deltas reflect OS/GC page reclamation between iterations; CPU memory headroom (`15.72 GiB` total) handled `65,536`-point 2nd-order AD passes easily in `< 1.35 s` without memory pressure.)*

---

## 7. Independent Execution of Physics, MMS & Data Verification Suites

All three suites were executed sequentially and independently from `C:\Users\padma\OneDrive\Desktop\INFOTECH`:

| Suite & Exact Command | Result | Duration | Exit Code |
|---|---|---:|---:|
| `C:\Python314\python.exe -m pytest tests/physics -v` | **`27 passed`** (`0 failed, 0 skipped`) | `10.20s` | `0` |
| `C:\Python314\python.exe -m pytest tests/mms -v` | **`15 passed`** (`0 failed, 0 skipped`) | `20.50s` | `0` |
| `C:\Python314\python.exe -m pytest tests/data -v` | **`7 passed`** (`0 failed, 0 skipped`) | `20.23s` | `0` |

*(Total modular verification tests passing on this CPU environment: **`49 / 49`**.)*

---

## 8. Limitations & Category Verdicts

| Audit Category | Verdict | Rationale |
|---|---|---|
| CPU Environment, Python & Core Math Packages | **PASS** | Python `3.14.0`, `torch 2.13.0+cpu`, `numpy 2.4.4`, `scipy 1.17.1`, `sympy 1.14.0`, `pytest 9.1.1` verified. |
| GPU Hardware & CUDA / cuDNN Readiness | **NOT VERIFIED / UNAVAILABLE** | Workstation has integrated Intel Iris Xe graphics only; no NVIDIA GPU, `nvidia-smi` absent, `torch.cuda.is_available() == False`. |
| PyTorch GPU Tensor / AD / Memory Checks | **NOT VERIFIED** | Cannot execute without CUDA hardware and a CUDA-enabled PyTorch build. |
| CPU Determinism & Bitwise Reproducibility | **PASS (CPU ONLY)** | Bitwise identical residuals and matmul under `torch.use_deterministic_algorithms(True)` and fixed seeds (`float32` & `float64`). |
| Float32 vs Float64 AD Consistency & CPU Memory | **PASS** | Normalized AD discrepancies `~7.4e-8`–`1.05e-7` (`N=4,096`); `0` OOMs up to `65,536` points (`<= 339 MB` RSS, `<= 1.344 s`). |
| Physics, MMS & Data Suite Compatibility | **PASS** | Independent runs passed all `27/27`, `15/15`, and `7/7` tests cleanly (`exit code 0`). |
| Visualization / Tracking Package Completeness | **PARTIAL / MISSING OPTIONAL DEPS** | `pyvista`, `vtk`, `plotly`, `meshio`, and `mlflow` are not installed; re-check before 3D UI/tracking phases. |
