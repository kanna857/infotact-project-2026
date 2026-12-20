# AeroTwin M6 — Final CFD Dataset Recovery Investigation Report

**Project:** AeroTwin — Unified Aerodynamic and Thermal Digital Twin Platform  
**Active Workspace:** `c:\Users\dhanu\Downloads\infotact-project-2026-main\infotact-project-2026-main`  
**Investigation Date:** `2026-12-14`  
**Mode:** Strictly Read-Only (`NO UPLOAD/DOWNLOAD`, `NO EXTRACTION`, `NO CODE/CONFIG/CHECKPOINT EDITS`, `NO TRAINING`, `NO TEST-PARTITION ACCESS`, `NO GIT COMMIT/PUSH`)  
**Final Verdict:** **`DATASET_NOT_FOUND`**

---

## 1. Executive Summary

A comprehensive, read-only second-pass forensic recovery investigation across all local volumes, Windows Recycle Bin, OneDrive sync roots, browser download databases, alternate `C:\` project/dataset folders, `106` local archive files, and repository provenance metadata confirms that **neither the original Fluent `.cas`/`.dat` files, `NACA 0012_M03_AoA10.zip`, nor `naca0012_cell_data.csv` exist anywhere on this host.**

Existing transfer provenance cleanly explains why: this machine downloaded the source repository directly from GitHub (`https://codeload.github.com/kanna857/infotact-project-2026/zip/refs/heads/main`, `42,792,872` bytes), where [.gitignore](../../.gitignore) explicitly excluded the `>100 MB` CFD files (`*.cas`, `*.dat`, `datasets/raw/`, `datasets/processed/naca0012_cell_data.csv`) present only on the original authoring host (`C:\Users\padma\OneDrive\Desktop\INFOTECH`).

---

## 2. Investigation Coverage & Findings (Items 1–7)

### 2.1 Windows Recycle Bin (Read-Only Shell COM Inspection)
- **Inspected:** `Shell.Application` `NameSpace(10)` (`276` total items).
- **Checks Performed:** Filename/original-path pattern matching (`NACA`, `0012`, `C0435`, `infotact`, `INFOTECH`, `aerotwin`, `.cas`, `.dat`, `.zip`, `.csv`) and inspection of all `25` items `> 10 MB` (e.g., `S1GFloods`, `Sen1Floods11`, `CYCLONE-X`, `ch2_ohr_ncp...`, `n8n-master`, `EpicInstaller`, personal media).
- **Result:** **0 matches** (`0` deleted CFD archives, `.cas`, `.dat`, or `.csv` files in Recycle Bin).

### 2.2 OneDrive & Locally Synchronized Folders
- **Inspected Registry & Filesystem:** `HKCU:\Software\Microsoft\OneDrive\Accounts\*` lists a single synced account (`dhanushpadma1@gmail.com` at `C:\Users\dhanu\OneDrive`).
- **User Profiles Present (`C:\Users\`):** `dhanu`, `Public`, `WsiAccount`, `defaultuser100000*` (`C:\Users\padma` does not exist on this system).
- **Result:** **0 matches** across `C:\Users\dhanu\OneDrive` (`Desktop`, `Documents`, `Downloads`, project subfolders).

### 2.3 Other Accessible Drives (`D:`, `E:`, External Storage)
- **Inspected:** `Get-Volume` & `Get-PSDrive -PSProvider FileSystem`.
- **Volumes Found:** Only fixed volume `C:\` (`Windows`, `510.67 GB` total, `~156.5–161.8 GB` free) plus an unlettered recovery/system partition (`1.14 GB`). **Zero** `D:`, `E:`, or external USB/network drives are mounted.
- **Result:** **No alternate drives available.**

### 2.4 Browser Download Directories & Download Metadata
- **Chrome (`C:\Users\dhanu\AppData\Local\Google\Chrome\User Data\Default\History`, read-only immutable SQLite query):**
  - Matched entry: `C:\Users\dhanu\Downloads\infotact-project-2026-main.zip` downloaded from `https://github.com/kanna857/infotact-project-2026` (`42,792,872` bytes).
  - **0** download records matching `NACA`, `C0435`, `.cas`, or `.dat`.
- **Microsoft Edge (`Edge\User Data\Default\History`):** **0** matching download entries.
- **NTFS `Zone.Identifier` ADS on `C:\Users\dhanu\Downloads\infotact-project-2026-main.zip`:**
  - `CreationTimeUtc`: `2026-12-14 14:19:19Z`
  - `HostUrl`: `https://codeload.github.com/kanna857/infotact-project-2026/zip/refs/heads/main`
  - `ReferrerUrl`: `https://github.com/`

### 2.5 Project Backups & Alternate Directories on `C:\`
Audited all non-OS top-level `C:\` folders:
- `C:\Batch3-SCI` — Brain MRI images (`Glioma`, `Healthy`, `Meningioma`, `Pituitary`).
- `C:\DATASET1` — Plant leaf disease images (`Blight`, `Common_Rust`, `Gray_Spot`, `Healthy`).
- `C:\datasets` — `final_1000_dataset` (Corn/Potato/Tomato leaf images).
- `C:\NAMSS-Net` — `Sen1Floods11` satellite flood dataset & CSV splits.
- `C:\Projects\SANVI-Manneguda` — Next.js web project.
- `C:\tmp` — `jetski_recording_*` screenshots.
- **Result:** **0** AeroTwin/NACA0012 backups or raw/processed CFD copies found.

### 2.6 Unrelated & Candidate Archive Inspection (Without Extraction)
Scanned `106` local archive files across `Downloads`, `Desktop`, `Documents`, and `OneDrive` via `zipfile.ZipFile.infolist()`, checking entry filenames and exact byte sizes (`31,098,827`, `100,231,100`, `118,683,398`, `92,382,264`):

| Archive Path (Representative Large & Candidate Archives) | Archive Size (bytes) | Entries | CFD / NACA0012 / Exact-Size Hits |
|---|---:|---:|---|
| `C:\Users\dhanu\Downloads\infotact-project-2026-main.zip` | `42,792,872` | `432` | Metadata/code refs only (`0` `.cas`, `.dat`, or `.csv` payload files) |
| `C:\Users\dhanu\Downloads\skin.zip` | `9,768,163,978` | `25,335` | `0` hits |
| `C:\Users\dhanu\OneDrive\Desktop\skin.zip` | `2,764,880,718` | `8,009` | `0` hits |
| `C:\Users\dhanu\Downloads\S1GFloods (1).zip` / `S1.zip` | `700,365,939` / `700,002,019` | `16,084` | `0` hits |
| `C:\Users\dhanu\OneDrive\Desktop\BATCH-01_DATASET.zip` | `310,049,399` | `18,019` | `0` hits |
| `C:\Users\dhanu\Downloads\research-agent-main.zip` | `235,470,480` | `37,879` | Unrelated `fluentd` skill files only (`0` CFD hits) |
| `C:\Users\dhanu\Downloads\DATASET2-*.zip` (4 files) & `OneDrive\Desktop\liver\DATASET2-*.zip` | `202,651,230–202,657,505` | `11,500` | `0` hits |
| `C:\Users\dhanu\Downloads\final_1000_dataset*.zip` & `OneDrive\Desktop\final_1000_dataset.zip` | `174,261,007` | `8,518` | `0` hits |
| `C:\Users\dhanu\Downloads\archive.zip` | `69,155,672` | `1` | `0` hits |
| `C:\Users\dhanu\Downloads\Mern*.zip` (2 files) | `57,421,798` | `18,018` | `0` CFD hits (`lib.es*.d.ts` substring only) |
| `C:\Users\dhanu\Downloads\Photos-1-001.zip` | `27,067,226` | `9` | `0` hits |
| `C:\Users\dhanu\Downloads\1.zip` | `18,327,824` | `25` | `0` hits |
| Remaining `89` smaller ZIPs / `.pack.gz` webpack caches | `< 5 MB` | — | `0` hits |

### 2.7 Repository Provenance Logs & Expected Checksums
From [naca0012_m03_aoa10_metadata.md](../../datasets/metadata/naca0012_m03_aoa10_metadata.md), [naca0012_m03_aoa10_metadata.json](../../datasets/metadata/naca0012_m03_aoa10_metadata.json), [dataset_inspection_report.md](../../docs/dataset_inspection_report.md), [dataset_extraction_report.md](../../docs/dataset_extraction_report.md), and [week1_progress_report.md](../../docs/week1_progress_report.md):
- **Original Archive Origin:** `C:\Users\padma\Downloads\NACA 0012_M03_AoA10.zip` (`92,382,264` bytes), extracted to `C:\Users\padma\Downloads\NACA 0012_M03_AoA10\` on the original authoring PC (`padma`), with Fluent autosave internal path `C:\Users\m.aguirre.ISAE.FR\Desktop\Fluent AoA 10\NACA_0012_M03_AoA10_static_C0435`.
- **GitHub Origin:** `kanna857/infotact-project-2026.git` (correctly `.gitignore`d the `>100 MB` CFD files).
- **Expected Targets & Checksums:**
  - `datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas` — `31,098,827` bytes | SHA-256 `6904FB70BB8F6B3008E1F27D446946B3EDC8AEED30A5695120A2B099BAAED163`
  - `datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat` — `100,231,100` bytes | SHA-256 `DB48E2C10955DE1A17F3A40C38492E8FFCFF81B77E0EBDE5E800E029186D34AD`
  - `datasets/processed/naca0012_cell_data.csv` — `118,683,398` bytes (`593,208` rows × `10` columns) | SHA-256 `3D37A19DBD85F4426E1AEA4E36E4961DABBDB228B685F39CA209795955E27328`

---

## 3. Recommended Exact External Recovery Action

Because no copy exists locally on this machine (`dhanu`), perform the following external recovery steps (preferring a CUDA-capable GPU host if executing M6 training):

1. **Retrieve `NACA 0012_M03_AoA10.zip` (`92,382,264` bytes)** — or the extracted `.cas`/`.dat` pair — directly from the original authoring machine/account (`C:\Users\padma\Downloads\NACA 0012_M03_AoA10.zip` or `C:\Users\padma\OneDrive\Desktop\INFOTECH\datasets\raw\`) or the project mentor's shared dataset storage (e.g., Google Drive / OneDrive / institutional share).
2. **Place the raw files under `datasets/raw/`** and verify both SHA-256 checksums (`6904FB70...` for `.cas`, `DB48E2C1...` for `.dat`).
3. **Regenerate `datasets/processed/naca0012_cell_data.csv`** cleanly via:
   ```powershell
   python -m src.data.extract_naca0012
   ```
   and confirm `593,208` rows and SHA-256 `3D37A19DBD85F4426E1AEA4E36E4961DABBDB228B685F39CA209795955E27328`.

---

## 4. Final Status

**`DATASET_NOT_FOUND`**
