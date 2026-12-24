import hashlib, json, os, re
import numpy as np
import pandas as pd
import torch

WS = r"C:\Users\dhanu\OneDrive\Desktop\dataset area"
SCRATCH = r"C:\Users\dhanu\.gemini\antigravity\brain\d3dff448-a72b-45dc-ad22-6ed4f7a52cb2\scratch"

print("=== 1. LIVE SHA-256 CHECKSUM AUDIT ===")
manifest = json.load(open(os.path.join(WS, r"AeroTwin_Complete_Dataset\metadata\sha256_checksums.json")))
all_sha_ok = True
for rel, info in manifest.items():
    p = os.path.join(WS, "AeroTwin_Complete_Dataset", rel.replace("/", os.sep))
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    digest = h.hexdigest()
    sz = os.path.getsize(p)
    ok = (digest == info["sha256"]) and (sz == info["size_bytes"])
    if not ok: all_sha_ok = False
    print(f"  {rel:<52s} | sha_ok={ok} | bytes={sz:,}")
print(f"ALL SHA-256 MATCH: {all_sha_ok}")

print("\n=== 2. CHECKPOINT METADATA AUDIT ===")
ck_list = [
    ("Stage2_Baseline_best", r"outputs\baseline\checkpoints\best_model.pth"),
    ("PhaseB_best",          r"outputs\pinn\checkpoints\best_model.pth"),
    ("PhaseB_mut_surrogate", r"outputs\pinn\checkpoints\mut_surrogate.pth"),
    ("P5_pilot_best",        r"outputs\pinn_b2\P5_combined_no_fourier\best_pilot.pth"),
    ("P6_pilot_best",        r"outputs\pinn_b2\P6_low_freq_fourier\best_pilot.pth"),
    ("P6_Full_best",         r"outputs\pinn_b2_full\checkpoints\best_model.pth"),
    ("P6_Full_final",        r"outputs\pinn_b2_full\checkpoints\final_model.pth"),
]
for lbl, rel in ck_list:
    fp = os.path.join(WS, rel)
    ck = torch.load(fp, map_location="cpu", weights_only=False)
    info = {k: ck[k] for k in ["epoch", "best_epoch", "phase", "w_pde", "seed", "val_mse_scaled", "val_data_mse_scaled", "val_data_weighted", "val_cp_r2", "params", "freqs", "data_weights"] if k in ck}
    print(f"  {lbl:<22s} ({os.path.getsize(fp):>9,} B): {info}")

print("\n=== 3. P6 FULL TRAINING HISTORY AUDIT ===")
hdf = pd.read_csv(os.path.join(WS, r"outputs\pinn_b2_full\metrics\training_history.csv"))
hr = hdf[hdf["phase"] != "WARM"]
hw = hdf[hdf["phase"] == "WARM"]
min_r = hr.loc[hr["val_data"].idxmin()]
min_w = hw.loc[hw["val_data"].idxmin()]
print(f"  Total epochs recorded : {len(hdf)} (last epoch = {int(hdf['epoch'].iloc[-1])})")
print(f"  Warm-up min val_data  : ep={int(min_w['epoch'])}, val_data={min_w['val_data']:.6f}, val_cp_r2={min_w['val_cp_r2']:.4f}")
print(f"  RANS min val_data     : ep={int(min_r['epoch'])}, phase={min_r['phase']}, w_pde={min_r['w_pde']}, val_data={min_r['val_data']:.6f}, val_cp_r2={min_r['val_cp_r2']:.4f}")
print(f"  Best flagged epochs   : {list(hdf.loc[hdf['is_best'], 'epoch'])}")
print(f"  Last flagged best ep  : {int(hdf.loc[hdf['is_best'], 'epoch'].iloc[-1])}")
print(f"  Epochs after best     : {int(hdf['epoch'].iloc[-1]) - int(min_r['epoch'])} (note early stopping triggers after ep>=40 and 18 non-improving eps)")
print(f"  Global positivity     : min_rho={hdf['min_rho'].min():.4f}, min_p={hdf['min_p'].min():.4f}, min_T={hdf['min_T'].min():.4f}")
print(f"  Grad norm range       : mean=[{hdf['grad_norm'].min():.3f}, {hdf['grad_norm'].max():.3f}], max_step={hdf['grad_norm_max'].max():.3f}")
print(f"  NaN/Inf in history    : {int(hdf.isna().sum().sum())}")

print("\n=== 4. STAGE 2 PARTITION EXACTNESS & ZERO-LEAKAGE CHECK ===")
b_cfg = json.load(open(os.path.join(WS, r"outputs\baseline\logs\training_config.json")))
ring_sums = [sum(r[k] for r in b_cfg["spatial_partition"]["ring_manifest"]) for k in ["train_count", "val_count", "test_count"]]
print(f"  Stage 2 ring manifest sums: Train={ring_sums[0]:,}, Val={ring_sums[1]:,}, Test={ring_sums[2]:,}, Total={sum(ring_sums):,}")
p6_m = json.load(open(os.path.join(WS, r"outputs\pinn_b2_full\metrics\p6_full_metrics.json")))
print(f"  P6 full metrics counts    : Train={p6_m['train']['n']:,}, Val={p6_m['val']['n']:,}, Test={p6_m['test']['n']:,}")
print(f"  Exact partition match     : {ring_sums == [p6_m['train']['n'], p6_m['val']['n'], p6_m['test']['n']]}")

# Check train_p6_full.py uses m_te ONLY after training ends
src = open(os.path.join(SCRATCH, "train_p6_full.py"), encoding="utf-8").read()
loop_start = src.find("for ep in range(1, TOTAL_EPOCHS + 1):")
loop_end = src.find("torch.save(payload, FINAL_CKPT)")
loop_body = src[loop_start:loop_end]
print(f"  References to 'm_te' or 'test' inside P6 training loop: {re.findall(r'\\b(m_te|m_te_r4_all|m_te_r4_wake)\\b', loop_body)}")

# Check Word COM availability
print("\n=== 5. WORD COM PDF EXPORT CHECK ===")
try:
    import win32com.client
    w = win32com.client.DispatchEx("Word.Application")
    print(f"  Microsoft Word COM available: version {w.Version}")
    w.Quit()
except Exception as e:
    print(f"  Word COM NOT available: {e}")
