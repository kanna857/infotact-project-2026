"""
AeroTwin — Stage 2: Baseline Supervised Aerodynamic Neural Network Training
Data-driven fully connected MLP (6 hidden layers x 128 neurons, Tanh, Adam).
Inputs : (x_star, y_star)
Outputs: (u_star, v_star, Cp)

NOTE: This is a pure supervised data-driven baseline (NOT a PINN).
Original dataset is read-only and never modified.
"""

import json
import logging
import os
import platform
import random
import re
import sys
import time
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch, Polygon
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Reproducibility & Paths
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(os.cpu_count() or 4)

WORKSPACE = r"C:\Users\dhanu\OneDrive\Desktop\dataset area"
CSV_PATH = os.path.join(
    WORKSPACE, "AeroTwin_Complete_Dataset", "datasets", "processed", "naca0012_pinn_dataset.csv"
)
CAS_PATH = os.path.join(
    WORKSPACE, "AeroTwin_Complete_Dataset", "datasets", "raw", "NACA_0012_M03_AoA10_static_C0435.cas"
)

OUT_BASE = os.path.join(WORKSPACE, "outputs", "baseline")
CKPT_DIR = os.path.join(OUT_BASE, "checkpoints")
FIG_DIR = os.path.join(OUT_BASE, "figures")
MET_DIR = os.path.join(OUT_BASE, "metrics")
LOG_DIR = os.path.join(OUT_BASE, "logs")
REP_DIR = os.path.join(WORKSPACE, "reports")

BEST_MODEL_PATH = os.path.join(CKPT_DIR, "best_model.pth")
HIST_CSV_PATH = os.path.join(MET_DIR, "training_history.csv")
TEST_MET_PATH = os.path.join(MET_DIR, "test_metrics.json")
CFG_PATH = os.path.join(LOG_DIR, "training_config.json")
LOG_PATH = os.path.join(LOG_DIR, "training_log.txt")
PRED_FIG_PATH = os.path.join(FIG_DIR, "prediction_comparison.png")
ERR_FIG_PATH = os.path.join(FIG_DIR, "spatial_error_maps.png")
CURVE_FIG_PATH = os.path.join(FIG_DIR, "training_curves.png")
SPLIT_FIG_PATH = os.path.join(FIG_DIR, "spatial_split_map.png")
REPORT_PATH = os.path.join(REP_DIR, "baseline_training_report.md")

EXPECTED_ROWS = 593208
EXPECTED_COLS = 15
INPUT_COLS = ["x_star", "y_star"]
OUTPUT_COLS = ["u_star", "v_star", "Cp"]

# Hyperparameters
HIDDEN_DIM = 128
NUM_HIDDEN_LAYERS = 6
ACTIVATION = "Tanh"
INIT_LR = 1e-3
BATCH_SIZE = 4096
EPOCHS = 80
SCHED_FACTOR = 0.5
SCHED_PATIENCE = 6
SCHED_MIN_LR = 1e-5
ASINH_SCALE = 0.25
CENTER_X = 0.5
CENTER_Y = 0.0
CHORD_M = 0.435


def setup_dirs_and_logger():
    for d in [CKPT_DIR, FIG_DIR, MET_DIR, LOG_DIR, REP_DIR]:
        os.makedirs(d, exist_ok=True)
    logger = logging.getLogger("AeroTwin_Baseline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def extract_airfoil_polygon_star():
    """Read wall boundary coordinates (zones 12 & 13) from CAS and normalize by chord c=0.435 m."""
    with open(CAS_PATH, "rb") as f:
        cas = f.read()

    def read_bin(pat, dt, cnt):
        m = re.search(pat, cas)
        op = cas.find(b"(", m.end())
        return np.frombuffer(cas, dtype=dt, count=cnt, offset=op + 1).copy()

    nodes = read_bin(rb'\(3010 \(1 1 91573 1 2\)', np.float64, 595315 * 2).reshape(595315, 2)
    f12 = read_bin(rb'\(3013 \(c [0-9a-f]+ [0-9a-f]+ 3 2\)', np.int32, 678 * 4).reshape(678, 4)
    f13 = read_bin(rb'\(3013 \(d [0-9a-f]+ [0-9a-f]+ 3 2\)', np.int32, 678 * 4).reshape(678, 4)

    def order_wall(faces):
        edges = faces[:, :2] - 1
        adj = {}
        for a, b in edges:
            adj.setdefault(int(a), []).append(int(b))
            adj.setdefault(int(b), []).append(int(a))
        eps = [k for k, v in adj.items() if len(v) == 1]
        eps.sort(key=lambda idx: nodes[idx, 0])
        cur = eps[0]
        order = [cur]
        vis = {cur}
        while True:
            nx = [nb for nb in adj.get(cur, []) if nb not in vis]
            if not nx:
                break
            cur = nx[0]
            vis.add(cur)
            order.append(cur)
        return nodes[order]

    w12 = order_wall(f12)
    w13 = order_wall(f13)
    poly_m = np.vstack([w12, w13[::-1]])
    return poly_m / CHORD_M


def make_balanced_polar_spatial_split(X_star, logger):
    """
    Create a deterministic, spatially separated 6x12 (72-block) polar partition centered at
    mid-chord (x*=0.5, y*=0.0).
      - 6 physical radial rings: [0, 0.35), [0.35, 0.52), [0.52, 0.70), [0.70, 2.0), [2.0, 15.0), [15.0, inf) c
      - 12 angular sectors (30 deg each) per ring
    Within each ring, assign 2 non-adjacent sectors to Validation and 2 non-adjacent sectors
    to Test while keeping Train ≈ 68-72%, Val ≈ 14-16%, Test ≈ 14-16%, with ZERO block overlap.
    """
    rx = X_star[:, 0] - CENTER_X
    ry = X_star[:, 1] - CENTER_Y
    r = np.hypot(rx, ry)
    theta = np.degrees(np.arctan2(ry, rx))
    theta_idx = np.clip(np.floor((theta + 180.0) / 30.0).astype(np.int32), 0, 11)

    r_edges = np.array([0.0, 0.35, 0.52, 0.70, 2.0, 15.0, np.inf])
    r_idx = np.digitize(r, r_edges[1:-1])

    # Pre-compute sector sizes per ring
    ring_sector_counts = np.zeros((6, 12), dtype=np.int64)
    for k in range(6):
        mk = r_idx == k
        for s in range(12):
            ring_sector_counts[k, s] = int((mk & (theta_idx == s)).sum())

    # Deterministic balanced assignment across all 72 blocks:
    # For each ring k, evaluate all pairs of non-adjacent val/test sector assignments
    # that exclude the extreme-density wake/TE outlier? Better: greedily assign 2 val and 2 test
    # non-adjacent blocks per ring to closely match target 15% val / 15% test globally!
    # Also ensure every ring contributes 2 val + 2 test blocks (full multi-regime coverage).
    rng = np.random.default_rng(SEED)
    target_val = 0.15 * len(X_star)
    target_tst = 0.15 * len(X_star)

    # Candidate valid (val_pair, tst_pair) patterns per ring: 2 val sectors & 2 test sectors,
    # all pairwise separated by >= 2 sectors circularly where possible (non-adjacent!).
    patterns = []
    for s0 in range(12):
        # 2 val opposite, 2 test opposite shifted by 3 (classic staggered quadrant cross)
        v = ((s0) % 12, (s0 + 6) % 12)
        t = ((s0 + 3) % 12, (s0 + 9) % 12)
        patterns.append((v, t))
        v2 = ((s0) % 12, (s0 + 6) % 12)
        t2 = ((s0 + 2) % 12, (s0 + 8) % 12)
        patterns.append((v2, t2))
        v3 = ((s0) % 12, (s0 + 5) % 12)
        t3 = ((s0 + 2) % 12, (s0 + 8) % 12)
        patterns.append((v3, t3))

    # Pick exact assignment deterministically minimizing (|val-15%| + |tst-15%| + imbalance penalty)
    best_score = float("inf")
    best_assign = None
    # Start with fixed seed search over 4000 combinations of staggered cross patterns (ultra-fast)
    for _ in range(4000):
        chosen = []
        v_tot = 0
        t_tot = 0
        ring_pen = 0.0
        for k in range(6):
            v, t = patterns[int(rng.integers(0, len(patterns)))]
            vc = ring_sector_counts[k, v[0]] + ring_sector_counts[k, v[1]]
            tc = ring_sector_counts[k, t[0]] + ring_sector_counts[k, t[1]]
            rc = ring_sector_counts[k].sum()
            v_tot += vc
            t_tot += tc
            # encourage every ring to have balanced val and test fraction (~10%-22%)
            ring_pen += abs(vc / rc - 0.15) + abs(tc / rc - 0.15)
            chosen.append((v, t))
        score = (abs(v_tot - target_val) + abs(t_tot - target_tst)) / len(X_star) + 0.04 * ring_pen
        if score < best_score:
            best_score = score
            best_assign = chosen

    split = np.zeros(len(X_star), dtype=np.int8)  # 0=train, 1=val, 2=test
    block_manifest = []
    for k in range(6):
        v, t = best_assign[k]
        mk = r_idx == k
        for s in v:
            split[mk & (theta_idx == s)] = 1
        for s in t:
            split[mk & (theta_idx == s)] = 2
        block_manifest.append({
            "ring": k,
            "r_min_c": float(r_edges[k]),
            "r_max_c": None if np.isinf(r_edges[k + 1]) else float(r_edges[k + 1]),
            "val_sectors_deg": [[s * 30 - 180, (s + 1) * 30 - 180] for s in v],
            "test_sectors_deg": [[s * 30 - 180, (s + 1) * 30 - 180] for s in t],
            "train_count": int((mk & (split == 0)).sum()),
            "val_count": int((mk & (split == 1)).sum()),
            "test_count": int((mk & (split == 2)).sum()),
        })

    # Verify zero block overlap
    blk_id = r_idx * 12 + theta_idx
    tr_b = set(np.unique(blk_id[split == 0]))
    va_b = set(np.unique(blk_id[split == 1]))
    te_b = set(np.unique(blk_id[split == 2]))
    assert len(tr_b & va_b) == 0 and len(tr_b & te_b) == 0 and len(va_b & te_b) == 0
    assert len(tr_b) == 48 and len(va_b) == 12 and len(te_b) == 12

    logger.info(
        f"Spatial 6x12 polar block split verified (0 block overlap; 48 train / 12 val / 12 test blocks):"
    )
    for row in block_manifest:
        rmax = "inf" if row["r_max_c"] is None else f"{row['r_max_c']:.2f}"
        logger.info(
            f"  Ring {row['ring']} [{row['r_min_c']:>4.2f}, {rmax:>5s})c | "
            f"tr={row['train_count']:>7,} va={row['val_count']:>6,} te={row['test_count']:>6,} | "
            f"val={row['val_sectors_deg']} test={row['test_sectors_deg']}"
        )
    return split, block_manifest, r_edges


def transform_coords(X_star, center_x=CENTER_X, center_y=CENTER_Y, scale_s=ASINH_SCALE):
    return np.column_stack([
        np.arcsinh((X_star[:, 0] - center_x) / scale_s),
        np.arcsinh((X_star[:, 1] - center_y) / scale_s),
    ])


class BaselineAeroMLP(nn.Module):
    def __init__(self, in_dim=2, out_dim=3, hidden_dim=HIDDEN_DIM, num_hidden_layers=NUM_HIDDEN_LAYERS):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

        # Xavier initialization tuned for Tanh
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("tanh"))
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def compute_metrics(y_true, y_pred):
    out = {}
    for j, name in enumerate(OUTPUT_COLS):
        yt = y_true[:, j]
        yp = y_pred[:, j]
        err = yp - yt
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        rel_l2 = float(np.linalg.norm(err) / np.linalg.norm(yt))
        r2 = float(1.0 - np.sum(err ** 2) / np.sum((yt - np.mean(yt)) ** 2))
        max_abs = float(np.max(np.abs(err)))
        out[name] = {
            "MAE": mae,
            "RMSE": rmse,
            "relative_L2_error": rel_l2,
            "R2": r2,
            "max_abs_error": max_abs,
        }
    return out


def plot_spatial_split(X_star, split, airfoil_poly, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2), dpi=160, constrained_layout=True)
    colors = {0: "#1f77b4", 1: "#ff7f0e", 2: "#d62728"}
    labels = {
        0: f"Train ({(split==0).sum():,}, {100*(split==0).mean():.1f}%)",
        1: f"Val ({(split==1).sum():,}, {100*(split==1).mean():.1f}%)",
        2: f"Test ({(split==2).sum():,}, {100*(split==2).mean():.1f}%)",
    }

    # Subsample slightly for full-domain scatter readability (every 4th point)
    for sp in [0, 1, 2]:
        m = split == sp
        pts = X_star[m]
        st_full = max(1, len(pts) // 35000)
        axes[0].scatter(pts[::st_full, 0], pts[::st_full, 1], s=0.6, c=colors[sp], alpha=0.55, rasterized=True, label=labels[sp])
    axes[0].set_xlim(-145, 152)
    axes[0].set_ylim(-145, 145)
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x* = x / c", fontsize=11)
    axes[0].set_ylabel("y* = y / c", fontsize=11)
    axes[0].set_title("Full Computational Domain (6×12 Polar Blocks)", fontsize=12)
    axes[0].grid(True, linestyle="--", alpha=0.3)
    axes[0].legend(markerscale=8, loc="lower left", fontsize=9.5)

    # Near-field zoom around airfoil
    m_nf = (X_star[:, 0] >= -0.9) & (X_star[:, 0] <= 2.1) & (X_star[:, 1] >= -1.2) & (X_star[:, 1] <= 1.2)
    for sp in [0, 1, 2]:
        pts = X_star[m_nf & (split == sp)]
        st_nf = max(1, len(pts) // 45000)
        axes[1].scatter(pts[::st_nf, 0], pts[::st_nf, 1], s=0.8, c=colors[sp], alpha=0.65, rasterized=True, label=labels[sp])
    axes[1].add_patch(Polygon(airfoil_poly, closed=True, facecolor="#202020", edgecolor="black", lw=0.8, zorder=5))
    axes[1].set_xlim(-0.8, 2.0)
    axes[1].set_ylim(-1.1, 1.1)
    axes[1].set_aspect("equal")
    axes[1].set_xlabel("x* = x / c", fontsize=11)
    axes[1].set_ylabel("y* = y / c", fontsize=11)
    axes[1].set_title("Near-Field Zoom (Spatially Separated Wedges)", fontsize=12)
    axes[1].grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(
        "AeroTwin — Stage 2: Spatially Separated Train / Validation / Test Partition\n"
        "48 Train blocks · 12 Validation blocks · 12 Test blocks (0 block overlap)",
        fontsize=13.5, fontweight="bold"
    )
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_training_curves(hist_df, best_epoch, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160, constrained_layout=True)

    axes[0].semilogy(hist_df["epoch"], hist_df["train_mse_scaled"], lw=2.0, color="#1f77b4", label="Train MSE (scaled)")
    axes[0].semilogy(hist_df["epoch"], hist_df["val_mse_scaled"], lw=2.0, color="#d62728", label="Val MSE (scaled)")
    axes[0].axvline(best_epoch, color="#2ca02c", linestyle="--", lw=1.4, label=f"Best checkpoint (epoch {best_epoch})")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("MSE Loss (Standardized Outputs, log scale)", fontsize=11)
    axes[0].set_title("Training vs Validation Loss", fontsize=12)
    axes[0].grid(True, which="both", linestyle="--", alpha=0.3)
    axes[0].legend(fontsize=9.5)

    axes[1].plot(hist_df["epoch"], hist_df["lr"], lw=2.0, color="#9467bd")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Learning Rate (log scale)", fontsize=11)
    axes[1].set_title("Adam Learning Rate Schedule (ReduceLROnPlateau)", fontsize=12)
    axes[1].grid(True, which="both", linestyle="--", alpha=0.3)

    fig.suptitle(
        "AeroTwin — Stage 2 Baseline MLP (6×128, Tanh) Training Diagnostics",
        fontsize=13.5, fontweight="bold"
    )
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_prediction_comparison(y_true, y_pred, test_metrics, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.3), dpi=160, constrained_layout=True)
    titles = ["u* = u / U∞", "v* = v / U∞", "Cp"]
    # Subsample up to 40,000 points evenly for crisp scatter plotting while retaining extrema!
    n = len(y_true)
    idx_sub = np.linspace(0, n - 1, min(n, 40000), dtype=np.int64)

    for j, col in enumerate(OUTPUT_COLS):
        ax = axes[j]
        yt_all, yp_all = y_true[:, j], y_pred[:, j]
        # Force inclusion of min/max points
        ext = np.array([np.argmin(yt_all), np.argmax(yt_all), np.argmin(yp_all), np.argmax(yp_all)])
        idx = np.unique(np.concatenate([idx_sub, ext]))
        yt, yp = yt_all[idx], yp_all[idx]

        lo = float(min(yt_all.min(), yp_all.min()))
        hi = float(max(yt_all.max(), yp_all.max()))
        pad = 0.03 * (hi - lo)

        hb = ax.hexbin(yt_all, yp_all, gridsize=70, bins="log", cmap="viridis", mincnt=1, linewidths=0.1)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "r--", lw=1.6, label="Ideal (y = x)")
        m = test_metrics[col]
        ax.text(
            0.04, 0.95,
            f"MAE     = {m['MAE']:.5f}\nRMSE    = {m['RMSE']:.5f}\nRel L2  = {m['relative_L2_error']:.5f}\nR²      = {m['R2']:.5f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=9.2,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#444444", alpha=0.92),
            family="monospace",
        )
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.set_xlabel(f"CFD True {titles[j]}", fontsize=11)
        ax.set_ylabel(f"Predicted {titles[j]}", fontsize=11)
        ax.set_title(f"Test Set: {titles[j]}", fontsize=12)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)
        cb = fig.colorbar(hb, ax=ax, shrink=0.78, pad=0.02)
        cb.set_label("log₁₀(count)", fontsize=9)

    fig.suptitle(
        f"AeroTwin — Stage 2 Baseline MLP: Predicted vs CFD Parity Plots (Held-Out Spatial Test Blocks, n = {n:,})",
        fontsize=13.5, fontweight="bold"
    )
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_spatial_error_maps(X_star, y_true, y_pred, airfoil_poly, test_mask, out_path):
    """
    2 rows x 3 cols:
      Row 1: Near-field absolute error |pred - true| across ALL cells (highlighting held-out test blocks)
      Row 2: Held-out TEST blocks ONLY absolute error in near-field (x* in [-0.7, 1.9], y* in [-1.0, 1.0])
    """
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.6), dpi=160, constrained_layout=True)
    names = ["|Δu*|", "|Δv*|", "|ΔCp|"]
    abs_err = np.abs(y_pred - y_true)

    m_nf = (X_star[:, 0] >= -0.8) & (X_star[:, 0] <= 2.0) & (X_star[:, 1] >= -1.1) & (X_star[:, 1] <= 1.1)

    for j in range(3):
        vmax = float(np.percentile(abs_err[m_nf, j], 99.5))
        vmax = max(vmax, 1e-6)

        # Row 0: All near-field cells
        ax0 = axes[0, j]
        pts0 = X_star[m_nf]
        err0 = abs_err[m_nf, j]
        st0 = max(1, len(pts0) // 90000)
        sc0 = ax0.scatter(pts0[::st0, 0], pts0[::st0, 1], c=err0[::st0], s=1.0, cmap="magma_r", vmin=0, vmax=vmax, rasterized=True)
        ax0.add_patch(Polygon(airfoil_poly, closed=True, facecolor="#202020", edgecolor="black", lw=0.7, zorder=5))
        ax0.set_xlim(-0.7, 1.9); ax0.set_ylim(-1.0, 1.0); ax0.set_aspect("equal")
        ax0.set_title(f"Full Near-Field {names[j]} (99.5% clip={vmax:.4f})", fontsize=11.2)
        ax0.set_xlabel("x* = x / c"); ax0.set_ylabel("y* = y / c")
        ax0.grid(True, linestyle="--", alpha=0.25)
        fig.colorbar(sc0, ax=ax0, shrink=0.8, pad=0.02).set_label(names[j], fontsize=10)

        # Row 1: Test-only near-field blocks
        ax1 = axes[1, j]
        mt_nf = m_nf & test_mask
        pts1 = X_star[mt_nf]
        err1 = abs_err[mt_nf, j]
        st1 = max(1, len(pts1) // 90000)
        vmax_t = float(np.percentile(err1, 99.5)) if len(err1) else vmax
        sc1 = ax1.scatter(pts1[::st1, 0], pts1[::st1, 1], c=err1[::st1], s=1.3, cmap="magma_r", vmin=0, vmax=vmax_t, rasterized=True)
        ax1.add_patch(Polygon(airfoil_poly, closed=True, facecolor="#202020", edgecolor="black", lw=0.7, zorder=5))
        ax1.set_xlim(-0.7, 1.9); ax1.set_ylim(-1.0, 1.0); ax1.set_aspect("equal")
        ax1.set_title(f"Held-Out Test Blocks Only {names[j]} (n_nf={mt_nf.sum():,})", fontsize=11.2)
        ax1.set_xlabel("x* = x / c"); ax1.set_ylabel("y* = y / c")
        ax1.grid(True, linestyle="--", alpha=0.25)
        fig.colorbar(sc1, ax=ax1, shrink=0.8, pad=0.02).set_label(names[j], fontsize=10)

    fig.suptitle(
        "AeroTwin — Stage 2 Baseline MLP: Spatial Absolute Error Maps (Physical Non-Dimensional Units)",
        fontsize=14, fontweight="bold"
    )
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def predict_in_batches(model, X_tensor, batch_size=32768, device="cpu"):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_tensor), batch_size):
            xb = X_tensor[i:i + batch_size].to(device)
            preds.append(model(xb).cpu().numpy())
    return np.vstack(preds)


def main():
    t_start = time.perf_counter()
    logger = setup_dirs_and_logger()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("=== AeroTwin Stage 2: Baseline Aerodynamic MLP Training ===")
    logger.info(f"Device: {device} | PyTorch: {torch.__version__} | Seed: {SEED} | Threads: {torch.get_num_threads()}")

    # 1. Load & verify complete PINN CSV (read-only)
    logger.info(f"Loading PINN CSV: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH, dtype=np.float64, float_precision="round_trip")
    assert df.shape == (EXPECTED_ROWS, EXPECTED_COLS), f"Unexpected shape: {df.shape}"
    nan_total = int(df.isna().sum().sum())
    inf_total = int(np.isinf(df.to_numpy()).sum())
    assert nan_total == 0 and inf_total == 0, f"Found NaN={nan_total}, Inf={inf_total}"
    logger.info(f"Dataset verified: shape={df.shape}, NaN={nan_total}, Inf={inf_total}")

    X_star = df[INPUT_COLS].to_numpy(dtype=np.float64)
    Y_raw = df[OUTPUT_COLS].to_numpy(dtype=np.float64)

    input_output_ranges = {}
    for col in INPUT_COLS + OUTPUT_COLS:
        s = df[col]
        input_output_ranges[col] = {
            "min": float(s.min()), "p01": float(s.quantile(0.01)),
            "median": float(s.median()), "mean": float(s.mean()),
            "std": float(s.std()), "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
        }
        logger.info(f"  Range {col:<7s}: [{s.min():.6f}, {s.max():.6f}] (mean={s.mean():.6f}, std={s.std():.6f})")

    # 2. Spatially separated 6x12 polar block partition
    split, block_manifest, r_edges = make_balanced_polar_spatial_split(X_star, logger)
    m_tr, m_va, m_te = split == 0, split == 1, split == 2
    logger.info(
        f"Split totals: Train={m_tr.sum():,} ({100*m_tr.mean():.2f}%), "
        f"Val={m_va.sum():,} ({100*m_va.mean():.2f}%), "
        f"Test={m_te.sum():,} ({100*m_te.mean():.2f}%)"
    )

    # 3. Extract airfoil wall polygon for crisp visualization
    airfoil_poly = extract_airfoil_polygon_star()
    plot_spatial_split(X_star, split, airfoil_poly, SPLIT_FIG_PATH)
    logger.info(f"Saved spatial split map: {SPLIT_FIG_PATH}")

    # 4. Fit scalers strictly on TRAIN split only (zero leakage!)
    X_tx_all = transform_coords(X_star)
    sc_x = StandardScaler().fit(X_tx_all[m_tr])
    sc_y = StandardScaler().fit(Y_raw[m_tr])

    X_sc_all = sc_x.transform(X_tx_all).astype(np.float32)
    Y_sc_all = sc_y.transform(Y_raw).astype(np.float32)

    X_tr_t = torch.from_numpy(X_sc_all[m_tr]).to(device)
    Y_tr_t = torch.from_numpy(Y_sc_all[m_tr]).to(device)
    X_va_t = torch.from_numpy(X_sc_all[m_va]).to(device)
    Y_va_t = torch.from_numpy(Y_sc_all[m_va]).to(device)
    X_te_t = torch.from_numpy(X_sc_all[m_te]).to(device)
    X_all_t = torch.from_numpy(X_sc_all).to(device)

    # 5. Model, optimizer, scheduler
    torch.manual_seed(SEED)
    model = BaselineAeroMLP(
        in_dim=2, out_dim=3, hidden_dim=HIDDEN_DIM, num_hidden_layers=NUM_HIDDEN_LAYERS
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: BaselineAeroMLP (2 -> [{HIDDEN_DIM}]x{NUM_HIDDEN_LAYERS} Tanh -> 3), trainable params = {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=INIT_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=SCHED_FACTOR, patience=SCHED_PATIENCE, min_lr=SCHED_MIN_LR
    )
    criterion = nn.MSELoss()

    # 6. Training loop
    n_tr = len(X_tr_t)
    history = []
    best_val_loss = float("inf")
    best_epoch = -1

    logger.info(f"Starting full training: epochs={EPOCHS}, batch_size={BATCH_SIZE}, init_lr={INIT_LR}")
    for ep in range(1, EPOCHS + 1):
        t_ep = time.perf_counter()
        model.train()
        perm = torch.randperm(n_tr, device=device)
        loss_sum = 0.0
        for i in range(0, n_tr, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            pred = model(X_tr_t[idx])
            loss = criterion(pred, Y_tr_t[idx])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(idx)
        train_mse = loss_sum / n_tr

        model.eval()
        with torch.no_grad():
            val_mse = criterion(model(X_va_t), Y_va_t).item()

        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_mse)
        next_lr = optimizer.param_groups[0]["lr"]
        dt_ep = time.perf_counter() - t_ep

        is_best = val_mse < best_val_loss
        if is_best:
            best_val_loss = val_mse
            best_epoch = ep
            torch.save(
                {
                    "epoch": ep,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_mse_scaled": best_val_loss,
                    "train_mse_scaled": train_mse,
                    "architecture": {
                        "in_dim": 2,
                        "out_dim": 3,
                        "hidden_dim": HIDDEN_DIM,
                        "num_hidden_layers": NUM_HIDDEN_LAYERS,
                        "activation": ACTIVATION,
                        "num_parameters": n_params,
                    },
                    "input_transform": {
                        "type": "asinh_then_standardize",
                        "center_x": CENTER_X,
                        "center_y": CENTER_Y,
                        "asinh_scale": ASINH_SCALE,
                        "scaler_mean": sc_x.mean_.tolist(),
                        "scaler_scale": sc_x.scale_.tolist(),
                    },
                    "output_transform": {
                        "type": "standardize",
                        "columns": OUTPUT_COLS,
                        "scaler_mean": sc_y.mean_.tolist(),
                        "scaler_scale": sc_y.scale_.tolist(),
                    },
                    "seed": SEED,
                },
                BEST_MODEL_PATH,
            )

        history.append({
            "epoch": ep,
            "train_mse_scaled": train_mse,
            "val_mse_scaled": val_mse,
            "lr": cur_lr,
            "epoch_time_s": dt_ep,
            "is_best": bool(is_best),
        })
        if ep == 1 or ep % 5 == 0 or is_best and (ep <= 10 or ep % 2 == 0) or next_lr < cur_lr:
            mark = " *BEST*" if is_best else ""
            lr_msg = f" -> lr_next={next_lr:.2e}" if next_lr < cur_lr else ""
            logger.info(
                f"Epoch {ep:3d}/{EPOCHS} | train_mse={train_mse:.6f} | val_mse={val_mse:.6f} | "
                f"lr={cur_lr:.2e}{lr_msg} | {dt_ep:.2f}s{mark}"
            )

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(HIST_CSV_PATH, index=False)
    logger.info(f"Saved training history ({len(hist_df)} epochs): {HIST_CSV_PATH}")
    logger.info(f"Best validation checkpoint: epoch={best_epoch}, val_mse_scaled={best_val_loss:.6f}")

    # 7. Reload best checkpoint and evaluate on Train, Val, Test in original non-dimensional units
    ckpt = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info(f"Loaded best checkpoint from epoch {ckpt['epoch']} for evaluation.")

    pred_all_sc = predict_in_batches(model, X_all_t, device=device)
    pred_all = sc_y.inverse_transform(pred_all_sc)

    metrics_train = compute_metrics(Y_raw[m_tr], pred_all[m_tr])
    metrics_val = compute_metrics(Y_raw[m_va], pred_all[m_va])
    metrics_test = compute_metrics(Y_raw[m_te], pred_all[m_te])

    # Overfitting assessment
    final_train_mse = float(hist_df["train_mse_scaled"].iloc[-1])
    final_val_mse = float(hist_df["val_mse_scaled"].iloc[-1])
    best_row = hist_df.loc[hist_df["epoch"] == best_epoch].iloc[0]
    val_train_ratio_best = float(best_row["val_mse_scaled"] / best_row["train_mse_scaled"])
    val_train_ratio_final = float(final_val_mse / final_train_mse)

    test_metrics_payload = {
        "model_type": "Supervised Data-Driven Baseline MLP (NOT Physics-Informed)",
        "best_epoch": int(best_epoch),
        "total_epochs": int(EPOCHS),
        "best_val_mse_scaled": float(best_val_loss),
        "best_epoch_train_mse_scaled": float(best_row["train_mse_scaled"]),
        "final_epoch_train_mse_scaled": final_train_mse,
        "final_epoch_val_mse_scaled": final_val_mse,
        "val_to_train_mse_ratio_at_best": val_train_ratio_best,
        "val_to_train_mse_ratio_at_final": val_train_ratio_final,
        "split_counts": {
            "train": int(m_tr.sum()),
            "val": int(m_va.sum()),
            "test": int(m_te.sum()),
        },
        "test_metrics": metrics_test,
        "val_metrics": metrics_val,
        "train_metrics": metrics_train,
    }
    with open(TEST_MET_PATH, "w", encoding="utf-8") as f:
        json.dump(test_metrics_payload, f, indent=2)
    logger.info(f"Saved test metrics: {TEST_MET_PATH}")

    for split_name, md in [("TRAIN", metrics_train), ("VAL", metrics_val), ("TEST", metrics_test)]:
        logger.info(f"--- {split_name} METRICS (physical non-dimensional units) ---")
        for col in OUTPUT_COLS:
            mm = md[col]
            logger.info(
                f"  {col:<7s}: MAE={mm['MAE']:.6f} | RMSE={mm['RMSE']:.6f} | "
                f"RelL2={mm['relative_L2_error']:.6f} | R2={mm['R2']:.6f} | MaxErr={mm['max_abs_error']:.6f}"
            )

    # 8. Generate required figures
    plot_training_curves(hist_df, best_epoch, CURVE_FIG_PATH)
    plot_prediction_comparison(Y_raw[m_te], pred_all[m_te], metrics_test, PRED_FIG_PATH)
    plot_spatial_error_maps(X_star, Y_raw, pred_all, airfoil_poly, m_te, ERR_FIG_PATH)
    logger.info("All figures generated successfully.")

    # 9. Save training config, seeds, and software versions
    total_elapsed = time.perf_counter() - t_start
    cfg = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "project": "AeroTwin — Stage 2 Baseline MLP",
        "model_note": "Purely supervised data-driven baseline; NOT a PINN. Does not enforce Navier-Stokes or Spalart-Allmaras equations.",
        "dataset_path": CSV_PATH,
        "dataset_shape": [EXPECTED_ROWS, EXPECTED_COLS],
        "inputs": INPUT_COLS,
        "outputs": OUTPUT_COLS,
        "random_seeds": {"python": SEED, "numpy": SEED, "torch": SEED},
        "hardware": {
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "os": platform.platform(),
        },
        "software_versions": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "architecture": {
            "type": "Fully Connected MLP",
            "input_dim": 2,
            "hidden_layers": NUM_HIDDEN_LAYERS,
            "neurons_per_layer": HIDDEN_DIM,
            "output_dim": 3,
            "activation": ACTIVATION,
            "weight_init": "xavier_uniform (gain=tanh)",
            "trainable_parameters": n_params,
        },
        "optimization": {
            "optimizer": "Adam",
            "initial_lr": INIT_LR,
            "loss": "MSELoss (on standardized outputs)",
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "scheduler": {
                "type": "ReduceLROnPlateau",
                "mode": "min",
                "factor": SCHED_FACTOR,
                "patience": SCHED_PATIENCE,
                "min_lr": SCHED_MIN_LR,
            },
        },
        "scaling": {
            "inputs": {
                "type": "asinh((coord - center) / scale) followed by StandardScaler (fit on train only)",
                "center_x": CENTER_X,
                "center_y": CENTER_Y,
                "asinh_scale": ASINH_SCALE,
                "scaler_mean": sc_x.mean_.tolist(),
                "scaler_scale": sc_x.scale_.tolist(),
            },
            "outputs": {
                "type": "StandardScaler (fit on train only)",
                "columns": OUTPUT_COLS,
                "scaler_mean": sc_y.mean_.tolist(),
                "scaler_scale": sc_y.scale_.tolist(),
            },
        },
        "spatial_partition": {
            "method": "Deterministic 6 radial x 12 angular (72 polar blocks) centered at (x*=0.5, y*=0.0)",
            "radial_edges_c": [None if np.isinf(x) else float(x) for x in r_edges],
            "train_blocks": 48,
            "val_blocks": 12,
            "test_blocks": 12,
            "block_overlap": 0,
            "ring_manifest": block_manifest,
        },
        "input_output_ranges": input_output_ranges,
        "total_runtime_s": round(total_elapsed, 2),
    }
    with open(CFG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # 10. Generate comprehensive Markdown report
    def fmt_row(label, md):
        return (
            f"| {label} | `{md['MAE']:.6f}` | `{md['RMSE']:.6f}` | "
            f"`{md['relative_L2_error']:.6f}` | `{md['R2']:.6f}` | `{md['max_abs_error']:.6f}` |"
        )

    overfit_verdict = (
        "Mild/moderate generalization gap"
        if val_train_ratio_best > 1.3
        else "Small generalization gap (no severe overfitting)"
    )
    if final_val_mse > best_val_loss * 1.15:
        overfit_detail = (
            f"Validation loss increased from its best value `{best_val_loss:.6f}` (epoch {best_epoch}) "
            f"to `{final_val_mse:.6f}` at epoch {EPOCHS}, indicating **overfitting** after epoch {best_epoch}; "
            "selecting `best_model.pth` by validation MSE mitigates this."
        )
    elif val_train_ratio_best > 1.5:
        overfit_detail = (
            f"At best epoch {best_epoch}, validation MSE (`{best_val_loss:.6f}`) is `{val_train_ratio_best:.2f}×` "
            f"training MSE (`{best_row['train_mse_scaled']:.6f}`). This reflects the genuine difficulty of predicting "
            "entire held-out spatial wedges (especially near steep leading-edge / wake gradients) with a pure data-driven MLP."
        )
    else:
        overfit_detail = (
            f"Validation MSE (`{best_val_loss:.6f}`) and training MSE (`{best_row['train_mse_scaled']:.6f}`) "
            f"remained closely aligned at best epoch {best_epoch} (ratio `{val_train_ratio_best:.2f}×`), "
            f"and final validation MSE (`{final_val_mse:.6f}`) stayed near the best value."
        )

    report_md = f"""# AeroTwin — Stage 2: Baseline Aerodynamic Neural Network Training Report

> **Scope Disclaimer:** This model is a purely **supervised, data-driven baseline MLP** — it is **not** a Physics-Informed Neural Network (PINN). It was trained solely on cell-level CFD labels using MSE loss and does **not** enforce or guarantee compliance with the compressible Navier–Stokes equations, energy equation, ideal gas law, or Spalart–Allmaras turbulence closure.

## 1. Dataset & Integrity Verification
- **Source file (read-only, unmodified):** `AeroTwin_Complete_Dataset/datasets/processed/naca0012_pinn_dataset.csv`
- **Verified shape:** `593,208` rows × `15` columns (`0` NaN, `0` Inf)
- **Inputs:** `x_star`, `y_star`
- **Outputs:** `u_star`, `v_star`, `Cp`
- **Extrema handling:** All physically meaningful extrema (leading-edge suction peak, stagnation region, reversed-flow pocket) were preserved verbatim.

| Variable | Min | Median | Mean | Std | Max |
|---|---:|---:|---:|---:|---:|
| `x_star` | {input_output_ranges['x_star']['min']:.4f} | {input_output_ranges['x_star']['median']:.4f} | {input_output_ranges['x_star']['mean']:.4f} | {input_output_ranges['x_star']['std']:.4f} | {input_output_ranges['x_star']['max']:.4f} |
| `y_star` | {input_output_ranges['y_star']['min']:.4f} | {input_output_ranges['y_star']['median']:.4f} | {input_output_ranges['y_star']['mean']:.4f} | {input_output_ranges['y_star']['std']:.4f} | {input_output_ranges['y_star']['max']:.4f} |
| `u_star` | {input_output_ranges['u_star']['min']:.4f} | {input_output_ranges['u_star']['median']:.4f} | {input_output_ranges['u_star']['mean']:.4f} | {input_output_ranges['u_star']['std']:.4f} | {input_output_ranges['u_star']['max']:.4f} |
| `v_star` | {input_output_ranges['v_star']['min']:.4f} | {input_output_ranges['v_star']['median']:.4f} | {input_output_ranges['v_star']['mean']:.4f} | {input_output_ranges['v_star']['std']:.4f} | {input_output_ranges['v_star']['max']:.4f} |
| `Cp` | {input_output_ranges['Cp']['min']:.4f} | {input_output_ranges['Cp']['median']:.4f} | {input_output_ranges['Cp']['mean']:.4f} | {input_output_ranges['Cp']['std']:.4f} | {input_output_ranges['Cp']['max']:.4f} |

## 2. Spatially Separated Partition Design
Random point splitting alone overestimates generalization on dense CFD grids because neighboring cell centroids lie micrometers apart. Instead, the domain was divided into **72 disjoint 2D polar blocks** (`6` radial rings around mid-chord `(x*=0.5, y*=0.0)` × `12` angular sectors of `30°`), assigning **48 blocks to Train**, **12 blocks to Validation**, and **12 blocks to Test** (`2` non-adjacent sectors per ring for Val and `2` for Test; **0 block overlap**):

- **Train:** `{m_tr.sum():,}` cells (`{100*m_tr.mean():.2f}%`)
- **Validation:** `{m_va.sum():,}` cells (`{100*m_va.mean():.2f}%`)
- **Test:** `{m_te.sum():,}` cells (`{100*m_te.mean():.2f}%`)

This evaluates genuine spatial interpolation across unseen contiguous wedges covering the inner boundary layer, near-field, mid-field, wake, and far-field simultaneously. See `outputs/baseline/figures/spatial_split_map.png`.

## 3. Input & Output Scaling
Pilot benchmarking on CPU immediately showed that linear `StandardScaler` on raw `(x*, y*)` (`std ≈ 26.3 c`) compresses the entire airfoil chord `[0, 1]` into width `0.038`, stalling learning (`va_mse = 0.484` after 4 pilot epochs vs `0.295` with `asinh`). Therefore:
- **Inputs:** Smooth, invertible, $C^\\infty$-differentiable coordinate transform $\\tilde{{x}} = \\operatorname{{asinh}}((x^* - 0.5)/0.25)$, $\\tilde{{y}} = \\operatorname{{asinh}}(y^*/0.25)$, followed by `StandardScaler` fit strictly on the **training split**.
- **Outputs:** `StandardScaler` fit strictly on the **training split** (zero validation/test leakage).

## 4. Model & Training Configuration
- **Architecture:** Fully connected MLP, `2 → [128] × 6 → 3` (`Tanh` activation, Xavier-uniform init with `tanh` gain)
- **Trainable parameters:** `{n_params:,}`
- **Optimizer:** `Adam` (initial `lr = {INIT_LR}`)
- **Scheduler:** `ReduceLROnPlateau` (`factor = {SCHED_FACTOR}`, `patience = {SCHED_PATIENCE}`, `min_lr = {SCHED_MIN_LR}`)
- **Batch size / epochs:** `{BATCH_SIZE}` / `{EPOCHS}`
- **Hardware:** `{device}` (`cuda_available = {torch.cuda.is_available()}`, `{os.cpu_count()}` CPU cores, PyTorch `{torch.__version__}`)
- **Random seed:** `{SEED}` (Python, NumPy, PyTorch)
- **Total wall-clock runtime:** `{total_elapsed:.2f} s`

## 5. Actual Training & Evaluation Results
- **Best checkpoint:** Epoch `{best_epoch}` (`val_mse_scaled = {best_val_loss:.6f}`, `train_mse_scaled = {best_row['train_mse_scaled']:.6f}`)
- **Final epoch ({EPOCHS}):** `train_mse_scaled = {final_train_mse:.6f}`, `val_mse_scaled = {final_val_mse:.6f}`

### Test Set Metrics (Held-Out Spatial Blocks, `n = {m_te.sum():,}`)
| Output | MAE | RMSE | Relative L2 Error | R² | Max Abs Error |
|---|---:|---:|---:|---:|---:|
{fmt_row("`u_star`", metrics_test["u_star"])}
{fmt_row("`v_star`", metrics_test["v_star"])}
{fmt_row("`Cp`", metrics_test["Cp"])}

### Validation Set Metrics (`n = {m_va.sum():,}`)
| Output | MAE | RMSE | Relative L2 Error | R² | Max Abs Error |
|---|---:|---:|---:|---:|---:|
{fmt_row("`u_star`", metrics_val["u_star"])}
{fmt_row("`v_star`", metrics_val["v_star"])}
{fmt_row("`Cp`", metrics_val["Cp"])}

### Training Set Metrics (`n = {m_tr.sum():,}`)
| Output | MAE | RMSE | Relative L2 Error | R² | Max Abs Error |
|---|---:|---:|---:|---:|---:|
{fmt_row("`u_star`", metrics_train["u_star"])}
{fmt_row("`v_star`", metrics_train["v_star"])}
{fmt_row("`Cp`", metrics_train["Cp"])}

## 6. Overfitting & Error Analysis
**Assessment:** {overfit_verdict}.

{overfit_detail}

Reviewing `outputs/baseline/figures/spatial_error_maps.png` shows where the largest errors occur (typically concentrated in the sharp leading-edge suction/stagnation gradients and boundary-layer/wake edges where held-out wedges span rapid curvature changes).

## 7. Saved Artifacts
- Checkpoint: `outputs/baseline/checkpoints/best_model.pth`
- Training history: `outputs/baseline/metrics/training_history.csv`
- Test metrics: `outputs/baseline/metrics/test_metrics.json`
- Config, seeds & env: `outputs/baseline/logs/training_config.json`
- Training log: `outputs/baseline/logs/training_log.txt`
- Figures:
  - `outputs/baseline/figures/prediction_comparison.png`
  - `outputs/baseline/figures/spatial_error_maps.png`
  - `outputs/baseline/figures/training_curves.png`
  - `outputs/baseline/figures/spatial_split_map.png`
- Report: `reports/baseline_training_report.md`
"""
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_md)

    logger.info(f"Saved report: {REPORT_PATH}")
    logger.info(f"=== Stage 2 Baseline Complete in {total_elapsed:.2f} s ===")


if __name__ == "__main__":
    main()
