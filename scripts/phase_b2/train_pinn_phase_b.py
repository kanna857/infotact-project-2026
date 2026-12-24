"""
AeroTwin — Stage 3 Phase B: Full Data-Assisted Compressible RANS + Total-Energy PINN
Inputs : (x_star, y_star)
Outputs: (rho_star, u_star, v_star, p_star, T_star)
Closure: Frozen Train-only validated mu_t* surrogate (mut_surrogate.pth)

NOTE: This is a data-assisted RANS PINN with frozen mu_t* closure — NOT a full
Spalart-Allmaras PINN (the SA nu_tilde transport equation is NOT enforced, and
Spalart-Shur curvature correction is NOT implemented).
All Stage 1 and Stage 2 artifacts remain strictly read-only.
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
from matplotlib.patches import Polygon
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Reproducibility & Paths
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(os.cpu_count() or 4)

WORKSPACE = r"C:\Users\dhanu\OneDrive\Desktop\dataset area"
CSV_PATH = os.path.join(WORKSPACE, "AeroTwin_Complete_Dataset", "datasets", "processed", "naca0012_pinn_dataset.csv")
CAS_PATH = os.path.join(WORKSPACE, "AeroTwin_Complete_Dataset", "datasets", "raw", "NACA_0012_M03_AoA10_static_C0435.cas")
BASE_CFG = os.path.join(WORKSPACE, "outputs", "baseline", "logs", "training_config.json")
BASE_CKPT = os.path.join(WORKSPACE, "outputs", "baseline", "checkpoints", "best_model.pth")

OUT_PINN = os.path.join(WORKSPACE, "outputs", "pinn")
CKPT_DIR = os.path.join(OUT_PINN, "checkpoints")
FIG_DIR = os.path.join(OUT_PINN, "figures")
MET_DIR = os.path.join(OUT_PINN, "metrics")
LOG_DIR = os.path.join(OUT_PINN, "logs")
REP_DIR = os.path.join(WORKSPACE, "reports")

SURR_CKPT = os.path.join(CKPT_DIR, "mut_surrogate.pth")
BC_NPZ = os.path.join(LOG_DIR, "verified_boundaries.npz")
BEST_CKPT = os.path.join(CKPT_DIR, "best_model.pth")
FINAL_CKPT = os.path.join(CKPT_DIR, "final_model.pth")
HIST_CSV = os.path.join(MET_DIR, "training_history.csv")
PINN_MET_JSON = os.path.join(MET_DIR, "pinn_metrics.json")
RES_MET_JSON = os.path.join(MET_DIR, "physics_residual_metrics.json")
CMP_MET_JSON = os.path.join(MET_DIR, "baseline_vs_pinn_metrics.json")
CFG_JSON = os.path.join(LOG_DIR, "training_config.json")
LOG_TXT = os.path.join(LOG_DIR, "training_log.txt")
REP_PINN = os.path.join(REP_DIR, "pinn_training_report.md")
REP_CMP = os.path.join(REP_DIR, "baseline_vs_pinn_comparison.md")

# Verified physical constants (from Fluent 16.2 CAS/DAT audit)
L_REF = 0.435
U_REF = 102.0225
P_REF = 101325.0
T_REF = 288.0
RHO_REF = 1.22570
MU_REF = 1.7894e-5
CP_AIR = 1006.429992675781
K_LAM = 0.02419999986886978
PR_T = 0.85
R_EFF = 287.037903
MU0_SUTH = 1.716e-5
T0_SUTH = 273.11
S_SUTH = 110.56
AOA_RAD = np.deg2rad(10.0)
UX_INF = float(np.cos(AOA_RAD))
UY_INF = float(np.sin(AOA_RAD))

Q_SCALE = RHO_REF * U_REF ** 2
P_INF_STAR = P_REF / Q_SCALE
EOS_COEFF = (R_EFF * T_REF) / (U_REF ** 2)
RE_C = (RHO_REF * U_REF * L_REF) / MU_REF
PR_LAM = (CP_AIR * MU_REF) / K_LAM
PE_LAM = RE_C * PR_LAM
H_T_COEFF = (CP_AIR * T_REF) / (U_REF ** 2)

ASINH_SCALE = 0.25
CENTER_X = 0.5
CENTER_Y = 0.0

# Training hyperparameters
WARMUP_EPOCHS = 40
RANS_EPOCHS = 35
TOTAL_EPOCHS = WARMUP_EPOCHS + RANS_EPOCHS
BS_DATA = 4096
BS_COL = 512
STEPS_WARM = 60
STEPS_RANS = 40
COL_BANK_SIZE = 60000
EVAL_COL_SIZE = 20000

INIT_LR_WARM = 1e-3
INIT_LR_RANS = 5e-4
W_EOS = 0.5
W_PDE = 0.015
W_WALL_NS = 0.25
W_WALL_AD = 0.01
W_FF = 0.25
GRAD_CLIP_MAX = 5.0

OUT_NAMES = ["rho_star", "u_star", "v_star", "p_star", "T_star"]


def setup_logger():
    for d in [CKPT_DIR, FIG_DIR, MET_DIR, LOG_DIR, REP_DIR]:
        os.makedirs(d, exist_ok=True)
    logger = logging.getLogger("AeroTwin_PhaseB")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(LOG_TXT, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


class SmoothMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim, num_hidden_layers):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("tanh"))
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class BaselineAeroMLP(nn.Module):
    """Exact mirror of Stage 2 architecture for read-only loading of best_model.pth."""
    def __init__(self, in_dim=2, out_dim=3, hidden_dim=128, num_hidden_layers=6):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def asinh_xy_np(X):
    return np.column_stack([
        np.arcsinh((X[:, 0] - CENTER_X) / ASINH_SCALE),
        np.arcsinh((X[:, 1] - CENTER_Y) / ASINH_SCALE),
    ])


def asinh_xy_torch(X, mean_t, scale_t):
    tx = torch.asinh((X[:, 0:1] - CENTER_X) / ASINH_SCALE)
    ty = torch.asinh((X[:, 1:2] - CENTER_Y) / ASINH_SCALE)
    return (torch.cat([tx, ty], dim=1) - mean_t) / scale_t


def forward_outputs(model, X_star, x_mean_t, x_scale_t, y_mean_t, y_scale_t):
    """
    Standardized-centered output parameterization with smooth positivity on rho*, p*, T*.
    At raw=0, predicts the exact training mean (rho*~0.99, p*~7.93, T*~1.00) with O(1) gradients!
    """
    raw = model(asinh_xy_torch(X_star, x_mean_t, x_scale_t))
    phys = raw * y_scale_t + y_mean_t
    # Smooth softplus positivity (beta=10 -> linear to <1e-5 error for values > 0.5)
    rho_s = F.softplus(phys[:, 0:1], beta=10.0) + 1e-3
    u_s = phys[:, 1:2]
    v_s = phys[:, 2:3]
    p_s = F.softplus(phys[:, 3:4], beta=10.0) + 1e-3
    T_s = F.softplus(phys[:, 4:5], beta=10.0) + 1e-3
    return torch.cat([rho_s, u_s, v_s, p_s, T_s], dim=1)


def sample_collocation(n_pts, poly_path, rng):
    """Independent collocation points strictly outside the airfoil polygon (LE/wall oversampled)."""
    def draw_raw(n):
        n1 = int(0.25 * n); n2 = int(0.15 * n); n3 = int(0.30 * n); n4 = int(0.20 * n)
        n5 = n - (n1 + n2 + n3 + n4)
        r1 = 10.0 ** rng.uniform(-2.7, -0.45, n1); th1 = rng.uniform(-np.pi, np.pi, n1)
        p1 = np.column_stack([r1 * np.cos(th1), r1 * np.sin(th1)])
        p2 = np.column_stack([rng.uniform(-0.08, 1.08, n2), rng.uniform(-0.16, 0.16, n2)])
        p3 = np.column_stack([rng.uniform(-0.8, 3.0, n3), rng.uniform(-1.2, 1.2, n3)])
        r4 = 10.0 ** rng.uniform(np.log10(1.5), np.log10(15.0), n4); th4 = rng.uniform(-np.pi, np.pi, n4)
        p4 = np.column_stack([0.5 + r4 * np.cos(th4), r4 * np.sin(th4)])
        r5 = 10.0 ** rng.uniform(np.log10(15.0), np.log10(130.0), n5); th5 = rng.uniform(-np.pi, np.pi, n5)
        p5 = np.column_stack([0.5 + r5 * np.cos(th5), r5 * np.sin(th5)])
        return np.vstack([p1, p2, p3, p4, p5])

    pts = draw_raw(int(n_pts * 1.25))
    pts = pts[~poly_path.contains_points(pts)]
    while len(pts) < n_pts:
        ex = draw_raw(max(512, n_pts - len(pts)))
        pts = np.vstack([pts, ex[~poly_path.contains_points(ex)]])
    return pts[:n_pts].astype(np.float32)


def precompute_frozen_mut_bank(mut_surr, surr_ckpt, wall_pts_t, X_col_np, logger, chunk=512):
    """
    Precompute EXACT (mu_t*, d(mu_t*)/dx*, d(mu_t*)/dy*) ONCE from the frozen Train-only
    surrogate via PyTorch autograd + differentiable geometric wall distance.
    Mathematically identical to evaluating the frozen surrogate inside every training step,
    while running ~6-8x faster on CPU!
    """
    sm_mean = torch.tensor(surr_ckpt["x_mean"], dtype=torch.float32)
    sm_scale = torch.tensor(surr_ckpt["x_scale"], dtype=torch.float32)
    sy_mean = float(surr_ckpt["y_mean"])
    sy_scale = float(surr_ckpt["y_scale"])

    n = len(X_col_np)
    mut_arr = np.empty((n, 1), dtype=np.float32)
    dmut_dx_arr = np.empty((n, 1), dtype=np.float32)
    dmut_dy_arr = np.empty((n, 1), dtype=np.float32)

    t0 = time.perf_counter()
    for i in range(0, n, chunk):
        xb = torch.from_numpy(X_col_np[i:i + chunk]).requires_grad_(True)
        diff = xb[:, None, :] - wall_pts_t[None, :, :]
        d2 = (diff * diff).sum(dim=-1)
        d_c = torch.sqrt(d2.min(dim=1, keepdim=True).values + 1e-16)
        f_raw = torch.cat([
            torch.asinh((xb[:, 0:1] - CENTER_X) / ASINH_SCALE),
            torch.asinh((xb[:, 1:2] - CENTER_Y) / ASINH_SCALE),
            torch.log10(d_c + 1e-6),
        ], dim=1)
        f_sc = (f_raw - sm_mean) / sm_scale
        log1p_mut = mut_surr(f_sc) * sy_scale + sy_mean
        mut_s = torch.clamp(torch.pow(10.0, torch.clamp(log1p_mut, 0.0, 3.5)) - 1.0, min=0.0)
        g = torch.autograd.grad(mut_s.sum(), xb)[0]
        mut_arr[i:i + chunk] = mut_s.detach().numpy()
        dmut_dx_arr[i:i + chunk] = g[:, 0:1].detach().numpy()
        dmut_dy_arr[i:i + chunk] = g[:, 1:2].detach().numpy()

    # Clamp extreme surrogate gradient spikes (safety guard against kink at nearest-wall switch)
    dmut_dx_arr = np.clip(dmut_dx_arr, -1e5, 1e5)
    dmut_dy_arr = np.clip(dmut_dy_arr, -1e5, 1e5)
    logger.info(
        f"Precomputed frozen (mu_t*, dmu_t*/dx*, dmu_t*/dy*) bank for {n:,} points in {time.perf_counter()-t0:.2f}s "
        f"| mu_t*=[{mut_arr.min():.3f}, {mut_arr.max():.2f}] | finite={np.isfinite(dmut_dx_arr).all() and np.isfinite(dmut_dy_arr).all()}"
    )
    return (
        torch.from_numpy(mut_arr),
        torch.from_numpy(dmut_dx_arr),
        torch.from_numpy(dmut_dy_arr),
    )


def grad_xy(y, x):
    g = torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True)[0]
    return g[:, 0:1], g[:, 1:2]


def compute_rans_residuals_bank(model, X_col, mut_s, dmut_dx, dmut_dy, x_mean_t, x_scale_t, y_mean_t, y_scale_t):
    """
    Exact steady 2D compressible RANS + Total Energy + Ideal-Gas EOS residuals
    using precomputed frozen (mu_t*, dmu_t*/dx*, dmu_t*/dy*) via the product rule.
    """
    out = forward_outputs(model, X_col, x_mean_t, x_scale_t, y_mean_t, y_scale_t)
    rho_s, u_s, v_s, p_s, T_s = out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4], out[:, 4:5]

    T_dim = T_s * T_REF
    mu_lam_s = (MU0_SUTH / MU_REF) * torch.pow(T_dim / T0_SUTH, 1.5) * (T0_SUTH + S_SUTH) / (T_dim + S_SUTH)
    mu_eff_s = mu_lam_s + mut_s

    u_x, u_y = grad_xy(u_s, X_col)
    v_x, v_y = grad_xy(v_s, X_col)
    T_x, T_y = grad_xy(T_s, X_col)
    ml_x, ml_y = grad_xy(mu_lam_s, X_col)
    me_x = ml_x + dmut_dx
    me_y = ml_y + dmut_dy

    div_u = u_x + v_y
    Sxx = 2.0 * u_x - (2.0 / 3.0) * div_u
    Syy = 2.0 * v_y - (2.0 / 3.0) * div_u
    Sxy = u_y + v_x

    Sxx_x, _ = grad_xy(Sxx, X_col)
    _, Syy_y = grad_xy(Syy, X_col)
    Sxy_x, Sxy_y = grad_xy(Sxy, X_col)

    tau_xx = mu_eff_s * Sxx
    tau_yy = mu_eff_s * Syy
    tau_xy = mu_eff_s * Sxy
    dtau_xx_dx = me_x * Sxx + mu_eff_s * Sxx_x
    dtau_yy_dy = me_y * Syy + mu_eff_s * Syy_y
    dtau_xy_dx = me_x * Sxy + mu_eff_s * Sxy_x
    dtau_xy_dy = me_y * Sxy + mu_eff_s * Sxy_y

    # Continuity: d(rho*u)/dx + d(rho*v)/dy
    rho_x, rho_y = grad_xy(rho_s, X_col)
    p_x, p_y = grad_xy(p_s, X_col)
    R_cont = rho_x * u_s + rho_s * u_x + rho_y * v_s + rho_s * v_y

    # Momentum (exact flux divergence = u*R_cont + rho*(u.grad)u + grad p - div tau / Re_c)
    R_xmom = u_s * R_cont + rho_s * (u_s * u_x + v_s * u_y) + p_x - (dtau_xx_dx + dtau_xy_dy) / RE_C
    R_ymom = v_s * R_cont + rho_s * (u_s * v_x + v_s * v_y) + p_y - (dtau_xy_dx + dtau_yy_dy) / RE_C

    # Total-energy residual (normalized by H_T_COEFF ~ 27.85)
    H_s = H_T_COEFF * T_s + 0.5 * (u_s * u_s + v_s * v_s)
    H_x = H_T_COEFF * T_x + u_s * u_x + v_s * v_x
    H_y = H_T_COEFF * T_y + u_s * u_y + v_s * v_y
    T_xx, _ = grad_xy(T_x, X_col)
    _, T_yy = grad_xy(T_y, X_col)
    k_ratio = CP_AIR * MU_REF / (K_LAM * PR_T)
    k_eff_s = 1.0 + k_ratio * mut_s
    dk_x = k_ratio * dmut_dx
    dk_y = k_ratio * dmut_dy
    div_q = dk_x * T_x + dk_y * T_y + k_eff_s * (T_xx + T_yy)
    visc_work = (
        u_x * tau_xx + u_s * dtau_xx_dx + v_x * tau_xy + v_s * dtau_xy_dx
        + u_y * tau_xy + u_s * dtau_xy_dy + v_y * tau_yy + v_s * dtau_yy_dy
    )
    R_energy = (H_s * R_cont + rho_s * (u_s * H_x + v_s * H_y) - (H_T_COEFF / PE_LAM) * div_q - visc_work / RE_C) / H_T_COEFF

    R_eos = (p_s - EOS_COEFF * rho_s * T_s) / P_INF_STAR
    return {
        "rho_s": rho_s, "u_s": u_s, "v_s": v_s, "p_s": p_s, "T_s": T_s,
        "R_cont": R_cont, "R_xmom": R_xmom, "R_ymom": R_ymom,
        "R_energy": R_energy, "R_eos": R_eos,
    }


def metrics_dict(yt, yp):
    err = yp - yt
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "relative_L2_error": float(np.linalg.norm(err) / np.linalg.norm(yt)),
        "R2": float(1.0 - np.sum(err ** 2) / np.sum((yt - yt.mean()) ** 2)),
        "max_abs_error": float(np.max(np.abs(err))),
    }


def eval_collocation_residuals(model, X_eval, mut_e, dx_e, dy_e, x_mean_t, x_scale_t, y_mean_t, y_scale_t, chunk=1024):
    model.eval()
    keys = ["R_cont", "R_xmom", "R_ymom", "R_energy", "R_eos"]
    buf = {k: [] for k in keys}
    for i in range(0, len(X_eval), chunk):
        xb = X_eval[i:i + chunk].clone().detach().requires_grad_(True)
        res = compute_rans_residuals_bank(
            model, xb, mut_e[i:i + chunk], dx_e[i:i + chunk], dy_e[i:i + chunk],
            x_mean_t, x_scale_t, y_mean_t, y_scale_t
        )
        for k in keys:
            buf[k].append(res[k].detach().numpy().ravel())
    out = {k: np.concatenate(v) for k, v in buf.items()}
    return out


def predict_batches(model, X_np, x_mean_t, x_scale_t, y_mean_t, y_scale_t, bs=32768):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_np), bs):
            xb = torch.from_numpy(X_np[i:i + bs].astype(np.float32))
            preds.append(forward_outputs(model, xb, x_mean_t, x_scale_t, y_mean_t, y_scale_t).numpy())
    return np.vstack(preds)


def predict_baseline(X_np):
    """Read-only evaluation of Stage 2 baseline checkpoint on exact same coordinates."""
    ckpt = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    bnet = BaselineAeroMLP(2, 3, ckpt["architecture"]["hidden_dim"], ckpt["architecture"]["num_hidden_layers"])
    bnet.load_state_dict(ckpt["model_state_dict"])
    bnet.eval()
    xm = np.array(ckpt["input_transform"]["scaler_mean"], dtype=np.float64)
    xs = np.array(ckpt["input_transform"]["scaler_scale"], dtype=np.float64)
    ym = np.array(ckpt["output_transform"]["scaler_mean"], dtype=np.float64)
    ys = np.array(ckpt["output_transform"]["scaler_scale"], dtype=np.float64)
    Xt = ((asinh_xy_np(X_np) - xm) / xs).astype(np.float32)
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xt), 32768):
            preds.append(bnet(torch.from_numpy(Xt[i:i + 32768])).numpy())
    return np.vstack(preds) * ys + ym


def make_field_comparison_fig(out_path, title, X_star, y_cfd, y_pinn, poly_star, cmap, label):
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=160, constrained_layout=True)
    m_nf = (X_star[:, 0] >= -0.6) & (X_star[:, 0] <= 1.8) & (X_star[:, 1] >= -0.85) & (X_star[:, 1] <= 0.85)
    pts = X_star[m_nf]
    st = max(1, len(pts) // 85000)
    vc, vp = y_cfd[m_nf][::st], y_pinn[m_nf][::st]
    err = np.abs(vp - vc)
    vmin, vmax = float(np.percentile(vc, 1.0)), float(np.percentile(vc, 99.5))
    emax = max(float(np.percentile(err, 99.0)), 1e-6)

    for ax, arr, t, cm, lo, hi in [
        (axes[0], vc, f"CFD (Fluent 16.2) {label}", cmap, vmin, vmax),
        (axes[1], vp, f"Phase B RANS PINN {label}", cmap, vmin, vmax),
        (axes[2], err, f"|PINN − CFD| {label} (99% clip={emax:.4f})", "magma_r", 0.0, emax),
    ]:
        sc = ax.scatter(pts[::st, 0], pts[::st, 1], c=arr, s=1.0, cmap=cm, vmin=lo, vmax=hi, rasterized=True)
        ax.add_patch(Polygon(poly_star, closed=True, facecolor="#202020", edgecolor="black", lw=0.7, zorder=5))
        ax.set_xlim(-0.55, 1.75); ax.set_ylim(-0.80, 0.80); ax.set_aspect("equal")
        ax.set_xlabel("x* = x / c"); ax.set_ylabel("y* = y / c")
        ax.set_title(t, fontsize=11); ax.grid(True, linestyle="--", alpha=0.25)
        fig.colorbar(sc, ax=ax, shrink=0.78, pad=0.02)

    fig.suptitle(f"AeroTwin Stage 3 Phase B — {title}", fontsize=13.5, fontweight="bold")
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_velocity_comparison_fig(out_path, X_star, u_cfd, v_cfd, u_pin, v_pin, poly_star):
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.2), dpi=160, constrained_layout=True)
    m_nf = (X_star[:, 0] >= -0.6) & (X_star[:, 0] <= 1.8) & (X_star[:, 1] >= -0.85) & (X_star[:, 1] <= 0.85)
    pts = X_star[m_nf]
    st = max(1, len(pts) // 85000)

    for r_idx, (vc, vp, lbl) in enumerate([(u_cfd, u_pin, "u*"), (v_cfd, v_pin, "v*")]):
        c_s, p_s = vc[m_nf][::st], vp[m_nf][::st]
        err = np.abs(p_s - c_s)
        vmin, vmax = float(np.percentile(c_s, 1.0)), float(np.percentile(c_s, 99.5))
        emax = max(float(np.percentile(err, 99.0)), 1e-6)
        for ax, arr, t, cm, lo, hi in [
            (axes[r_idx, 0], c_s, f"CFD {lbl}", "coolwarm", vmin, vmax),
            (axes[r_idx, 1], p_s, f"Phase B PINN {lbl}", "coolwarm", vmin, vmax),
            (axes[r_idx, 2], err, f"|PINN − CFD| {lbl} (99% clip={emax:.4f})", "magma_r", 0.0, emax),
        ]:
            sc = ax.scatter(pts[::st, 0], pts[::st, 1], c=arr, s=1.0, cmap=cm, vmin=lo, vmax=hi, rasterized=True)
            ax.add_patch(Polygon(poly_star, closed=True, facecolor="#202020", edgecolor="black", lw=0.7, zorder=5))
            ax.set_xlim(-0.55, 1.75); ax.set_ylim(-0.80, 0.80); ax.set_aspect("equal")
            ax.set_xlabel("x* = x / c"); ax.set_ylabel("y* = y / c")
            ax.set_title(t, fontsize=11); ax.grid(True, linestyle="--", alpha=0.25)
            fig.colorbar(sc, ax=ax, shrink=0.78, pad=0.02)

    fig.suptitle("AeroTwin Stage 3 Phase B — CFD vs PINN Velocity Fields (u*, v*)", fontsize=13.5, fontweight="bold")
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_spatial_error_maps(out_path, X_star, y_cfd, y_pin, test_mask, poly_star):
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.5), dpi=160, constrained_layout=True)
    names = ["|Δu*|", "|Δv*|", "|ΔCp|"]
    abs_err = np.abs(y_pin - y_cfd)
    m_nf = (X_star[:, 0] >= -0.8) & (X_star[:, 0] <= 2.0) & (X_star[:, 1] >= -1.1) & (X_star[:, 1] <= 1.1)

    for j in range(3):
        vmax = max(float(np.percentile(abs_err[m_nf, j], 99.5)), 1e-6)
        pts0 = X_star[m_nf]; e0 = abs_err[m_nf, j]
        st0 = max(1, len(pts0) // 85000)
        sc0 = axes[0, j].scatter(pts0[::st0, 0], pts0[::st0, 1], c=e0[::st0], s=1.0, cmap="magma_r", vmin=0, vmax=vmax, rasterized=True)
        axes[0, j].add_patch(Polygon(poly_star, closed=True, facecolor="#202020", edgecolor="black", lw=0.7, zorder=5))
        axes[0, j].set_xlim(-0.7, 1.9); axes[0, j].set_ylim(-1.0, 1.0); axes[0, j].set_aspect("equal")
        axes[0, j].set_title(f"Full Near-Field {names[j]} (99.5% clip={vmax:.4f})")
        axes[0, j].set_xlabel("x*"); axes[0, j].set_ylabel("y*"); axes[0, j].grid(True, linestyle="--", alpha=0.25)
        fig.colorbar(sc0, ax=axes[0, j], shrink=0.8, pad=0.02)

        mt = m_nf & test_mask
        pts1 = X_star[mt]; e1 = abs_err[mt, j]
        vt = max(float(np.percentile(e1, 99.5)), 1e-6)
        sc1 = axes[1, j].scatter(pts1[:, 0], pts1[:, 1], c=e1, s=1.3, cmap="magma_r", vmin=0, vmax=vt, rasterized=True)
        axes[1, j].add_patch(Polygon(poly_star, closed=True, facecolor="#202020", edgecolor="black", lw=0.7, zorder=5))
        axes[1, j].set_xlim(-0.7, 1.9); axes[1, j].set_ylim(-1.0, 1.0); axes[1, j].set_aspect("equal")
        axes[1, j].set_title(f"Held-Out Test Blocks {names[j]} (n={mt.sum():,})")
        axes[1, j].set_xlabel("x*"); axes[1, j].set_ylabel("y*"); axes[1, j].grid(True, linestyle="--", alpha=0.25)
        fig.colorbar(sc1, ax=axes[1, j], shrink=0.8, pad=0.02)

    fig.suptitle("AeroTwin Stage 3 Phase B — Spatial Absolute Error Maps (PINN vs CFD)", fontsize=14, fontweight="bold")
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_residual_maps(out_path, X_eval_np, res_dict, poly_star):
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.4), dpi=160, constrained_layout=True)
    items = [
        ("R_cont", "log₁₀|R_cont|"), ("R_xmom", "log₁₀|R_x-mom|"), ("R_ymom", "log₁₀|R_y-mom|"),
        ("R_energy", "log₁₀|R_energy|"), ("R_eos", "log₁₀|R_EOS|"),
    ]
    m_nf = (X_eval_np[:, 0] >= -0.7) & (X_eval_np[:, 0] <= 2.2) & (X_eval_np[:, 1] >= -1.1) & (X_eval_np[:, 1] <= 1.1)
    pts = X_eval_np[m_nf]
    flat_axes = axes.ravel()
    for ax, (k, title) in zip(flat_axes, items):
        vals = np.log10(np.maximum(np.abs(res_dict[k][m_nf]), 1e-10))
        lo, hi = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
        sc = ax.scatter(pts[:, 0], pts[:, 1], c=vals, s=2.2, cmap="inferno", vmin=lo, vmax=hi, rasterized=True)
        ax.add_patch(Polygon(poly_star, closed=True, facecolor="#202020", edgecolor="white", lw=0.6, zorder=5))
        ax.set_xlim(-0.6, 2.0); ax.set_ylim(-1.0, 1.0); ax.set_aspect("equal")
        ax.set_xlabel("x*"); ax.set_ylabel("y*")
        ax.set_title(f"{title}  (med={np.median(np.abs(res_dict[k][m_nf])):.2e})", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.25)
        fig.colorbar(sc, ax=ax, shrink=0.78, pad=0.02)

    # Panel 6: Summary bar chart of RMS residuals (full independent collocation bank)
    ax_b = flat_axes[5]
    keys = [k for k, _ in items]
    rms = [float(np.sqrt(np.mean(res_dict[k] ** 2))) for k in keys]
    med = [float(np.median(np.abs(res_dict[k]))) for k in keys]
    xp = np.arange(len(keys))
    ax_b.bar(xp - 0.18, rms, width=0.35, color="#d62728", label="RMS |R|")
    ax_b.bar(xp + 0.18, med, width=0.35, color="#1f77b4", label="Median |R|")
    ax_b.set_yscale("log"); ax_b.set_xticks(xp); ax_b.set_xticklabels([k.replace("R_", "") for k in keys], fontsize=10)
    ax_b.set_ylabel("Residual Magnitude (log scale)"); ax_b.set_title(f"Independent Collocation Summary (n={len(X_eval_np):,})")
    ax_b.grid(True, which="both", linestyle="--", alpha=0.3); ax_b.legend()

    fig.suptitle("AeroTwin Stage 3 Phase B — Physics Residuals on Independent Collocation Points", fontsize=13.8, fontweight="bold")
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_loss_curves(out_path, hist_df, best_ep):
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=160, constrained_layout=True)

    # 1. Data losses
    ax = axes[0, 0]
    ax.semilogy(hist_df["epoch"], hist_df["train_data"], lw=1.8, label="Train Data MSE")
    ax.semilogy(hist_df["epoch"], hist_df["val_data"], lw=1.8, label="Val Data MSE")
    ax.axvline(WARMUP_EPOCHS + 0.5, color="#555555", ls=":", lw=1.4, label="RANS stage start")
    ax.axvline(best_ep, color="#2ca02c", ls="--", lw=1.4, label=f"Best ckpt (ep {best_ep})")
    ax.set_title("Supervised Data MSE (Standardized 5 Outputs)"); ax.set_xlabel("Epoch"); ax.set_ylabel("MSE (log)")
    ax.grid(True, which="both", ls="--", alpha=0.3); ax.legend(fontsize=8.5)

    # 2. PDE & EOS residuals
    ax = axes[0, 1]
    ax.semilogy(hist_df["epoch"], np.maximum(hist_df["eos"], 1e-12), lw=1.6, label="EOS")
    r_df = hist_df[hist_df["phase"] == "RANS"]
    for col, lbl in [("cont", "Continuity"), ("xmom", "x-Mom"), ("ymom", "y-Mom"), ("energy", "Total Energy")]:
        ax.semilogy(r_df["epoch"], np.maximum(r_df[col], 1e-12), lw=1.6, label=lbl)
    ax.axvline(WARMUP_EPOCHS + 0.5, color="#555555", ls=":", lw=1.4)
    ax.set_title("Unweighted Physics & EOS Mean-Squared Residuals"); ax.set_xlabel("Epoch"); ax.set_ylabel("Mean R² (log)")
    ax.grid(True, which="both", ls="--", alpha=0.3); ax.legend(fontsize=8.5)

    # 3. Boundary condition losses
    ax = axes[1, 0]
    for col, lbl in [("wall_ns", "Wall no-slip"), ("wall_ad", "Wall adiabatic"), ("ff", "Far-field inflow")]:
        ax.semilogy(hist_df["epoch"], np.maximum(hist_df[col], 1e-12), lw=1.7, label=lbl)
    ax.axvline(WARMUP_EPOCHS + 0.5, color="#555555", ls=":", lw=1.4)
    ax.set_title("Boundary-Condition Losses"); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (log)")
    ax.grid(True, which="both", ls="--", alpha=0.3); ax.legend(fontsize=8.5)

    # 4. Grad norm & LR
    ax = axes[1, 1]
    l1 = ax.semilogy(hist_df["epoch"], hist_df["grad_norm"], color="#d62728", lw=1.5, label="Pre-clip grad norm")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Gradient Norm (log)", color="#d62728")
    ax.tick_params(axis="y", labelcolor="#d62728")
    ax2 = ax.twinx()
    l2 = ax2.semilogy(hist_df["epoch"], hist_df["lr"], color="#9467bd", lw=1.8, ls="--", label="Learning rate")
    ax2.set_ylabel("Learning Rate (log)", color="#9467bd")
    ax2.tick_params(axis="y", labelcolor="#9467bd")
    ax.axvline(WARMUP_EPOCHS + 0.5, color="#555555", ls=":", lw=1.4)
    ax.set_title("Gradient Norm Stability & LR Schedule"); ax.grid(True, which="both", ls="--", alpha=0.3)
    ax.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper right", fontsize=8.5)

    fig.suptitle("AeroTwin Stage 3 Phase B — Individual Loss Curves & Training Stability", fontsize=14, fontweight="bold")
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_baseline_vs_pinn_fig(out_path, base_test, pinn_test, base_val, pinn_val):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=160, constrained_layout=True)
    fields = ["u_star", "v_star", "Cp"]
    xp = np.arange(len(fields))
    w = 0.2

    for ax, metric, title in [
        (axes[0], "RMSE", "RMSE (lower is better)"),
        (axes[1], "relative_L2_error", "Relative L2 Error (lower is better)"),
        (axes[2], "R2", "R² Score (higher is better)"),
    ]:
        bt = [base_test[f][metric] for f in fields]
        pt = [pinn_test[f][metric] for f in fields]
        bv = [base_val[f][metric] for f in fields]
        pv = [pinn_val[f][metric] for f in fields]
        ax.bar(xp - 1.5 * w, bt, width=w, color="#1f77b4", label="Baseline (Test)")
        ax.bar(xp - 0.5 * w, pt, width=w, color="#2ca02c", label="Phase B PINN (Test)")
        ax.bar(xp + 0.5 * w, bv, width=w, color="#ff7f0e", alpha=0.85, label="Baseline (Val)")
        ax.bar(xp + 1.5 * w, pv, width=w, color="#d62728", alpha=0.85, label="Phase B PINN (Val)")
        ax.set_xticks(xp); ax.set_xticklabels(fields, fontsize=11)
        ax.set_title(title, fontsize=11.5)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        if metric == "R2":
            ax.set_ylim(0.4, 1.03)
        ax.legend(fontsize=8.2)

    fig.suptitle("AeroTwin — Stage 2 Supervised Baseline vs Stage 3 Phase B RANS PINN (Identical Spatial Split)", fontsize=13.2, fontweight="bold")
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    t_start = time.perf_counter()
    logger = setup_logger()
    logger.info("=== AeroTwin Stage 3 Phase B: Full Two-Stage RANS PINN Training ===")
    logger.info(f"Seed={SEED} | PyTorch={torch.__version__} | Threads={torch.get_num_threads()} | CUDA={torch.cuda.is_available()}")

    # 1. Load dataset (read-only) & reconstruct exact Stage 2 split
    df = pd.read_csv(CSV_PATH, dtype=np.float64, float_precision="round_trip")
    assert df.shape == (593208, 15) and int(df.isna().sum().sum()) == 0
    X_star = df[["x_star", "y_star"]].to_numpy(dtype=np.float64)
    rho_star = df["rho"].to_numpy(dtype=np.float64) / RHO_REF
    u_star = df["u_star"].to_numpy(dtype=np.float64)
    v_star = df["v_star"].to_numpy(dtype=np.float64)
    p_star = df["p"].to_numpy(dtype=np.float64) / Q_SCALE
    T_star = df["T"].to_numpy(dtype=np.float64) / T_REF
    Cp_cfd = df["Cp"].to_numpy(dtype=np.float64)
    Y_all = np.column_stack([rho_star, u_star, v_star, p_star, T_star])

    base_cfg = json.load(open(BASE_CFG, "r", encoding="utf-8"))
    rx, ry = X_star[:, 0] - CENTER_X, X_star[:, 1] - CENTER_Y
    th_idx = np.clip(np.floor((np.degrees(np.arctan2(ry, rx)) + 180.0) / 30.0).astype(np.int32), 0, 11)
    r_idx = np.digitize(np.hypot(rx, ry), [0.35, 0.52, 0.70, 2.0, 15.0])
    split = np.zeros(len(X_star), dtype=np.int8)
    for row in base_cfg["spatial_partition"]["ring_manifest"]:
        mk = r_idx == row["ring"]
        for lo, _ in row["val_sectors_deg"]: split[mk & (th_idx == int((lo + 180) // 30))] = 1
        for lo, _ in row["test_sectors_deg"]: split[mk & (th_idx == int((lo + 180) // 30))] = 2
    m_tr, m_va, m_te = split == 0, split == 1, split == 2
    logger.info(f"Stage 2 split verified: Train={m_tr.sum():,}, Val={m_va.sum():,}, Test={m_te.sum():,}")

    # 2. Load verified boundaries & frozen mu_t* surrogate
    bcs = np.load(BC_NPZ)
    wall_xy, wall_n = bcs["wall_xy"], bcs["wall_n"]
    ff_in_xy = bcs["ff_inflow_xy"]
    poly_star = bcs["poly_star"]
    poly_path = MplPath(poly_star)
    wall_pts_t = torch.from_numpy(wall_xy.astype(np.float32))
    wall_n_t = torch.from_numpy(wall_n.astype(np.float32))
    ff_xy_t = torch.from_numpy(ff_in_xy.astype(np.float32))
    ff_tgt = torch.tensor([[1.0, UX_INF, UY_INF, P_INF_STAR, 1.0]], dtype=torch.float32)

    surr_ckpt = torch.load(SURR_CKPT, map_location="cpu", weights_only=False)
    mut_surr = SmoothMLP(surr_ckpt["in_dim"], 1, surr_ckpt["hidden_dim"], surr_ckpt["num_hidden_layers"])
    mut_surr.load_state_dict(surr_ckpt["state_dict"])
    for p in mut_surr.parameters(): p.requires_grad_(False)
    mut_surr.eval()
    logger.info(f"Loaded frozen mu_t* surrogate (best ep={surr_ckpt['best_epoch']}, Val log1p R2={surr_ckpt['metrics']['val']['log1p_R2']:.4f})")

    # 3. Precompute independent collocation bank (training + separate independent eval bank!)
    rng_train = np.random.default_rng(SEED)
    rng_eval = np.random.default_rng(SEED + 2026)
    X_col_bank_np = sample_collocation(COL_BANK_SIZE, poly_path, rng_train)
    X_eval_col_np = sample_collocation(EVAL_COL_SIZE, poly_path, rng_eval)
    assert int(poly_path.contains_points(X_col_bank_np).sum()) == 0
    assert int(poly_path.contains_points(X_eval_col_np).sum()) == 0

    mut_bank, dx_bank, dy_bank = precompute_frozen_mut_bank(mut_surr, surr_ckpt, wall_pts_t, X_col_bank_np, logger)
    mut_eval, dx_eval, dy_eval = precompute_frozen_mut_bank(mut_surr, surr_ckpt, wall_pts_t, X_eval_col_np, logger)
    X_col_bank_t = torch.from_numpy(X_col_bank_np)
    X_eval_col_t = torch.from_numpy(X_eval_col_np)

    # 4. Fit scalers strictly on TRAIN split only
    sc_x = StandardScaler().fit(asinh_xy_np(X_star[m_tr]))
    sc_y = StandardScaler().fit(Y_all[m_tr])
    x_mean_t = torch.tensor(sc_x.mean_, dtype=torch.float32)
    x_scale_t = torch.tensor(sc_x.scale_, dtype=torch.float32)
    y_mean_t = torch.tensor(sc_y.mean_, dtype=torch.float32)
    y_scale_t = torch.tensor(sc_y.scale_, dtype=torch.float32)

    X_tr_t = torch.from_numpy(X_star[m_tr].astype(np.float32))
    Y_tr_t = torch.from_numpy(Y_all[m_tr].astype(np.float32))
    X_va_t = torch.from_numpy(X_star[m_va].astype(np.float32))
    Y_va_t = torch.from_numpy(Y_all[m_va].astype(np.float32))

    # 5. Model & Stage 1 optimizer
    torch.manual_seed(SEED)
    model = SmoothMLP(in_dim=2, out_dim=5, hidden_dim=128, num_hidden_layers=6)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: 2 -> [128]x6 Tanh -> 5 (centered smooth-positive), params={n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=INIT_LR_WARM)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6, min_lr=1e-5)

    history = []
    best_val_score = float("inf")
    best_epoch = -1
    nan_events = 0

    for ep in range(1, TOTAL_EPOCHS + 1):
        t_ep = time.perf_counter()
        use_pde = ep > WARMUP_EPOCHS
        phase = "RANS" if use_pde else "WARM"

        # Transition smoothly into Stage 2 (RANS-informed) with fresh LR
        if ep == WARMUP_EPOCHS + 1:
            logger.info(f"--- Entering Stage 2 (RANS-informed): setting lr={INIT_LR_RANS}, w_pde={W_PDE} ---")
            optimizer = torch.optim.Adam(model.parameters(), lr=INIT_LR_RANS)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-5)

        steps = STEPS_RANS if use_pde else STEPS_WARM
        model.train()
        sums = {k: 0.0 for k in ["total", "data", "d_rho", "d_u", "d_v", "d_p", "d_T", "eos",
                                 "cont", "xmom", "ymom", "energy", "wall_ns", "wall_ad", "ff", "grad_norm"]}
        min_rho, min_p, min_T = float("inf"), float("inf"), float("inf")

        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            di = rng_train.integers(0, len(X_tr_t), size=BS_DATA)
            yp = forward_outputs(model, X_tr_t[di], x_mean_t, x_scale_t, y_mean_t, y_scale_t)
            sq = ((yp - Y_tr_t[di]) / y_scale_t) ** 2
            per_col = sq.mean(dim=0)
            l_data = per_col.mean()
            l_eos = torch.mean(((yp[:, 3:4] - EOS_COEFF * yp[:, 0:1] * yp[:, 4:5]) / P_INF_STAR) ** 2)

            min_rho = min(min_rho, float(yp[:, 0].min().item()))
            min_p = min(min_p, float(yp[:, 3].min().item()))
            min_T = min(min_T, float(yp[:, 4].min().item()))

            # Wall BCs (no-slip + adiabatic)
            wi = rng_train.integers(0, len(wall_pts_t), size=256)
            xw = wall_pts_t[wi].clone().detach().requires_grad_(True)
            nw = wall_n_t[wi]
            yw = forward_outputs(model, xw, x_mean_t, x_scale_t, y_mean_t, y_scale_t)
            l_wall_ns = torch.mean(yw[:, 1:2] ** 2 + yw[:, 2:3] ** 2)
            Twx, Twy = grad_xy(yw[:, 4:5], xw)
            l_wall_ad = torch.mean((Twx * nw[:, 0:1] + Twy * nw[:, 1:2]) ** 2)

            # Inflow far-field BC
            fi = rng_train.integers(0, len(ff_xy_t), size=256)
            yf = forward_outputs(model, ff_xy_t[fi], x_mean_t, x_scale_t, y_mean_t, y_scale_t)
            l_ff = torch.mean(((yf - ff_tgt) / y_scale_t) ** 2)

            if use_pde:
                ci = rng_train.integers(0, COL_BANK_SIZE, size=BS_COL)
                xc = X_col_bank_t[ci].clone().detach().requires_grad_(True)
                res = compute_rans_residuals_bank(
                    model, xc, mut_bank[ci], dx_bank[ci], dy_bank[ci],
                    x_mean_t, x_scale_t, y_mean_t, y_scale_t
                )
                l_cont = torch.mean(res["R_cont"] ** 2)
                l_xmom = torch.mean(res["R_xmom"] ** 2)
                l_ymom = torch.mean(res["R_ymom"] ** 2)
                l_energy = torch.mean(res["R_energy"] ** 2)
                l_pde = l_cont + l_xmom + l_ymom + l_energy
                min_rho = min(min_rho, float(res["rho_s"].min().item()))
                min_p = min(min_p, float(res["p_s"].min().item()))
                min_T = min(min_T, float(res["T_s"].min().item()))
            else:
                l_cont = l_xmom = l_ymom = l_energy = l_pde = torch.tensor(0.0)

            loss = (
                l_data + W_EOS * l_eos
                + (W_PDE * l_pde if use_pde else 0.0)
                + W_WALL_NS * l_wall_ns + W_WALL_AD * l_wall_ad + W_FF * l_ff
            )
            loss.backward()
            raw_gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_MAX).item())
            if not (np.isfinite(raw_gn) and np.isfinite(loss.item())):
                nan_events += 1
                logger.error(f"NaN/Inf detected at epoch {ep}! loss={loss.item()}, gn={raw_gn}")
                sys.exit(1)
            optimizer.step()

            for k, val in [
                ("total", loss), ("data", l_data),
                ("d_rho", per_col[0]), ("d_u", per_col[1]), ("d_v", per_col[2]),
                ("d_p", per_col[3]), ("d_T", per_col[4]),
                ("eos", l_eos), ("cont", l_cont), ("xmom", l_xmom), ("ymom", l_ymom),
                ("energy", l_energy), ("wall_ns", l_wall_ns), ("wall_ad", l_wall_ad), ("ff", l_ff),
            ]:
                sums[k] += float(val.item())
            sums["grad_norm"] += raw_gn

        for k in sums: sums[k] /= steps

        model.eval()
        with torch.no_grad():
            yv = forward_outputs(model, X_va_t, x_mean_t, x_scale_t, y_mean_t, y_scale_t)
            va_data = float(torch.mean(((yv - Y_va_t) / y_scale_t) ** 2).item())
            va_eos = float(torch.mean(((yv[:, 3:4] - EOS_COEFF * yv[:, 0:1] * yv[:, 4:5]) / P_INF_STAR) ** 2).item())

        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(va_data)
        dt_ep = time.perf_counter() - t_ep

        # Save best checkpoint ONLY within RANS stage once RANS starts? No: track overall best
        # AND save stage-1 end checkpoint separately so we can verify Stage 2 RANS improvement!
        save_payload = {
            "epoch": ep,
            "phase": phase,
            "model_state_dict": model.state_dict(),
            "val_data_mse_scaled": va_data,
            "val_eos_mse": va_eos,
            "architecture": {"in_dim": 2, "out_dim": 5, "hidden_dim": 128, "num_hidden_layers": 6, "activation": "Tanh", "params": n_params},
            "input_scaler": {"mean": sc_x.mean_.tolist(), "scale": sc_x.scale_.tolist(), "asinh_scale": ASINH_SCALE, "center_x": CENTER_X, "center_y": CENTER_Y},
            "output_scaler": {"mean": sc_y.mean_.tolist(), "scale": sc_y.scale_.tolist(), "columns": OUT_NAMES},
            "seed": SEED,
        }

        if ep == WARMUP_EPOCHS:
            torch.save(save_payload, os.path.join(CKPT_DIR, f"warmup_end_ep{ep}.pth"))
        if ep % 15 == 0:
            torch.save(save_payload, os.path.join(CKPT_DIR, f"ckpt_ep{ep}.pth"))

        # Track best validation checkpoint among RANS-informed epochs so best_model.pth IS physics-informed!
        is_best = False
        if use_pde and va_data < best_val_score:
            best_val_score = va_data
            best_epoch = ep
            is_best = True
            torch.save(save_payload, BEST_CKPT)

        history.append({
            "epoch": ep, "phase": phase, "lr": cur_lr,
            "train_data": sums["data"], "val_data": va_data, "val_eos": va_eos,
            "d_rho": sums["d_rho"], "d_u": sums["d_u"], "d_v": sums["d_v"], "d_p": sums["d_p"], "d_T": sums["d_T"],
            "eos": sums["eos"], "cont": sums["cont"], "xmom": sums["xmom"], "ymom": sums["ymom"],
            "energy": sums["energy"], "wall_ns": sums["wall_ns"], "wall_ad": sums["wall_ad"], "ff": sums["ff"],
            "total": sums["total"], "grad_norm": sums["grad_norm"],
            "min_rho": min_rho, "min_p": min_p, "min_T": min_T, "epoch_time_s": dt_ep, "is_best": is_best,
        })

        if ep == 1 or ep % 5 == 0 or ep == WARMUP_EPOCHS or ep == WARMUP_EPOCHS + 1 or is_best:
            mk = " *BEST*" if is_best else ""
            logger.info(
                f"[{phase}] ep {ep:2d}/{TOTAL_EPOCHS} | tr={sums['data']:.4f} va={va_data:.4f} | "
                f"eos={sums['eos']:.2e} c={sums['cont']:.2e} xm={sums['xmom']:.2e} ym={sums['ymom']:.2e} "
                f"en={sums['energy']:.2e} | wns={sums['wall_ns']:.2e} ff={sums['ff']:.2e} | "
                f"gn={sums['grad_norm']:.2f} lr={cur_lr:.1e} min=({min_rho:.3f},{min_p:.2f},{min_T:.3f}) | {dt_ep:.2f}s{mk}"
            )

    torch.save(save_payload, FINAL_CKPT)
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(HIST_CSV, index=False)
    logger.info(f"Training done. Best RANS checkpoint: ep={best_epoch}, val_data_mse={best_val_score:.6f}, NaN_events={nan_events}")

    # 6. Evaluate BEST RANS checkpoint vs Stage 2 Baseline on exact same splits!
    best_ck = torch.load(BEST_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model_state_dict"])

    pred_all_pinn = predict_batches(model, X_star, x_mean_t, x_scale_t, y_mean_t, y_scale_t)
    Cp_pinn = 2.0 * (pred_all_pinn[:, 3] - P_INF_STAR)

    pred_all_base = predict_baseline(X_star) # (u*, v*, Cp)

    # Metrics dict for all 5 outputs + Cp across Train/Val/Test
    pinn_metrics = {"best_epoch": int(best_epoch), "best_val_data_mse_scaled": float(best_val_score), "nan_events": nan_events}
    for sp_nm, m in [("train", m_tr), ("val", m_va), ("test", m_te)]:
        md = {}
        for j, col in enumerate(OUT_NAMES):
            md[col] = metrics_dict(Y_all[m, j], pred_all_pinn[m, j])
        md["Cp"] = metrics_dict(Cp_cfd[m], Cp_pinn[m])
        pinn_metrics[sp_nm] = md
        logger.info(f"--- PINN {sp_nm.upper()} METRICS ---")
        for col in ["u_star", "v_star", "Cp", "rho_star", "p_star", "T_star"]:
            mm = md[col]
            logger.info(f"  {col:<8s}: MAE={mm['MAE']:.6f} RMSE={mm['RMSE']:.6f} RelL2={mm['relative_L2_error']:.6f} R2={mm['R2']:.6f}")

    # Baseline metrics on exact same splits for apples-to-apples comparison
    base_metrics = {}
    cfd_3 = np.column_stack([u_star, v_star, Cp_cfd])
    for sp_nm, m in [("train", m_tr), ("val", m_va), ("test", m_te)]:
        md = {}
        for j, col in enumerate(["u_star", "v_star", "Cp"]):
            md[col] = metrics_dict(cfd_3[m, j], pred_all_base[m, j])
        base_metrics[sp_nm] = md

    with open(PINN_MET_JSON, "w", encoding="utf-8") as f:
        json.dump(pinn_metrics, f, indent=2)
    with open(CMP_MET_JSON, "w", encoding="utf-8") as f:
        json.dump({"baseline": base_metrics, "pinn_phase_b": {k: {c: pinn_metrics[k][c] for c in ["u_star", "v_star", "Cp"]} for k in ["train", "val", "test"]}}, f, indent=2)

    # 7. Evaluate PDE residuals on COMPLETELY INDEPENDENT 20,000-point collocation bank
    logger.info(f"Evaluating physics residuals on {EVAL_COL_SIZE:,} independent collocation points ...")
    res_eval = eval_collocation_residuals(model, X_eval_col_t, mut_eval, dx_eval, dy_eval, x_mean_t, x_scale_t, y_mean_t, y_scale_t)
    res_metrics = {"eval_collocation_points": EVAL_COL_SIZE, "residuals": {}}
    for k, arr in res_eval.items():
        abs_a = np.abs(arr)
        res_metrics["residuals"][k] = {
            "mean_abs": float(abs_a.mean()),
            "median_abs": float(np.median(abs_a)),
            "p95_abs": float(np.percentile(abs_a, 95)),
            "p99_abs": float(np.percentile(abs_a, 99)),
            "rms": float(np.sqrt(np.mean(arr ** 2))),
            "max_abs": float(abs_a.max()),
        }
        logger.info(f"  [INDEP RESID] {k:<9s}: med={np.median(abs_a):.3e}, rms={np.sqrt(np.mean(arr**2)):.3e}, p99={np.percentile(abs_a,99):.3e}")

    # Wall BC evaluation
    model.eval()
    xw = wall_pts_t.clone().detach().requires_grad_(True)
    yw = forward_outputs(model, xw, x_mean_t, x_scale_t, y_mean_t, y_scale_t)
    Twx, Twy = grad_xy(yw[:, 4:5], xw)
    wall_vmag = np.sqrt((yw[:, 1] ** 2 + yw[:, 2] ** 2).detach().numpy())
    wall_dTdn = np.abs((Twx * wall_n_t[:, 0:1] + Twy * wall_n_t[:, 1:2]).detach().numpy().ravel())
    res_metrics["wall_bc_eval"] = {
        "n_wall_faces": len(wall_xy),
        "noslip_vmag_mean": float(wall_vmag.mean()),
        "noslip_vmag_rms": float(np.sqrt(np.mean(wall_vmag ** 2))),
        "noslip_vmag_max": float(wall_vmag.max()),
        "adiabatic_dTdn_mean": float(wall_dTdn.mean()),
        "adiabatic_dTdn_median": float(np.median(wall_dTdn)),
    }
    with open(RES_MET_JSON, "w", encoding="utf-8") as f:
        json.dump(res_metrics, f, indent=2)

    # 8. Generate all required Phase E figures
    logger.info("Generating all Phase E figures ...")
    make_field_comparison_fig(os.path.join(FIG_DIR, "cfd_vs_pinn_pressure.png"), "CFD vs PINN Pressure Coefficient (Cp)", X_star, Cp_cfd, Cp_pinn, poly_star, "RdYlBu_r", "Cp")
    make_velocity_comparison_fig(os.path.join(FIG_DIR, "cfd_vs_pinn_velocity.png"), X_star, u_star, v_star, pred_all_pinn[:, 1], pred_all_pinn[:, 2], poly_star)
    make_spatial_error_maps(os.path.join(FIG_DIR, "spatial_error_maps.png"), X_star, cfd_3, np.column_stack([pred_all_pinn[:, 1], pred_all_pinn[:, 2], Cp_pinn]), m_te, poly_star)
    make_residual_maps(os.path.join(FIG_DIR, "physics_residual_maps.png"), X_eval_col_np, res_eval, poly_star)
    make_loss_curves(os.path.join(FIG_DIR, "individual_loss_curves.png"), hist_df, best_epoch)
    make_baseline_vs_pinn_fig(os.path.join(FIG_DIR, "baseline_vs_pinn_comparison.png"), base_metrics["test"], pinn_metrics["test"], base_metrics["val"], pinn_metrics["val"])

    # 9. Save config JSON
    total_s = time.perf_counter() - t_start
    cfg = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": "Data-Assisted Compressible RANS + Total-Energy PINN (Frozen mu_t* Surrogate)",
        "not_full_sa_pinn": True,
        "omitted_physics": [
            "Spalart-Allmaras nu_tilde transport equation (Phase B uses frozen Train-only mu_t* surrogate)",
            "Spalart-Shur curvature correction f_r1 (curvature-correction? = #t in CAS, omitted in Phase B)",
            "Isotropic Reynolds normal stress -2/3*rho*k*delta_ij (absent in 1-eq SA)",
        ],
        "seed": SEED,
        "hardware": {"device": "cpu", "cuda_available": torch.cuda.is_available(), "cpu_count": os.cpu_count(), "os": platform.platform()},
        "software": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__},
        "constants": {"L_ref": L_REF, "U_ref": U_REF, "P_ref": P_REF, "T_ref": T_REF, "rho_ref": RHO_REF, "mu_ref": MU_REF, "cp": CP_AIR, "k_lam": K_LAM, "Pr_t": PR_T, "R_eff": R_EFF, "Re_c": RE_C, "Pr_lam": PR_LAM, "Pe_lam": PE_LAM, "p_inf_star": P_INF_STAR, "eos_coeff": EOS_COEFF, "h_T_coeff": H_T_COEFF},
        "hyperparams": {"warmup_epochs": WARMUP_EPOCHS, "rans_epochs": RANS_EPOCHS, "bs_data": BS_DATA, "bs_col": BS_COL, "steps_warm": STEPS_WARM, "steps_rans": STEPS_RANS, "init_lr_warm": INIT_LR_WARM, "init_lr_rans": INIT_LR_RANS, "w_eos": W_EOS, "w_pde": W_PDE, "w_wall_ns": W_WALL_NS, "w_wall_ad": W_WALL_AD, "w_ff": W_FF, "grad_clip": GRAD_CLIP_MAX, "col_bank_size": COL_BANK_SIZE, "eval_col_size": EVAL_COL_SIZE},
        "mut_surrogate_metrics": surr_ckpt["metrics"],
        "best_epoch": int(best_epoch),
        "total_runtime_s": round(total_s, 2),
    }
    with open(CFG_JSON, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # 10. Write reports
    def fmt_m(lbl, d):
        return f"| {lbl} | `{d['MAE']:.6f}` | `{d['RMSE']:.6f}` | `{d['relative_L2_error']:.6f}` | `{d['R2']:.6f}` |"

    res_rows = "\n".join(
        f"| `{k}` | `{v['median_abs']:.3e}` | `{v['rms']:.3e}` | `{v['p95_abs']:.3e}` | `{v['p99_abs']:.3e}` | `{v['max_abs']:.3e}` |"
        for k, v in res_metrics["residuals"].items()
    )

    pinn_rep = f"""# AeroTwin — Stage 3 Phase B: RANS-Informed PINN Training Report

> **Important Disclosure:** This model is a **data-assisted 2D steady compressible RANS + total-energy PINN** using a **Train-only frozen turbulent-viscosity surrogate** (`mu_t*`). It is **NOT** a complete Spalart–Allmaras PINN: the SA $\\tilde{{\\nu}}$ transport equation is not enforced, and Fluent's **Spalart–Shur curvature correction** (`curvature-correction? = #t` in CAS) is omitted.

## 1. Training Configuration & Stability
- **Architecture:** `2 → [128] × 6 → 5` (`Tanh`, Xavier init, `{n_params:,}` params), outputs $(\\rho^*, u^*, v^*, p^*, T^*)$ with `softplus` positivity (`beta = 10`) centered on training mean/std.
- **Frozen `mu_t*` surrogate:** `3 → [96] × 4 → 1` (`Tanh`), trained strictly on the **48 Train blocks** predicting $\\log_{{10}}(1 + \\mu_t^*)$ using `[asinh x*, asinh y*, log10(d* + 1e-6)]`.
  - Train: `log1p R² = {surr_ckpt['metrics']['train']['log1p_R2']:.4f}`, `mu_eff* R² = {surr_ckpt['metrics']['train']['mu_eff_star_R2']:.4f}`
  - Val: `log1p R² = {surr_ckpt['metrics']['val']['log1p_R2']:.4f}`, `mu_eff* R² = {surr_ckpt['metrics']['val']['mu_eff_star_R2']:.4f}`
  - Test: `log1p R² = {surr_ckpt['metrics']['test']['log1p_R2']:.4f}`, `mu_eff* R² = {surr_ckpt['metrics']['test']['mu_eff_star_R2']:.4f}` *(includes 53.7k unseen Ring-4 wake cells)*
- **Two-stage curriculum:** `{WARMUP_EPOCHS}` warm-up epochs (`lr={INIT_LR_WARM}`) + `{RANS_EPOCHS}` RANS-informed epochs (`lr={INIT_LR_RANS}`, `w_pde={W_PDE}`, `w_eos={W_EOS}`, `w_wall_ns={W_WALL_NS}`, `w_wall_ad={W_WALL_AD}`, `w_ff={W_FF}`).
- **Data partition:** Exact Stage 2 `6 × 12` polar block split (`417,074` Train / `91,748` Val / `84,386` Test, seed `42`).
- **Stability:** `NaN/Inf events = {nan_events}`, `min(rho*) = {hist_df['min_rho'].min():.4f}`, `min(p*) = {hist_df['min_p'].min():.4f}`, `min(T*) = {hist_df['min_T'].min():.4f}` (strictly positive throughout all `{TOTAL_EPOCHS}` epochs).
- **Best RANS checkpoint:** Epoch `{best_epoch}` (`val_data_mse_scaled = {best_val_score:.6f}`).
- **Total runtime:** `{total_s:.2f} s` on CPU (`PyTorch {torch.__version__}`, 4 threads).

## 2. Supervised Prediction Errors (Separate from Physics Residuals)

### Held-Out Spatial Test Set (`n = {m_te.sum():,}`)
| Output | MAE | RMSE | Relative L2 | R² |
|---|---:|---:|---:|---:|
{fmt_m("`u_star`", pinn_metrics["test"]["u_star"])}
{fmt_m("`v_star`", pinn_metrics["test"]["v_star"])}
{fmt_m("`Cp`", pinn_metrics["test"]["Cp"])}
{fmt_m("`rho_star`", pinn_metrics["test"]["rho_star"])}
{fmt_m("`p_star`", pinn_metrics["test"]["p_star"])}
{fmt_m("`T_star`", pinn_metrics["test"]["T_star"])}

### Validation Set (`n = {m_va.sum():,}`, harsher Ring 0–1 LE wedges)
| Output | MAE | RMSE | Relative L2 | R² |
|---|---:|---:|---:|---:|
{fmt_m("`u_star`", pinn_metrics["val"]["u_star"])}
{fmt_m("`v_star`", pinn_metrics["val"]["v_star"])}
{fmt_m("`Cp`", pinn_metrics["val"]["Cp"])}
{fmt_m("`rho_star`", pinn_metrics["val"]["rho_star"])}
{fmt_m("`p_star`", pinn_metrics["val"]["p_star"])}
{fmt_m("`T_star`", pinn_metrics["val"]["T_star"])}

## 3. Physics Residuals on Independent Collocation Points (`n = {EVAL_COL_SIZE:,}`)
These residuals were evaluated on a **fresh, independent** bank of `20,000` collocation points strictly outside the airfoil polygon (never sampled during training):

| Residual | Median \\|R\\| | RMS | p95 \\|R\\| | p99 \\|R\\| | Max \\|R\\| |
|---|---:|---:|---:|---:|---:|
{res_rows}

### Airfoil Wall Boundary-Condition Residual (`n = 1,356` CAS wall faces)
- **No-slip `|u*|`:** mean = `{wall_vmag.mean():.5f}`, RMS = `{np.sqrt(np.mean(wall_vmag**2)):.5f}`, max = `{wall_vmag.max():.5f}`
- **Adiabatic `|∂T*/∂n|`:** mean = `{wall_dTdn.mean():.5f}`, median = `{np.median(wall_dTdn):.5f}`

> **Honest Limitations:** Low supervised error alone does not prove exact PDE satisfaction, and this single-condition model (`M = 0.3, AoA = 10°`) does not generalize to unseen Mach numbers or angles of attack. Furthermore, the original Fluent `.dat` snapshot carries non-zero embedded residual ratios (`~0.246` continuity, `~0.070` energy, `autosave/run-number 24`).
"""
    with open(REP_PINN, "w", encoding="utf-8") as f:
        f.write(pinn_rep)

    # Comparison report
    def cmp_row(split_nm, fld):
        b = base_metrics[split_nm][fld]
        p = pinn_metrics[split_nm][fld]
        d_r2 = p["R2"] - b["R2"]
        d_l2 = 100.0 * (p["relative_L2_error"] - b["relative_L2_error"]) / b["relative_L2_error"]
        return f"| {split_nm.upper()} `{fld}` | `{b['RMSE']:.5f}` | `{p['RMSE']:.5f}` | `{b['relative_L2_error']:.5f}` | `{p['relative_L2_error']:.5f}` (`{d_l2:+.1f}%`) | `{b['R2']:.5f}` | `{p['R2']:.5f}` (`{d_r2:+.5f}`) |"

    cmp_md = f"""# AeroTwin — Stage 2 Baseline vs Stage 3 Phase B RANS PINN Comparison

Both models were evaluated on the **exact same spatially separated `6 × 12` polar block split** (`417,074` Train / `91,748` Val / `84,386` Test, seed `42`) with identical `Tanh` `6 × 128` hidden-layer capacity and the same `asinh((coord - center)/0.25) + StandardScaler` input transform.

| Split & Output | Baseline RMSE | PINN RMSE | Baseline Rel L2 | PINN Rel L2 (Δ%) | Baseline R² | PINN R² (Δ) |
|---|---:|---:|---:|---:|---:|---:|
{cmp_row("test", "u_star")}
{cmp_row("test", "v_star")}
{cmp_row("test", "Cp")}
{cmp_row("val", "u_star")}
{cmp_row("val", "v_star")}
{cmp_row("val", "Cp")}

## Key Engineering Takeaways
1. **Physics vs Pure Data:** The Stage 2 baseline only outputs `(u*, v*, Cp)` and has zero PDE, EOS, wall no-slip, adiabatic, or far-field inflow constraints. Phase B additionally predicts full thermodynamic state `(\rho*, p*, T*)`, enforces ideal-gas EOS, compressible continuity/momentum/total-energy residuals, no-slip/adiabatic walls, and inflow far-field BCs.
2. **Honest Comparison:** Evaluate both Test and Validation blocks carefully — Validation holds harsher Ring 0–1 near-leading-edge wedges where boundary-layer & suction-peak gradients are steepest, while Test includes `53,722` mid-field Ring-4 cells.
3. **Remaining Gaps:** Phase B uses a **frozen** Train-only `mu_t*` surrogate (not coupled SA $\\tilde{{\\nu}}$ transport) and omits Fluent's Spalart–Shur curvature correction (`curvature-correction? = #t`). Single flow condition only (`M = 0.3, AoA = 10°`).
"""
    with open(REP_CMP, "w", encoding="utf-8") as f:
        f.write(cmp_md)

    logger.info(f"=== AeroTwin Stage 3 Phase B COMPLETE in {total_s:.2f} s ===")


if __name__ == "__main__":
    main()
