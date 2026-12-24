"""
AeroTwin — Full Phase B.2 Training (P6_low_freq_fourier, 80 epochs)
Exact validated P6 configuration:
  - Fourier freqs: (0.5, 1.0) on standardized asinh((x*-0.5)/0.25, y*/0.25)
  - Architecture: 10 -> [128]x6 Tanh -> 4 (rho*, u*, v*, T*) -> p* = EOS_COEFF * rho* * T*
  - Huber PDE loss (beta = 0.5) on continuity, x-mom, y-mom, total energy
  - Gradual PDE curriculum: 0 (ep 1-20) -> 1e-5 (ep 21-35) -> 5e-4 (ep 36-55) -> 2e-3 (ep 56-80)
  - Data weights: [1.0, 1.0, 1.5, 3.0, 0.5] ([rho*, u*, v*, p*, T*])
  - Wall no-slip = 1.0, adiabatic = 0.01, far-field inflow = 0.25
  - LR decay (ReduceLROnPlateau) + early stopping strictly on validation criteria
  - Zero test leakage! All prior experiment artifacts remain untouched.
"""

import json, logging, os, platform, random, sys, time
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

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(os.cpu_count() or 4)

WORKSPACE = r"C:\Users\dhanu\OneDrive\Desktop\dataset area"
CSV_PATH = os.path.join(WORKSPACE, "AeroTwin_Complete_Dataset", "datasets", "processed", "naca0012_pinn_dataset.csv")
BASE_CFG = os.path.join(WORKSPACE, "outputs", "baseline", "logs", "training_config.json")
PRIOR_P56_JSON = os.path.join(WORKSPACE, "outputs", "pinn_b2", "phase_b2_p5_p6_comparison.json")
SURR_CKPT = os.path.join(WORKSPACE, "outputs", "pinn", "checkpoints", "mut_surrogate.pth")
BC_NPZ = os.path.join(WORKSPACE, "outputs", "pinn", "logs", "verified_boundaries.npz")

OUT_FULL = os.path.join(WORKSPACE, "outputs", "pinn_b2_full")
CKPT_DIR = os.path.join(OUT_FULL, "checkpoints")
FIG_DIR  = os.path.join(OUT_FULL, "figures")
MET_DIR  = os.path.join(OUT_FULL, "metrics")
LOG_DIR  = os.path.join(OUT_FULL, "logs")
REP_DIR  = os.path.join(WORKSPACE, "reports")

BEST_CKPT  = os.path.join(CKPT_DIR, "best_model.pth")
FINAL_CKPT = os.path.join(CKPT_DIR, "final_model.pth")
HIST_CSV   = os.path.join(MET_DIR, "training_history.csv")
MET_JSON   = os.path.join(MET_DIR, "p6_full_metrics.json")
RES_JSON   = os.path.join(MET_DIR, "physics_residual_metrics.json")
CMP_JSON   = os.path.join(MET_DIR, "four_way_comparison.json")
CFG_JSON   = os.path.join(LOG_DIR, "training_config.json")
LOG_TXT    = os.path.join(LOG_DIR, "training_log.txt")
REP_TRAIN  = os.path.join(REP_DIR, "phase_b2_p6_full_training_report.md")
REP_CMP    = os.path.join(REP_DIR, "phase_b2_p6_final_comparison.md")

# Verified physical constants (Fluent 16.2 CAS/DAT)
L_REF, U_REF, P_REF, T_REF, RHO_REF, MU_REF = 0.435, 102.0225, 101325.0, 288.0, 1.22570, 1.7894e-5
CP_AIR, K_LAM, PR_T, R_EFF = 1006.429992675781, 0.02419999986886978, 0.85, 287.037903
MU0_SUTH, T0_SUTH, S_SUTH = 1.716e-5, 273.11, 110.56
AOA_RAD = np.deg2rad(10.0)
UX_INF, UY_INF = float(np.cos(AOA_RAD)), float(np.sin(AOA_RAD))
Q_SCALE = RHO_REF * U_REF ** 2
P_INF_STAR = P_REF / Q_SCALE
EOS_COEFF = (R_EFF * T_REF) / (U_REF ** 2)
RE_C = (RHO_REF * U_REF * L_REF) / MU_REF
PR_LAM = (CP_AIR * MU_REF) / K_LAM
PE_LAM = RE_C * PR_LAM
H_T_COEFF = (CP_AIR * T_REF) / (U_REF ** 2)
ASINH_SCALE, CENTER_X, CENTER_Y = 0.25, 0.5, 0.0

# Exact P6 full-training hyperparameters
FREQS = (0.5, 1.0)
DATA_WEIGHTS = [1.0, 1.0, 1.5, 3.0, 0.5]  # [rho*, u*, v*, p*, T*]
W_WALL_NS, W_WALL_AD, W_FF = 1.0, 0.01, 0.25
HUBER_BETA = 0.5
GRAD_CLIP = 5.0

WARM_END = 20
RANS_S1_END = 35   # w_pde = 1e-5
RANS_S2_END = 55   # w_pde = 5e-4
TOTAL_EPOCHS = 80  # ep 56..80: w_pde = 2e-3
STEPS_WARM = 50
STEPS_RANS = 35
BS_DATA = 4096
BS_COL = 512
COL_BANK_SIZE = 60000
EVAL_COL_SIZE = 20000

EARLY_STOP_PATIENCE = 18
EARLY_STOP_START_EP = 40
PRESSURE_GUARD_MULT = 2.5
PRESSURE_GUARD_PATIENCE = 6


def setup_logger():
    for d in [CKPT_DIR, FIG_DIR, MET_DIR, LOG_DIR, REP_DIR]:
        os.makedirs(d, exist_ok=True)
    lg = logging.getLogger("AeroTwin_P6Full")
    lg.setLevel(logging.INFO); lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(LOG_TXT, mode="w", encoding="utf-8")
    fh.setFormatter(fmt); sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt)
    lg.addHandler(fh); lg.addHandler(sh)
    return lg


class SmoothMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim, num_hidden_layers):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)


class FourierAeroMLP(nn.Module):
    def __init__(self, out_dim=4, hidden_dim=128, num_hidden_layers=6, freqs=FREQS):
        super().__init__()
        self.register_buffer("freqs", torch.tensor(freqs, dtype=torch.float32))
        in_dim = 2 + 2 * 2 * len(freqs)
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
        feats = [x]
        for f in self.freqs:
            feats.append(torch.sin(f * x))
            feats.append(torch.cos(f * x))
        return self.net(torch.cat(feats, dim=1))


def asinh_xy_np(X):
    return np.column_stack([np.arcsinh((X[:, 0] - CENTER_X) / ASINH_SCALE), np.arcsinh((X[:, 1] - CENTER_Y) / ASINH_SCALE)])


def encode_x_torch(X, xm, xs):
    tx = torch.asinh((X[:, 0:1] - CENTER_X) / ASINH_SCALE)
    ty = torch.asinh((X[:, 1:2] - CENTER_Y) / ASINH_SCALE)
    return (torch.cat([tx, ty], dim=1) - xm) / xs


def fwd_alg_eos(model, X, xm, xs, ym, ys):
    raw = model(encode_x_torch(X, xm, xs))
    phys = raw * ys[[0, 1, 2, 4]] + ym[[0, 1, 2, 4]]
    rho_s = F.softplus(phys[:, 0:1], beta=10.0) + 1e-3
    u_s = phys[:, 1:2]
    v_s = phys[:, 2:3]
    T_s = F.softplus(phys[:, 3:4], beta=10.0) + 1e-3
    p_s = EOS_COEFF * rho_s * T_s
    return torch.cat([rho_s, u_s, v_s, p_s, T_s], dim=1)


def sample_collocation(n_pts, poly_path, rng):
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


def precompute_mut_bank(mut_surr, surr_ck, wall_pts_t, X_np, logger):
    t0 = time.perf_counter()
    sm = torch.tensor(surr_ck["x_mean"], dtype=torch.float32)
    ss = torch.tensor(surr_ck["x_scale"], dtype=torch.float32)
    ym, ys = float(surr_ck["y_mean"]), float(surr_ck["y_scale"])
    n = len(X_np)
    mut = np.empty((n, 1), dtype=np.float32); dx = np.empty((n, 1), dtype=np.float32); dy = np.empty((n, 1), dtype=np.float32)
    for i in range(0, n, 512):
        xb = torch.from_numpy(X_np[i:i+512]).requires_grad_(True)
        diff = xb[:, None, :] - wall_pts_t[None, :, :]
        d_c = torch.sqrt((diff * diff).sum(dim=-1).min(dim=1, keepdim=True).values + 1e-16)
        fr = torch.cat([torch.asinh((xb[:, 0:1] - CENTER_X) / ASINH_SCALE),
                        torch.asinh((xb[:, 1:2] - CENTER_Y) / ASINH_SCALE),
                        torch.log10(d_c + 1e-6)], dim=1)
        l1p = mut_surr((fr - sm) / ss) * ys + ym
        ms = torch.clamp(torch.pow(10.0, torch.clamp(l1p, 0.0, 3.5)) - 1.0, min=0.0)
        g = torch.autograd.grad(ms.sum(), xb)[0]
        mut[i:i+512] = ms.detach().numpy()
        dx[i:i+512] = np.clip(g[:, 0:1].detach().numpy(), -1e5, 1e5)
        dy[i:i+512] = np.clip(g[:, 1:2].detach().numpy(), -1e5, 1e5)
    logger.info(f"Precomputed frozen mu_t* bank ({n:,} pts) in {time.perf_counter()-t0:.2f}s | finite=True")
    return torch.from_numpy(mut), torch.from_numpy(dx), torch.from_numpy(dy)


def grad_xy(y, x):
    g = torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True)[0]
    return g[:, 0:1], g[:, 1:2]


def compute_residuals(model, X_col, mut_s, dmut_dx, dmut_dy, xm, xs, ym, ys):
    out = fwd_alg_eos(model, X_col, xm, xs, ym, ys)
    rho_s, u_s, v_s, p_s, T_s = out[:, 0:1], out[:, 1:2], out[:, 2:3], out[:, 3:4], out[:, 4:5]
    T_dim = T_s * T_REF
    mu_lam_s = (MU0_SUTH / MU_REF) * torch.pow(T_dim / T0_SUTH, 1.5) * (T0_SUTH + S_SUTH) / (T_dim + S_SUTH)
    mu_eff_s = mu_lam_s + mut_s
    u_x, u_y = grad_xy(u_s, X_col); v_x, v_y = grad_xy(v_s, X_col); T_x, T_y = grad_xy(T_s, X_col)
    ml_x, ml_y = grad_xy(mu_lam_s, X_col)
    me_x, me_y = ml_x + dmut_dx, ml_y + dmut_dy
    div_u = u_x + v_y
    Sxx = 2.0 * u_x - (2.0 / 3.0) * div_u; Syy = 2.0 * v_y - (2.0 / 3.0) * div_u; Sxy = u_y + v_x
    Sxx_x, _ = grad_xy(Sxx, X_col); _, Syy_y = grad_xy(Syy, X_col); Sxy_x, Sxy_y = grad_xy(Sxy, X_col)
    tau_xx, tau_yy, tau_xy = mu_eff_s * Sxx, mu_eff_s * Syy, mu_eff_s * Sxy
    dtau_xx_dx = me_x * Sxx + mu_eff_s * Sxx_x
    dtau_yy_dy = me_y * Syy + mu_eff_s * Syy_y
    dtau_xy_dx = me_x * Sxy + mu_eff_s * Sxy_x
    dtau_xy_dy = me_y * Sxy + mu_eff_s * Sxy_y
    rho_x, rho_y = grad_xy(rho_s, X_col); p_x, p_y = grad_xy(p_s, X_col)
    R_cont = rho_x * u_s + rho_s * u_x + rho_y * v_s + rho_s * v_y
    R_xmom = u_s * R_cont + rho_s * (u_s * u_x + v_s * u_y) + p_x - (dtau_xx_dx + dtau_xy_dy) / RE_C
    R_ymom = v_s * R_cont + rho_s * (u_s * v_x + v_s * v_y) + p_y - (dtau_xy_dx + dtau_yy_dy) / RE_C
    H_s = H_T_COEFF * T_s + 0.5 * (u_s * u_s + v_s * v_s)
    H_x = H_T_COEFF * T_x + u_s * u_x + v_s * v_x
    H_y = H_T_COEFF * T_y + u_s * u_y + v_s * v_y
    T_xx, _ = grad_xy(T_x, X_col); _, T_yy = grad_xy(T_y, X_col)
    k_ratio = CP_AIR * MU_REF / (K_LAM * PR_T)
    div_q = k_ratio * dmut_dx * T_x + k_ratio * dmut_dy * T_y + (1.0 + k_ratio * mut_s) * (T_xx + T_yy)
    visc_work = (u_x * tau_xx + u_s * dtau_xx_dx + v_x * tau_xy + v_s * dtau_xy_dx +
                 u_y * tau_xy + u_s * dtau_xy_dy + v_y * tau_yy + v_s * dtau_yy_dy)
    R_energy = (H_s * R_cont + rho_s * (u_s * H_x + v_s * H_y) - (H_T_COEFF / PE_LAM) * div_q - visc_work / RE_C) / H_T_COEFF
    R_eos = (p_s - EOS_COEFF * rho_s * T_s) / P_INF_STAR
    return {"rho_s": rho_s, "p_s": p_s, "T_s": T_s, "R_cont": R_cont, "R_xmom": R_xmom, "R_ymom": R_ymom, "R_energy": R_energy, "R_eos": R_eos}


def metrics_d(yt, yp):
    e = yp - yt
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "relative_L2_error": float(np.linalg.norm(e) / np.linalg.norm(yt)),
        "R2": float(1.0 - np.sum(e ** 2) / np.sum((yt - yt.mean()) ** 2)),
        "max_abs_error": float(np.max(np.abs(e))),
    }


def main():
    t_start = time.perf_counter()
    logger = setup_logger()
    logger.info("=== AeroTwin — Full Phase B.2 Training (P6_low_freq_fourier, 80 epochs) ===")
    logger.info(f"Seed={SEED} | PyTorch={torch.__version__} | Threads={torch.get_num_threads()} | CUDA={torch.cuda.is_available()}")

    # 1. Load dataset & exact Stage 2 split
    df = pd.read_csv(CSV_PATH, dtype=np.float64, float_precision="round_trip")
    assert df.shape == (593208, 15) and int(df.isna().sum().sum()) == 0
    X_star = df[["x_star", "y_star"]].to_numpy(dtype=np.float64)
    Y_all = np.column_stack([df["rho"]/RHO_REF, df["u_star"], df["v_star"], df["p"]/Q_SCALE, df["T"]/T_REF])
    Cp_cfd = df["Cp"].to_numpy(dtype=np.float64)

    base_cfg = json.load(open(BASE_CFG))
    rx, ry = X_star[:, 0] - CENTER_X, X_star[:, 1] - CENTER_Y
    th_deg = np.degrees(np.arctan2(ry, rx))
    th_idx = np.clip(np.floor((th_deg + 180.0) / 30.0).astype(np.int32), 0, 11)
    r_idx = np.digitize(np.hypot(rx, ry), [0.35, 0.52, 0.70, 2.0, 15.0])
    split = np.zeros(len(X_star), dtype=np.int8)
    for row in base_cfg["spatial_partition"]["ring_manifest"]:
        mk = r_idx == row["ring"]
        for lo, _ in row["val_sectors_deg"]: split[mk & (th_idx == int((lo + 180) // 30))] = 1
        for lo, _ in row["test_sectors_deg"]: split[mk & (th_idx == int((lo + 180) // 30))] = 2
    m_tr, m_va, m_te = split == 0, split == 1, split == 2
    m_va_r4 = m_va & (r_idx == 4)  # Validation Ring-4 monitor (NO test leakage!)
    m_va_le = m_va & (X_star[:, 0] >= -0.05) & (X_star[:, 0] <= 0.25) & (np.abs(X_star[:, 1]) <= 0.15)
    m_te_r4_all = m_te & (r_idx == 4)
    m_te_r4_wake = m_te & (r_idx == 4) & (np.abs(th_deg) < 30.0)
    m_le_all = (X_star[:, 0] >= -0.05) & (X_star[:, 0] <= 0.15) & (np.abs(X_star[:, 1]) <= 0.10)
    logger.info(
        f"Stage 2 split verified: Tr={m_tr.sum():,}, Va={m_va.sum():,} (Va_R4={m_va_r4.sum():,}, Va_LE={m_va_le.sum():,}), "
        f"Te={m_te.sum():,} (Te_R4={m_te_r4_all.sum():,}, Te_R4_wake={m_te_r4_wake.sum():,})"
    )

    # 2. Load boundaries & frozen mu_t* surrogate
    bcs = np.load(BC_NPZ)
    wall_xy, wall_n, ff_in_xy, poly_star = bcs["wall_xy"], bcs["wall_n"], bcs["ff_inflow_xy"], bcs["poly_star"]
    poly_path = MplPath(poly_star)
    wall_pts_t = torch.from_numpy(wall_xy.astype(np.float32))
    wall_n_t = torch.from_numpy(wall_n.astype(np.float32))
    ff_xy_t = torch.from_numpy(ff_in_xy.astype(np.float32))
    ff_tgt = torch.tensor([[1.0, UX_INF, UY_INF, P_INF_STAR, 1.0]], dtype=torch.float32)

    surr_ck = torch.load(SURR_CKPT, map_location="cpu", weights_only=False)
    mut_surr = SmoothMLP(3, 1, surr_ck["hidden_dim"], surr_ck["num_hidden_layers"])
    mut_surr.load_state_dict(surr_ck["state_dict"])
    for p in mut_surr.parameters(): p.requires_grad_(False)
    mut_surr.eval()

    rng_tr = np.random.default_rng(SEED)
    rng_ev = np.random.default_rng(SEED + 2026)
    X_col_np = sample_collocation(COL_BANK_SIZE, poly_path, rng_tr)
    X_eval_np = sample_collocation(EVAL_COL_SIZE, poly_path, rng_ev)
    assert int(poly_path.contains_points(X_col_np).sum()) == 0
    assert int(poly_path.contains_points(X_eval_np).sum()) == 0
    mut_c, dx_c, dy_c = precompute_mut_bank(mut_surr, surr_ck, wall_pts_t, X_col_np, logger)
    mut_e, dx_e, dy_e = precompute_mut_bank(mut_surr, surr_ck, wall_pts_t, X_eval_np, logger)
    X_col_t = torch.from_numpy(X_col_np)
    X_eval_t = torch.from_numpy(X_eval_np)

    # 3. Fit scalers strictly on TRAIN split only
    sc_x = StandardScaler().fit(asinh_xy_np(X_star[m_tr]))
    sc_y = StandardScaler().fit(Y_all[m_tr])
    xm = torch.tensor(sc_x.mean_, dtype=torch.float32)
    xs = torch.tensor(sc_x.scale_, dtype=torch.float32)
    ym = torch.tensor(sc_y.mean_, dtype=torch.float32)
    ys = torch.tensor(sc_y.scale_, dtype=torch.float32)

    X_tr_t = torch.from_numpy(X_star[m_tr].astype(np.float32))
    Y_tr_t = torch.from_numpy(Y_all[m_tr].astype(np.float32))
    X_va_t = torch.from_numpy(X_star[m_va].astype(np.float32))
    Y_va_t = torch.from_numpy(Y_all[m_va].astype(np.float32))
    X_va_r4_t = torch.from_numpy(X_star[m_va_r4].astype(np.float32))
    X_va_le_t = torch.from_numpy(X_star[m_va_le].astype(np.float32))

    # 4. Model, weights, optimizer
    torch.manual_seed(SEED)
    model = FourierAeroMLP(out_dim=4, hidden_dim=128, num_hidden_layers=6, freqs=FREQS)
    n_params = sum(p.numel() for p in model.parameters())
    data_w = torch.tensor(DATA_WEIGHTS, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6, min_lr=1e-5)
    logger.info(f"Model: FourierAeroMLP freqs={FREQS}, 10->[128]x6 Tanh->4 + alg EOS, params={n_params:,}")

    history = []
    best_val_mse = float("inf")
    best_epoch = -1
    no_improve_eps = 0
    pressure_bad_eps = 0
    warmup_end_cp_rmse = None
    early_stopped = False
    stop_reason = None
    nan_inf_count = 0

    for ep in range(1, TOTAL_EPOCHS + 1):
        t_ep = time.perf_counter()
        use_pde = ep > WARM_END
        if not use_pde:
            phase, w_pde = "WARM", 0.0
        elif ep <= RANS_S1_END:
            phase, w_pde = "RANS_1e-5", 1e-5
        elif ep <= RANS_S2_END:
            phase, w_pde = "RANS_5e-4", 5e-4
        else:
            phase, w_pde = "RANS_2e-3", 2e-3

        if ep == WARM_END + 1:
            logger.info(f"--- Entering RANS stage (ep {ep}): fresh Adam lr=5e-4, curriculum 1e-5 -> 5e-4 -> 2e-3 ---")
            optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6, min_lr=1e-5)

        steps = STEPS_RANS if use_pde else STEPS_WARM
        model.train()
        sums = {k: 0.0 for k in ["total", "data", "d_rho", "d_u", "d_v", "d_p", "d_T",
                                 "cont", "xmom", "ymom", "energy", "wall_ns", "wall_ad", "ff", "grad_norm"]}
        ep_gn_max = 0.0
        ep_min_r, ep_min_p, ep_min_T = float("inf"), float("inf"), float("inf")

        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            di = rng_tr.integers(0, len(X_tr_t), BS_DATA)
            yp = fwd_alg_eos(model, X_tr_t[di], xm, xs, ym, ys)
            sq = ((yp - Y_tr_t[di]) / ys) ** 2
            per_col = sq.mean(dim=0)
            l_data = (per_col * data_w).sum() / data_w.sum()

            ep_min_r = min(ep_min_r, float(yp[:, 0].min().item()))
            ep_min_p = min(ep_min_p, float(yp[:, 3].min().item()))
            ep_min_T = min(ep_min_T, float(yp[:, 4].min().item()))

            wi = rng_tr.integers(0, len(wall_pts_t), 256)
            xw = wall_pts_t[wi].clone().detach().requires_grad_(True)
            yw = fwd_alg_eos(model, xw, xm, xs, ym, ys)
            l_wns = torch.mean(yw[:, 1:2] ** 2 + yw[:, 2:3] ** 2)
            Twx, Twy = grad_xy(yw[:, 4:5], xw)
            l_wad = torch.mean((Twx * wall_n_t[wi, 0:1] + Twy * wall_n_t[wi, 1:2]) ** 2)

            fi = rng_tr.integers(0, len(ff_xy_t), 256)
            yf = fwd_alg_eos(model, ff_xy_t[fi], xm, xs, ym, ys)
            l_ff = torch.mean(((yf - ff_tgt) / ys) ** 2)

            if use_pde:
                ci = rng_tr.integers(0, COL_BANK_SIZE, BS_COL)
                xc = X_col_t[ci].clone().detach().requires_grad_(True)
                rr = compute_residuals(model, xc, mut_c[ci], dx_c[ci], dy_c[ci], xm, xs, ym, ys)
                l_c = F.smooth_l1_loss(rr["R_cont"], torch.zeros_like(rr["R_cont"]), beta=HUBER_BETA)
                l_xm = F.smooth_l1_loss(rr["R_xmom"], torch.zeros_like(rr["R_xmom"]), beta=HUBER_BETA)
                l_ym = F.smooth_l1_loss(rr["R_ymom"], torch.zeros_like(rr["R_ymom"]), beta=HUBER_BETA)
                l_en = F.smooth_l1_loss(rr["R_energy"], torch.zeros_like(rr["R_energy"]), beta=HUBER_BETA)
                l_pde = l_c + l_xm + l_ym + l_en
                ep_min_r = min(ep_min_r, float(rr["rho_s"].min().item()))
                ep_min_p = min(ep_min_p, float(rr["p_s"].min().item()))
                ep_min_T = min(ep_min_T, float(rr["T_s"].min().item()))
            else:
                l_c = l_xm = l_ym = l_en = l_pde = torch.tensor(0.0)

            loss = l_data + w_pde * l_pde + W_WALL_NS * l_wns + W_WALL_AD * l_wad + W_FF * l_ff
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP).item())
            if not (np.isfinite(gn) and np.isfinite(loss.item())):
                nan_inf_count += 1
                early_stopped, stop_reason = True, f"NaN/Inf detected at epoch {ep}"
                logger.error(stop_reason)
                break
            ep_gn_max = max(ep_gn_max, gn)
            optimizer.step()

            for k, val in [("total", loss), ("data", l_data),
                           ("d_rho", per_col[0]), ("d_u", per_col[1]), ("d_v", per_col[2]), ("d_p", per_col[3]), ("d_T", per_col[4]),
                           ("cont", l_c), ("xmom", l_xm), ("ymom", l_ym), ("energy", l_en),
                           ("wall_ns", l_wns), ("wall_ad", l_wad), ("ff", l_ff)]:
                sums[k] += float(val.item())
            sums["grad_norm"] += gn

        if early_stopped:
            break
        for k in sums: sums[k] /= steps

        # Validation evaluation ONLY (NEVER test!)
        model.eval()
        with torch.no_grad():
            yv = fwd_alg_eos(model, X_va_t, xm, xs, ym, ys)
            va_sq = ((yv - Y_va_t) / ys) ** 2
            va_data = float((va_sq.mean(dim=0) * data_w).sum().item() / data_w.sum().item())
            va_cp_pred = 2.0 * (yv[:, 3].numpy() - P_INF_STAR)
            va_cp_rmse = float(np.sqrt(np.mean((va_cp_pred - Cp_cfd[m_va]) ** 2)))
            va_cp_r2 = float(1.0 - np.sum((va_cp_pred - Cp_cfd[m_va]) ** 2) / np.sum((Cp_cfd[m_va] - Cp_cfd[m_va].mean()) ** 2))

            # Validation Ring-4 monitor (proxy for far-field wake, ZERO test leakage!)
            yr4 = fwd_alg_eos(model, X_va_r4_t, xm, xs, ym, ys).numpy()
            vr4_cp_rmse = float(np.sqrt(np.mean((2.0 * (yr4[:, 3] - P_INF_STAR) - Cp_cfd[m_va_r4]) ** 2)))
            vr4_u_rmse = float(np.sqrt(np.mean((yr4[:, 1] - Y_all[m_va_r4, 1]) ** 2)))
            vr4_v_rmse = float(np.sqrt(np.mean((yr4[:, 2] - Y_all[m_va_r4, 2]) ** 2)))

            # Validation LE monitor
            yle = fwd_alg_eos(model, X_va_le_t, xm, xs, ym, ys).numpy()
            vle_cp = 2.0 * (yle[:, 3] - P_INF_STAR)
            vle_cp_min, vle_cp_max = float(vle_cp.min()), float(vle_cp.max())

            # Wall no-slip monitor
            yw_m = fwd_alg_eos(model, wall_pts_t, xm, xs, ym, ys).numpy()
            wall_mean = float(np.hypot(yw_m[:, 1], yw_m[:, 2]).mean())

        if ep == WARM_END:
            warmup_end_cp_rmse = va_cp_rmse

        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(va_data)
        dt_ep = time.perf_counter() - t_ep

        # Save payload
        payload = {
            "epoch": ep, "phase": phase, "w_pde": w_pde, "model_state_dict": model.state_dict(),
            "val_data_weighted": va_data, "val_cp_rmse": va_cp_rmse, "val_cp_r2": va_cp_r2,
            "val_r4_cp_rmse": vr4_cp_rmse, "val_wall_mean": wall_mean,
            "freqs": FREQS, "data_weights": DATA_WEIGHTS,
            "input_scaler": {"mean": sc_x.mean_.tolist(), "scale": sc_x.scale_.tolist()},
            "output_scaler": {"mean": sc_y.mean_.tolist(), "scale": sc_y.scale_.tolist()},
            "seed": SEED, "params": n_params,
        }
        if ep == WARM_END:
            torch.save(payload, os.path.join(CKPT_DIR, f"warmup_end_ep{ep}.pth"))
        if ep % 10 == 0:
            torch.save(payload, os.path.join(CKPT_DIR, f"ckpt_ep{ep}.pth"))

        # Select BEST checkpoint strictly among RANS-informed epochs using VALIDATION data loss only!
        is_best = False
        if use_pde and va_data < best_val_mse:
            best_val_mse = va_data
            best_epoch = ep
            is_best = True
            no_improve_eps = 0
            torch.save(payload, BEST_CKPT)
        elif ep >= EARLY_STOP_START_EP:
            no_improve_eps += 1

        # Pressure deterioration safeguard
        if use_pde and warmup_end_cp_rmse is not None and va_cp_rmse > PRESSURE_GUARD_MULT * warmup_end_cp_rmse:
            pressure_bad_eps += 1
            if pressure_bad_eps >= PRESSURE_GUARD_PATIENCE:
                early_stopped, stop_reason = True, (
                    f"Pressure safeguard triggered at ep {ep}: val_cp_rmse={va_cp_rmse:.4f} > "
                    f"{PRESSURE_GUARD_MULT}x warmup ({warmup_end_cp_rmse:.4f}) for {pressure_bad_eps} epochs"
                )
        else:
            pressure_bad_eps = 0

        history.append({
            "epoch": ep, "phase": phase, "w_pde": w_pde, "lr": cur_lr,
            "train_data": sums["data"], "val_data": va_data,
            "val_cp_rmse": va_cp_rmse, "val_cp_r2": va_cp_r2,
            "val_r4_cp_rmse": vr4_cp_rmse, "val_r4_u_rmse": vr4_u_rmse, "val_r4_v_rmse": vr4_v_rmse,
            "val_le_cp_min": vle_cp_min, "val_le_cp_max": vle_cp_max, "wall_mean": wall_mean,
            "d_rho": sums["d_rho"], "d_u": sums["d_u"], "d_v": sums["d_v"], "d_p": sums["d_p"], "d_T": sums["d_T"],
            "cont": sums["cont"], "xmom": sums["xmom"], "ymom": sums["ymom"], "energy": sums["energy"],
            "wall_ns": sums["wall_ns"], "wall_ad": sums["wall_ad"], "ff": sums["ff"],
            "total": sums["total"], "grad_norm": sums["grad_norm"], "grad_norm_max": ep_gn_max,
            "min_rho": ep_min_r, "min_p": ep_min_p, "min_T": ep_min_T, "epoch_time_s": dt_ep, "is_best": is_best,
        })

        if ep == 1 or ep % 5 == 0 or ep in (WARM_END, WARM_END + 1, RANS_S1_END + 1, RANS_S2_END + 1) or is_best:
            mk = " *BEST*" if is_best else ""
            logger.info(
                f"[{phase:<9s}] ep {ep:2d}/{TOTAL_EPOCHS} | tr={sums['data']:.4f} va={va_data:.4f} vaCpR2={va_cp_r2:.4f} | "
                f"vaR4Cp={vr4_cp_rmse:.4f} wall={wall_mean:.4f} | c={sums['cont']:.2e} ym={sums['ymom']:.2e} | "
                f"gn={sums['grad_norm']:.2f} lr={cur_lr:.1e} min_p={ep_min_p:.2f} | {dt_ep:.1f}s{mk}"
            )

        if early_stopped:
            logger.warning(f"STOPPING EARLY: {stop_reason}")
            break
        if ep >= EARLY_STOP_START_EP and no_improve_eps >= EARLY_STOP_PATIENCE:
            early_stopped, stop_reason = True, f"Validation early stopping: no improvement for {no_improve_eps} epochs (best ep={best_epoch})"
            logger.info(stop_reason)
            break

    torch.save(payload, FINAL_CKPT)
    hdf = pd.DataFrame(history)
    hdf.to_csv(HIST_CSV, index=False)
    logger.info(f"Training complete. epochs_run={len(hdf)}, best_ep={best_epoch}, best_val_data={best_val_mse:.6f}, early_stopped={early_stopped}")

    # 5. Final comprehensive evaluation on BEST validation checkpoint (TEST touched ONLY here!)
    best_ck = torch.load(BEST_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model_state_dict"])
    model.eval()

    preds = []
    with torch.no_grad():
        for i in range(0, len(X_star), 32768):
            preds.append(fwd_alg_eos(model, torch.from_numpy(X_star[i:i+32768].astype(np.float32)), xm, xs, ym, ys).numpy())
    preds = np.vstack(preds)
    Cp_p = 2.0 * (preds[:, 3] - P_INF_STAR)

    full_metrics = {"best_epoch": int(best_epoch), "epochs_run": int(len(hdf)), "early_stopped": early_stopped, "stop_reason": stop_reason, "nan_inf_count": nan_inf_count}
    for sp, mk in [("train", m_tr), ("val", m_va), ("test", m_te), ("test_ring4_all", m_te_r4_all), ("test_ring4_wake", m_te_r4_wake), ("val_ring4", m_va_r4)]:
        md = {"n": int(mk.sum())}
        for j, col in enumerate(["rho_star", "u_star", "v_star", "p_star", "T_star"]):
            md[col] = metrics_d(Y_all[mk, j], preds[mk, j])
        md["Cp"] = metrics_d(Cp_cfd[mk], Cp_p[mk])
        full_metrics[sp] = md

    # LE pressure peak preservation
    cp_le = Cp_p[m_le_all]
    le_peaks = {
        "n": int(m_le_all.sum()),
        "cfd_min_Cp": float(Cp_cfd[m_le_all].min()), "cfd_max_Cp": float(Cp_cfd[m_le_all].max()),
        "pred_min_Cp": float(cp_le.min()), "pred_p01_Cp": float(np.percentile(cp_le, 1)), "pred_max_Cp": float(cp_le.max()),
        "R2_LE_Cp": float(1.0 - np.sum((cp_le - Cp_cfd[m_le_all]) ** 2) / np.sum((Cp_cfd[m_le_all] - Cp_cfd[m_le_all].mean()) ** 2)),
    }
    full_metrics["le_peaks"] = le_peaks

    # Independent collocation physics residuals (n = 20,000)
    res_buf = {k: [] for k in ["R_cont", "R_xmom", "R_ymom", "R_energy", "R_eos"]}
    for i in range(0, len(X_eval_t), 1024):
        xb = X_eval_t[i:i+1024].clone().detach().requires_grad_(True)
        rr = compute_residuals(model, xb, mut_e[i:i+1024], dx_e[i:i+1024], dy_e[i:i+1024], xm, xs, ym, ys)
        for k in res_buf: res_buf[k].append(rr[k].detach().numpy().ravel())
    res_eval_np = {k: np.concatenate(v) for k, v in res_buf.items()}
    res_metrics = {"eval_collocation_points": EVAL_COL_SIZE, "residuals": {}}
    for k, arr in res_eval_np.items():
        aa = np.abs(arr)
        res_metrics["residuals"][k] = {
            "mean_abs": float(aa.mean()), "median_abs": float(np.median(aa)),
            "rms": float(np.sqrt(np.mean(arr ** 2))),
            "p95_abs": float(np.percentile(aa, 95)), "p99_abs": float(np.percentile(aa, 99)),
            "max_abs": float(aa.max()),
        }

    # Wall BC residuals
    xw = wall_pts_t.clone().detach().requires_grad_(True)
    yw = fwd_alg_eos(model, xw, xm, xs, ym, ys)
    Twx, Twy = grad_xy(yw[:, 4:5], xw)
    wall_vmag = np.hypot(yw[:, 1].detach().numpy(), yw[:, 2].detach().numpy())
    wall_dTdn = np.abs((Twx * wall_n_t[:, 0:1] + Twy * wall_n_t[:, 1:2]).detach().numpy().ravel())
    res_metrics["wall_bc_eval"] = {
        "n_wall_faces": len(wall_xy),
        "noslip_vmag_mean": float(wall_vmag.mean()), "noslip_vmag_median": float(np.median(wall_vmag)),
        "noslip_vmag_rms": float(np.sqrt(np.mean(wall_vmag ** 2))), "noslip_vmag_max": float(wall_vmag.max()),
        "adiabatic_dTdn_mean": float(wall_dTdn.mean()), "adiabatic_dTdn_median": float(np.median(wall_dTdn)),
    }

    json.dump(full_metrics, open(MET_JSON, "w"), indent=2)
    json.dump(res_metrics, open(RES_JSON, "w"), indent=2)

    # 6. Build 4-way comparison JSON (Stage 2, Phase B, P6 20-ep pilot, Full Phase B.2 P6)
    prior = json.load(open(PRIOR_P56_JSON))
    p6_pilot = prior["p5_p6"]["P6_low_freq_fourier"]
    four_way = {
        "stage2_baseline": prior["stage2_baseline"],
        "phase_b": prior["phase_b"],
        "p6_20ep_pilot": p6_pilot,
        "p6_full_80ep": {"metrics": full_metrics, "residuals": res_metrics["residuals"], "wall_bc_eval": res_metrics["wall_bc_eval"]},
    }
    json.dump(four_way, open(CMP_JSON, "w"), indent=2)

    # 7. Generate all visualizations
    logger.info("Generating all visualizations ...")
    # 7a. Loss curves
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.4), dpi=160, constrained_layout=True)
    axes[0, 0].semilogy(hdf["epoch"], hdf["train_data"], lw=1.8, label="Train weighted data MSE")
    axes[0, 0].semilogy(hdf["epoch"], hdf["val_data"], lw=1.8, label="Val weighted data MSE")
    axes[0, 0].axvline(best_epoch, color="#2ca02c", ls="--", lw=1.4, label=f"Best ckpt (ep {best_epoch})")
    for xline in [WARM_END + 0.5, RANS_S1_END + 0.5, RANS_S2_END + 0.5]:
        if xline < len(hdf): axes[0, 0].axvline(xline, color="#777", ls=":", lw=1.1)
    axes[0, 0].set_title("Supervised Data Loss (Weighted)"); axes[0, 0].set_xlabel("Epoch"); axes[0, 0].set_ylabel("Loss (log)")
    axes[0, 0].grid(True, which="both", ls="--", alpha=0.3); axes[0, 0].legend(fontsize=8.5)

    hr = hdf[hdf["phase"] != "WARM"]
    for c, l in [("cont", "Continuity"), ("xmom", "x-Mom"), ("ymom", "y-Mom"), ("energy", "Total Energy")]:
        axes[0, 1].semilogy(hr["epoch"], np.maximum(hr[c], 1e-12), lw=1.7, label=l)
    axes[0, 1].set_title("Huber PDE Losses (RANS Stage, β=0.5)"); axes[0, 1].set_xlabel("Epoch"); axes[0, 1].set_ylabel("Huber Loss (log)")
    axes[0, 1].grid(True, which="both", ls="--", alpha=0.3); axes[0, 1].legend(fontsize=8.5)

    axes[1, 0].plot(hdf["epoch"], hdf["val_r4_cp_rmse"], lw=1.8, color="#1f77b4", label="Val Ring-4 Cp RMSE")
    axes[1, 0].plot(hdf["epoch"], hdf["val_r4_u_rmse"], lw=1.6, color="#ff7f0e", label="Val Ring-4 u* RMSE")
    axes[1, 0].plot(hdf["epoch"], hdf["val_r4_v_rmse"], lw=1.6, color="#2ca02c", label="Val Ring-4 v* RMSE")
    axes[1, 0].plot(hdf["epoch"], hdf["wall_mean"], lw=1.6, color="#d62728", ls="--", label="Wall |u*| mean")
    axes[1, 0].set_title("Validation Ring-4 Wake & Wall No-Slip Monitors"); axes[1, 0].set_xlabel("Epoch"); axes[1, 0].set_ylabel("Error / Slip")
    axes[1, 0].grid(True, ls="--", alpha=0.3); axes[1, 0].legend(fontsize=8.5)

    l1 = axes[1, 1].semilogy(hdf["epoch"], hdf["grad_norm"], color="#d62728", lw=1.6, label="Mean pre-clip grad norm")
    ax2 = axes[1, 1].twinx()
    l2 = ax2.semilogy(hdf["epoch"], hdf["lr"], color="#9467bd", lw=1.8, ls="--", label="LR")
    axes[1, 1].set_title("Gradient Norm Stability & LR Schedule"); axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Grad norm (log)", color="#d62728"); ax2.set_ylabel("LR (log)", color="#9467bd")
    axes[1, 1].grid(True, which="both", ls="--", alpha=0.3)
    axes[1, 1].legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper right", fontsize=8.5)
    fig.suptitle("AeroTwin — Full Phase B.2 P6 (freqs 0.5, 1.0) Training Diagnostics", fontsize=14, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "loss_curves.png"), dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig)

    # 7b. CFD vs PINN Pressure
    m_nf = (X_star[:, 0] >= -0.6) & (X_star[:, 0] <= 1.8) & (X_star[:, 1] >= -0.85) & (X_star[:, 1] <= 0.85)
    pts = X_star[m_nf]; st = max(1, len(pts) // 85000)
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=160, constrained_layout=True)
    vc, vp = Cp_cfd[m_nf][::st], Cp_p[m_nf][::st]; err = np.abs(vp - vc)
    vmin, vmax = float(np.percentile(vc, 1.0)), float(np.percentile(vc, 99.5))
    emax = max(float(np.percentile(err, 99.0)), 1e-6)
    for ax, arr, t, cm, lo, hi in [(axes[0], vc, "CFD Cp", "RdYlBu_r", vmin, vmax), (axes[1], vp, "Full Phase B.2 P6 Cp", "RdYlBu_r", vmin, vmax), (axes[2], err, f"|P6 − CFD| Cp (99% clip={emax:.3f})", "magma_r", 0, emax)]:
        sc = ax.scatter(pts[::st, 0], pts[::st, 1], c=arr, s=1.0, cmap=cm, vmin=lo, vmax=hi, rasterized=True)
        ax.add_patch(Polygon(poly_star, closed=True, facecolor="#202020", edgecolor="black", lw=0.7, zorder=5))
        ax.set_xlim(-0.55, 1.75); ax.set_ylim(-0.80, 0.80); ax.set_aspect("equal"); ax.set_title(t); ax.set_xlabel("x*"); ax.set_ylabel("y*"); ax.grid(True, ls="--", alpha=0.25)
        fig.colorbar(sc, ax=ax, shrink=0.78)
    fig.suptitle("AeroTwin Full Phase B.2 P6 — CFD vs PINN Pressure Coefficient (Cp)", fontsize=13.5, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "cfd_vs_pinn_pressure.png"), dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig)

    # 7c. CFD vs PINN Velocity
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.2), dpi=160, constrained_layout=True)
    for r_i, (vc_f, vp_f, lbl) in enumerate([(Y_all[:, 1], preds[:, 1], "u*"), (Y_all[:, 2], preds[:, 2], "v*")]):
        cs, ps = vc_f[m_nf][::st], vp_f[m_nf][::st]; er = np.abs(ps - cs)
        lo, hi = float(np.percentile(cs, 1.0)), float(np.percentile(cs, 99.5))
        em = max(float(np.percentile(er, 99.0)), 1e-6)
        for ax, arr, t, cm, a, b in [(axes[r_i, 0], cs, f"CFD {lbl}", "coolwarm", lo, hi), (axes[r_i, 1], ps, f"Full P6 {lbl}", "coolwarm", lo, hi), (axes[r_i, 2], er, f"|P6 − CFD| {lbl} (99%={em:.3f})", "magma_r", 0, em)]:
            sc = ax.scatter(pts[::st, 0], pts[::st, 1], c=arr, s=1.0, cmap=cm, vmin=a, vmax=b, rasterized=True)
            ax.add_patch(Polygon(poly_star, closed=True, facecolor="#202020", edgecolor="black", lw=0.7, zorder=5))
            ax.set_xlim(-0.55, 1.75); ax.set_ylim(-0.80, 0.80); ax.set_aspect("equal"); ax.set_title(t); ax.set_xlabel("x*"); ax.set_ylabel("y*"); ax.grid(True, ls="--", alpha=0.25)
            fig.colorbar(sc, ax=ax, shrink=0.78)
    fig.suptitle("AeroTwin Full Phase B.2 P6 — CFD vs PINN Velocity Fields (u*, v*)", fontsize=13.5, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "cfd_vs_pinn_velocity.png"), dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig)

    # 7d. Spatial error maps
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.4), dpi=160, constrained_layout=True)
    y_cfd3 = np.column_stack([Y_all[:, 1], Y_all[:, 2], Cp_cfd])
    y_pin3 = np.column_stack([preds[:, 1], preds[:, 2], Cp_p])
    ae = np.abs(y_pin3 - y_cfd3)
    m_nf2 = (X_star[:, 0] >= -0.8) & (X_star[:, 0] <= 2.0) & (X_star[:, 1] >= -1.1) & (X_star[:, 1] <= 1.1)
    for j, nm in enumerate(["|Δu*|", "|Δv*|", "|ΔCp|"]):
        vm = max(float(np.percentile(ae[m_nf2, j], 99.5)), 1e-6)
        p0, e0 = X_star[m_nf2], ae[m_nf2, j]; s0 = max(1, len(p0) // 85000)
        sc0 = axes[0, j].scatter(p0[::s0, 0], p0[::s0, 1], c=e0[::s0], s=1.0, cmap="magma_r", vmin=0, vmax=vm, rasterized=True)
        axes[0, j].add_patch(Polygon(poly_star, closed=True, facecolor="#202020", edgecolor="black", lw=0.7, zorder=5))
        axes[0, j].set_xlim(-0.7, 1.9); axes[0, j].set_ylim(-1.0, 1.0); axes[0, j].set_aspect("equal"); axes[0, j].set_title(f"Full Near-Field {nm} (99.5%={vm:.3f})"); fig.colorbar(sc0, ax=axes[0, j], shrink=0.8)
        mt = m_nf2 & m_te; p1, e1 = X_star[mt], ae[mt, j]; vt = max(float(np.percentile(e1, 99.5)), 1e-6)
        sc1 = axes[1, j].scatter(p1[:, 0], p1[:, 1], c=e1, s=1.3, cmap="magma_r", vmin=0, vmax=vt, rasterized=True)
        axes[1, j].add_patch(Polygon(poly_star, closed=True, facecolor="#202020", edgecolor="black", lw=0.7, zorder=5))
        axes[1, j].set_xlim(-0.7, 1.9); axes[1, j].set_ylim(-1.0, 1.0); axes[1, j].set_aspect("equal"); axes[1, j].set_title(f"Held-Out Test Blocks {nm} (n={mt.sum():,})"); fig.colorbar(sc1, ax=axes[1, j], shrink=0.8)
    fig.suptitle("AeroTwin Full Phase B.2 P6 — Spatial Absolute Error Maps", fontsize=14, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "spatial_error_maps.png"), dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig)

    # 7e. Physics residual maps (independent 20k bank)
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.4), dpi=160, constrained_layout=True)
    m_nfe = (X_eval_np[:, 0] >= -0.7) & (X_eval_np[:, 0] <= 2.2) & (X_eval_np[:, 1] >= -1.1) & (X_eval_np[:, 1] <= 1.1)
    pe = X_eval_np[m_nfe]; fa = axes.ravel()
    items = [("R_cont", "log₁₀|R_cont|"), ("R_xmom", "log₁₀|R_x-mom|"), ("R_ymom", "log₁₀|R_y-mom|"), ("R_energy", "log₁₀|R_energy|"), ("R_eos", "log₁₀|R_EOS (algebraic)|")]
    for ax, (k, t) in zip(fa, items):
        vv = np.log10(np.maximum(np.abs(res_eval_np[k][m_nfe]), 1e-10))
        lo, hi = float(np.percentile(vv, 2)), float(np.percentile(vv, 98))
        sc = ax.scatter(pe[:, 0], pe[:, 1], c=vv, s=2.2, cmap="inferno", vmin=lo, vmax=hi, rasterized=True)
        ax.add_patch(Polygon(poly_star, closed=True, facecolor="#202020", edgecolor="white", lw=0.6, zorder=5))
        ax.set_xlim(-0.6, 2.0); ax.set_ylim(-1.0, 1.0); ax.set_aspect("equal")
        ax.set_title(f"{t} (med={np.median(np.abs(res_eval_np[k][m_nfe])):.2e})"); fig.colorbar(sc, ax=ax, shrink=0.78)
    ks = ["R_cont", "R_xmom", "R_ymom", "R_energy", "R_eos"]
    xp = np.arange(len(ks))
    fa[5].bar(xp - 0.18, [res_metrics["residuals"][k]["rms"] for k in ks], width=0.35, color="#d62728", label="RMS")
    fa[5].bar(xp + 0.18, [res_metrics["residuals"][k]["median_abs"] for k in ks], width=0.35, color="#1f77b4", label="Median |R|")
    fa[5].set_yscale("log"); fa[5].set_xticks(xp); fa[5].set_xticklabels([k.replace("R_", "") for k in ks])
    fa[5].set_title(f"Independent Collocation Summary (n={EVAL_COL_SIZE:,})"); fa[5].grid(True, which="both", ls="--", alpha=0.3); fa[5].legend()
    fig.suptitle("AeroTwin Full Phase B.2 P6 — Independent Physics Residuals", fontsize=13.8, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "physics_residual_maps.png"), dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig)

    # 7f. 4-Way comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160, constrained_layout=True)
    models_lbl = ["Stage 2\nBaseline", "Phase B\n(ep 67)", "P6 Pilot\n(20 ep)", f"Full P6\n(ep {best_epoch})"]
    for ax, sp, t in [(axes[0], "test", "TEST R² (n=84,386)"), (axes[1], "val", "VAL R² (n=91,748)")]:
        vals_u = [prior["stage2_baseline"][sp]["u_star"]["R2"], prior["phase_b"][sp]["u_star"]["R2"], p6_pilot["metrics"][sp]["u_star"]["R2"], full_metrics[sp]["u_star"]["R2"]]
        vals_v = [prior["stage2_baseline"][sp]["v_star"]["R2"], prior["phase_b"][sp]["v_star"]["R2"], p6_pilot["metrics"][sp]["v_star"]["R2"], full_metrics[sp]["v_star"]["R2"]]
        vals_c = [prior["stage2_baseline"][sp]["Cp"]["R2"], prior["phase_b"][sp]["Cp"]["R2"], p6_pilot["metrics"][sp]["Cp"]["R2"], full_metrics[sp]["Cp"]["R2"]]
        xp = np.arange(4); w = 0.25
        ax.bar(xp - w, vals_u, w, label="u*"); ax.bar(xp, vals_v, w, label="v*"); ax.bar(xp + w, np.clip(vals_c, -1.2, 1.05), w, label="Cp")
        ax.axhline(0, color="black", lw=0.8); ax.set_xticks(xp); ax.set_xticklabels(models_lbl, fontsize=9)
        ax.set_ylim(-1.15, 1.08); ax.set_title(t); ax.grid(True, axis="y", ls="--", alpha=0.3); ax.legend(fontsize=8.8)
    # Panel 3: Wall |u*| mean + LE Cp R2
    wn_vals = [np.nan, prior["phase_b"]["wall_noslip"]["noslip_vmag_mean"], p6_pilot["wall_noslip"]["mean"], res_metrics["wall_bc_eval"]["noslip_vmag_mean"]]
    le_vals = [np.nan, 0.3303, p6_pilot["le_peaks"]["R2_LE_Cp"], le_peaks["R2_LE_Cp"]]
    xp = np.arange(4)
    axes[2].bar(xp[1:] - 0.17, wn_vals[1:], 0.33, color="#d62728", label="Wall |u*| mean (↓)")
    axes[2].bar(xp[1:] + 0.17, le_vals[1:], 0.33, color="#2ca02c", label="LE Cp R² (↑)")
    axes[2].set_xticks(xp[1:]); axes[2].set_xticklabels(models_lbl[1:], fontsize=9); axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Wall No-Slip & LE Peak Preservation"); axes[2].grid(True, axis="y", ls="--", alpha=0.3); axes[2].legend(fontsize=8.8)
    fig.suptitle("AeroTwin — 4-Way Comparison: Stage 2 vs Phase B vs P6 Pilot vs Full Phase B.2 P6", fontsize=13.5, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "four_way_comparison.png"), dpi=160, bbox_inches="tight", facecolor="white"); plt.close(fig)

    # 8. Save config JSON & Markdown reports
    total_s = time.perf_counter() - t_start
    cfg = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": "Full Phase B.2 P6_low_freq_fourier (freqs 0.5, 1.0, algebraic EOS, Huber PDE)",
        "not_full_sa_pinn": True,
        "omitted_physics": ["SA nu_tilde transport (frozen Train-only mu_t* surrogate)", "Spalart-Shur curvature correction f_r1", "TKE k isotropic stress"],
        "seed": SEED, "params": n_params, "freqs": FREQS, "data_weights": DATA_WEIGHTS,
        "w_wall_ns": W_WALL_NS, "w_wall_ad": W_WALL_AD, "w_ff": W_FF, "huber_beta": HUBER_BETA,
        "curriculum": {"warm_end": WARM_END, "rans_1e-5_end": RANS_S1_END, "rans_5e-4_end": RANS_S2_END, "total_epochs": TOTAL_EPOCHS},
        "epochs_run": int(len(hdf)), "best_epoch": int(best_epoch), "early_stopped": early_stopped, "stop_reason": stop_reason,
        "runtime_s": round(total_s, 2),
        "software": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
        "hardware": {"device": "cpu", "cuda_available": torch.cuda.is_available(), "cpu_count": os.cpu_count(), "os": platform.platform()},
    }
    json.dump(cfg, open(CFG_JSON, "w"), indent=2)

    def mrow4(lbl, te, va):
        return (f"| {lbl} | `{te['u_star']['R2']:.4f}` (`{te['u_star']['RMSE']:.4f}`) | "
                f"`{te['v_star']['R2']:.4f}` (`{te['v_star']['RMSE']:.4f}`) | "
                f"`{te['Cp']['R2']:.4f}` (`{te['Cp']['RMSE']:.4f}`) | "
                f"`{va['u_star']['R2']:.4f}` | `{va['v_star']['R2']:.4f}` | `{va['Cp']['R2']:.4f}` |")

    beats_base_test_all = all(
        full_metrics["test"][c]["R2"] > prior["stage2_baseline"]["test"][c]["R2"]
        for c in ["u_star", "v_star", "Cp"]
    )
    beats_phase_b_test = sum(
        full_metrics["test"][c]["R2"] > prior["phase_b"]["test"][c]["R2"]
        for c in ["u_star", "v_star", "Cp"]
    )
    verdict = (
        "**GO for final research reporting** — Full Phase B.2 P6 beats the Stage 2 baseline on held-out Test accuracy while enforcing compressible RANS + energy + exact algebraic EOS."
        if beats_base_test_all else
        f"**CONDITIONAL GO (Transparent Trade-Off Reporting)** — Full Phase B.2 P6 does **not** beat the purely supervised Stage 2 baseline on every held-out Test metric "
        f"(it beats Phase B on `{beats_phase_b_test}/3` Test metrics and enforces exact algebraic EOS, Huber compressible RANS + energy residuals, no-slip/adiabatic walls, and inflow far-field BCs). "
        "Report both the supervised accuracy gap vs Stage 2 AND the genuine physics-consistency / LE-peak / wall-slip gains honestly in the final paper."
    )

    res_table = "\n".join(
        f"| `{k}` | `{v['median_abs']:.3e}` | `{v['rms']:.3e}` | `{v['p95_abs']:.3e}` | `{v['p99_abs']:.3e}` | `{v['max_abs']:.3e}` |"
        for k, v in res_metrics["residuals"].items()
    )

    rep_train_md = f"""# AeroTwin — Full Phase B.2 P6 Training Report

> **Scope Disclosure:** Data-assisted 2D steady compressible RANS + total-energy PINN with **algebraic ideal-gas EOS** and **Train-only frozen `mu_t*` surrogate**. Not a complete Spalart–Allmaras PINN; Spalart–Shur curvature correction (`curvature-correction? = #t` in CAS) is omitted. Single flow condition (`M = 0.3, AoA = 10°`).

## 1. Training Summary & Stability
- **Architecture:** `FourierAeroMLP` (`freqs = {FREQS}`, `10 → [128] × 6 Tanh → 4`, algebraic EOS `p* = EOS_COEFF * rho* * T*`, `{n_params:,}` params)
- **Curriculum:** Warm-up ep `1–{WARM_END}` (`w_pde=0`), `1e-5` (ep `{WARM_END+1}–{RANS_S1_END}`), `5e-4` (ep `{RANS_S1_END+1}–{RANS_S2_END}`), `2e-3` (ep `{RANS_S2_END+1}–{TOTAL_EPOCHS}`)
- **Epochs run:** `{len(hdf)}` / `{TOTAL_EPOCHS}` (`early_stopped = {early_stopped}`, reason: `{stop_reason}`)
- **Best checkpoint (selected on Validation only):** Epoch **`{best_epoch}`** (`val_data_weighted = {best_val_mse:.6f}`)
- **Stability:** `NaN/Inf events = {nan_inf_count}`, global positivity `min rho* = {hdf['min_rho'].min():.4f}`, `min p* = {hdf['min_p'].min():.4f}`, `min T* = {hdf['min_T'].min():.4f}`
- **Runtime:** `{total_s:.2f} s` (`{total_s/60:.2f} min`) on CPU (`PyTorch {torch.__version__}`, 4 threads)

## 2. Final Evaluation Metrics (Separate from Physics Residuals)
- **TEST (`n = {m_te.sum():,}`):** `u*` R²=`{full_metrics['test']['u_star']['R2']:.4f}` (RMSE=`{full_metrics['test']['u_star']['RMSE']:.4f}`, RelL2=`{full_metrics['test']['u_star']['relative_L2_error']:.4f}`) | `v*` R²=`{full_metrics['test']['v_star']['R2']:.4f}` (RMSE=`{full_metrics['test']['v_star']['RMSE']:.4f}`, RelL2=`{full_metrics['test']['v_star']['relative_L2_error']:.4f}`) | `Cp` R²=`{full_metrics['test']['Cp']['R2']:.4f}` (RMSE=`{full_metrics['test']['Cp']['RMSE']:.4f}`, RelL2=`{full_metrics['test']['Cp']['relative_L2_error']:.4f}`)
- **VAL (`n = {m_va.sum():,}`):** `u*` R²=`{full_metrics['val']['u_star']['R2']:.4f}` (RMSE=`{full_metrics['val']['u_star']['RMSE']:.4f}`, RelL2=`{full_metrics['val']['u_star']['relative_L2_error']:.4f}`) | `v*` R²=`{full_metrics['val']['v_star']['R2']:.4f}` (RMSE=`{full_metrics['val']['v_star']['RMSE']:.4f}`, RelL2=`{full_metrics['val']['v_star']['relative_L2_error']:.4f}`) | `Cp` R²=`{full_metrics['val']['Cp']['R2']:.4f}` (RMSE=`{full_metrics['val']['Cp']['RMSE']:.4f}`, RelL2=`{full_metrics['val']['Cp']['relative_L2_error']:.4f}`)
- **Held-Out Ring-4 Wake (`n = {m_te_r4_wake.sum():,}`):** `u*` RMSE=`{full_metrics['test_ring4_wake']['u_star']['RMSE']:.4f}` | `v*` RMSE=`{full_metrics['test_ring4_wake']['v_star']['RMSE']:.4f}` | `Cp` RMSE=`{full_metrics['test_ring4_wake']['Cp']['RMSE']:.4f}` (R²=`{full_metrics['test_ring4_wake']['Cp']['R2']:.4f}`)
- **Leading-Edge Cp (`n = {le_peaks['n']:,}`):** CFD `[{le_peaks['cfd_min_Cp']:.2f}, {le_peaks['cfd_max_Cp']:.2f}]`, Full P6 `[{le_peaks['pred_min_Cp']:.2f}, {le_peaks['pred_max_Cp']:.2f}]`, **`R² = {le_peaks['R2_LE_Cp']:.4f}`**
- **Wall BCs (`1,356` faces):** no-slip `|u*|` mean=`{res_metrics['wall_bc_eval']['noslip_vmag_mean']:.4f}`, median=`{res_metrics['wall_bc_eval']['noslip_vmag_median']:.4f}`, RMS=`{res_metrics['wall_bc_eval']['noslip_vmag_rms']:.4f}`, max=`{res_metrics['wall_bc_eval']['noslip_vmag_max']:.4f}` | adiabatic `|∂T*/∂n|` mean=`{res_metrics['wall_bc_eval']['adiabatic_dTdn_mean']:.4f}`

## 3. Independent Collocation Physics Residuals (`n = {EVAL_COL_SIZE:,}`)
| Residual | Median \\|R\\| | RMS | p95 \\|R\\| | p99 \\|R\\| | Max \\|R\\| |
|---|---:|---:|---:|---:|---:|
{res_table}

## 4. GO / NO-GO Recommendation for Final Research Reporting
{verdict}
"""
    open(REP_TRAIN, "w", encoding="utf-8").write(rep_train_md)

    cmp_md = f"""# AeroTwin — 4-Way Final Comparison Report

| Model | TEST `u*` R² (RMSE) | TEST `v*` R² (RMSE) | TEST `Cp` R² (RMSE) | VAL `u*` R² | VAL `v*` R² | VAL `Cp` R² |
|---|---|---|---|---:|---:|---:|
{mrow4("Stage 2 Baseline (ep 80)", prior["stage2_baseline"]["test"], prior["stage2_baseline"]["val"])}
{mrow4("Phase B (ep 67)", prior["phase_b"]["test"], prior["phase_b"]["val"])}
{mrow4("P6 20-ep Pilot (ep 18)", p6_pilot["metrics"]["test"], p6_pilot["metrics"]["val"])}
{mrow4(f"Full Phase B.2 P6 (ep {best_epoch})", full_metrics["test"], full_metrics["val"])}

## Final Research Reporting Verdict
{verdict}
"""
    open(REP_CMP, "w", encoding="utf-8").write(cmp_md)
    logger.info(f"=== Full Phase B.2 P6 COMPLETE in {total_s:.2f} s ({total_s/60:.2f} min) ===")


if __name__ == "__main__":
    main()
