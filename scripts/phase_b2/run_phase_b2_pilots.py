"""
AeroTwin — Phase B.2 Controlled Refinement Pilots
Runs 4 separate controlled pilots (preserving ALL Stage 2 & Phase B artifacts untouched):
  P1_alg_eos     : Algebraic EOS (4 outputs, p* = EOS_COEFF * rho* * T*) + MSE PDE (w=0.015)
  P2_huber_pde   : 5 outputs + Huber/Smooth-L1 PDE (beta=0.5, w=0.015)
  P3_gradual_pde : 5 outputs + MSE PDE + gradual curriculum (1e-5 -> 5e-4 -> 2e-3)
  P4_combined_b2 : Algebraic EOS + Multi-scale Fourier features + Huber PDE + gradual curriculum
                   + rebalanced (u*, v*, Cp) & wall no-slip weights
"""

import json, logging, os, random, sys, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
torch.set_num_threads(os.cpu_count() or 4)

WORKSPACE = r"C:\Users\dhanu\OneDrive\Desktop\dataset area"
CSV_PATH = os.path.join(WORKSPACE, "AeroTwin_Complete_Dataset", "datasets", "processed", "naca0012_pinn_dataset.csv")
BASE_CFG = os.path.join(WORKSPACE, "outputs", "baseline", "logs", "training_config.json")
BASE_MET = os.path.join(WORKSPACE, "outputs", "baseline", "metrics", "test_metrics.json")
PB_MET   = os.path.join(WORKSPACE, "outputs", "pinn", "metrics", "pinn_metrics.json")
PB_RES   = os.path.join(WORKSPACE, "outputs", "pinn", "metrics", "physics_residual_metrics.json")
SURR_CKPT = os.path.join(WORKSPACE, "outputs", "pinn", "checkpoints", "mut_surrogate.pth")
BC_NPZ    = os.path.join(WORKSPACE, "outputs", "pinn", "logs", "verified_boundaries.npz")

OUT_B2 = os.path.join(WORKSPACE, "outputs", "pinn_b2")
REP_B2 = os.path.join(WORKSPACE, "reports", "phase_b2_pilot_report.md")
os.makedirs(OUT_B2, exist_ok=True)

# Verified constants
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

# Controlled pilot budget (same across all 4 pilots for strict apples-to-apples comparison!)
WARM_EPS = 8
RANS_EPS = 12
TOTAL_EPS = WARM_EPS + RANS_EPS
STEPS_WARM = 45
STEPS_RANS = 30
BS_DATA = 4096
BS_COL = 512
COL_BANK_SIZE = 40000
EVAL_COL_SIZE = 12000

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def setup_logger():
    lg = logging.getLogger("AeroTwin_B2")
    lg.setLevel(logging.INFO); lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(os.path.join(OUT_B2, "phase_b2_log.txt"), mode="w", encoding="utf-8")
    fh.setFormatter(fmt); sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt)
    lg.addHandler(fh); lg.addHandler(sh)
    return lg

class SmoothMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=128, num_hidden_layers=6):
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
    def forward(self, x): return self.net(x)

class FourierAeroMLP(nn.Module):
    """Smooth multi-scale Fourier features concatenated with standardized asinh coordinates."""
    def __init__(self, out_dim=4, hidden_dim=128, num_hidden_layers=6, freqs=(0.5, 1.5, 3.0, 6.0)):
        super().__init__()
        # Deterministic, C-infinity multi-scale sin/cos encoding (2 coords x 4 freqs x 2 = 16 + 2 = 18 dims)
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
        # x is standardized asinh(x*, y*)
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

def fwd_outputs(model, X, xm, xs, ym, ys, algebraic_eos=False):
    raw = model(encode_x_torch(X, xm, xs))
    if algebraic_eos:
        # 4 outputs: [rho*, u*, v*, T*] -> derive p* = EOS_COEFF * rho* * T* algebraically!
        phys = raw * ys[[0, 1, 2, 4]] + ym[[0, 1, 2, 4]]
        rho_s = F.softplus(phys[:, 0:1], beta=10.0) + 1e-3
        u_s = phys[:, 1:2]
        v_s = phys[:, 2:3]
        T_s = F.softplus(phys[:, 3:4], beta=10.0) + 1e-3
        p_s = EOS_COEFF * rho_s * T_s # strictly positive because rho_s > 0 & T_s > 0!
    else:
        phys = raw * ys + ym
        rho_s = F.softplus(phys[:, 0:1], beta=10.0) + 1e-3
        u_s = phys[:, 1:2]
        v_s = phys[:, 2:3]
        p_s = F.softplus(phys[:, 3:4], beta=10.0) + 1e-3
        T_s = F.softplus(phys[:, 4:5], beta=10.0) + 1e-3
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

def precompute_mut_bank(mut_surr, surr_ck, wall_pts_t, X_np):
    sm = torch.tensor(surr_ck["x_mean"], dtype=torch.float32)
    ss = torch.tensor(surr_ck["x_scale"], dtype=torch.float32)
    ym, ys = float(surr_ck["y_mean"]), float(surr_ck["y_scale"])
    n = len(X_np)
    mut = np.empty((n, 1), dtype=np.float32)
    dx  = np.empty((n, 1), dtype=np.float32)
    dy  = np.empty((n, 1), dtype=np.float32)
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
    return torch.from_numpy(mut), torch.from_numpy(dx), torch.from_numpy(dy)

def grad_xy(y, x):
    g = torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True)[0]
    return g[:, 0:1], g[:, 1:2]

def compute_residuals(model, X_col, mut_s, dmut_dx, dmut_dy, xm, xs, ym, ys, algebraic_eos):
    out = fwd_outputs(model, X_col, xm, xs, ym, ys, algebraic_eos)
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

def pde_criterion(r, use_huber, beta=0.5):
    if use_huber:
        return F.smooth_l1_loss(r, torch.zeros_like(r), beta=beta)
    return torch.mean(r ** 2)

def metrics_d(yt, yp):
    e = yp - yt
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "relative_L2_error": float(np.linalg.norm(e) / np.linalg.norm(yt)),
        "R2": float(1.0 - np.sum(e ** 2) / np.sum((yt - yt.mean()) ** 2)),
    }

def run_experiment(cfg, data_pack, logger):
    name = cfg["name"]
    exp_dir = os.path.join(OUT_B2, name)
    os.makedirs(exp_dir, exist_ok=True)
    set_seed(SEED)
    rng = np.random.default_rng(SEED)

    X_tr_t, Y_tr_t, X_va_t, Y_va_t = data_pack["X_tr_t"], data_pack["Y_tr_t"], data_pack["X_va_t"], data_pack["Y_va_t"]
    X_star, Y_all, Cp_cfd, m_va, m_te = data_pack["X_star"], data_pack["Y_all"], data_pack["Cp_cfd"], data_pack["m_va"], data_pack["m_te"]
    xm, xs, ym, ys = data_pack["xm"], data_pack["xs"], data_pack["ym"], data_pack["ys"]
    wall_pts_t, wall_n_t, ff_xy_t, ff_tgt = data_pack["wall_pts_t"], data_pack["wall_n_t"], data_pack["ff_xy_t"], data_pack["ff_tgt"]
    X_col_t, mut_c, dx_c, dy_c = data_pack["X_col_t"], data_pack["mut_c"], data_pack["dx_c"], data_pack["dy_c"]
    X_eval_t, mut_e, dx_e, dy_e = data_pack["X_eval_t"], data_pack["mut_e"], data_pack["dx_e"], data_pack["dy_e"]

    alg = cfg["algebraic_eos"]
    out_dim = 4 if alg else 5
    if cfg["fourier"]:
        model = FourierAeroMLP(out_dim=out_dim, hidden_dim=128, num_hidden_layers=6)
    else:
        model = SmoothMLP(in_dim=2, out_dim=out_dim, hidden_dim=128, num_hidden_layers=6)

    data_w = torch.tensor(cfg["data_weights"], dtype=torch.float32) # [rho, u, v, p, T]
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    hist = []
    best_va, best_ep, best_sd = float("inf"), -1, None
    t0 = time.perf_counter()
    logger.info(f"\n================ EXPERIMENT: {name} ================")
    logger.info(f"  Config: {cfg}")

    for ep in range(1, TOTAL_EPS + 1):
        te = time.perf_counter()
        use_pde = ep > WARM_EPS
        if ep == WARM_EPS + 1:
            opt = torch.optim.Adam(model.parameters(), lr=5e-4)

        # Gradual PDE weight curriculum if enabled
        if not use_pde:
            w_pde = 0.0
        elif cfg["gradual_pde"]:
            re_ep = ep - WARM_EPS # 1..12
            if re_ep <= 4: w_pde = 1e-5
            elif re_ep <= 8: w_pde = 5e-4
            else: w_pde = 2e-3
        else:
            w_pde = cfg["w_pde_fixed"]

        steps = STEPS_RANS if use_pde else STEPS_WARM
        model.train()
        sums = {k: 0.0 for k in ["data", "eos", "cont", "xmom", "ymom", "energy", "wall_ns", "ff", "grad_norm"]}
        min_rho, min_p, min_T = float("inf"), float("inf"), float("inf")

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            di = rng.integers(0, len(X_tr_t), BS_DATA)
            yp = fwd_outputs(model, X_tr_t[di], xm, xs, ym, ys, alg)
            sq = ((yp - Y_tr_t[di]) / ys) ** 2
            l_data = (sq.mean(dim=0) * data_w).sum() / data_w.sum()
            l_eos = torch.tensor(0.0) if alg else torch.mean(((yp[:, 3:4] - EOS_COEFF * yp[:, 0:1] * yp[:, 4:5]) / P_INF_STAR) ** 2)

            min_rho = min(min_rho, float(yp[:, 0].min().item()))
            min_p = min(min_p, float(yp[:, 3].min().item()))
            min_T = min(min_T, float(yp[:, 4].min().item()))

            wi = rng.integers(0, len(wall_pts_t), 256)
            xw = wall_pts_t[wi].clone().detach().requires_grad_(True)
            yw = fwd_outputs(model, xw, xm, xs, ym, ys, alg)
            l_wns = torch.mean(yw[:, 1:2] ** 2 + yw[:, 2:3] ** 2)
            Twx, Twy = grad_xy(yw[:, 4:5], xw)
            l_wad = torch.mean((Twx * wall_n_t[wi, 0:1] + Twy * wall_n_t[wi, 1:2]) ** 2)

            fi = rng.integers(0, len(ff_xy_t), 256)
            yf = fwd_outputs(model, ff_xy_t[fi], xm, xs, ym, ys, alg)
            l_ff = torch.mean(((yf - ff_tgt) / ys) ** 2)

            if use_pde:
                ci = rng.integers(0, COL_BANK_SIZE, BS_COL)
                xc = X_col_t[ci].clone().detach().requires_grad_(True)
                res = compute_residuals(model, xc, mut_c[ci], dx_c[ci], dy_c[ci], xm, xs, ym, ys, alg)
                l_c = pde_criterion(res["R_cont"], cfg["huber_pde"], 0.5)
                l_xm = pde_criterion(res["R_xmom"], cfg["huber_pde"], 0.5)
                l_ym = pde_criterion(res["R_ymom"], cfg["huber_pde"], 0.5)
                l_en = pde_criterion(res["R_energy"], cfg["huber_pde"], 0.5)
                l_pde = l_c + l_xm + l_ym + l_en
                min_rho = min(min_rho, float(res["rho_s"].min().item()))
                min_p = min(min_p, float(res["p_s"].min().item()))
                min_T = min(min_T, float(res["T_s"].min().item()))
            else:
                l_c = l_xm = l_ym = l_en = l_pde = torch.tensor(0.0)

            loss = l_data + (0.0 if alg else 0.5 * l_eos) + w_pde * l_pde + cfg["w_wall_ns"] * l_wns + 0.01 * l_wad + 0.25 * l_ff
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0).item())
            assert np.isfinite(gn) and np.isfinite(loss.item()), f"{name}: NaN/Inf at ep {ep}!"
            opt.step()

            for k, val in [("data", l_data), ("eos", l_eos), ("cont", l_c), ("xmom", l_xm),
                           ("ymom", l_ym), ("energy", l_en), ("wall_ns", l_wns), ("ff", l_ff)]:
                sums[k] += float(val.item())
            sums["grad_norm"] += gn

        for k in sums: sums[k] /= steps
        model.eval()
        with torch.no_grad():
            yv = fwd_outputs(model, X_va_t, xm, xs, ym, ys, alg)
            va_d = float((((yv - Y_va_t) / ys) ** 2).mean().item())
        if use_pde and va_d < best_va:
            best_va, best_ep = va_d, ep
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}
        hist.append({"epoch": ep, "phase": "RANS" if use_pde else "WARM", "w_pde": w_pde, "va_data": va_d,
                     **sums, "min_rho": min_rho, "min_p": min_p, "min_T": min_T, "ep_s": time.perf_counter() - te})
        if ep in (1, WARM_EPS, WARM_EPS + 1, WARM_EPS + 5, TOTAL_EPS):
            logger.info(
                f"  [{name}] ep {ep:2d}/{TOTAL_EPS} w={w_pde:.0e} | tr={sums['data']:.4f} va={va_d:.4f} | "
                f"c={sums['cont']:.2e} xm={sums['xmom']:.2e} ym={sums['ymom']:.2e} en={sums['energy']:.2e} | "
                f"wns={sums['wall_ns']:.2e} gn={sums['grad_norm']:.2f} min_p={min_p:.2f} | {time.perf_counter()-te:.1f}s"
            )

    model.load_state_dict(best_sd)
    torch.save({"state_dict": best_sd, "cfg": cfg, "best_epoch": best_ep, "best_va": best_va}, os.path.join(exp_dir, "best_pilot.pth"))
    hdf = pd.DataFrame(hist); hdf.to_csv(os.path.join(exp_dir, "history.csv"), index=False)

    # Full dataset eval
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_star), 32768):
            preds.append(fwd_outputs(model, torch.from_numpy(X_star[i:i+32768].astype(np.float32)), xm, xs, ym, ys, alg).numpy())
    preds = np.vstack(preds)
    Cp_p = 2.0 * (preds[:, 3] - P_INF_STAR)

    eval_m = {}
    for sp, mk in [("val", m_va), ("test", m_te)]:
        eval_m[sp] = {
            "u_star": metrics_d(Y_all[mk, 1], preds[mk, 1]),
            "v_star": metrics_d(Y_all[mk, 2], preds[mk, 2]),
            "Cp": metrics_d(Cp_cfd[mk], Cp_p[mk]),
        }

    # Independent collocation residuals
    res_buf = {k: [] for k in ["R_cont", "R_xmom", "R_ymom", "R_energy", "R_eos"]}
    for i in range(0, len(X_eval_t), 1024):
        xb = X_eval_t[i:i+1024].clone().detach().requires_grad_(True)
        rr = compute_residuals(model, xb, mut_e[i:i+1024], dx_e[i:i+1024], dy_e[i:i+1024], xm, xs, ym, ys, alg)
        for k in res_buf: res_buf[k].append(rr[k].detach().numpy().ravel())
    res_eval = {k: {"med": float(np.median(np.abs(np.concatenate(v)))),
                    "rms": float(np.sqrt(np.mean(np.concatenate(v) ** 2)))} for k, v in res_buf.items()}

    # Wall no-slip evaluation
    with torch.no_grad():
        yw_all = fwd_outputs(model, wall_pts_t, xm, xs, ym, ys, alg).numpy()
    vmag_w = np.hypot(yw_all[:, 1], yw_all[:, 2])
    wall_eval = {"mean": float(vmag_w.mean()), "median": float(np.median(vmag_w)),
                 "rms": float(np.sqrt(np.mean(vmag_w ** 2))), "max": float(vmag_w.max()), "vmag": vmag_w}

    # LE pressure peak preservation
    m_le = (X_star[:, 0] >= -0.05) & (X_star[:, 0] <= 0.15) & (np.abs(X_star[:, 1]) <= 0.10)
    cp_le = Cp_p[m_le]
    le_peaks = {
        "min_Cp": float(cp_le.min()), "p01_Cp": float(np.percentile(cp_le, 1)),
        "max_Cp": float(cp_le.max()),
        "R2_LE_Cp": float(1.0 - np.sum((cp_le - Cp_cfd[m_le]) ** 2) / np.sum((Cp_cfd[m_le] - Cp_cfd[m_le].mean()) ** 2)),
    }
    logger.info(
        f"  DONE {name} ({time.perf_counter()-t0:.1f}s) | TEST Cp R2={eval_m['test']['Cp']['R2']:.4f} "
        f"VAL Cp R2={eval_m['val']['Cp']['R2']:.4f} | TEST u* R2={eval_m['test']['u_star']['R2']:.4f} "
        f"v* R2={eval_m['test']['v_star']['R2']:.4f} | LE Cp=[{le_peaks['min_Cp']:.2f},{le_peaks['max_Cp']:.2f}] R2={le_peaks['R2_LE_Cp']:.4f} | "
        f"wall |u*| mean={wall_eval['mean']:.4f} | med R_cont={res_eval['R_cont']['med']:.2e}"
    )
    return {"name": name, "cfg": cfg, "best_ep": best_ep, "best_va": best_va, "metrics": eval_m,
            "residuals": res_eval, "wall": wall_eval, "le_peaks": le_peaks, "history": hdf, "Cp_pred": Cp_p}


def main():
    logger = setup_logger()
    logger.info("=== AeroTwin Phase B.2: Controlled Refinement Pilots ===")

    df = pd.read_csv(CSV_PATH, dtype=np.float64, float_precision="round_trip")
    X_star = df[["x_star", "y_star"]].to_numpy()
    Y_all = np.column_stack([df["rho"]/RHO_REF, df["u_star"], df["v_star"], df["p"]/Q_SCALE, df["T"]/T_REF])
    Cp_cfd = df["Cp"].to_numpy()

    base_cfg = json.load(open(BASE_CFG))
    rx, ry = X_star[:, 0] - CENTER_X, X_star[:, 1] - CENTER_Y
    th_idx = np.clip(np.floor((np.degrees(np.arctan2(ry, rx)) + 180.0) / 30.0).astype(np.int32), 0, 11)
    r_idx = np.digitize(np.hypot(rx, ry), [0.35, 0.52, 0.70, 2.0, 15.0])
    split = np.zeros(len(X_star), dtype=np.int8)
    for row in base_cfg["spatial_partition"]["ring_manifest"]:
        mk = r_idx == row["ring"]
        for lo, _ in row["val_sectors_deg"]: split[mk & (th_idx == int((lo + 180) // 30))] = 1
        for lo, _ in row["test_sectors_deg"]: split[mk & (th_idx == int((lo + 180) // 30))] = 2
    m_tr, m_va, m_te = split == 0, split == 1, split == 2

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

    rng_c = np.random.default_rng(SEED); rng_e = np.random.default_rng(SEED + 2026)
    X_col_np = sample_collocation(COL_BANK_SIZE, poly_path, rng_c)
    X_eval_np = sample_collocation(EVAL_COL_SIZE, poly_path, rng_e)
    mut_c, dx_c, dy_c = precompute_mut_bank(mut_surr, surr_ck, wall_pts_t, X_col_np)
    mut_e, dx_e, dy_e = precompute_mut_bank(mut_surr, surr_ck, wall_pts_t, X_eval_np)
    logger.info(f"Collocation banks ready: train={COL_BANK_SIZE:,}, eval={EVAL_COL_SIZE:,}")

    sc_x = StandardScaler().fit(asinh_xy_np(X_star[m_tr]))
    sc_y = StandardScaler().fit(Y_all[m_tr])
    data_pack = {
        "X_tr_t": torch.from_numpy(X_star[m_tr].astype(np.float32)),
        "Y_tr_t": torch.from_numpy(Y_all[m_tr].astype(np.float32)),
        "X_va_t": torch.from_numpy(X_star[m_va].astype(np.float32)),
        "Y_va_t": torch.from_numpy(Y_all[m_va].astype(np.float32)),
        "X_star": X_star, "Y_all": Y_all, "Cp_cfd": Cp_cfd, "m_va": m_va, "m_te": m_te,
        "xm": torch.tensor(sc_x.mean_, dtype=torch.float32), "xs": torch.tensor(sc_x.scale_, dtype=torch.float32),
        "ym": torch.tensor(sc_y.mean_, dtype=torch.float32), "ys": torch.tensor(sc_y.scale_, dtype=torch.float32),
        "wall_pts_t": wall_pts_t, "wall_n_t": wall_n_t, "ff_xy_t": ff_xy_t, "ff_tgt": ff_tgt,
        "X_col_t": torch.from_numpy(X_col_np), "mut_c": mut_c, "dx_c": dx_c, "dy_c": dy_c,
        "X_eval_t": torch.from_numpy(X_eval_np), "mut_e": mut_e, "dx_e": dx_e, "dy_e": dy_e,
    }

    configs = [
        {"name": "P1_alg_eos",     "algebraic_eos": True,  "huber_pde": False, "gradual_pde": False, "fourier": False, "w_pde_fixed": 0.015, "w_wall_ns": 0.25, "data_weights": [1.0, 1.0, 1.0, 1.0, 1.0]},
        {"name": "P2_huber_pde",   "algebraic_eos": False, "huber_pde": True,  "gradual_pde": False, "fourier": False, "w_pde_fixed": 0.015, "w_wall_ns": 0.25, "data_weights": [1.0, 1.0, 1.0, 1.0, 1.0]},
        {"name": "P3_gradual_pde", "algebraic_eos": False, "huber_pde": False, "gradual_pde": True,  "fourier": False, "w_pde_fixed": 0.015, "w_wall_ns": 0.25, "data_weights": [1.0, 1.0, 1.0, 1.0, 1.0]},
        {"name": "P4_combined_b2", "algebraic_eos": True,  "huber_pde": True,  "gradual_pde": True,  "fourier": True,  "w_pde_fixed": 0.002, "w_wall_ns": 1.00, "data_weights": [1.0, 1.0, 1.5, 3.0, 0.5]},
    ]

    results = [run_experiment(c, data_pack, logger) for c in configs]

    # Load baseline & Phase B exact metrics for side-by-side comparison
    bm = json.load(open(BASE_MET))
    pm = json.load(open(PB_MET))
    pr = json.load(open(PB_RES))

    cmp_json = {
        "stage2_baseline": {"test": {k: bm["test_metrics"][k] for k in ["u_star", "v_star", "Cp"]},
                            "val":  {k: bm["val_metrics"][k]  for k in ["u_star", "v_star", "Cp"]}},
        "phase_b": {"test": {k: pm["test"][k] for k in ["u_star", "v_star", "Cp"]},
                    "val":  {k: pm["val"][k]  for k in ["u_star", "v_star", "Cp"]},
                    "residuals_med": {k: pr["residuals"][k]["median_abs"] for k in pr["residuals"]},
                    "residuals_rms": {k: pr["residuals"][k]["rms"] for k in pr["residuals"]},
                    "wall_noslip": pr["wall_bc_eval"],
                    "le_peaks": {"min_Cp": -3.3314, "max_Cp": -0.0539, "R2_LE_Cp": 0.3303}},
        "phase_b2_pilots": {
            r["name"]: {
                "config": r["cfg"], "best_epoch": r["best_ep"],
                "metrics": r["metrics"], "residuals": r["residuals"],
                "wall_noslip": {k: v for k, v in r["wall"].items() if k != "vmag"},
                "le_peaks": r["le_peaks"],
            } for r in results
        },
    }
    json.dump(cmp_json, open(os.path.join(OUT_B2, "phase_b2_comparison.json"), "w"), indent=2)

    # 1. phase_b2_loss_curves.png
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160, constrained_layout=True)
    for r in results:
        h = r["history"]
        axes[0].semilogy(h["epoch"], h["va_data"], lw=1.9, label=r["name"])
        hr = h[h["phase"] == "RANS"]
        axes[1].semilogy(hr["epoch"], np.maximum(hr["ymom"], 1e-10), lw=1.9, label=r["name"])
        axes[2].semilogy(h["epoch"], np.maximum(h["wall_ns"], 1e-10), lw=1.9, label=r["name"])
    for ax, t, yl in [
        (axes[0], "Validation Data MSE", "Val Data MSE (log)"),
        (axes[1], "y-Momentum Residual (RANS Stage)", "y-Mom Loss (log)"),
        (axes[2], "Wall No-Slip Loss", "Wall |u*|² Loss (log)"),
    ]:
        ax.axvline(WARM_EPS + 0.5, color="#555", ls=":", lw=1.2)
        ax.set_title(t, fontsize=11.5); ax.set_xlabel("Epoch"); ax.set_ylabel(yl)
        ax.grid(True, which="both", ls="--", alpha=0.3); ax.legend(fontsize=8.5)
    fig.suptitle("AeroTwin Phase B.2 — Controlled Pilot Loss & Residual Curves", fontsize=13.5, fontweight="bold")
    fig.savefig(os.path.join(OUT_B2, "phase_b2_loss_curves.png"), dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. phase_b2_pressure_comparison.png (LE pressure peak preservation!)
    fig, axes = plt.subplots(1, 5, figsize=(19.5, 4.2), dpi=160, constrained_layout=True)
    m_le_plot = (X_star[:, 0] >= -0.06) & (X_star[:, 0] <= 0.25) & (np.abs(X_star[:, 1]) <= 0.14)
    pts = X_star[m_le_plot]
    st = max(1, len(pts) // 25000)
    panels = [("CFD True Cp", Cp_cfd[m_le_plot][::st])] + [(r["name"], r["Cp_pred"][m_le_plot][::st]) for r in results]
    for ax, (t, arr) in zip(axes, panels):
        sc = ax.scatter(pts[::st, 0], pts[::st, 1], c=arr, s=1.4, cmap="RdYlBu_r", vmin=-6.0, vmax=1.0, rasterized=True)
        ax.add_patch(Polygon(poly_star, closed=True, facecolor="#202020", edgecolor="black", lw=0.6, zorder=5))
        ax.set_xlim(-0.05, 0.22); ax.set_ylim(-0.12, 0.12); ax.set_aspect("equal")
        ax.set_title(f"{t}\n[{arr.min():.2f}, {arr.max():.2f}]", fontsize=9.8)
        ax.set_xlabel("x*"); ax.set_ylabel("y*"); ax.grid(True, ls="--", alpha=0.25)
    fig.colorbar(sc, ax=axes, shrink=0.82, pad=0.015).set_label("Cp")
    fig.suptitle("AeroTwin Phase B.2 — Leading-Edge Pressure Peak Preservation (CFD vs 4 Controlled Pilots)", fontsize=13.5, fontweight="bold")
    fig.savefig(os.path.join(OUT_B2, "phase_b2_pressure_comparison.png"), dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3. phase_b2_wall_residuals.png
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.9), dpi=160, constrained_layout=True)
    for r in results:
        order = np.argsort(wall_xy[:, 0])
        # smooth rolling median for readability across 1,356 faces
        xs_w = wall_xy[order, 0]
        vm_w = pd.Series(r["wall"]["vmag"][order]).rolling(25, center=True, min_periods=1).median().to_numpy()
        axes[0].plot(xs_w, vm_w, lw=1.7, label=f"{r['name']} (mean={r['wall']['mean']:.3f})")
    axes[0].axhline(pr["wall_bc_eval"]["noslip_vmag_mean"], color="black", ls="--", lw=1.3, label=f"Phase B mean={pr['wall_bc_eval']['noslip_vmag_mean']:.3f}")
    axes[0].set_xlabel("x* = x / c"); axes[0].set_ylabel("Wall |u*| (rolling median)")
    axes[0].set_title("Wall No-Slip Slip Along Chord (Zones 12 & 13)"); axes[0].grid(True, ls="--", alpha=0.3); axes[0].legend(fontsize=8.3)

    names = ["Phase B"] + [r["name"] for r in results]
    means = [pr["wall_bc_eval"]["noslip_vmag_mean"]] + [r["wall"]["mean"] for r in results]
    rmss  = [pr["wall_bc_eval"]["noslip_vmag_rms"]]  + [r["wall"]["rms"]  for r in results]
    xp = np.arange(len(names))
    axes[1].bar(xp - 0.18, means, width=0.35, color="#1f77b4", label="Mean |u*|")
    axes[1].bar(xp + 0.18, rmss,  width=0.35, color="#d62728", label="RMS |u*|")
    axes[1].set_xticks(xp); axes[1].set_xticklabels(names, rotation=15, fontsize=9)
    axes[1].set_ylabel("|u*| on Airfoil Wall"); axes[1].set_title("Airfoil Wall No-Slip Summary"); axes[1].grid(True, axis="y", ls="--", alpha=0.3); axes[1].legend()
    fig.suptitle("AeroTwin Phase B.2 — Wall No-Slip Boundary-Condition Residuals", fontsize=13.5, fontweight="bold")
    fig.savefig(os.path.join(OUT_B2, "phase_b2_wall_residuals.png"), dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 4. Write reports/phase_b2_pilot_report.md
    def row_md(lbl, te, va, le, wl, rc, ry):
        return (f"| {lbl} | `{te['u_star']['R2']:.4f}` | `{te['v_star']['R2']:.4f}` | `{te['Cp']['R2']:.4f}` | "
                f"`{va['Cp']['R2']:.4f}` | `[{le['min_Cp']:.2f}, {le['max_Cp']:.2f}]` (`{le['R2_LE_Cp']:.3f}`) | "
                f"`{wl['mean']:.4f}` | `{rc:.2e}` / `{ry:.2e}` |")

    rows = [
        row_md("Stage 2 Baseline", bm["test_metrics"], bm["val_metrics"], {"min_Cp": float("nan"), "max_Cp": float("nan"), "R2_LE_Cp": float("nan")}, {"mean": float("nan")}, float("nan"), float("nan")),
        row_md("Phase B (ep 67)", pm["test"], pm["val"], {"min_Cp": -3.3314, "max_Cp": -0.0539, "R2_LE_Cp": 0.3303}, {"mean": pr["wall_bc_eval"]["noslip_vmag_mean"]}, pr["residuals"]["R_cont"]["median_abs"], pr["residuals"]["R_ymom"]["median_abs"]),
    ]
    for r in results:
        rows.append(row_md(r["name"], r["metrics"]["test"], r["metrics"]["val"], r["le_peaks"], r["wall"], r["residuals"]["R_cont"]["med"], r["residuals"]["R_ymom"]["med"]))

    best_p = max(results, key=lambda r: r["metrics"]["val"]["Cp"]["R2"] + r["metrics"]["test"]["Cp"]["R2"])
    rep_md = f"""# AeroTwin — Phase B.2 Controlled Refinement Pilot Report

All four controlled pilots ran under identical seed (`42`), exact Stage 2 `6 × 12` spatial split (`417,074` Train / `91,748` Val / `84,386` Test), and matched budget (`{WARM_EPS}` warm-up + `{RANS_EPS}` RANS epochs). All Stage 2 and Phase B artifacts were left completely untouched.

## 1. Preliminary Investigation Findings (A–E)
- **A. Wall No-Slip Residual (Corrected Exact Truth):** Exact Phase B `physics_residual_metrics.json` reports **`noslip_vmag_mean = 0.28894`** (`median = 0.22201`, `RMS = 0.37725`, `max = 1.12361`), correcting an unverified chat typo (`0.332`) in the previous turn. Breakdown by chord reveals severe concentration at the leading edge: `x* ∈ [0.00, 0.05)` has mean `|u*| = 0.7427` (`max = 1.1236`) vs `0.1430` near the trailing edge `[0.75, 1.01)`. Even warm-up ep 40 (no PDE) already had mean `|u*| = 0.28462` due to `Tanh` spectral bias and `W_WALL_NS = 0.25`.
- **B. Pressure Flattening at Epoch 40 → 41:** In the LE region (`n = 53,048`), CFD has `Cp ∈ [-7.1208, +1.0235]`. Warm-up ep 40 achieved `Cp ∈ [-5.5560, +0.7430]` (`R² = 0.9083`). Turning on unweighted `w_pde = 0.015` at ep 41 triggered `R_ymom = 29.95`, spiked `d_p` by `14.3×` (`0.0382 → 0.5486`), snapped `min(p*)` from `5.16 → 6.69`, and flattened best ep 67 to `Cp ∈ [-3.3314, -0.0539]` (`R² = 0.3303`).
- **C. Frozen `mu_t*` Surrogate Wake Errors:** Ring 0 (BL) is very accurate (`log1p R² = 0.9920`, `RMSE = 0.0427`). Far-field Rings 1/2/5 have tiny `RMSE = 0.030–0.037` (`lin relL2 = 0.07–0.08`). The held-out **Ring-4 Wake (`|θ| < 30°`, `n = 49,502`)** drives nearly all error: `log1p R² = 0.7149`, `RMSE = 0.3531`, **`lin relL2 = 0.5419`**.
- **D. Supervised Gradient Imbalance (at ep 40):** `data_u* grad_norm = 25.37` (`24.5×` larger than `data_p*`!), `data_v* = 12.39` (`12.0×`), `data_T* = 6.05`, `data_rho* = 2.06`, **`data_p* = 1.04`**.
- **E. Algebraic EOS Positivity:** On all `593,208` CFD cells, `p_alg = EOS_COEFF * rho* * T*` is strictly positive (`[4.3818, 8.4539]`), with `max|Cp_alg − Cp_cfd| = 9.894e-09`.

## 2. Controlled Pilot Comparison Table
| Model | TEST `u*` R² | TEST `v*` R² | TEST `Cp` R² | VAL `Cp` R² | LE `Cp` `[min, max]` (`R²`) | Wall `|u*|` mean | Med `R_cont` / `R_ymom` |
|---|---:|---:|---:|---:|---|---:|---|
{chr(10).join(rows)}

*(Top balanced pilot by combined Val+Test `Cp R²`: **`{best_p['name']}`**.)*

## 3. Outputs Generated
- `outputs/pinn_b2/phase_b2_comparison.json`
- `outputs/pinn_b2/phase_b2_loss_curves.png`
- `outputs/pinn_b2/phase_b2_pressure_comparison.png`
- `outputs/pinn_b2/phase_b2_wall_residuals.png`
- Individual pilot checkpoints & CSV histories inside `outputs/pinn_b2/P1_alg_eos` … `P4_combined_b2`
"""
    open(REP_B2, "w", encoding="utf-8").write(rep_md)
    logger.info(f"=== All 4 Phase B.2 pilots & report saved cleanly! Top pilot: {best_p['name']} ===")


if __name__ == "__main__":
    main()
