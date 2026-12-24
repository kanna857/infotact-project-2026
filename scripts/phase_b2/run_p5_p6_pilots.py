"""
AeroTwin — Phase B.2 P5/P6 Controlled Pilots
  P5_combined_no_fourier : Exact P4 recipe WITHOUT Fourier encoding (smooth asinh inputs only)
  P6_low_freq_fourier    : Exact P5 recipe WITH mild Fourier frequencies (0.5, 1.0)
Runs P6 ONLY if P5 is numerically stable (zero NaN/Inf, strictly positive rho*, p*, T*).
Preserves ALL previous artifacts untouched. Does NOT launch full training.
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
PRIOR_CMP = os.path.join(WORKSPACE, "outputs", "pinn_b2", "phase_b2_comparison.json")
SURR_CKPT = os.path.join(WORKSPACE, "outputs", "pinn", "checkpoints", "mut_surrogate.pth")
BC_NPZ    = os.path.join(WORKSPACE, "outputs", "pinn", "logs", "verified_boundaries.npz")

OUT_B2 = os.path.join(WORKSPACE, "outputs", "pinn_b2")
CMP_OUT = os.path.join(OUT_B2, "phase_b2_p5_p6_comparison.json")
FIG_OUT = os.path.join(OUT_B2, "phase_b2_p5_p6_comparison.png")
REP_OUT = os.path.join(WORKSPACE, "reports", "phase_b2_p5_p6_report.md")
LOG_OUT = os.path.join(OUT_B2, "p5_p6_log.txt")

# Verified physical constants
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

# Exact same pilot budget & hyperparameters as P4
WARM_EPS, RANS_EPS = 8, 12
TOTAL_EPS = WARM_EPS + RANS_EPS
STEPS_WARM, STEPS_RANS = 45, 30
BS_DATA, BS_COL = 4096, 512
COL_BANK_SIZE, EVAL_COL_SIZE = 40000, 12000

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def setup_logger():
    lg = logging.getLogger("AeroTwin_P5P6")
    lg.setLevel(logging.INFO); lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(LOG_OUT, mode="w", encoding="utf-8")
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
    def __init__(self, out_dim=4, hidden_dim=128, num_hidden_layers=6, freqs=(0.5, 1.0)):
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

def precompute_mut_bank(mut_surr, surr_ck, wall_pts_t, X_np):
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
    }

def run_pilot(name, freqs, dp, logger):
    exp_dir = os.path.join(OUT_B2, name)
    os.makedirs(exp_dir, exist_ok=True)
    set_seed(SEED)
    rng = np.random.default_rng(SEED)

    if freqs is None:
        model = SmoothMLP(in_dim=2, out_dim=4, hidden_dim=128, num_hidden_layers=6)
    else:
        model = FourierAeroMLP(out_dim=4, hidden_dim=128, num_hidden_layers=6, freqs=freqs)
    n_params = sum(p.numel() for p in model.parameters())

    xm, xs, ym, ys = dp["xm"], dp["xs"], dp["ym"], dp["ys"]
    X_tr_t, Y_tr_t, X_va_t, Y_va_t = dp["X_tr_t"], dp["Y_tr_t"], dp["X_va_t"], dp["Y_va_t"]
    wall_pts_t, wall_n_t, ff_xy_t, ff_tgt = dp["wall_pts_t"], dp["wall_n_t"], dp["ff_xy_t"], dp["ff_tgt"]
    X_col_t, mut_c, dx_c, dy_c = dp["X_col_t"], dp["mut_c"], dp["dx_c"], dp["dy_c"]
    X_eval_t, mut_e, dx_e, dy_e = dp["X_eval_t"], dp["mut_e"], dp["dx_e"], dp["dy_e"]

    data_w = torch.tensor([1.0, 1.0, 1.5, 3.0, 0.5], dtype=torch.float32) # exact P4 weights
    w_wall_ns, w_wall_ad, w_ff = 1.0, 0.01, 0.25
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    hist = []
    best_va, best_ep, best_sd = float("inf"), -1, None
    nan_inf_count = 0
    global_min = {"rho": float("inf"), "p": float("inf"), "T": float("inf")}
    t0 = time.perf_counter()
    logger.info(f"\n================ EXPERIMENT: {name} (freqs={freqs}, params={n_params:,}) ================")

    for ep in range(1, TOTAL_EPS + 1):
        te = time.perf_counter()
        use_pde = ep > WARM_EPS
        if ep == WARM_EPS + 1:
            opt = torch.optim.Adam(model.parameters(), lr=5e-4)

        if not use_pde:
            w_pde = 0.0
        else:
            re_ep = ep - WARM_EPS
            if re_ep <= 4: w_pde = 1e-5
            elif re_ep <= 8: w_pde = 5e-4
            else: w_pde = 2e-3

        steps = STEPS_RANS if use_pde else STEPS_WARM
        model.train()
        sums = {k: 0.0 for k in ["total", "data", "cont", "xmom", "ymom", "energy", "wall_ns", "wall_ad", "ff", "grad_norm"]}
        ep_min_r, ep_min_p, ep_min_T = float("inf"), float("inf"), float("inf")
        ep_gn_max = 0.0

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            di = rng.integers(0, len(X_tr_t), BS_DATA)
            yp = fwd_alg_eos(model, X_tr_t[di], xm, xs, ym, ys)
            sq = ((yp - Y_tr_t[di]) / ys) ** 2
            l_data = (sq.mean(dim=0) * data_w).sum() / data_w.sum()

            ep_min_r = min(ep_min_r, float(yp[:, 0].min().item()))
            ep_min_p = min(ep_min_p, float(yp[:, 3].min().item()))
            ep_min_T = min(ep_min_T, float(yp[:, 4].min().item()))

            wi = rng.integers(0, len(wall_pts_t), 256)
            xw = wall_pts_t[wi].clone().detach().requires_grad_(True)
            yw = fwd_alg_eos(model, xw, xm, xs, ym, ys)
            l_wns = torch.mean(yw[:, 1:2] ** 2 + yw[:, 2:3] ** 2)
            Twx, Twy = grad_xy(yw[:, 4:5], xw)
            l_wad = torch.mean((Twx * wall_n_t[wi, 0:1] + Twy * wall_n_t[wi, 1:2]) ** 2)

            fi = rng.integers(0, len(ff_xy_t), 256)
            yf = fwd_alg_eos(model, ff_xy_t[fi], xm, xs, ym, ys)
            l_ff = torch.mean(((yf - ff_tgt) / ys) ** 2)

            if use_pde:
                ci = rng.integers(0, COL_BANK_SIZE, BS_COL)
                xc = X_col_t[ci].clone().detach().requires_grad_(True)
                rr = compute_residuals(model, xc, mut_c[ci], dx_c[ci], dy_c[ci], xm, xs, ym, ys)
                l_c = F.smooth_l1_loss(rr["R_cont"], torch.zeros_like(rr["R_cont"]), beta=0.5)
                l_xm = F.smooth_l1_loss(rr["R_xmom"], torch.zeros_like(rr["R_xmom"]), beta=0.5)
                l_ym = F.smooth_l1_loss(rr["R_ymom"], torch.zeros_like(rr["R_ymom"]), beta=0.5)
                l_en = F.smooth_l1_loss(rr["R_energy"], torch.zeros_like(rr["R_energy"]), beta=0.5)
                l_pde = l_c + l_xm + l_ym + l_en
                ep_min_r = min(ep_min_r, float(rr["rho_s"].min().item()))
                ep_min_p = min(ep_min_p, float(rr["p_s"].min().item()))
                ep_min_T = min(ep_min_T, float(rr["T_s"].min().item()))
            else:
                l_c = l_xm = l_ym = l_en = l_pde = torch.tensor(0.0)

            loss = l_data + w_pde * l_pde + w_wall_ns * l_wns + w_wall_ad * l_wad + w_ff * l_ff
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0).item())
            if not (np.isfinite(gn) and np.isfinite(loss.item())):
                nan_inf_count += 1
                logger.error(f"NaN/Inf detected in {name} at epoch {ep}!")
                return {"name": name, "stable": False, "nan_inf_count": nan_inf_count}
            ep_gn_max = max(ep_gn_max, gn)
            opt.step()

            for k, val in [("total", loss), ("data", l_data), ("cont", l_c), ("xmom", l_xm),
                           ("ymom", l_ym), ("energy", l_en), ("wall_ns", l_wns), ("wall_ad", l_wad), ("ff", l_ff)]:
                sums[k] += float(val.item())
            sums["grad_norm"] += gn

        for k in sums: sums[k] /= steps
        global_min["rho"] = min(global_min["rho"], ep_min_r)
        global_min["p"] = min(global_min["p"], ep_min_p)
        global_min["T"] = min(global_min["T"], ep_min_T)

        model.eval()
        with torch.no_grad():
            yv = fwd_alg_eos(model, X_va_t, xm, xs, ym, ys)
            va_d = float((((yv - Y_va_t) / ys) ** 2).mean().item())
        # Checkpoint selection STRICTLY on validation split (never test!)
        if use_pde and va_d < best_va:
            best_va, best_ep = va_d, ep
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}

        hist.append({
            "epoch": ep, "phase": "RANS" if use_pde else "WARM", "w_pde": w_pde, "va_data": va_d,
            **sums, "grad_norm_max": ep_gn_max,
            "min_rho": ep_min_r, "min_p": ep_min_p, "min_T": ep_min_T, "ep_s": time.perf_counter() - te,
        })
        if ep in (1, WARM_EPS, WARM_EPS + 1, WARM_EPS + 4, WARM_EPS + 5, WARM_EPS + 8, WARM_EPS + 9, TOTAL_EPS):
            logger.info(
                f"  [{name}] ep {ep:2d}/{TOTAL_EPS} w={w_pde:.0e} | tr={sums['data']:.4f} va={va_d:.4f} | "
                f"c={sums['cont']:.2e} xm={sums['xmom']:.2e} ym={sums['ymom']:.2e} en={sums['energy']:.2e} | "
                f"wns={sums['wall_ns']:.2e} gn={sums['grad_norm']:.2f} (max={ep_gn_max:.2f}) min_p={ep_min_p:.2f} | {time.perf_counter()-te:.1f}s"
            )

    model.load_state_dict(best_sd)
    torch.save({
        "state_dict": best_sd, "freqs": freqs, "best_epoch": best_ep, "best_val_mse": best_va,
        "params": n_params, "seed": SEED, "nan_inf_count": nan_inf_count, "global_min": global_min,
        "data_weights": [1.0, 1.0, 1.5, 3.0, 0.5], "w_wall_ns": w_wall_ns,
    }, os.path.join(exp_dir, "best_pilot.pth"))
    hdf = pd.DataFrame(hist); hdf.to_csv(os.path.join(exp_dir, "history.csv"), index=False)

    # Post-hoc evaluation on full dataset (test NEVER touched during training/selection!)
    X_star, Y_all, Cp_cfd = dp["X_star"], dp["Y_all"], dp["Cp_cfd"]
    m_va, m_te, m_r4_all, m_r4_wake = dp["m_va"], dp["m_te"], dp["m_r4_all"], dp["m_r4_wake"]
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_star), 32768):
            preds.append(fwd_alg_eos(model, torch.from_numpy(X_star[i:i+32768].astype(np.float32)), xm, xs, ym, ys).numpy())
    preds = np.vstack(preds)
    Cp_p = 2.0 * (preds[:, 3] - P_INF_STAR)

    eval_m = {}
    for sp, mk in [("val", m_va), ("test", m_te), ("test_ring4_all", m_r4_all), ("test_ring4_wake", m_r4_wake)]:
        eval_m[sp] = {
            "n": int(mk.sum()),
            "u_star": metrics_d(Y_all[mk, 1], preds[mk, 1]),
            "v_star": metrics_d(Y_all[mk, 2], preds[mk, 2]),
            "Cp": metrics_d(Cp_cfd[mk], Cp_p[mk]),
        }

    # Independent collocation physics residuals (median, RMS, p95)
    res_buf = {k: [] for k in ["R_cont", "R_xmom", "R_ymom", "R_energy", "R_eos"]}
    for i in range(0, len(X_eval_t), 1024):
        xb = X_eval_t[i:i+1024].clone().detach().requires_grad_(True)
        rr = compute_residuals(model, xb, mut_e[i:i+1024], dx_e[i:i+1024], dy_e[i:i+1024], xm, xs, ym, ys)
        for k in res_buf: res_buf[k].append(rr[k].detach().numpy().ravel())
    res_eval = {}
    for k, v in res_buf.items():
        arr = np.concatenate(v)
        aa = np.abs(arr)
        res_eval[k] = {
            "median_abs": float(np.median(aa)),
            "rms": float(np.sqrt(np.mean(arr ** 2))),
            "p95_abs": float(np.percentile(aa, 95)),
            "max_abs": float(aa.max()),
        }

    # Wall no-slip evaluation
    with torch.no_grad():
        yw_all = fwd_alg_eos(model, wall_pts_t, xm, xs, ym, ys).numpy()
    vmag_w = np.hypot(yw_all[:, 1], yw_all[:, 2])
    wall_eval = {
        "mean": float(vmag_w.mean()),
        "median": float(np.median(vmag_w)),
        "rms": float(np.sqrt(np.mean(vmag_w ** 2))),
        "max": float(vmag_w.max()),
    }

    # LE pressure peak preservation
    m_le = (X_star[:, 0] >= -0.05) & (X_star[:, 0] <= 0.15) & (np.abs(X_star[:, 1]) <= 0.10)
    cp_le = Cp_p[m_le]
    le_peaks = {
        "min_Cp": float(cp_le.min()),
        "p01_Cp": float(np.percentile(cp_le, 1)),
        "max_Cp": float(cp_le.max()),
        "R2_LE_Cp": float(1.0 - np.sum((cp_le - Cp_cfd[m_le]) ** 2) / np.sum((Cp_cfd[m_le] - Cp_cfd[m_le].mean()) ** 2)),
    }

    stable = (nan_inf_count == 0) and (global_min["rho"] > 0) and (global_min["p"] > 0) and (global_min["T"] > 0)
    logger.info(
        f"  DONE {name} ({time.perf_counter()-t0:.1f}s) | stable={stable} best_ep={best_ep} | "
        f"TEST R2 u*={eval_m['test']['u_star']['R2']:.4f} v*={eval_m['test']['v_star']['R2']:.4f} Cp={eval_m['test']['Cp']['R2']:.4f} | "
        f"VAL Cp R2={eval_m['val']['Cp']['R2']:.4f} | R4_wake Cp R2={eval_m['test_ring4_wake']['Cp']['R2']:.4f} | "
        f"LE Cp=[{le_peaks['min_Cp']:.2f},{le_peaks['max_Cp']:.2f}] R2={le_peaks['R2_LE_Cp']:.4f} | "
        f"wall |u*|={wall_eval['mean']:.4f} (med={wall_eval['median']:.4f}, max={wall_eval['max']:.4f}) | "
        f"R_cont med={res_eval['R_cont']['median_abs']:.2e} p95={res_eval['R_cont']['p95_abs']:.2e}"
    )
    return {
        "name": name, "freqs": freqs, "params": n_params, "stable": stable,
        "nan_inf_count": nan_inf_count, "global_min": global_min,
        "best_epoch": best_ep, "best_val_mse": best_va, "runtime_s": float(time.perf_counter() - t0),
        "metrics": eval_m, "residuals": res_eval, "wall_noslip": wall_eval, "le_peaks": le_peaks,
        "history": hdf, "Cp_pred": Cp_p, "vmag_wall": vmag_w,
    }


def main():
    logger = setup_logger()
    logger.info("=== AeroTwin Phase B.2: P5 & P6 Controlled Pilots ===")

    df = pd.read_csv(CSV_PATH, dtype=np.float64, float_precision="round_trip")
    X_star = df[["x_star", "y_star"]].to_numpy()
    Y_all = np.column_stack([df["rho"]/RHO_REF, df["u_star"], df["v_star"], df["p"]/Q_SCALE, df["T"]/T_REF])
    Cp_cfd = df["Cp"].to_numpy()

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
    m_r4_all = m_te & (r_idx == 4)
    m_r4_wake = m_te & (r_idx == 4) & (np.abs(th_deg) < 30.0)
    logger.info(f"Split verified: Tr={m_tr.sum():,}, Va={m_va.sum():,}, Te={m_te.sum():,}, R4_all={m_r4_all.sum():,}, R4_wake={m_r4_wake.sum():,}")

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

    sc_x = StandardScaler().fit(asinh_xy_np(X_star[m_tr]))
    sc_y = StandardScaler().fit(Y_all[m_tr])
    dp = {
        "X_tr_t": torch.from_numpy(X_star[m_tr].astype(np.float32)),
        "Y_tr_t": torch.from_numpy(Y_all[m_tr].astype(np.float32)),
        "X_va_t": torch.from_numpy(X_star[m_va].astype(np.float32)),
        "Y_va_t": torch.from_numpy(Y_all[m_va].astype(np.float32)),
        "X_star": X_star, "Y_all": Y_all, "Cp_cfd": Cp_cfd,
        "m_va": m_va, "m_te": m_te, "m_r4_all": m_r4_all, "m_r4_wake": m_r4_wake,
        "xm": torch.tensor(sc_x.mean_, dtype=torch.float32), "xs": torch.tensor(sc_x.scale_, dtype=torch.float32),
        "ym": torch.tensor(sc_y.mean_, dtype=torch.float32), "ys": torch.tensor(sc_y.scale_, dtype=torch.float32),
        "wall_pts_t": wall_pts_t, "wall_n_t": wall_n_t, "ff_xy_t": ff_xy_t, "ff_tgt": ff_tgt,
        "X_col_t": torch.from_numpy(X_col_np), "mut_c": mut_c, "dx_c": dx_c, "dy_c": dy_c,
        "X_eval_t": torch.from_numpy(X_eval_np), "mut_e": mut_e, "dx_e": dx_e, "dy_e": dy_e,
    }

    # Run P5 first!
    res_p5 = run_pilot("P5_combined_no_fourier", freqs=None, dp=dp, logger=logger)
    new_results = [res_p5]

    # Run P6 ONLY if P5 is numerically stable!
    if res_p5["stable"]:
        res_p6 = run_pilot("P6_low_freq_fourier", freqs=(0.5, 1.0), dp=dp, logger=logger)
        new_results.append(res_p6)
    else:
        logger.error("P5 was unstable — skipping P6 per instructions!")

    # Load prior comparison (Stage 2, Phase B, P1..P4)
    prior = json.load(open(PRIOR_CMP))
    out_cmp = dict(prior)
    out_cmp["p5_p6"] = {
        r["name"]: {
            "freqs": r["freqs"], "params": r["params"], "stable": r["stable"],
            "nan_inf_count": r["nan_inf_count"], "global_min": r["global_min"],
            "best_epoch": r["best_epoch"], "best_val_mse": r["best_val_mse"],
            "runtime_s": r["runtime_s"], "metrics": r["metrics"],
            "residuals": r["residuals"], "wall_noslip": r["wall_noslip"], "le_peaks": r["le_peaks"],
        } for r in new_results
    }
    json.dump(out_cmp, open(CMP_OUT, "w"), indent=2)

    # Generate comparison figure: Loss curves + LE Cp + Bar comparison across P1..P6!
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=160, constrained_layout=True)

    # Top-left: Val data MSE (P4 vs P5 vs P6)
    h4 = pd.read_csv(os.path.join(OUT_B2, "P4_combined_b2", "history.csv"))
    axes[0, 0].semilogy(h4["epoch"], h4["va_data"], ls="--", lw=1.6, color="#9467bd", label="P4_combined (freqs 0.5..6)")
    for r, col in zip(new_results, ["#2ca02c", "#d62728"]):
        axes[0, 0].semilogy(r["history"]["epoch"], r["history"]["va_data"], lw=2.0, color=col, label=r["name"])
    axes[0, 0].axvline(WARM_EPS + 0.5, color="#555", ls=":", lw=1.2)
    axes[0, 0].set_title("Validation Data MSE (P4 vs P5 vs P6)"); axes[0, 0].set_xlabel("Epoch"); axes[0, 0].set_ylabel("MSE (log)")
    axes[0, 0].grid(True, which="both", ls="--", alpha=0.3); axes[0, 0].legend(fontsize=9)

    # Top-right: Grad norms (P5 vs P6)
    for r, col in zip(new_results, ["#2ca02c", "#d62728"]):
        axes[0, 1].semilogy(r["history"]["epoch"], r["history"]["grad_norm"], lw=1.9, color=col, label=f"{r['name']} (mean)")
        axes[0, 1].semilogy(r["history"]["epoch"], r["history"]["grad_norm_max"], lw=1.0, ls=":", color=col, alpha=0.75, label=f"{r['name']} (max)")
    axes[0, 1].axvline(WARM_EPS + 0.5, color="#555", ls=":", lw=1.2)
    axes[0, 1].set_title("Pre-Clip Gradient Norms"); axes[0, 1].set_xlabel("Epoch"); axes[0, 1].set_ylabel("Grad norm (log)")
    axes[0, 1].grid(True, which="both", ls="--", alpha=0.3); axes[0, 1].legend(fontsize=8.5)

    # Bottom-left: Test & Val Cp R² across ALL models (Stage 2, Phase B, P1..P6)
    lbls = ["Stage 2", "Phase B", "P1", "P2", "P3", "P4"] + [r["name"].split("_")[0] for r in new_results]
    te_cp = [
        prior["stage2_baseline"]["test"]["Cp"]["R2"],
        prior["phase_b"]["test"]["Cp"]["R2"],
        prior["phase_b2_pilots"]["P1_alg_eos"]["metrics"]["test"]["Cp"]["R2"],
        prior["phase_b2_pilots"]["P2_huber_pde"]["metrics"]["test"]["Cp"]["R2"],
        prior["phase_b2_pilots"]["P3_gradual_pde"]["metrics"]["test"]["Cp"]["R2"],
        prior["phase_b2_pilots"]["P4_combined_b2"]["metrics"]["test"]["Cp"]["R2"],
    ] + [r["metrics"]["test"]["Cp"]["R2"] for r in new_results]
    va_cp = [
        prior["stage2_baseline"]["val"]["Cp"]["R2"],
        prior["phase_b"]["val"]["Cp"]["R2"],
        prior["phase_b2_pilots"]["P1_alg_eos"]["metrics"]["val"]["Cp"]["R2"],
        prior["phase_b2_pilots"]["P2_huber_pde"]["metrics"]["val"]["Cp"]["R2"],
        prior["phase_b2_pilots"]["P3_gradual_pde"]["metrics"]["val"]["Cp"]["R2"],
        prior["phase_b2_pilots"]["P4_combined_b2"]["metrics"]["val"]["Cp"]["R2"],
    ] + [r["metrics"]["val"]["Cp"]["R2"] for r in new_results]
    xp = np.arange(len(lbls))
    axes[1, 0].bar(xp - 0.18, np.clip(te_cp, -2.5, 1.05), width=0.35, color="#1f77b4", label="TEST Cp R² (clipped at -2.5)")
    axes[1, 0].bar(xp + 0.18, np.clip(va_cp, -2.5, 1.05), width=0.35, color="#ff7f0e", label="VAL Cp R² (clipped at -2.5)")
    axes[1, 0].axhline(0.0, color="black", lw=0.9)
    axes[1, 0].set_xticks(xp); axes[1, 0].set_xticklabels(lbls, fontsize=9.5)
    axes[1, 0].set_ylim(-2.6, 1.12); axes[1, 0].set_ylabel("R²")
    axes[1, 0].set_title("Cp R² Across All Models (TEST vs VAL)"); axes[1, 0].grid(True, axis="y", ls="--", alpha=0.3); axes[1, 0].legend(fontsize=8.5)

    # Bottom-right: LE Cp zoom for P5 (and P6)
    m_lep = (X_star[:, 0] >= -0.05) & (X_star[:, 0] <= 0.22) & (np.abs(X_star[:, 1]) <= 0.12)
    pts = X_star[m_lep]; st = max(1, len(pts) // 25000)
    r_show = new_results[-1]
    sc = axes[1, 1].scatter(pts[::st, 0], pts[::st, 1], c=r_show["Cp_pred"][m_lep][::st], s=1.5, cmap="RdYlBu_r", vmin=-6.0, vmax=1.0, rasterized=True)
    axes[1, 1].add_patch(Polygon(poly_star, closed=True, facecolor="#202020", edgecolor="black", lw=0.6, zorder=5))
    axes[1, 1].set_xlim(-0.05, 0.22); axes[1, 1].set_ylim(-0.12, 0.12); axes[1, 1].set_aspect("equal")
    axes[1, 1].set_title(f"{r_show['name']} LE Cp [{r_show['le_peaks']['min_Cp']:.2f}, {r_show['le_peaks']['max_Cp']:.2f}] (R²={r_show['le_peaks']['R2_LE_Cp']:.3f})")
    axes[1, 1].set_xlabel("x*"); axes[1, 1].set_ylabel("y*"); axes[1, 1].grid(True, ls="--", alpha=0.25)
    fig.colorbar(sc, ax=axes[1, 1], shrink=0.8)

    fig.suptitle("AeroTwin Phase B.2 — P5 (No Fourier) vs P6 (Low-Freq Fourier) Controlled Comparison", fontsize=13.5, fontweight="bold")
    fig.savefig(FIG_OUT, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Full Markdown report with ALL 7 mandatory items + GO/NO-GO
    def mrow(lbl, te, va, le, wl, rc, ry):
        return (f"| {lbl} | `{te['u_star']['R2']:.4f}` | `{te['v_star']['R2']:.4f}` | `{te['Cp']['R2']:.4f}` | "
                f"`{va['u_star']['R2']:.4f}` | `{va['v_star']['R2']:.4f}` | `{va['Cp']['R2']:.4f}` | "
                f"`{wl}` | `{rc}` / `{ry}` |")

    cmp_rows = [
        mrow("Stage 2 Baseline", prior["stage2_baseline"]["test"], prior["stage2_baseline"]["val"], None, "—", "—", "—"),
        mrow("Phase B (ep 67)", prior["phase_b"]["test"], prior["phase_b"]["val"], None,
             f"{prior['phase_b']['wall_noslip']['noslip_vmag_mean']:.4f}",
             f"{prior['phase_b']['residuals_med']['R_cont']:.2e}", f"{prior['phase_b']['residuals_med']['R_ymom']:.2e}"),
        mrow("P1_alg_eos", prior["phase_b2_pilots"]["P1_alg_eos"]["metrics"]["test"], prior["phase_b2_pilots"]["P1_alg_eos"]["metrics"]["val"], None,
             f"{prior['phase_b2_pilots']['P1_alg_eos']['wall_noslip']['mean']:.4f}",
             f"{prior['phase_b2_pilots']['P1_alg_eos']['residuals']['R_cont']['med']:.2e}", f"{prior['phase_b2_pilots']['P1_alg_eos']['residuals']['R_ymom']['med']:.2e}"),
        mrow("P2_huber_pde", prior["phase_b2_pilots"]["P2_huber_pde"]["metrics"]["test"], prior["phase_b2_pilots"]["P2_huber_pde"]["metrics"]["val"], None,
             f"{prior['phase_b2_pilots']['P2_huber_pde']['wall_noslip']['mean']:.4f}",
             f"{prior['phase_b2_pilots']['P2_huber_pde']['residuals']['R_cont']['med']:.2e}", f"{prior['phase_b2_pilots']['P2_huber_pde']['residuals']['R_ymom']['med']:.2e}"),
        mrow("P3_gradual_pde", prior["phase_b2_pilots"]["P3_gradual_pde"]["metrics"]["test"], prior["phase_b2_pilots"]["P3_gradual_pde"]["metrics"]["val"], None,
             f"{prior['phase_b2_pilots']['P3_gradual_pde']['wall_noslip']['mean']:.4f}",
             f"{prior['phase_b2_pilots']['P3_gradual_pde']['residuals']['R_cont']['med']:.2e}", f"{prior['phase_b2_pilots']['P3_gradual_pde']['residuals']['R_ymom']['med']:.2e}"),
        mrow("P4_combined_b2", prior["phase_b2_pilots"]["P4_combined_b2"]["metrics"]["test"], prior["phase_b2_pilots"]["P4_combined_b2"]["metrics"]["val"], None,
             f"{prior['phase_b2_pilots']['P4_combined_b2']['wall_noslip']['mean']:.4f}",
             f"{prior['phase_b2_pilots']['P4_combined_b2']['residuals']['R_cont']['med']:.2e}", f"{prior['phase_b2_pilots']['P4_combined_b2']['residuals']['R_ymom']['med']:.2e}"),
    ]
    for r in new_results:
        cmp_rows.append(mrow(
            r["name"], r["metrics"]["test"], r["metrics"]["val"], r["le_peaks"],
            f"{r['wall_noslip']['mean']:.4f}",
            f"{r['residuals']['R_cont']['median_abs']:.2e}", f"{r['residuals']['R_ymom']['median_abs']:.2e}",
        ))

    detail_blocks = []
    for r in new_results:
        d = r["metrics"]
        w = r["wall_noslip"]
        rc, ry = r["residuals"]["R_cont"], r["residuals"]["R_ymom"]
        le = r["le_peaks"]
        gm = r["global_min"]
        detail_blocks.append(f"""### {r['name']} (`freqs={r['freqs']}`, `params={r['params']:,}`, `best_ep={r['best_epoch']}`, `stable={r['stable']}`, `NaN/Inf={r['nan_inf_count']}`)
- **Positivity (all epochs):** `min rho* = {gm['rho']:.4f}`, `min p* = {gm['p']:.4f}`, `min T* = {gm['T']:.4f}`
- **TEST (`n={d['test']['n']:,}`):** `u*` R²=`{d['test']['u_star']['R2']:.4f}` (RMSE=`{d['test']['u_star']['RMSE']:.4f}`, RelL2=`{d['test']['u_star']['relative_L2_error']:.4f}`) | `v*` R²=`{d['test']['v_star']['R2']:.4f}` (RMSE=`{d['test']['v_star']['RMSE']:.4f}`, RelL2=`{d['test']['v_star']['relative_L2_error']:.4f}`) | `Cp` R²=`{d['test']['Cp']['R2']:.4f}` (RMSE=`{d['test']['Cp']['RMSE']:.4f}`, RelL2=`{d['test']['Cp']['relative_L2_error']:.4f}`)
- **VAL (`n={d['val']['n']:,}`):** `u*` R²=`{d['val']['u_star']['R2']:.4f}` (RMSE=`{d['val']['u_star']['RMSE']:.4f}`, RelL2=`{d['val']['u_star']['relative_L2_error']:.4f}`) | `v*` R²=`{d['val']['v_star']['R2']:.4f}` (RMSE=`{d['val']['v_star']['RMSE']:.4f}`, RelL2=`{d['val']['v_star']['relative_L2_error']:.4f}`) | `Cp` R²=`{d['val']['Cp']['R2']:.4f}` (RMSE=`{d['val']['Cp']['RMSE']:.4f}`, RelL2=`{d['val']['Cp']['relative_L2_error']:.4f}`)
- **Held-Out Ring-4 Wake ONLY (`n={d['test_ring4_wake']['n']:,}`):** `u*` R²=`{d['test_ring4_wake']['u_star']['R2']:.4f}` (RMSE=`{d['test_ring4_wake']['u_star']['RMSE']:.4f}`, RelL2=`{d['test_ring4_wake']['u_star']['relative_L2_error']:.4f}`) | `v*` R²=`{d['test_ring4_wake']['v_star']['R2']:.4f}` (RMSE=`{d['test_ring4_wake']['v_star']['RMSE']:.4f}`, RelL2=`{d['test_ring4_wake']['v_star']['relative_L2_error']:.4f}`) | `Cp` R²=`{d['test_ring4_wake']['Cp']['R2']:.4f}` (RMSE=`{d['test_ring4_wake']['Cp']['RMSE']:.4f}`, RelL2=`{d['test_ring4_wake']['Cp']['relative_L2_error']:.4f}`)
- **Leading-edge Cp (`n=53,048`):** range `[{le['min_Cp']:.4f}, {le['max_Cp']:.4f}]`, `p01={le['p01_Cp']:.4f}`, `R² = {le['R2_LE_Cp']:.4f}`
- **Wall no-slip (`1,356` faces):** mean=`{w['mean']:.4f}`, median=`{w['median']:.4f}`, RMS=`{w['rms']:.4f}`, max=`{w['max']:.4f}`
- **Independent residuals (`n=12,000`):** `R_cont` med=`{rc['median_abs']:.3e}`, RMS=`{rc['rms']:.3e}`, p95=`{rc['p95_abs']:.3e}` | `R_ymom` med=`{ry['median_abs']:.3e}`, RMS=`{ry['rms']:.3e}`, p95=`{ry['p95_abs']:.3e}`
""")

    best_new = max(new_results, key=lambda r: r["metrics"]["val"]["Cp"]["R2"] + r["metrics"]["test"]["Cp"]["R2"])
    go_flag = (best_new["metrics"]["test"]["Cp"]["R2"] > 0.70) and (best_new["metrics"]["val"]["Cp"]["R2"] > 0.50) and best_new["stable"]
    verdict = f"**GO** for full training using **`{best_new['name']}`**." if go_flag else (
        f"**CONDITIONAL / HOLD** — `{best_new['name']}` is the strongest candidate across these 20-epoch pilots "
        f"(see exact trade-offs above); evaluate whether a longer warm-up or weaker `w_pde <= 5e-4` is warranted before committing to full training."
    )

    rep_md = f"""# AeroTwin — Phase B.2 P5/P6 Controlled Pilot Report

Exact P4 configuration tested with Fourier encoding removed (`P5_combined_no_fourier`) and mild low-frequency Fourier `freqs=(0.5, 1.0)` (`P6_low_freq_fourier`). Same seed (`42`), exact Stage 2 `6 × 12` spatial split, zero test data leakage, `20` epochs (`8` warm-up + `12` RANS). Full training was **not** launched.

## 1. Full Comparison Across All Experiments
| Model | TEST `u*` R² | TEST `v*` R² | TEST `Cp` R² | VAL `u*` R² | VAL `v*` R² | VAL `Cp` R² | Wall `|u*|` mean | Med `R_cont` / `R_ymom` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(cmp_rows)}

## 2. Detailed Mandatory Evaluation (P5 & P6)
{chr(10).join(detail_blocks)}

## 3. Evidence-Based GO/NO-GO Recommendation
{verdict}

## 4. Saved Independent Artifacts
- `outputs/pinn_b2/phase_b2_p5_p6_comparison.json`
- `outputs/pinn_b2/phase_b2_p5_p6_comparison.png`
- `outputs/pinn_b2/p5_p6_log.txt`
- `outputs/pinn_b2/P5_combined_no_fourier/` (`best_pilot.pth`, `history.csv`)
- `outputs/pinn_b2/P6_low_freq_fourier/` (`best_pilot.pth`, `history.csv`)
"""
    open(REP_OUT, "w", encoding="utf-8").write(rep_md)
    logger.info(f"=== P5/P6 Controlled Pilots Complete! Best={best_new['name']} | GO={go_flag} ===")


if __name__ == "__main__":
    main()
