import re
import numpy as np
import pandas as pd

CAS_PATH = r"C:\Users\dhanu\OneDrive\Desktop\dataset area\AeroTwin_Complete_Dataset\datasets\raw\NACA_0012_M03_AoA10_static_C0435.cas"
DAT_PATH = r"C:\Users\dhanu\OneDrive\Desktop\dataset area\AeroTwin_Complete_Dataset\datasets\raw\NACA_0012_M03_AoA10_static_C0435.dat"
PINN_CSV = r"C:\Users\dhanu\OneDrive\Desktop\dataset area\AeroTwin_Complete_Dataset\datasets\processed\naca0012_pinn_dataset.csv"

with open(CAS_PATH, "rb") as f:
    cas = f.read()
with open(DAT_PATH, "rb") as f:
    dat = f.read()

vars_start = cas.find(b'(0 "Variables:")')
vars_end = cas.find(b'(0 "Cortex variables:")')
vtxt = cas[vars_start:vars_end].decode("latin1", errors="replace")

print("=== 1. AIR MATERIAL FULL DEFINITION (FROM CAS) ===")
idx_air = vtxt.find("(air fluid ")
# balance parens
depth = 0
i = idx_air
while i < len(vtxt):
    if vtxt[i] == "(": depth += 1
    elif vtxt[i] == ")":
        depth -= 1
        if depth == 0: break
    i += 1
print(vtxt[idx_air:i+1])

print("\n=== 2. ALL SPALART-ALLMARAS & TURBULENCE RPVARS (FROM CAS) ===")
for line in vtxt.replace("\r", "").split("\n"):
    low = line.lower()
    if any(k in low for k in ["(sa-", "(sa/", "spalart", "cb1", "cb2", "cw1", "cw2", "cw3", "cv1", "ct3", "ct4", "sigma", "t-prandtl", "prandtl", "turb-prandtl", "energy-prandtl", "wall-prt", "rp-sa", "visc-dissip", "viscous-heating", "compress", "production-type", "vorticity", "curvature", "rough"]):
        if len(line) < 260:
            print(" ", line)

print("\n=== 3. EXACT SOLVER & ENERGY FLAGS (CASE-CONFIG) ===")
cc_start = vtxt.find("(case-config ")
depth = 0
i = cc_start
while i < len(vtxt):
    if vtxt[i] == "(": depth += 1
    elif vtxt[i] == ")":
        depth -= 1
        if depth == 0: break
    i += 1
cc_txt = vtxt[cc_start:i+1]
for flag in ["rp-seg?", "rp-unsteady?", "rf-energy?", "rp-sa?", "rp-turb?", "rp-visc?", "rp-inviscid?", "rp-axi?", "rp-ke?", "rp-kw?", "sg-dpm?", "sg-rad?", "sg-soret?"]:
    m = re.search(rf'\({re.escape(flag)} \. [^\)]+\)', cc_txt)
    if m:
        print(" ", m.group(0))

print("\n=== 4. CHECK SV_WALL_DIST, SV_H, SV_T, SV_P, SV_DENSITY, SV_MU_LAM, SV_NUT, SV_MU_T IN DAT ===")
def read_3300(id_num, count=593208):
    m = re.search(rf'\(3300 \({id_num} 10 1 0 1 1 {count}\)'.encode("ascii"), dat)
    if not m: return None
    op = dat.find(b"(", m.end())
    return np.frombuffer(dat, dtype=np.float64, count=count, offset=op + 1)

wd = read_3300(96)
if wd is not None:
    print(f"SV_WALL_DIST (id=96, zone 10): shape={wd.shape}, min={wd.min():.6e}, max={wd.max():.6e}, mean={wd.mean():.6e}, nan={np.isnan(wd).sum()}, inf={np.isinf(wd).sum()}")
    print(f"  d/c range: [{wd.min()/0.435:.6e}, {wd.max()/0.435:.6e}]")
else:
    print("SV_WALL_DIST NOT FOUND")

h_arr = read_3300(4)
T_arr = read_3300(3)
p_arr = read_3300(1)
rho_arr = read_3300(101)
mu_lam = read_3300(102)
nut = read_3300(500)
mu_t = read_3300(103)
u_arr = read_3300(111)
v_arr = read_3300(112)

if h_arr is not None:
    print(f"\nSV_H (id=4, enthalpy): min={h_arr.min():.4f}, max={h_arr.max():.4f}, mean={h_arr.mean():.4f}")
    # Check constant cp vs piecewise-polynomial cp!
    h_lin = 1006.43 * (T_arr - 298.15)
    diff_h = h_arr - 1006.43 * T_arr
    print(f"  (SV_H - 1006.43*T): min={diff_h.min():.6f}, max={diff_h.max():.6f}, std={diff_h.std():.6f}")
    # Fit exact cp and offset
    cp_fit, h0_fit = np.polyfit(T_arr, h_arr, 1)
    resid_h = np.max(np.abs(h_arr - (cp_fit * T_arr + h0_fit)))
    print(f"  Linear fit h = cp*T + h0: cp={cp_fit:.6f} J/(kg*K), h0={h0_fit:.6f} J/kg, max|err|={resid_h:.6e}")
    # Check ideal gas R and gamma
    R_eff = p_arr / (rho_arr * T_arr)
    cv_eff = cp_fit - R_eff.mean()
    gamma_eff = cp_fit / cv_eff
    print(f"  Ideal gas R_eff = {R_eff.mean():.6f} J/(kg*K) (std={R_eff.std():.3e}), cp/cv = {gamma_eff:.6f}")

# Check exact Sutherland fit constants from CAS vs data
print("\n=== 5. SUTHERLAND LAW & THERMAL CONDUCTIVITY CHECK ===")
# Check mu_lam vs Fluent standard Sutherland (1.716e-5, 273.11, 110.56)
mu_s1 = 1.716e-5 * (T_arr / 273.11)**1.5 * (273.11 + 110.56) / (T_arr + 110.56)
print(f"  vs (1.716e-5, 273.11, 110.56): max_rel_err={np.max(np.abs(mu_lam-mu_s1)/mu_lam):.3e}")
mu_s2 = 1.7894e-5 * (T_arr / 288.15)**1.5 * (288.15 + 110.4) / (T_arr + 110.4)
print(f"  vs (1.7894e-5, 288.15, 110.4): max_rel_err={np.max(np.abs(mu_lam-mu_s2)/mu_lam):.3e}")

# Check SA far-field and wall values in DAT
print("\n=== 6. SA NUT ON BOUNDARY ZONES (FROM DAT) ===")
for zname, zid, first, last in [("wall_extrados", 12, 1184310, 1184987), ("wall_intrados", 13, 1184988, 1185665), ("far_field", 14, 1185666, 1188523)]:
    cnt = last - first + 1
    m = re.search(rf'\(3300 \(500 {zid} 1 0 1 {first} {last}\)'.encode("ascii"), dat)
    if m:
        op = dat.find(b"(", m.end())
        arr = np.frombuffer(dat, dtype=np.float64, count=cnt, offset=op + 1)
        print(f"  {zname:<14s} (zone {zid}, {cnt} faces): nut min={arr.min():.6e}, max={arr.max():.6e}, mean={arr.mean():.6e}")

# Check total temperature T0 / stagnation enthalpy invariance check in inviscid core (mu_t small / far-field)
vmag2 = u_arr**2 + v_arr**2
T0 = T_arr + 0.5 * vmag2 / 1006.43
print(f"\n=== 7. TOTAL TEMPERATURE T0 CHECK (cp=1006.43) ===")
print(f"  T0: min={T0.min():.4f} K, p01={np.percentile(T0,1):.4f}, med={np.median(T0):.4f}, p99={np.percentile(T0,99):.4f}, max={T0.max():.4f} K")
print(f"  Expected freestream T0 = 288 * (1 + 0.2*0.3^2) = {288*(1+0.2*0.09):.4f} K")

# Check exact fv1 formula vs Fluent cv1=7.1
chi = nut / (mu_lam / rho_arr)
fv1 = chi**3 / (chi**3 + 7.1**3)
print(f"\n=== 8. SPALART-ALLMARAS fv1 & chi RANGES ===")
print(f"  chi = nu_tilde / nu: min={chi.min():.6e}, med={np.median(chi):.6e}, max={chi.max():.6e}")
print(f"  fv1: min={fv1.min():.6e}, max={fv1.max():.6e}")
print(f"  max|mu_t - rho*nut*fv1| = {np.max(np.abs(mu_t - rho_arr*nut*fv1)):.6e} Pa*s")
print(f"  mu_t / mu_lam ratio: min={(mu_t/mu_lam).min():.6e}, med={np.median(mu_t/mu_lam):.6e}, max={(mu_t/mu_lam).max():.6e}")
print(f"  Note: Far-field BC sets mu_t/mu_lam = 10 -> expected nu_tilde_inf ~ 10 * nu_inf = {10*1.7894e-5/1.225701948054398:.6e} m^2/s")

# Check pressure-based coupled / wall-treatment flags in CAS
print("\n=== 9. EXTRA SOLVER / WALL / THERMAL SETTINGS (FROM CAS) ===")
for pat in [r'\(visc-dissip[^\)]*\)', r'\(pr-t[^\)]*\)', r'\(t-prandtl[^\)]*\)', r'\(energy/prandtl[^\)]*\)', r'\(turb/[^\)]*\)', r'\(pressure/scheme\s+\d+\)', r'\(mom/scheme\s+\d+\)', r'\(energy/scheme\s+\d+\)', r'\(nut/scheme\s+\d+\)', r'\(sa/[^\)]*\)']:
    matches = re.findall(pat, vtxt)
    if matches:
        for mm in matches[:10]:
            if len(mm) < 150:
                print(" ", mm)
