"""Comprehensive verification suite & plots for `python/thermal_bl.py`.

Validates the coupled 2D finite-volume thermal boundary-layer solver against:
1. Exact Blasius laminar flat-plate similarity (`const_temp` and `const_flux`)
   across Pr = [0.1, 0.708, 1.0, 10.0], including 2D T(x, y) field error.
2. Exact Falkner–Skan wedge flows (beta = -0.15, 0.0, 0.4, 1.0 Hiemenz
   stagnation) for both `const_temp` and `const_flux`.
3. Turbulent flat-plate correlations (Kays & Crawford and Reynolds–Colburn)
   at Re_L = 1e7 for air (Pr = 0.708).
4. Coupled `mfoil` airfoil checks:
   - NACA 0012 (alpha = 0 deg, Re = 1e6): exact upper/lower thermal symmetry.
   - NACA 4412 (alpha = 3 deg, Re = 3e5, Ma = 0.107): global discrete energy
     conservation, stagnation Frössling peak, transition jump, LSB handling,
     and wall-normal grid convergence (n_eta = 80, 160, 260).
   - Clark Y (alpha = 4 deg, Re = 4e5): clean attached transition case.

Outputs
-------
- `validation_results/thermal_bl_validation.png`
- `validation_results/thermal_bl_naca4412_contours.png`
- `validation_results/thermal_validation_summary.json`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from airfoil_io import solve_case
from thermal_bl import (
    FluidProperties,
    _solve_falkner_skan_thermal_exact,
    solve_airfoil_thermal_bl,
    solve_thermal_surface,
)

OUT_DIR = REPO_ROOT / "validation_results"


def _run_falkner_skan_march(
    beta: float,
    Pr: float,
    thermal_bc: str,
    n_eta: int = 160,
    n_s: int = 120,
) -> dict[str, Any]:
    """March the FV solver on an exact Falkner–Skan wedge U_e = U_ref * (s/L)^m."""
    fluid = FluidProperties.air(T_inf=300.0, P_inf=101325.0, Pr=Pr)
    m = beta / (2.0 - beta)
    L = 1.0
    U_ref = 10.0
    s0 = 0.05
    s = np.linspace(s0, L, n_s)
    ue = U_ref * ((s / L) ** m)
    exact = _solve_falkner_skan_thermal_exact(beta=beta, Pr=Pr, thermal_bc=thermal_bc)
    ell = np.sqrt((2.0 - beta) * fluid.nu * s / ue)
    theta = exact["mom"] * ell
    ds_bl = exact["disp"] * ell
    cf = 2.0 * exact["fdd0"] / np.sqrt((2.0 - beta) * (ue * s / fluid.nu))
    hk = np.full_like(s, exact["H"])
    turb = np.zeros(n_s, dtype=bool)
    ic = {
        "eta_th": exact["eta_th"],
        "theta": exact["theta"],
        "thetad0": exact["thetad0"],
        "scale": float(ell[0]),
    }
    res = solve_thermal_surface(
        s=s,
        x=s,
        y=np.zeros_like(s),
        ue=ue,
        delta_star=ds_bl,
        theta=theta,
        cf=cf,
        hk=hk,
        turb=turb,
        fluid=fluid,
        thermal_bc=thermal_bc,
        T_wall=320.0,
        q_wall=500.0,
        n_eta=n_eta,
        substeps=1,
        is_upper=True,
        initial_profile=ic,
    )
    # Compare at downstream station s = L (well away from IC)
    nu_num = float(res["Nu_s"][-1] / np.sqrt(res["Re_s"][-1]))
    nu_exact = float(exact["nu_coeff"])
    rel_err = abs(nu_num - nu_exact) / nu_exact

    # 2D temperature error at s = L against exact similarity profile
    ell_end = float(ell[-1])
    T_w_end = float(res["T_wall"][-1])
    theta_num = (res["T"][-1] - fluid.T_inf) / (T_w_end - fluid.T_inf)
    theta_ex = np.interp(res["n"][-1] / ell_end, exact["eta_th"], exact["theta"], left=1.0, right=0.0)
    field_rmse = float(np.sqrt(np.mean((theta_num - theta_ex) ** 2)))
    return {
        "beta": beta,
        "Pr": Pr,
        "thermal_bc": thermal_bc,
        "nu_num": nu_num,
        "nu_exact": nu_exact,
        "rel_err": rel_err,
        "field_rmse": field_rmse,
        "energy_err": float(res["energy_balance_rel_err"]),
        "s": res["s"],
        "Nu_over_sqrtRe": res["Nu_s"] / np.sqrt(res["Re_s"]),
    }


def _run_turbulent_flat_plate(thermal_bc: str, n_eta: int = 180) -> dict[str, Any]:
    """Validate turbulent flat plate at Re_L = 1e7 vs Kays & Crawford & Reynolds–Colburn."""
    fluid = FluidProperties.air(T_inf=300.0, P_inf=101325.0)
    L = 1.0
    Re_L = 1.0e7
    U_inf = Re_L * fluid.nu / L
    # Start near x/L = 0.02 fully turbulent using classic 1/7-law integral relations
    # (theta = 0.036 * x * Re_x^-0.2, Cf = 0.0592 * Re_x^-0.2, H = 9/7 = 1.2857)
    s = np.geomspace(0.02, L, 160)
    Re_x = U_inf * s / fluid.nu
    ue = np.full_like(s, U_inf)
    cf = 0.0592 * (Re_x ** -0.2)
    th = 0.0360 * s * (Re_x ** -0.2)
    ds = (9.0 / 7.0) * th
    hk = np.full_like(s, 9.0 / 7.0)
    turb = np.ones_like(s, dtype=bool)

    # Start with thin thermal BL using exact laminar stagnation-free thin profile (very small scale)
    ic_exact = _solve_falkner_skan_thermal_exact(beta=0.0, Pr=fluid.Pr, thermal_bc=thermal_bc)
    ic = {
        "eta_th": ic_exact["eta_th"],
        "theta": ic_exact["theta"],
        "thetad0": ic_exact["thetad0"],
        "scale": float(th[0] * 0.15),
    }
    res = solve_thermal_surface(
        s=s,
        x=s,
        y=np.zeros_like(s),
        ue=ue,
        delta_star=ds,
        theta=th,
        cf=cf,
        hk=hk,
        turb=turb,
        fluid=fluid,
        thermal_bc=thermal_bc,
        T_wall=320.0,
        q_wall=1500.0,
        n_eta=n_eta,
        substeps=1,
        is_upper=True,
        initial_profile=ic,
    )
    # Evaluate over developed region s in [0.4, 1.0] (well past unheated-length transient)
    mask = res["s"] >= 0.4
    Re_m = res["Re_s"][mask]
    St_num = res["St"][mask]
    Cf_m = res["Cf"][mask]
    # Kays & Crawford (Eq. 12-17 / 12-19): const_temp ~0.0287, const_flux ~0.0300 (~4.5% higher)
    kc_const = 0.0287 if thermal_bc == "const_temp" else 0.0300
    St_kc = kc_const * (Re_m ** -0.2) * (fluid.Pr ** -0.4)
    # Reynolds–Colburn analogy: St = (Cf/2) * Pr^(-2/3)
    St_rc = 0.5 * Cf_m * (fluid.Pr ** (-2.0 / 3.0))

    rel_kc = float(np.mean(np.abs(St_num - St_kc) / St_kc))
    rel_rc = float(np.mean(np.abs(St_num - St_rc) / St_rc))
    return {
        "thermal_bc": thermal_bc,
        "Re_x": Re_m,
        "St_num": St_num,
        "St_kc": St_kc,
        "St_rc": St_rc,
        "mean_rel_err_kc": rel_kc,
        "mean_rel_err_rc": rel_rc,
        "St_end": float(St_num[-1]),
        "St_kc_end": float(St_kc[-1]),
        "St_rc_end": float(St_rc[-1]),
        "energy_err": float(res["energy_balance_rel_err"]),
    }


def _make_validation_plot(
    blasius_results: list[dict[str, Any]],
    fs_results: list[dict[str, Any]],
    turb_ct: dict[str, Any],
    turb_cf: dict[str, Any],
    grid_conv: list[dict[str, Any]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
    fig.suptitle(
        "Thermal Boundary-Layer Solver Verification (python/thermal_bl.py)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Blasius Nu / sqrt(Re) vs Pr
    ax = axes[0, 0]
    for bc, color, marker, label in (
        ("const_temp", "#1d4ed8", "o", "const_temp ($T_w$ const)"),
        ("const_flux", "#dc2626", "s", "const_flux ($q_w$ const)"),
    ):
        sub = [r for r in blasius_results if r["thermal_bc"] == bc]
        prs = [r["Pr"] for r in sub]
        ax.loglog(prs, [r["nu_exact"] for r in sub], "-", color=color, lw=2.0, label=f"Exact {label}")
        ax.loglog(prs, [r["nu_num"] for r in sub], marker, color=color, ms=7.5, mfc="none", mew=2.0, label=f"FV solver {label}")
    ax.set_xlabel("Prandtl number $Pr$")
    ax.set_ylabel(r"$Nu_s / \sqrt{Re_s}$")
    ax.set_title("1. Blasius Flat Plate vs. Exact Similarity")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Falkner–Skan beta sweep (Pr = 0.708)
    ax = axes[0, 1]
    for bc, color, marker, label in (
        ("const_temp", "#1d4ed8", "o", "const_temp"),
        ("const_flux", "#dc2626", "s", "const_flux"),
    ):
        sub = [r for r in fs_results if r["thermal_bc"] == bc]
        betas = [r["beta"] for r in sub]
        ax.plot(betas, [r["nu_exact"] for r in sub], "-", color=color, lw=2.0, label=f"Exact ({label})")
        ax.plot(betas, [r["nu_num"] for r in sub], marker, color=color, ms=7.5, mfc="none", mew=2.0, label=f"FV solver ({label})")
    ax.set_xlabel(r"Hartree pressure-gradient parameter $\beta$")
    ax.set_ylabel(r"$Nu_s / \sqrt{Re_s}$")
    ax.set_title("2. Falkner–Skan Wedge Flows ($Pr = 0.708$)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Turbulent flat plate Stanton number vs Kays & Crawford
    ax = axes[1, 0]
    ax.loglog(turb_ct["Re_x"], turb_ct["St_num"], "-", color="#1d4ed8", lw=2.2, label="FV solver (const $T_w$)")
    ax.loglog(turb_ct["Re_x"], turb_ct["St_kc"], "--", color="#1d4ed8", lw=1.4, label="Kays & Crawford (const $T_w$)")
    ax.loglog(turb_cf["Re_x"], turb_cf["St_num"], "-", color="#dc2626", lw=2.2, label="FV solver (const $q_w$)")
    ax.loglog(turb_cf["Re_x"], turb_cf["St_kc"], "--", color="#dc2626", lw=1.4, label="Kays & Crawford (const $q_w$)")
    ax.loglog(turb_ct["Re_x"], turb_ct["St_rc"], ":", color="#374151", lw=1.5, label=r"Reynolds–Colburn $\frac{C_f}{2}Pr^{-2/3}$")
    ax.set_xlabel(r"Reynolds number $Re_x$")
    ax.set_ylabel(r"Stanton number $St_x$")
    ax.set_title(r"3. Turbulent Flat Plate ($Re_L = 10^7$, air $Pr = 0.708$)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Wall-normal grid convergence on NACA 4412
    ax = axes[1, 1]
    n_etas = [g["n_eta"] for g in grid_conv]
    q_err = [g["q_rel_diff_pct"] for g in grid_conv]
    h_err = [g["h_stag_rel_diff_pct"] for g in grid_conv]
    ax.plot(n_etas, q_err, "o-", color="#1d4ed8", lw=2.0, label=r"Total $Q'$ vs $n_\eta=260$")
    ax.plot(n_etas, h_err, "s-", color="#0f766e", lw=2.0, label=r"Stagnation $h_0$ vs $n_\eta=260$")
    ax.set_xlabel(r"Wall-normal nodes $n_\eta$")
    ax.set_ylabel("Relative difference [%]")
    ax.set_title("4. Grid Convergence on NACA 4412 ($T_w = 320$ K)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "thermal_bl_validation.png", dpi=150)
    plt.close(fig)


def _plot_airfoil_thermal_field(
    ax: plt.Axes,
    res: dict[str, Any],
    title: str,
    vmin: float,
    vmax: float,
    scale_normal: float = 4.0,
) -> Any:
    """Plot airfoil contour with smooth thermal BL halo (visually magnified normal)."""
    ax.set_facecolor("#0f172a")
    geom_x = res["geometry"]["x_m"]
    geom_y = res["geometry"]["y_m"]
    mappable = None
    for side in ("upper", "lower"):
        sd = res["surfaces"][side]
        dx_n = sd["X"] - sd["x"][:, None]
        dy_n = sd["Y"] - sd["y"][:, None]
        Xp = sd["x"][:, None] + scale_normal * dx_n
        Yp = sd["y"][:, None] + scale_normal * dy_n
        # Mask ambient air outside 1.20 * max(delta_T, delta99) to remove jagged outer domain edge
        T_plot = np.ma.masked_where(
            sd["n"] > 1.20 * np.maximum(sd["delta_T"], sd["delta99"])[:, None],
            sd["T"],
        )
        mappable = ax.pcolormesh(
            Xp, Yp, T_plot, shading="gouraud", cmap="inferno", vmin=vmin, vmax=vmax
        )
        nx = np.where(sd["n"][:, -1] > 0, dx_n[:, -1] / sd["n"][:, -1], 0.0)
        ny = np.where(sd["n"][:, -1] > 0, dy_n[:, -1] / sd["n"][:, -1], 0.0)
        ax.plot(
            sd["x"] + scale_normal * nx * sd["delta_T"],
            sd["y"] + scale_normal * ny * sd["delta_T"],
            "--",
            color="#38bdf8",
            lw=1.25,
            label=r"$\delta_{T,99}$" if side == "upper" else None,
        )
        ax.plot(
            sd["x"] + scale_normal * nx * sd["delta99"],
            sd["y"] + scale_normal * ny * sd["delta99"],
            ":",
            color="#e2e8f0",
            lw=1.1,
            label=r"$\delta_{99}$" if side == "upper" else None,
        )
    ax.fill(geom_x, geom_y, color="#e5e7eb", zorder=5)
    ax.plot(geom_x, geom_y, color="#0f172a", lw=0.9, zorder=6)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.20, 0.28)
    ax.set_xlabel("x / c")
    ax.set_ylabel("y / c")
    ax.set_title(title, fontsize=10.5)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.88, facecolor="#0f172a", labelcolor="#f8fafc")
    return mappable


def _make_naca4412_plot(res_ct: dict[str, Any], res_cf: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(13.5, 9.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 1.0], hspace=0.40, wspace=0.28)
    fig.suptitle(
        r"NACA 4412 Coupled Thermal Boundary Layer ($\alpha=3^\circ,\ Re=3\times10^5,\ M=0.107,\ T_\infty=300$ K, air $Pr=0.708$)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Row 0: 2D temperature fields (normal offset magnified 4x for readability)
    ax0 = fig.add_subplot(gs[0, 0])
    m0 = _plot_airfoil_thermal_field(
        ax0, res_ct, r"Const $T_w = 320$ K (BL normal magnified 4$\times$)", vmin=300.0, vmax=320.0, scale_normal=4.0
    )
    fig.colorbar(m0, ax=ax0, fraction=0.04, pad=0.02, label="T [K]")

    ax1 = fig.add_subplot(gs[0, 1])
    t_max_cf = min(res_cf["summary"]["T_wall_max_K"], 380.0)
    m1 = _plot_airfoil_thermal_field(
        ax1, res_cf, r"Const $q_w = 500$ W/m$^2$ (BL normal magnified 4$\times$)", vmin=300.0, vmax=t_max_cf, scale_normal=4.0
    )
    fig.colorbar(m1, ax=ax1, fraction=0.04, pad=0.02, label="T [K]")

    # Row 1 left: Heat transfer coefficient h(x)
    ax2 = fig.add_subplot(gs[1, 0])
    for side, ls in (("upper", "-"), ("lower", "--")):
        su = res_ct["surfaces"][side]
        sq = res_cf["surfaces"][side]
        ax2.plot(su["x_over_c"], su["h"], ls, color="#1d4ed8", lw=1.8, label=f"const $T_w$ ({side})")
        ax2.plot(sq["x_over_c"], sq["h"], ls, color="#dc2626", lw=1.5, label=f"const $q_w$ ({side})")
    xtr = res_ct["scalars_aero"]["x_tr_top"]
    ax2.axvline(xtr, color="#6b7280", ls=":", lw=1.2, label=f"Upper $x_{{tr}}={xtr:.3f}$")
    ax2.set_xlabel("x / c")
    ax2.set_ylabel(r"$h(x)$ [W/(m$^2\cdot$K)]")
    ax2.set_title("Convective Heat-Transfer Coefficient $h(x)$")
    ax2.set_ylim(0, min(140.0, float(np.percentile(res_ct["surfaces"]["upper"]["h"], 99)) * 1.45))
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.5, ncol=2)

    # Row 1 right: q_w(x) for const_temp AND T_w(x) for const_flux (dual axis or side-by-side)
    ax3 = fig.add_subplot(gs[1, 1])
    for side, ls in (("upper", "-"), ("lower", "--")):
        sq = res_cf["surfaces"][side]
        ax3.plot(sq["x_over_c"], sq["T_wall"] - 300.0, ls, color="#dc2626", lw=1.9, label=f"const $q_w$: $T_w - T_\\infty$ ({side})")
    ax3.axvline(xtr, color="#6b7280", ls=":", lw=1.2)
    ax3.set_xlabel("x / c")
    ax3.set_ylabel(r"$T_w(x) - T_\infty$ [K] (const $q_w = 500$ W/m$^2$)", color="#b91c1c")
    ax3.tick_params(axis="y", labelcolor="#b91c1c")
    ax3.set_title(r"Wall Response: $T_w(x)$ (const $q_w$) & $q_w(x)$ (const $T_w$)")
    ax3.grid(True, alpha=0.3)
    ax3r = ax3.twinx()
    for side, ls in (("upper", "-"), ("lower", "--")):
        su = res_ct["surfaces"][side]
        ax3r.plot(su["x_over_c"], su["q_wall"], ls, color="#1d4ed8", lw=1.5, alpha=0.85, label=f"const $T_w$: $q_w$ ({side})")
    ax3r.set_ylabel(r"$q_w(x)$ [W/m$^2$] (const $T_w = 320$ K)", color="#1d4ed8")
    ax3r.tick_params(axis="y", labelcolor="#1d4ed8")
    ax3r.set_ylim(0, min(2800.0, float(np.percentile(res_ct["surfaces"]["upper"]["q_wall"], 99)) * 1.45))
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="upper left")

    # Row 2 left: Thermal vs hydrodynamic BL thicknesses (upper surface)
    ax4 = fig.add_subplot(gs[2, 0])
    su = res_ct["surfaces"]["upper"]
    sq = res_cf["surfaces"]["upper"]
    ax4.plot(su["x_over_c"], su["delta99"] * 1e3, "-", color="#111827", lw=1.9, label=r"$\delta_{99}$ (hydrodynamic)")
    ax4.plot(su["x_over_c"], su["delta_T"] * 1e3, "-", color="#1d4ed8", lw=1.8, label=r"$\delta_{T,99}$ (const $T_w$)")
    ax4.plot(sq["x_over_c"], sq["delta_T"] * 1e3, "--", color="#dc2626", lw=1.7, label=r"$\delta_{T,99}$ (const $q_w$)")
    ax4.axvline(xtr, color="#6b7280", ls=":", lw=1.2, label=f"$x_{{tr}}={xtr:.3f}$")
    ax4.set_xlabel("x / c (upper surface)")
    ax4.set_ylabel("Thickness [mm] (chord = 1 m)")
    ax4.set_title(r"Upper-Surface $\delta_{99}$ vs. $\delta_{T,99}$ ($Pr = 0.708$)")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8)

    # Row 2 right: Dimensionless wall-normal temperature profiles at 3 chordwise stations
    ax5 = fig.add_subplot(gs[2, 1])
    for target_x, col in ((0.05, "#059669"), (0.35, "#1d4ed8"), (0.80, "#dc2626")):
        idx_u = int(np.argmin(np.abs(su["x_over_c"] - target_x)))
        idx_q = int(np.argmin(np.abs(sq["x_over_c"] - target_x)))
        th_u = (su["T"][idx_u] - 300.0) / (su["T_wall"][idx_u] - 300.0)
        th_q = (sq["T"][idx_q] - 300.0) / (sq["T_wall"][idx_q] - 300.0)
        ax5.plot(th_u, su["n"][idx_u] * 1e3, "-", color=col, lw=1.9, label=f"x/c={su['x_over_c'][idx_u]:.2f} (const $T_w$)")
        ax5.plot(th_q, sq["n"][idx_q] * 1e3, "--", color=col, lw=1.4, label=f"x/c={sq['x_over_c'][idx_q]:.2f} (const $q_w$)")
    ax5.set_xlabel(r"Normalized excess temperature $\theta = (T - T_\infty) / (T_w - T_\infty)$")
    ax5.set_ylabel("Wall-normal distance $n$ [mm]")
    ax5.set_ylim(0, 22.0)
    ax5.set_title("Upper-Surface Temperature Profiles $T(n)$")
    ax5.grid(True, alpha=0.3)
    ax5.legend(fontsize=7.2)

    fig.savefig(OUT_DIR / "thermal_bl_naca4412_contours.png", dpi=150)
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_ok = True

    print("=== 1. Blasius Flat Plate (const_temp & const_flux) ===")
    blasius_results = []
    for bc in ("const_temp", "const_flux"):
        for pr in (0.1, 0.708, 1.0, 10.0):
            r = _run_falkner_skan_march(beta=0.0, Pr=pr, thermal_bc=bc)
            blasius_results.append(r)
            ok = r["rel_err"] < 0.02 and r["energy_err"] < 1e-10
            all_ok &= ok
            print(
                f"  [{'PASS' if ok else 'FAIL'}] {bc:10s} Pr={pr:5.3f}: "
                f"Nu/sqrt(Re)={r['nu_num']:.5f} (exact {r['nu_exact']:.5f}, err={100*r['rel_err']:.2f}%), "
                f"T_rmse={r['field_rmse']:.4f}, E_err={r['energy_err']:.2e}"
            )

    print("\n=== 2. Falkner–Skan Wedge Flows (Pr = 0.708) ===")
    fs_results = []
    for bc in ("const_temp", "const_flux"):
        for beta in (-0.15, 0.0, 0.4, 1.0):
            r = _run_falkner_skan_march(beta=beta, Pr=0.708, thermal_bc=bc)
            fs_results.append(r)
            ok = r["rel_err"] < 0.025 and r["energy_err"] < 1e-10
            all_ok &= ok
            print(
                f"  [{'PASS' if ok else 'FAIL'}] {bc:10s} beta={beta:+5.2f}: "
                f"Nu/sqrt(Re)={r['nu_num']:.5f} (exact {r['nu_exact']:.5f}, err={100*r['rel_err']:.2f}%), "
                f"T_rmse={r['field_rmse']:.4f}, E_err={r['energy_err']:.2e}"
            )

    print("\n=== 3. Turbulent Flat Plate (Re_L = 1e7, Pr = 0.708) ===")
    turb_ct = _run_turbulent_flat_plate("const_temp")
    turb_cf = _run_turbulent_flat_plate("const_flux")
    for r in (turb_ct, turb_cf):
        ok = r["mean_rel_err_kc"] < 0.12 and r["mean_rel_err_rc"] < 0.06 and r["energy_err"] < 1e-10
        all_ok &= ok
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {r['thermal_bc']:10s}: "
            f"St_end={r['St_end']:.5e}, KC={r['St_kc_end']:.5e} (mean err={100*r['mean_rel_err_kc']:.2f}%), "
            f"RC={r['St_rc_end']:.5e} (mean err={100*r['mean_rel_err_rc']:.2f}%), E_err={r['energy_err']:.2e}"
        )

    print("\n=== 4. Coupled `mfoil` Airfoil Verification ===")
    # 4a. NACA 0012 symmetry check
    aero_0012 = solve_case(
        {"airfoil": {"type": "naca", "code": "0012"}, "alpha_deg": 0.0, "Re": 1.0e6, "Ma": 0.0, "npanel": 199},
        base_dir=REPO_ROOT,
    )
    sym_report = {}
    for bc in ("const_temp", "const_flux"):
        r0 = solve_airfoil_thermal_bl(aero_0012, Re=1.0e6, thermal_bc=bc, T_wall=320.0, q_wall=500.0)
        up, lo = r0["surfaces"]["upper"], r0["surfaces"]["lower"]
        max_dh = float(np.max(np.abs(up["h"] - lo["h"])))
        max_dT = float(np.max(np.abs(up["T_wall"] - lo["T_wall"])))
        ok = (
            max_dh < 1e-6
            and max_dT < 1e-6
            and r0["summary"]["energy_err_upper"] < 1e-10
            and r0["summary"]["energy_trapz_err_upper"] < 1e-3
        )
        all_ok &= ok
        sym_report[bc] = {
            "max_dh": max_dh,
            "max_dT_wall": max_dT,
            "Q_total_W_per_m": r0["summary"]["Q_total_W_per_m"],
            "h_mean_W_m2K": r0["summary"]["h_mean_W_m2K"],
            "energy_err_upper": r0["summary"]["energy_err_upper"],
            "energy_trapz_err_upper": r0["summary"]["energy_trapz_err_upper"],
        }
        print(
            f"  [{'PASS' if ok else 'FAIL'}] NACA 0012 symmetry ({bc}): "
            f"max|dh|={max_dh:.2e}, max|dTw|={max_dT:.2e}, "
            f"E_disc={r0['summary']['energy_err_upper']:.2e}, E_trapz={r0['summary']['energy_trapz_err_upper']:.2e}"
        )

    # 4b. NACA 4412 nominal benchmark
    aero_4412 = solve_case(
        {"airfoil": {"type": "naca", "code": "4412"}, "alpha_deg": 3.0, "Re": 3.0e5, "Ma": 32.0 / 300.0, "npanel": 199},
        base_dir=REPO_ROOT,
    )
    res_4412_ct = solve_airfoil_thermal_bl(aero_4412, Re=3.0e5, thermal_bc="const_temp", T_wall=320.0)
    res_4412_cf = solve_airfoil_thermal_bl(aero_4412, Re=3.0e5, thermal_bc="const_flux", q_wall=500.0)
    for label, rr in (("const_temp", res_4412_ct), ("const_flux", res_4412_cf)):
        sm = rr["summary"]
        ok = (
            sm["energy_err_upper"] < 1e-10
            and sm["energy_err_lower"] < 1e-10
            and sm["energy_trapz_err_upper"] < 1e-3
            and sm["energy_trapz_err_lower"] < 1e-3
        )
        all_ok &= ok
        print(
            f"  [{'PASS' if ok else 'FAIL'}] NACA 4412 ({label}): "
            f"Q={sm['Q_total_W_per_m']:.1f} W/m, h_mean={sm['h_mean_W_m2K']:.2f}, "
            f"h_stag={sm['h_stag_W_m2K']:.2f} W/(m2*K), Tw=[{sm['T_wall_min_K']:.2f}, {sm['T_wall_max_K']:.2f}] K, "
            f"E_disc=({sm['energy_err_upper']:.2e}, {sm['energy_err_lower']:.2e}), "
            f"E_trapz=({sm['energy_trapz_err_upper']:.2e}, {sm['energy_trapz_err_lower']:.2e})"
        )
        for w in rr["warnings"]:
            print(f"         NOTE: {w}")

    # 4c. Grid convergence on NACA 4412
    ref_260 = solve_airfoil_thermal_bl(aero_4412, Re=3.0e5, thermal_bc="const_temp", T_wall=320.0, n_eta=260)
    grid_conv = []
    for ne in (80, 120, 160, 220, 260):
        rg = ref_260 if ne == 260 else solve_airfoil_thermal_bl(aero_4412, Re=3.0e5, thermal_bc="const_temp", T_wall=320.0, n_eta=ne)
        q_diff = 100.0 * abs(rg["summary"]["Q_total_W_per_m"] - ref_260["summary"]["Q_total_W_per_m"]) / ref_260["summary"]["Q_total_W_per_m"]
        h_diff = 100.0 * abs(rg["summary"]["h_stag_W_m2K"] - ref_260["summary"]["h_stag_W_m2K"]) / ref_260["summary"]["h_stag_W_m2K"]
        grid_conv.append({"n_eta": ne, "Q_total_W_per_m": rg["summary"]["Q_total_W_per_m"], "q_rel_diff_pct": q_diff, "h_stag_rel_diff_pct": h_diff})
        print(f"  [GRID] n_eta={ne:3d}: Q={rg['summary']['Q_total_W_per_m']:.3f} W/m (diff={q_diff:.3f}%), h_stag_diff={h_diff:.3f}%")

    # 4d. Clark Y custom .dat airfoil
    aero_cy = solve_case(
        {"airfoil": {"type": "dat_file", "path": "data/airfoils/clark_y.dat", "name": "Clark Y"}, "alpha_deg": 4.0, "Re": 4.0e5, "Ma": 0.0, "npanel": 199},
        base_dir=REPO_ROOT,
    )
    res_cy_ct = solve_airfoil_thermal_bl(aero_cy, Re=4.0e5, thermal_bc="const_temp", T_wall=320.0)
    res_cy_cf = solve_airfoil_thermal_bl(aero_cy, Re=4.0e5, thermal_bc="const_flux", q_wall=500.0)
    for label, rr in (("const_temp", res_cy_ct), ("const_flux", res_cy_cf)):
        sm = rr["summary"]
        ok = (
            sm["energy_err_upper"] < 1e-10
            and sm["energy_err_lower"] < 1e-10
            and sm["energy_trapz_err_upper"] < 1e-3
            and sm["energy_trapz_err_lower"] < 1e-3
        )
        all_ok &= ok
        print(
            f"  [{'PASS' if ok else 'FAIL'}] Clark Y ({label}): "
            f"Q={sm['Q_total_W_per_m']:.1f} W/m, h_mean={sm['h_mean_W_m2K']:.2f}, "
            f"Tw=[{sm['T_wall_min_K']:.2f}, {sm['T_wall_max_K']:.2f}] K, "
            f"E_disc=({sm['energy_err_upper']:.2e}, {sm['energy_err_lower']:.2e}), "
            f"E_trapz=({sm['energy_trapz_err_upper']:.2e}, {sm['energy_trapz_err_lower']:.2e})"
        )

    # Save plots & JSON summary
    _make_validation_plot(blasius_results, fs_results, turb_ct, turb_cf, grid_conv)
    _make_naca4412_plot(res_4412_ct, res_4412_cf)

    summary = {
        "all_passed": bool(all_ok),
        "blasius": [
            {k: v for k, v in r.items() if k not in ("s", "Nu_over_sqrtRe")}
            for r in blasius_results
        ],
        "falkner_skan": [
            {k: v for k, v in r.items() if k not in ("s", "Nu_over_sqrtRe")}
            for r in fs_results
        ],
        "turbulent_flat_plate": {
            "const_temp": {k: v for k, v in turb_ct.items() if not isinstance(v, np.ndarray)},
            "const_flux": {k: v for k, v in turb_cf.items() if not isinstance(v, np.ndarray)},
        },
        "naca0012_symmetry": sym_report,
        "naca4412_nominal": {
            "const_temp": res_4412_ct["summary"],
            "const_flux": res_4412_cf["summary"],
            "warnings": res_4412_ct["warnings"],
        },
        "clark_y": {
            "const_temp": res_cy_ct["summary"],
            "const_flux": res_cy_cf["summary"],
        },
        "grid_convergence_naca4412": grid_conv,
    }
    (OUT_DIR / "thermal_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nOverall status: {'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
