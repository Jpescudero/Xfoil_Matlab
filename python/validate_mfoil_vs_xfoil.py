#!/usr/bin/env python3
"""Validate mfoil (Python) against XFOIL 6.99 on NACA 4412.

Executes:
1. Nominal point: NACA 4412, alpha = 3 deg, Re = 3e5, Ma = 32/300 (~0.10667)
   (matching the original Xfoil-Matlab reference case).
2. Alpha sweep: alpha = -4 deg to 14 deg (1 deg step) at Re = 3e5, Ma = 0.10667.

Reports quantitative discrepancy metrics for CL, CD, CD_f, CD_p, Cm, x_tr
(upper and lower), Cp(x), Ue(x), delta*(x), theta(x), Cf(x), and H(x), and
saves comparison figures and JSON summary in ``validation_results/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure local python/ directory is importable regardless of working directory
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from airfoil_io import solve_case, solve_polar
from xfoil_runner import (
    parse_xfoil_cp,
    parse_xfoil_dump,
    parse_xfoil_log_drag_split,
    parse_xfoil_polar,
    run_xfoil_nominal,
    run_xfoil_sweep,
)

# Nominal operating point matching Xfoil-Matlab/main.m
NACA_CODE = "4412"
NOMINAL_ALPHA = 3.0
REYNOLDS = 300_000.0
MACH = 32.0 / 300.0  # 0.106667 (displayed as 0.107 in XFOIL polar header)
NCRIT = 9.0
NPANEL = 199
SWEEP_ALPHAS = [float(a) for a in range(-4, 15, 1)]


def _split_cp_surfaces(cp_data: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Split XFOIL CPWR arrays into upper and lower surfaces ordered LE -> TE."""
    x = cp_data["x"]
    cp = cp_data["Cp"]
    le_idx = int(np.argmin(x))
    # XFOIL CPWR starts at upper TE (x=1), goes to LE, then to lower TE (x=1)
    up_x = x[: le_idx + 1][::-1]
    up_cp = cp[: le_idx + 1][::-1]
    low_x = x[le_idx:]
    low_cp = cp[le_idx:]
    return {"x": up_x, "Cp": up_cp}, {"x": low_x, "Cp": low_cp}


def _interp_surface_metrics(
    x_ref: np.ndarray,
    y_ref: np.ndarray,
    x_mod: np.ndarray,
    y_mod: np.ndarray,
    x_grid: np.ndarray,
) -> dict[str, float]:
    """Compare two 1D surface distributions on a common monotonic x/c grid."""
    # Ensure strictly increasing x for np.interp
    ref_order = np.argsort(x_ref)
    mod_order = np.argsort(x_mod)
    xr, yr = x_ref[ref_order], y_ref[ref_order]
    xm, ym = x_mod[mod_order], y_mod[mod_order]

    xr_u, idx_r = np.unique(xr, return_index=True)
    xm_u, idx_m = np.unique(xm, return_index=True)
    yr_u = yr[idx_r]
    ym_u = ym[idx_m]

    xmin = max(float(xr_u[0]), float(xm_u[0]), float(x_grid[0]))
    xmax = min(float(xr_u[-1]), float(xm_u[-1]), float(x_grid[-1]))
    xg = x_grid[(x_grid >= xmin) & (x_grid <= xmax)]

    vr = np.interp(xg, xr_u, yr_u)
    vm = np.interp(xg, xm_u, ym_u)
    diff = vm - vr
    abs_diff = np.abs(diff)
    rmse = float(np.sqrt(np.mean(diff**2)))
    mae = float(np.mean(abs_diff))
    max_abs = float(np.max(abs_diff))
    ref_rms = float(np.sqrt(np.mean(vr**2)))
    rel_l2_pct = float(100.0 * rmse / ref_rms) if ref_rms > 1e-12 else 0.0
    return {
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "max_abs": round(max_abs, 6),
        "rel_l2_pct": round(rel_l2_pct, 3),
    }


def _scalar_diff(mfoil_val: float, xfoil_val: float) -> dict[str, float]:
    diff = mfoil_val - xfoil_val
    rel_pct = (100.0 * abs(diff) / abs(xfoil_val)) if abs(xfoil_val) > 1e-12 else 0.0
    return {
        "mfoil": round(float(mfoil_val), 6),
        "xfoil": round(float(xfoil_val), 6),
        "abs_diff": round(float(abs(diff)), 6),
        "signed_diff": round(float(diff), 6),
        "rel_err_pct": round(float(rel_pct), 3),
    }


def plot_nominal_comparison(
    mfoil_nom: dict[str, Any],
    xfoil_cp_up: dict[str, np.ndarray],
    xfoil_cp_low: dict[str, np.ndarray],
    xfoil_dump: dict[str, Any],
    out_png: Path,
) -> None:
    """Plot 6-panel nominal Cp and boundary-layer comparison (mfoil vs XFOIL 6.99)."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.8), dpi=160)
    fig.suptitle(
        f"NACA {NACA_CODE} — Nominal Validation: mfoil vs XFOIL 6.99  "
        f"($\\alpha = {NOMINAL_ALPHA:.0f}^\\circ$, $Re = 3\\times 10^5$, $M = {MACH:.3f}$)",
        fontsize=13,
        fontweight="bold",
    )

    m_up = mfoil_nom["surfaces"]["upper"]
    m_low = mfoil_nom["surfaces"]["lower"]
    x_up = xfoil_dump["upper"]
    x_low = xfoil_dump["lower"]

    c_up = "#1f77b4"
    c_low = "#d62728"

    # 1. -Cp(x) (aerodynamic convention: inverted vertical axis)
    ax = axes[0, 0]
    ax.plot(m_up["x"], m_up["Cp"], "-", color=c_up, lw=2.0, label="mfoil upper")
    ax.plot(m_low["x"], m_low["Cp"], "-", color=c_low, lw=2.0, label="mfoil lower")
    ax.plot(xfoil_cp_up["x"], xfoil_cp_up["Cp"], "--", color="#0b3c5d", lw=1.4, label="XFOIL upper")
    ax.plot(xfoil_cp_low["x"], xfoil_cp_low["Cp"], "--", color="#7f1010", lw=1.4, label="XFOIL lower")
    ax.invert_yaxis()
    ax.set_xlabel("x/c")
    ax.set_ylabel("$C_p$  (inverted)")
    ax.set_title("Pressure Coefficient $C_p(x)$")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # 2. Edge velocity Ue/Vinf
    ax = axes[0, 1]
    ax.plot(m_up["x"], m_up["Ue"], "-", color=c_up, lw=2.0, label="mfoil upper")
    ax.plot(m_low["x"], m_low["Ue"], "-", color=c_low, lw=2.0, label="mfoil lower")
    ax.plot(x_up["x"], x_up["Ue"], "--", color="#0b3c5d", lw=1.4, label="XFOIL upper")
    ax.plot(x_low["x"], x_low["Ue"], "--", color="#7f1010", lw=1.4, label="XFOIL lower")
    ax.set_xlabel("x/c")
    ax.set_ylabel("$U_e / V_\\infty$")
    ax.set_title("Boundary-Layer Edge Velocity")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    # 3. Displacement thickness delta*
    ax = axes[0, 2]
    ax.plot(m_up["x"], np.asarray(m_up["delta_star"]) * 1e3, "-", color=c_up, lw=2.0, label="mfoil upper")
    ax.plot(m_low["x"], np.asarray(m_low["delta_star"]) * 1e3, "-", color=c_low, lw=2.0, label="mfoil lower")
    ax.plot(x_up["x"], x_up["delta_star"] * 1e3, "--", color="#0b3c5d", lw=1.4, label="XFOIL upper")
    ax.plot(x_low["x"], x_low["delta_star"] * 1e3, "--", color="#7f1010", lw=1.4, label="XFOIL lower")
    ax.set_xlabel("x/c")
    ax.set_ylabel("$\\delta^* / c \\times 10^3$")
    ax.set_title("Displacement Thickness $\\delta^*(x)$")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    # 4. Momentum thickness theta
    ax = axes[1, 0]
    ax.plot(m_up["x"], np.asarray(m_up["theta"]) * 1e3, "-", color=c_up, lw=2.0, label="mfoil upper")
    ax.plot(m_low["x"], np.asarray(m_low["theta"]) * 1e3, "-", color=c_low, lw=2.0, label="mfoil lower")
    ax.plot(x_up["x"], x_up["theta"] * 1e3, "--", color="#0b3c5d", lw=1.4, label="XFOIL upper")
    ax.plot(x_low["x"], x_low["theta"] * 1e3, "--", color="#7f1010", lw=1.4, label="XFOIL lower")
    ax.set_xlabel("x/c")
    ax.set_ylabel("$\\theta / c \\times 10^3$")
    ax.set_title("Momentum Thickness $\\theta(x)$")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    # 5. Skin friction Cf
    ax = axes[1, 1]
    ax.plot(m_up["x"], np.asarray(m_up["Cf"]) * 1e3, "-", color=c_up, lw=2.0, label="mfoil upper")
    ax.plot(m_low["x"], np.asarray(m_low["Cf"]) * 1e3, "-", color=c_low, lw=2.0, label="mfoil lower")
    ax.plot(x_up["x"], x_up["Cf"] * 1e3, "--", color="#0b3c5d", lw=1.4, label="XFOIL upper")
    ax.plot(x_low["x"], x_low["Cf"] * 1e3, "--", color="#7f1010", lw=1.4, label="XFOIL lower")
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.5)
    ax.axvline(mfoil_nom["scalars"]["x_tr_top"], color=c_up, ls=":", lw=1.1, alpha=0.8)
    ax.set_xlabel("x/c")
    ax.set_ylabel("$C_f \\times 10^3$")
    ax.set_title("Skin Friction Coefficient $C_f(x)$")
    ax.set_ylim(-1.0, 20.0)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    # 6. Shape factor H = delta* / theta
    ax = axes[1, 2]
    ax.plot(m_up["x"], m_up["H"], "-", color=c_up, lw=2.0, label="mfoil upper")
    ax.plot(m_low["x"], m_low["H"], "-", color=c_low, lw=2.0, label="mfoil lower")
    ax.plot(x_up["x"], x_up["H"], "--", color="#0b3c5d", lw=1.4, label="XFOIL upper")
    ax.plot(x_low["x"], x_low["H"], "--", color="#7f1010", lw=1.4, label="XFOIL lower")
    ax.axhline(2.591, color="gray", ls="-.", lw=1.0, label="Blasius $H = 2.591$")
    ax.set_xlabel("x/c")
    ax.set_ylabel("$H = \\delta^* / \\theta$")
    ax.set_title("Shape Factor $H(x)$")
    ax.set_ylim(1.0, 5.0)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png)
    plt.close(fig)


def plot_polar_comparison(
    mfoil_sweep: list[dict[str, Any]],
    xfoil_sweep: list[dict[str, float]],
    out_png: Path,
) -> None:
    """Plot 4-panel alpha sweep comparison (CL, CL-CD, Cm, transition x_tr)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), dpi=160)
    fig.suptitle(
        f"NACA {NACA_CODE} — Alpha Sweep Validation ($\\alpha \\in [-4^\\circ, 14^\\circ]$, "
        f"$Re = 3\\times 10^5$, $M = {MACH:.3f}$)",
        fontsize=13,
        fontweight="bold",
    )

    m_conv = [r for r in mfoil_sweep if r["converged"]]
    ma = [r["alpha_deg"] for r in m_conv]
    mcl = [r["scalars"]["CL"] for r in m_conv]
    mcd = [r["scalars"]["CD"] for r in m_conv]
    mcm = [r["scalars"]["Cm"] for r in m_conv]
    mxt = [r["scalars"]["x_tr_top"] for r in m_conv]
    mxb = [r["scalars"]["x_tr_bot"] for r in m_conv]

    xa = [r["alpha"] for r in xfoil_sweep]
    xcl = [r["CL"] for r in xfoil_sweep]
    xcd = [r["CD"] for r in xfoil_sweep]
    xcm = [r["Cm"] for r in xfoil_sweep]
    xxt = [r["x_tr_top"] for r in xfoil_sweep]
    xxb = [r["x_tr_bot"] for r in xfoil_sweep]

    # 1. CL(alpha)
    ax = axes[0, 0]
    ax.plot(ma, mcl, "-o", ms=4.5, lw=1.8, color="#1f77b4", label="mfoil")
    ax.plot(xa, xcl, "--s", ms=4.5, lw=1.4, color="#d62728", mfc="none", label="XFOIL 6.99")
    ax.set_xlabel("$\\alpha$ [deg]")
    ax.set_ylabel("$C_L$")
    ax.set_title("Lift Curve $C_L(\\alpha)$")
    ax.grid(True, alpha=0.25)
    ax.legend()

    # 2. Drag polar CL vs CD
    ax = axes[0, 1]
    ax.plot(np.asarray(mcd) * 1e4, mcl, "-o", ms=4.5, lw=1.8, color="#1f77b4", label="mfoil")
    ax.plot(np.asarray(xcd) * 1e4, xcl, "--s", ms=4.5, lw=1.4, color="#d62728", mfc="none", label="XFOIL 6.99")
    ax.set_xlabel("$C_D$ [drag counts, $\\times 10^4$]")
    ax.set_ylabel("$C_L$")
    ax.set_title("Drag Polar $C_L - C_D$")
    ax.grid(True, alpha=0.25)
    ax.legend()

    # 3. Cm(alpha)
    ax = axes[1, 0]
    ax.plot(ma, mcm, "-o", ms=4.5, lw=1.8, color="#1f77b4", label="mfoil")
    ax.plot(xa, xcm, "--s", ms=4.5, lw=1.4, color="#d62728", mfc="none", label="XFOIL 6.99")
    ax.set_xlabel("$\\alpha$ [deg]")
    ax.set_ylabel("$C_{m, c/4}$")
    ax.set_title("Pitching Moment Coefficient $C_m(\\alpha)$")
    ax.grid(True, alpha=0.25)
    ax.legend()

    # 4. Transition location x_tr(alpha)
    ax = axes[1, 1]
    ax.plot(ma, mxt, "-o", ms=4.5, lw=1.8, color="#1f77b4", label="mfoil upper $x_{tr}$")
    ax.plot(xa, xxt, "--s", ms=4.5, lw=1.4, color="#0b3c5d", mfc="none", label="XFOIL upper $x_{tr}$")
    ax.plot(ma, mxb, "-^", ms=4.5, lw=1.8, color="#d62728", label="mfoil lower $x_{tr}$")
    ax.plot(xa, xxb, "--v", ms=4.5, lw=1.4, color="#7f1010", mfc="none", label="XFOIL lower $x_{tr}$")
    ax.set_xlabel("$\\alpha$ [deg]")
    ax.set_ylabel("$x_{tr} / c$")
    ax.set_title("Free Transition Location $x_{tr}(\\alpha)$")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate mfoil against XFOIL 6.99.")
    parser.add_argument(
        "--use-cached",
        action="store_true",
        help="Use existing files in data/xfoil_reference/ instead of invoking xfoil.",
    )
    args = parser.parse_args()

    ref_dir = REPO_ROOT / "data" / "xfoil_reference"
    out_dir = REPO_ROOT / "validation_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    nom_polar_path = ref_dir / f"naca{NACA_CODE}_nominal_polar.txt"
    nom_cp_path = ref_dir / f"naca{NACA_CODE}_nominal_cp.txt"
    nom_dump_path = ref_dir / f"naca{NACA_CODE}_nominal_dump.txt"
    nom_log_path = ref_dir / f"naca{NACA_CODE}_nominal_xfoil.log"
    sweep_polar_path = ref_dir / f"naca{NACA_CODE}_sweep_polar.txt"

    if not args.use_cached:
        print("Running XFOIL 6.99 nominal case...")
        run_xfoil_nominal(
            naca_code=NACA_CODE,
            alpha_deg=NOMINAL_ALPHA,
            Re=REYNOLDS,
            Ma=MACH,
            out_dir=ref_dir,
            ncrit=NCRIT,
        )
        print("Running XFOIL 6.99 alpha sweep [-4, 14] deg...")
        run_xfoil_sweep(
            naca_code=NACA_CODE,
            alpha_min=SWEEP_ALPHAS[0],
            alpha_max=SWEEP_ALPHAS[-1],
            alpha_step=1.0,
            Re=REYNOLDS,
            Ma=MACH,
            out_dir=ref_dir,
            ncrit=NCRIT,
        )

    # Parse XFOIL 6.99 reference outputs
    xfoil_nom_rows = parse_xfoil_polar(nom_polar_path)
    if not xfoil_nom_rows:
        raise RuntimeError(f"No rows parsed from {nom_polar_path}")
    xfoil_nom = xfoil_nom_rows[0]
    drag_split = parse_xfoil_log_drag_split(nom_log_path) if nom_log_path.exists() else None
    if drag_split is not None:
        xfoil_nom["CD_f"] = drag_split["CD_f"]
        xfoil_nom["CD_p"] = drag_split["CD_p"]
    else:
        xfoil_nom["CD_p"] = xfoil_nom["CDp_polar"]
        xfoil_nom["CD_f"] = xfoil_nom["CD"] - xfoil_nom["CD_p"]

    xfoil_cp_raw = parse_xfoil_cp(nom_cp_path)
    xfoil_cp_up, xfoil_cp_low = _split_cp_surfaces(xfoil_cp_raw)
    xfoil_dump = parse_xfoil_dump(nom_dump_path)
    xfoil_sweep = parse_xfoil_polar(sweep_polar_path)

    # Run mfoil nominal case
    print("Running mfoil nominal case...")
    mfoil_nom = solve_case(
        {
            "airfoil": {"type": "naca", "code": NACA_CODE},
            "alpha_deg": NOMINAL_ALPHA,
            "Re": REYNOLDS,
            "Ma": MACH,
            "ncrit": NCRIT,
            "npanel": NPANEL,
        }
    )
    if not mfoil_nom["converged"]:
        raise RuntimeError("mfoil did not converge on the nominal NACA 4412 case!")

    # Run mfoil alpha sweep
    print("Running mfoil alpha sweep [-4, 14] deg...", flush=True)
    mfoil_sweep = solve_polar(
        airfoil_spec={"type": "naca", "code": NACA_CODE},
        alphas_deg=SWEEP_ALPHAS,
        Re=REYNOLDS,
        Ma=MACH,
        npanel=NPANEL,
        ncrit=NCRIT,
        verbose=True,
    )

    # --- Compute nominal scalar metrics ---
    ms = mfoil_nom["scalars"]
    nominal_scalars = {
        "CL": _scalar_diff(ms["CL"], xfoil_nom["CL"]),
        "CD": _scalar_diff(ms["CD"], xfoil_nom["CD"]),
        "CD_f": _scalar_diff(ms["CD_f"], xfoil_nom["CD_f"]),
        "CD_p": _scalar_diff(ms["CD_p"], xfoil_nom["CD_p"]),
        "Cm": _scalar_diff(ms["Cm"], xfoil_nom["Cm"]),
        "x_tr_top": _scalar_diff(ms["x_tr_top"], xfoil_nom["x_tr_top"]),
        "x_tr_bot": _scalar_diff(ms["x_tr_bot"], xfoil_nom["x_tr_bot"]),
    }

    # --- Compute nominal surface distribution metrics on x/c in [0.02, 0.98] ---
    x_grid = np.linspace(0.02, 0.98, 200)
    m_up = mfoil_nom["surfaces"]["upper"]
    m_low = mfoil_nom["surfaces"]["lower"]

    dist_metrics: dict[str, dict[str, dict[str, float]]] = {"upper": {}, "lower": {}}
    dist_metrics["upper"]["Cp"] = _interp_surface_metrics(
        xfoil_cp_up["x"],
        xfoil_cp_up["Cp"],
        np.asarray(m_up["x"]),
        np.asarray(m_up["Cp"]),
        x_grid,
    )
    dist_metrics["lower"]["Cp"] = _interp_surface_metrics(
        xfoil_cp_low["x"],
        xfoil_cp_low["Cp"],
        np.asarray(m_low["x"]),
        np.asarray(m_low["Cp"]),
        x_grid,
    )

    for surf_name, m_surf, x_surf in [
        ("upper", m_up, xfoil_dump["upper"]),
        ("lower", m_low, xfoil_dump["lower"]),
    ]:
        for var in ("Ue", "delta_star", "theta", "Cf", "H"):
            dist_metrics[surf_name][var] = _interp_surface_metrics(
                x_surf["x"],
                x_surf[var],
                np.asarray(m_surf["x"]),
                np.asarray(m_surf[var]),
                x_grid,
            )

    # --- Compute alpha-sweep discrepancy metrics ---
    xfoil_by_a = {round(r["alpha"], 3): r for r in xfoil_sweep}
    sweep_table: list[dict[str, Any]] = []
    for mr in mfoil_sweep:
        a = round(mr["alpha_deg"], 3)
        xr = xfoil_by_a.get(a)
        row: dict[str, Any] = {
            "alpha_deg": a,
            "mfoil_converged": mr["converged"],
            "xfoil_present": xr is not None,
            "mfoil_CL": mr["scalars"]["CL"],
            "mfoil_CD": mr["scalars"]["CD"],
            "mfoil_Cm": mr["scalars"]["Cm"],
            "mfoil_x_tr_top": mr["scalars"]["x_tr_top"],
            "mfoil_x_tr_bot": mr["scalars"]["x_tr_bot"],
        }
        if xr is not None:
            row.update(
                {
                    "xfoil_CL": xr["CL"],
                    "xfoil_CD": xr["CD"],
                    "xfoil_Cm": xr["Cm"],
                    "xfoil_x_tr_top": xr["x_tr_top"],
                    "xfoil_x_tr_bot": xr["x_tr_bot"],
                    "dCL": round(mr["scalars"]["CL"] - xr["CL"], 5),
                    "dCD": round(mr["scalars"]["CD"] - xr["CD"], 6),
                    "dCm": round(mr["scalars"]["Cm"] - xr["Cm"], 5),
                    "dx_tr_top": round(mr["scalars"]["x_tr_top"] - xr["x_tr_top"], 5),
                    "dx_tr_bot": round(mr["scalars"]["x_tr_bot"] - xr["x_tr_bot"], 5),
                }
            )
        sweep_table.append(row)

    def _agg_sweep(rows: list[dict[str, Any]]) -> dict[str, Any]:
        valid = [r for r in rows if r["mfoil_converged"] and r["xfoil_present"]]
        out: dict[str, Any] = {"n_compared": len(valid)}
        for key, dkey, xkey in [
            ("CL", "dCL", "xfoil_CL"),
            ("CD", "dCD", "xfoil_CD"),
            ("Cm", "dCm", "xfoil_Cm"),
            ("x_tr_top", "dx_tr_top", "xfoil_x_tr_top"),
            ("x_tr_bot", "dx_tr_bot", "xfoil_x_tr_bot"),
        ]:
            diffs = np.asarray([r[dkey] for r in valid], dtype=float)
            refs = np.asarray([r[xkey] for r in valid], dtype=float)
            mae = float(np.mean(np.abs(diffs)))
            rmse = float(np.sqrt(np.mean(diffs**2)))
            max_abs = float(np.max(np.abs(diffs)))
            rel_pct = float(100.0 * rmse / np.sqrt(np.mean(refs**2))) if np.any(refs) else 0.0
            out[key] = {
                "mae": round(mae, 6),
                "rmse": round(rmse, 6),
                "max_abs": round(max_abs, 6),
                "rel_l2_pct": round(rel_pct, 3),
            }
        return out

    sweep_agg_all = _agg_sweep(sweep_table)
    sweep_agg_attached = _agg_sweep([r for r in sweep_table if -4.0 <= r["alpha_deg"] <= 10.0])

    # Check against archived Windows Xfoil-Matlab/polar.txt if present
    legacy_polar = REPO_ROOT / "Xfoil-Matlab" / "polar.txt"
    legacy_check = None
    if legacy_polar.exists():
        leg_rows = parse_xfoil_polar(legacy_polar)
        if leg_rows:
            leg = leg_rows[0]
            legacy_check = {
                "source": "Xfoil-Matlab/polar.txt",
                "CL": leg["CL"],
                "CD": leg["CD"],
                "CDp": leg["CDp_polar"],
                "Cm": leg["Cm"],
                "x_tr_top": leg["x_tr_top"],
                "x_tr_bot": leg["x_tr_bot"],
            }

    summary = {
        "case": {
            "airfoil": f"NACA {NACA_CODE}",
            "nominal_alpha_deg": NOMINAL_ALPHA,
            "Re": REYNOLDS,
            "Ma": round(MACH, 6),
            "ncrit": NCRIT,
            "mfoil_npanel": NPANEL,
            "sweep_alphas_deg": SWEEP_ALPHAS,
        },
        "legacy_windows_xfoil_reference": legacy_check,
        "nominal_scalars": nominal_scalars,
        "nominal_distributions_x_0p02_to_0p98": dist_metrics,
        "sweep_aggregate_all": sweep_agg_all,
        "sweep_aggregate_attached_m4_to_10": sweep_agg_attached,
        "sweep_table": sweep_table,
    }

    summary_path = out_dir / "validation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Generate comparison figures
    nom_png = out_dir / "nominal_cp_and_bl_comparison.png"
    polar_png = out_dir / "polar_sweep_comparison.png"
    plot_nominal_comparison(mfoil_nom, xfoil_cp_up, xfoil_cp_low, xfoil_dump, nom_png)
    plot_polar_comparison(mfoil_sweep, xfoil_sweep, polar_png)

    # Pretty console report
    print("\n" + "=" * 78)
    print(f"VALIDATION SUMMARY: mfoil vs XFOIL 6.99 — NACA {NACA_CODE} (Re=3e5, M={MACH:.3f})")
    print("=" * 78)
    print(f"\n[1] Nominal Point (alpha = {NOMINAL_ALPHA:.1f} deg)")
    print(f"{'Metric':<10} {'mfoil':>12} {'XFOIL 6.99':>12} {'Signed Diff':>13} {'Rel Err %':>11}")
    print("-" * 62)
    for k, v in nominal_scalars.items():
        print(
            f"{k:<10} {v['mfoil']:>12.6f} {v['xfoil']:>12.6f} "
            f"{v['signed_diff']:>+13.6f} {v['rel_err_pct']:>10.3f}%"
        )

    print("\n[2] Nominal Surface Distributions (x/c in [0.02, 0.98])")
    print(f"{'Surface':<8} {'Var':<11} {'RMSE':>11} {'MAE':>11} {'Max |err|':>11} {'Rel L2 %':>10}")
    print("-" * 66)
    for surf in ("upper", "lower"):
        for var, m in dist_metrics[surf].items():
            print(
                f"{surf:<8} {var:<11} {m['rmse']:>11.6f} {m['mae']:>11.6f} "
                f"{m['max_abs']:>11.6f} {m['rel_l2_pct']:>9.3f}%"
            )

    print("\n[3] Alpha Sweep [-4, 14] deg")
    print(
        f"{'alpha':>6} {'conv':>5} {'CL_mf':>8} {'CL_xf':>8} {'dCL':>8} "
        f"{'CD_mf':>9} {'CD_xf':>9} {'dCD':>9} {'Cm_mf':>8} {'Cm_xf':>8} "
        f"{'xtrT_m':>7} {'xtrT_x':>7}"
    )
    print("-" * 104)
    for r in sweep_table:
        if r["xfoil_present"]:
            print(
                f"{r['alpha_deg']:>6.1f} {str(r['mfoil_converged']):>5} "
                f"{r['mfoil_CL']:>8.4f} {r['xfoil_CL']:>8.4f} {r['dCL']:>+8.4f} "
                f"{r['mfoil_CD']:>9.5f} {r['xfoil_CD']:>9.5f} {r['dCD']:>+9.5f} "
                f"{r['mfoil_Cm']:>8.4f} {r['xfoil_Cm']:>8.4f} "
                f"{r['mfoil_x_tr_top']:>7.4f} {r['xfoil_x_tr_top']:>7.4f}"
            )
        else:
            print(f"{r['alpha_deg']:>6.1f} {str(r['mfoil_converged']):>5} {r['mfoil_CL']:>8.4f}      N/A")

    print("\n[4] Aggregate Sweep Metrics")
    for label, agg in [
        ("Full sweep [-4, 14] deg", sweep_agg_all),
        ("Attached regime [-4, 10] deg", sweep_agg_attached),
    ]:
        print(f"  {label} (n={agg['n_compared']}):")
        for k in ("CL", "CD", "Cm", "x_tr_top", "x_tr_bot"):
            m = agg[k]
            print(
                f"    {k:<9}: MAE={m['mae']:.6f}, RMSE={m['rmse']:.6f}, "
                f"Max={m['max_abs']:.6f}, RelL2={m['rel_l2_pct']:.3f}%"
            )

    print(f"\nSaved summary: {summary_path}")
    print(f"Saved figures: {nom_png}, {polar_png}")


if __name__ == "__main__":
    main()
