"""Reproducible XFOIL 6.99 runner and output parser (polar, CPWR, DUMP).

Handles headless execution on Linux via ``xvfb-run`` when available (avoiding
the Debian/Ubuntu XFOIL 6.99 SIGFPE bug when ``PLOP G`` disables screen plots).
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any
import numpy as np


def _xfoil_cmd() -> list[str]:
    xfoil_bin = shutil.which("xfoil")
    if xfoil_bin is None:
        raise FileNotFoundError("XFOIL binary ('xfoil') not found on PATH.")
    xvfb = shutil.which("xvfb-run")
    if xvfb is not None:
        return [xvfb, "-a", xfoil_bin]
    return [xfoil_bin]


def run_xfoil_nominal(
    naca_code: str,
    alpha_deg: float,
    Re: float,
    Ma: float,
    out_dir: str | Path,
    ncrit: float = 9.0,
    n_iter: int = 200,
) -> dict[str, Path]:
    """Run XFOIL 6.99 at a single operating point and save polar, CPWR, and DUMP."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    polar_file = out_path / f"naca{naca_code}_nominal_polar.txt"
    cp_file = out_path / f"naca{naca_code}_nominal_cp.txt"
    dump_file = out_path / f"naca{naca_code}_nominal_dump.txt"
    log_file = out_path / f"naca{naca_code}_nominal_xfoil.log"

    with tempfile.TemporaryDirectory() as tmp:
        script = "\n".join(
            [
                f"NACA {naca_code}",
                "PANE",
                "OPER",
                f"ITER {n_iter}",
                "VPAR",
                f"N {ncrit:.3f}",
                "",
                f"VISC {Re:.6g}",
                f"MACH {Ma:.6f}",
                "PACC",
                "polar.txt",
                "",
                f"ALFA {alpha_deg:.4f}",
                "CPWR cp.txt",
                "DUMP dump.txt",
                "PACC",
                "",
                "QUIT",
                "",
            ]
        )
        proc = subprocess.run(
            _xfoil_cmd(),
            input=script,
            text=True,
            cwd=tmp,
            capture_output=True,
            check=False,
        )
        log_file.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(
                f"XFOIL nominal run failed (rc={proc.returncode}). See {log_file}."
            )
        for src_name, dst in [
            ("polar.txt", polar_file),
            ("cp.txt", cp_file),
            ("dump.txt", dump_file),
        ]:
            src = Path(tmp) / src_name
            if not src.exists():
                raise RuntimeError(f"Expected XFOIL output '{src_name}' missing.")
            shutil.copy2(src, dst)

    return {
        "polar": polar_file,
        "cp": cp_file,
        "dump": dump_file,
        "log": log_file,
    }


def run_xfoil_sweep(
    naca_code: str,
    alpha_min: float,
    alpha_max: float,
    alpha_step: float,
    Re: float,
    Ma: float,
    out_dir: str | Path,
    ncrit: float = 9.0,
    n_iter: int = 250,
) -> Path:
    """Run XFOIL 6.99 alpha sweep via two branches from 0 deg for best convergence."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    polar_file = out_path / f"naca{naca_code}_sweep_polar.txt"
    log_file = out_path / f"naca{naca_code}_sweep_xfoil.log"

    # Build two sweeps starting at 0 deg: 0 -> alpha_max, then INIT and 0 -> alpha_min
    lines = [
        f"NACA {naca_code}",
        "PANE",
        "OPER",
        f"ITER {n_iter}",
        "VPAR",
        f"N {ncrit:.3f}",
        "",
        f"VISC {Re:.6g}",
        f"MACH {Ma:.6f}",
        "PACC",
        "polar.txt",
        "",
        f"ASEQ 0 {alpha_max:.4f} {alpha_step:.4f}",
        "INIT",
        f"ASEQ {-alpha_step:.4f} {alpha_min:.4f} {-alpha_step:.4f}",
        "PACC",
        "",
        "QUIT",
        "",
    ]

    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(
            _xfoil_cmd(),
            input="\n".join(lines),
            text=True,
            cwd=tmp,
            capture_output=True,
            check=False,
        )
        log_file.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"XFOIL sweep failed (rc={proc.returncode}). See {log_file}.")
        src = Path(tmp) / "polar.txt"
        if not src.exists():
            raise RuntimeError("XFOIL sweep did not produce polar.txt.")
        shutil.copy2(src, polar_file)

    return polar_file


def parse_xfoil_polar(path: str | Path) -> list[dict[str, float]]:
    """Parse an XFOIL 6.99 polar file into a list of dicts sorted by alpha."""
    rows: list[dict[str, float]] = []
    in_table = False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if re.match(r"^\s*-+\s+-+", line):
            in_table = True
            continue
        if not in_table:
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        try:
            vals = [float(p) for p in parts[:7]]
        except ValueError:
            continue
        rows.append(
            {
                "alpha": vals[0],
                "CL": vals[1],
                "CD": vals[2],
                "CDp_polar": vals[3],
                "Cm": vals[4],
                "x_tr_top": vals[5],
                "x_tr_bot": vals[6],
            }
        )
    # Deduplicate by alpha and sort ascending
    dedup = {round(r["alpha"], 4): r for r in rows}
    return [dedup[k] for k in sorted(dedup.keys())]


def parse_xfoil_log_drag_split(log_path: str | Path) -> dict[str, float] | None:
    """Extract final converged CD, CDf, CDp reported by XFOIL stdout."""
    text = Path(log_path).read_text(encoding="utf-8")
    matches = re.findall(
        r"CD\s*=\s*([-\d.]+)\s*=>\s*CDf\s*=\s*([-\d.]+)\s*CDp\s*=\s*([-\d.]+)",
        text,
    )
    if not matches:
        return None
    cd, cdf, cdp = matches[-1]
    return {"CD": float(cd), "CD_f": float(cdf), "CD_p": float(cdp)}


def parse_xfoil_cp(path: str | Path) -> dict[str, np.ndarray]:
    """Parse an XFOIL ``CPWR`` file (handles both 2-column and 3-column formats)."""
    xs: list[float] = []
    ys: list[float] = []
    cps: list[float] = []
    has_y = False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            continue
        if len(nums) == 3:
            has_y = True
            xs.append(nums[0])
            ys.append(nums[1])
            cps.append(nums[2])
        elif len(nums) == 2:
            xs.append(nums[0])
            cps.append(nums[1])

    out = {"x": np.asarray(xs, dtype=float), "Cp": np.asarray(cps, dtype=float)}
    if has_y:
        out["y"] = np.asarray(ys, dtype=float)
    return out


def parse_xfoil_dump(path: str | Path) -> dict[str, Any]:
    """Parse an XFOIL ``DUMP`` boundary-layer file and split upper/lower/wake.

    XFOIL DUMP columns: ``s, x, y, Ue/Vinf, Dstar, Theta, Cf, H, ...``
    Ordering starts at upper TE (s=0), goes along upper surface to LE (Ue > 0),
    crosses stagnation onto lower surface (Ue < 0) to lower TE, then wake (x > 1).
    """
    cols = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 8:
            continue
        try:
            cols.append([float(p) for p in parts[:8]])
        except ValueError:
            continue

    data = np.asarray(cols, dtype=float)
    s_all, x_all, y_all, ue_all, ds_all, th_all, cf_all, h_all = data.T

    # Separate airfoil nodes from wake nodes: wake begins after lower TE where x > 1.00001
    # Find the second occurrence of x ~ 1.0 (lower TE)
    te_candidates = np.where((x_all > 0.999) & (np.arange(len(x_all)) > 10))[0]
    n_foil = int(te_candidates[0]) + 1 if len(te_candidates) > 0 else len(x_all)

    s_f = s_all[:n_foil]
    x_f = x_all[:n_foil]
    y_f = y_all[:n_foil]
    ue_f = ue_all[:n_foil]
    ds_f = ds_all[:n_foil]
    th_f = th_all[:n_foil]
    cf_f = cf_all[:n_foil]
    h_f = h_all[:n_foil]

    # Upper surface: Ue >= 0 (ordered TE -> LE in DUMP; reverse to LE -> TE)
    # Lower surface: Ue < 0 (already ordered LE -> TE in DUMP)
    sign_change = np.where(ue_f < 0.0)[0]
    split_idx = int(sign_change[0]) if len(sign_change) > 0 else int(np.argmin(x_f))

    up_idx = np.arange(split_idx - 1, -1, -1)
    low_idx = np.arange(split_idx, n_foil)

    def _pack(idx: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "s": s_f[idx],
            "x": x_f[idx],
            "y": y_f[idx],
            "Ue": np.abs(ue_f[idx]),
            "delta_star": ds_f[idx],
            "theta": th_f[idx],
            "Cf": cf_f[idx],
            "H": h_f[idx],
        }

    return {
        "upper": _pack(up_idx),
        "lower": _pack(low_idx),
        "n_foil": n_foil,
        "n_wake": len(x_all) - n_foil,
    }
