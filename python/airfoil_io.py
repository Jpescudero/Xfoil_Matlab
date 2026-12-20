"""Airfoil geometry I/O and web-contract solver wrapper around mfoil.

Supports:
- NACA 4-digit and 5-digit designations (via mfoil's panel generator)
- Airfoil coordinate `.dat` files in both Selig and Lednicer formats
- Inline coordinate arrays conforming to the Jpescudero.github.io web contract
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import re
import numpy as np

from mfoil import mfoil


def parse_airfoil_dat_text(text: str, default_name: str = "custom") -> tuple[str, np.ndarray]:
    """Parse airfoil coordinates from Selig or Lednicer `.dat` text.

    Returns
    -------
    name : str
        Airfoil name parsed from the header line (or ``default_name``).
    coords : np.ndarray
        Array of shape ``(2, N)`` ordered continuously from trailing edge
        around the airfoil back to trailing edge (Selig ordering: upper TE ->
        LE -> lower TE), ready to pass to ``mfoil(coords=coords)``.
    """
    raw_lines = [line.strip() for line in text.splitlines()]

    def _parse_pair(line: str) -> tuple[float, float] | None:
        parts = line.split()
        if len(parts) < 2:
            return None
        try:
            return float(parts[0]), float(parts[1])
        except ValueError:
            return None

    # Identify header line (first non-empty line if it is not a numeric pair)
    idx = 0
    while idx < len(raw_lines) and not raw_lines[idx]:
        idx += 1

    name = default_name
    if idx < len(raw_lines) and _parse_pair(raw_lines[idx]) is None:
        name = raw_lines[idx]
        idx += 1

    # Collect contiguous numeric blocks separated by blank lines
    blocks: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for line in raw_lines[idx:]:
        if not line:
            if current:
                blocks.append(current)
                current = []
            continue
        pair = _parse_pair(line)
        if pair is None:
            continue
        current.append(pair)
    if current:
        blocks.append(current)

    if not blocks:
        raise ValueError("No numeric airfoil coordinates found in .dat input.")

    # Detect Lednicer format:
    # Either first block is a single (N_upper, N_lower) count line (> 2.0 each),
    # or there are two blocks both starting near LE (x ~ 0) and ending near TE (x ~ 1).
    if len(blocks) >= 2:
        first_block = blocks[0]
        if (
            len(first_block) == 1
            and first_block[0][0] >= 5.0
            and first_block[0][1] >= 5.0
            and abs(first_block[0][0] - round(first_block[0][0])) < 1e-6
            and abs(first_block[0][1] - round(first_block[0][1])) < 1e-6
        ):
            blocks = blocks[1:]
        elif (
            len(first_block) > 1
            and first_block[0][0] >= 5.0
            and first_block[0][1] >= 5.0
            and abs(first_block[0][0] - round(first_block[0][0])) < 1e-6
            and abs(first_block[0][1] - round(first_block[0][1])) < 1e-6
        ):
            blocks[0] = first_block[1:]

    if len(blocks) == 2:
        upper = np.asarray(blocks[0], dtype=float)
        lower = np.asarray(blocks[1], dtype=float)
        # Lednicer: both upper and lower run from LE (x ~ 0) to TE (x ~ 1).
        if upper[0, 0] < 0.2 and upper[-1, 0] > 0.8 and lower[0, 0] < 0.2 and lower[-1, 0] > 0.8:
            upper_rev = upper[::-1]
            # Avoid duplicate LE point if identical
            if np.hypot(*(upper_rev[-1] - lower[0])) < 1e-9:
                combined = np.vstack([upper_rev, lower[1:]])
            else:
                combined = np.vstack([upper_rev, lower])
            return name, combined.T

    # Default Selig format: single continuous loop TE -> upper -> LE -> lower -> TE
    flat = [pt for block in blocks for pt in block]
    arr = np.asarray(flat, dtype=float)
    if arr.shape[0] < 10:
        raise ValueError(f"Too few airfoil coordinates ({arr.shape[0]}).")
    return name, arr.T


def load_airfoil_dat(path: str | Path) -> tuple[str, np.ndarray]:
    """Load an airfoil `.dat` file (Selig or Lednicer format)."""
    p = Path(path)
    return parse_airfoil_dat_text(p.read_text(encoding="utf-8"), default_name=p.stem)


def build_mfoil_from_spec(
    airfoil_spec: dict[str, Any],
    npanel: int = 199,
    base_dir: str | Path | None = None,
) -> mfoil:
    """Instantiate an ``mfoil`` solver object from a web-contract geometry spec."""
    gtype = airfoil_spec["type"].lower()
    if gtype == "naca":
        code = str(airfoil_spec["code"]).strip()
        if not re.fullmatch(r"\d{4,5}", code):
            raise ValueError(f"Unsupported NACA code '{code}'; expected 4 or 5 digits.")
        M = mfoil(naca=code, npanel=npanel)
    elif gtype == "dat_file":
        fpath = Path(airfoil_spec["path"])
        if not fpath.is_absolute() and base_dir is not None:
            fpath = Path(base_dir) / fpath
        name, coords = load_airfoil_dat(fpath)
        M = mfoil(coords=coords, npanel=npanel)
        M.geom.name = airfoil_spec.get("name", name)
    elif gtype == "dat_text":
        name, coords = parse_airfoil_dat_text(
            airfoil_spec["text"], default_name=airfoil_spec.get("name", "custom")
        )
        M = mfoil(coords=coords, npanel=npanel)
        M.geom.name = airfoil_spec.get("name", name)
    elif gtype == "coordinates":
        xs = np.asarray(airfoil_spec["x"], dtype=float)
        ys = np.asarray(airfoil_spec["y"], dtype=float)
        if xs.shape != ys.shape or xs.ndim != 1 or xs.size < 10:
            raise ValueError("Inline coordinates must be 1D arrays x, y of equal length >= 10.")
        coords = np.vstack([xs, ys])
        M = mfoil(coords=coords, npanel=npanel)
        M.geom.name = airfoil_spec.get("name", "custom")
    else:
        raise ValueError(f"Unsupported airfoil spec type: {gtype!r}")

    M.param.doplot = False
    M.param.verb = 0
    return M


def _extract_transition_x(M: mfoil, surface_idx: int) -> float:
    """Return transition x/c on surface ``surface_idx`` (0=lower, 1=upper).

    Returns 1.0 if the boundary layer remains laminar to the trailing edge.
    """
    Is = M.vsol.Is[surface_idx]
    turb = np.asarray(M.vsol.turb[Is], dtype=bool)
    if not np.any(turb):
        return 1.0
    if np.all(turb):
        return float(M.foil.x[0, Is[0]])
    x_tr = float(M.vsol.Xt[surface_idx, 1])
    # Guard against numerical noise slightly outside [0, 1]
    return float(np.clip(x_tr, 0.0, 1.0))


def _extract_surface_dict(M: mfoil, surface_idx: int, decimals: int = 6) -> dict[str, list[Any]]:
    """Extract boundary-layer and pressure distributions along one airfoil surface.

    ``surface_idx = 1`` is the upper (suction) surface, ``0`` is the lower
    (pressure) surface. Both run from the stagnation point to the trailing edge.
    """
    Is = M.vsol.Is[surface_idx]
    x = M.foil.x[0, Is]
    y = M.foil.x[1, Is]
    s = M.isol.xi[Is]
    cp = M.post.cp[Is]
    cp_inv = M.post.cpi[Is]
    ue = M.post.ue[Is]
    ds = M.post.ds[Is]
    th = M.post.th[Is]
    cf = M.post.cf[Is]
    hk = M.post.Hk[Is]
    h_total = np.where(th > 1e-12, ds / th, hk)
    re_theta = M.post.Ret[Is]
    turb = np.asarray(M.vsol.turb[Is], dtype=bool)

    def _r(arr: np.ndarray) -> list[float]:
        return [round(float(v), decimals) for v in arr]

    return {
        "s": _r(s),
        "x": _r(x),
        "y": _r(y),
        "Cp": _r(cp),
        "Cp_inviscid": _r(cp_inv),
        "Ue": _r(ue),
        "delta_star": _r(ds),
        "theta": _r(th),
        "Cf": _r(cf),
        "H": _r(h_total),
        "Hk": _r(hk),
        "Re_theta": [round(float(v), 3) for v in re_theta],
        "regime": ["turbulent" if flag else "laminar" for flag in turb],
    }


def extract_mfoil_result(M: mfoil, decimals: int = 6) -> dict[str, Any]:
    """Extract a web-contract result dictionary from a solved ``mfoil`` instance."""
    viscous = bool(M.oper.viscous)
    if viscous:
        x_tr_bot = _extract_transition_x(M, 0)
        x_tr_top = _extract_transition_x(M, 1)
        upper = _extract_surface_dict(M, 1, decimals=decimals)
        lower = _extract_surface_dict(M, 0, decimals=decimals)
        res_norm = float(np.linalg.norm(M.glob.R)) if len(M.glob.R) else 0.0
        converged = bool(M.glob.conv)
    else:
        x_tr_bot = None
        x_tr_top = None
        # Split inviscid foil nodes at minimum x (leading edge)
        le_idx = int(np.argmin(M.foil.x[0, :]))
        low_idx = np.arange(le_idx, -1, -1)
        up_idx = np.arange(le_idx, M.foil.N)

        def _inv_surf(idx: np.ndarray) -> dict[str, list[Any]]:
            return {
                "x": [round(float(v), decimals) for v in M.foil.x[0, idx]],
                "y": [round(float(v), decimals) for v in M.foil.x[1, idx]],
                "Cp": [round(float(v), decimals) for v in M.post.cp[idx]],
                "Cp_inviscid": [round(float(v), decimals) for v in M.post.cpi[idx]],
                "Ue": [round(float(v), decimals) for v in np.abs(M.isol.gam[idx])],
                "delta_star": [],
                "theta": [],
                "Cf": [],
                "H": [],
                "Hk": [],
                "Re_theta": [],
                "regime": [],
            }

        upper = _inv_surf(up_idx)
        lower = _inv_surf(low_idx)
        res_norm = 0.0
        converged = True

    return {
        "converged": converged,
        "residual_norm": float(f"{res_norm:.3e}"),
        "scalars": {
            "CL": round(float(M.post.cl), decimals),
            "CD": round(float(M.post.cd), decimals),
            "CD_f": round(float(M.post.cdf), decimals),
            "CD_p": round(float(M.post.cdp), decimals),
            "Cm": round(float(M.post.cm), decimals),
            "x_tr_top": round(x_tr_top, decimals) if x_tr_top is not None else None,
            "x_tr_bot": round(x_tr_bot, decimals) if x_tr_bot is not None else None,
        },
        "geometry": {
            "name": str(M.geom.name),
            "n_nodes": int(M.foil.N),
            "x": [round(float(v), decimals) for v in M.foil.x[0, :]],
            "y": [round(float(v), decimals) for v in M.foil.x[1, :]],
        },
        "surfaces": {
            "upper": upper,
            "lower": lower,
        },
    }


def solve_case(
    case_input: dict[str, Any],
    base_dir: str | Path | None = None,
    decimals: int = 6,
) -> dict[str, Any]:
    """Run ``mfoil`` for a single web-contract input specification."""
    npanel = int(case_input.get("npanel", 199))
    M = build_mfoil_from_spec(case_input["airfoil"], npanel=npanel, base_dir=base_dir)
    M.param.ncrit = float(case_input.get("ncrit", 9.0))
    M.param.niglob = int(case_input.get("max_iter", 80))

    alpha = float(case_input["alpha_deg"])
    reynolds = case_input.get("Re", None)
    mach = float(case_input.get("Ma", 0.0))
    viscous = bool(case_input.get("viscous", reynolds is not None))

    if viscous:
        if reynolds is None:
            raise ValueError("Reynolds number 'Re' is required when viscous=True.")
        M.setoper(alpha=alpha, Re=float(reynolds), Ma=mach, visc=True)
    else:
        M.setoper(alpha=alpha, Ma=mach, visc=False)

    M.solve()
    # If direct initialization failed at high alpha, retry with continuation from alpha=0
    if viscous and not M.glob.conv and abs(alpha) > 3.0:
        M_cont = build_mfoil_from_spec(case_input["airfoil"], npanel=npanel, base_dir=base_dir)
        M_cont.param.ncrit = M.param.ncrit
        M_cont.param.niglob = M.param.niglob
        step = 2.0 if alpha > 0 else -2.0
        alphas = list(np.arange(0.0, alpha, step)) + [alpha]
        for k, a in enumerate(alphas):
            M_cont.oper.initbl = k == 0
            M_cont.setoper(alpha=float(a), Re=float(reynolds), Ma=mach, visc=True)
            M_cont.solve()
        M = M_cont

    return extract_mfoil_result(M, decimals=decimals)


def solve_polar(
    airfoil_spec: dict[str, Any],
    alphas_deg: list[float],
    Re: float,
    Ma: float = 0.0,
    npanel: int = 199,
    ncrit: float = 9.0,
    base_dir: str | Path | None = None,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """Run an alpha sweep with two-branch continuation from 0 deg for robustness."""
    alphas = [float(a) for a in alphas_deg]
    pos = sorted([a for a in alphas if a >= 0.0])
    neg = sorted([a for a in alphas if a < 0.0], reverse=True)

    results_by_alpha: dict[float, dict[str, Any]] = {}

    def _safe_solve(M_obj: mfoil, a_val: float, initbl: bool) -> bool:
        try:
            M_obj.oper.initbl = initbl
            M_obj.setoper(alpha=a_val, Re=float(Re), Ma=float(Ma), visc=True)
            M_obj.solve()
            return bool(M_obj.glob.conv)
        except (AssertionError, ValueError, RuntimeError, np.linalg.LinAlgError):
            M_obj.glob.conv = False
            return False

    def _run_branch(branch: list[float]) -> None:
        if not branch:
            return
        M = build_mfoil_from_spec(airfoil_spec, npanel=npanel, base_dir=base_dir)
        M.param.ncrit = float(ncrit)
        M.param.niglob = 60
        M.oper.redowake = False
        prev_ok = False
        prev_a: float | None = None
        for a in branch:
            ok = _safe_solve(M, a, initbl=not prev_ok)
            # If continuation failed, try a midpoint sub-step from previous converged alpha
            if not ok and prev_ok and prev_a is not None and abs(a - prev_a) >= 0.75:
                M_mid = build_mfoil_from_spec(airfoil_spec, npanel=npanel, base_dir=base_dir)
                M_mid.param.ncrit = float(ncrit)
                M_mid.param.niglob = 60
                if _safe_solve(M_mid, prev_a, initbl=True):
                    mid_a = 0.5 * (prev_a + a)
                    if _safe_solve(M_mid, mid_a, initbl=False) and _safe_solve(M_mid, a, initbl=False):
                        M = M_mid
                        ok = True
            # Fallback: fresh solver instance with direct BL initialization
            if not ok:
                M_fresh = build_mfoil_from_spec(airfoil_spec, npanel=npanel, base_dir=base_dir)
                M_fresh.param.ncrit = float(ncrit)
                M_fresh.param.niglob = 60
                if _safe_solve(M_fresh, a, initbl=True):
                    M = M_fresh
                    ok = True
                else:
                    M = M_fresh

            prev_ok = ok
            if ok:
                prev_a = a
                res = extract_mfoil_result(M)
            else:
                res = {
                    "converged": False,
                    "residual_norm": None,
                    "scalars": {
                        "CL": float("nan"),
                        "CD": float("nan"),
                        "CD_f": float("nan"),
                        "CD_p": float("nan"),
                        "Cm": float("nan"),
                        "x_tr_top": float("nan"),
                        "x_tr_bot": float("nan"),
                    },
                    "geometry": {"name": str(M.geom.name), "n_nodes": int(M.foil.N), "x": [], "y": []},
                    "surfaces": {"upper": {}, "lower": {}},
                }
            res["alpha_deg"] = a
            results_by_alpha[a] = res
            if verbose:
                sc = res["scalars"]
                print(
                    f"  alpha={a:+5.1f} deg -> conv={res['converged']} "
                    f"CL={sc['CL']:+.4f} CD={sc['CD']:.5f} Cm={sc['Cm']:+.4f} "
                    f"xtr=({sc['x_tr_top']:.3f},{sc['x_tr_bot']:.3f})",
                    flush=True,
                )

    _run_branch(pos)
    _run_branch(neg)
    return [results_by_alpha[a] for a in sorted(results_by_alpha.keys())]
