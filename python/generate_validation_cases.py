#!/usr/bin/env python3
"""Generate web_contract/validation_cases.json with 5 reference mfoil cases.

These cases act as the golden unit-test suite for validating the aerodynamic
solver when deployed on Jpescudero.github.io.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from airfoil_io import parse_airfoil_dat_text, solve_case


def _verify_lednicer_parser() -> None:
    """Self-test Lednicer .dat parsing alongside Selig parsing."""
    selig_path = REPO_ROOT / "data" / "airfoils" / "clark_y.dat"
    selig_text = selig_path.read_text(encoding="utf-8")
    _, coords_selig = parse_airfoil_dat_text(selig_text)

    # Convert Selig coordinates into Lednicer format and verify round-trip
    le_idx = int(np.argmin(coords_selig[0]))
    upper = coords_selig[:, : le_idx + 1][:, ::-1].T  # LE -> TE
    lower = coords_selig[:, le_idx:].T  # LE -> TE

    lines = [
        "CLARK Y LEDNICER TEST",
        f"  {len(upper):.1f}  {len(lower):.1f}",
        "",
    ]
    lines.extend(f"  {x:.6f}  {y:.6f}" for x, y in upper)
    lines.append("")
    lines.extend(f"  {x:.6f}  {y:.6f}" for x, y in lower)
    lednicer_text = "\n".join(lines) + "\n"

    _, coords_lednicer = parse_airfoil_dat_text(lednicer_text)
    if coords_selig.shape != coords_lednicer.shape:
        raise AssertionError(
            f"Lednicer round-trip shape mismatch: {coords_selig.shape} vs {coords_lednicer.shape}"
        )
    max_err = float(np.max(np.abs(coords_selig - coords_lednicer)))
    if max_err > 1e-6:
        raise AssertionError(f"Lednicer round-trip coordinate error too large: {max_err}")
    print(f"Lednicer/Selig parser round-trip verified (max_err={max_err:.2e}).")


def main() -> None:
    _verify_lednicer_parser()

    clark_y_rel = "data/airfoils/clark_y.dat"
    clark_y_text = (REPO_ROOT / clark_y_rel).read_text(encoding="utf-8")

    case_specs: list[dict[str, Any]] = [
        {
            "id": "naca4412_nominal",
            "description": "Nominal validation case matching XFOIL 6.99 reference (NACA 4412, Re=3e5, M=0.107).",
            "input": {
                "airfoil": {"type": "naca", "code": "4412"},
                "alpha_deg": 3.0,
                "Re": 300000.0,
                "Ma": round(32.0 / 300.0, 6),
                "ncrit": 9.0,
                "npanel": 199,
                "viscous": True,
            },
        },
        {
            "id": "naca0012_symmetric",
            "description": "Symmetric airfoil zero-lift control case (NACA 0012, alpha=0 deg, Re=1e6, incompressible).",
            "input": {
                "airfoil": {"type": "naca", "code": "0012"},
                "alpha_deg": 0.0,
                "Re": 1000000.0,
                "Ma": 0.0,
                "ncrit": 9.0,
                "npanel": 199,
                "viscous": True,
            },
        },
        {
            "id": "naca2412_moderate_re",
            "description": "Classic cambered 4-digit airfoil with moderate lift and Mach correction (NACA 2412).",
            "input": {
                "airfoil": {"type": "naca", "code": "2412"},
                "alpha_deg": 5.0,
                "Re": 500000.0,
                "Ma": 0.15,
                "ncrit": 9.0,
                "npanel": 199,
                "viscous": True,
            },
        },
        {
            "id": "naca23012_5digit",
            "description": "Reflex-cambered 5-digit NACA airfoil at compressible subsonic conditions (NACA 23012).",
            "input": {
                "airfoil": {"type": "naca", "code": "23012"},
                "alpha_deg": 2.0,
                "Re": 1000000.0,
                "Ma": 0.2,
                "ncrit": 9.0,
                "npanel": 199,
                "viscous": True,
            },
        },
        {
            "id": "clark_y_custom_dat",
            "description": "Custom airfoil loaded from Selig .dat coordinates (Clark Y, flat lower surface).",
            "input": {
                "airfoil": {
                    "type": "dat_text",
                    "name": "Clark Y",
                    "format": "selig",
                    "source_file": clark_y_rel,
                    "text": clark_y_text,
                },
                "alpha_deg": 4.0,
                "Re": 400000.0,
                "Ma": 0.0,
                "ncrit": 9.0,
                "npanel": 199,
                "viscous": True,
            },
        },
    ]

    cases_out: list[dict[str, Any]] = []
    for spec in case_specs:
        cid = spec["id"]
        print(f"Solving reference case: {cid} ...")
        result = solve_case(spec["input"], base_dir=REPO_ROOT, decimals=6)
        if not result["converged"]:
            raise RuntimeError(f"Case '{cid}' failed to converge!")
        s = result["scalars"]
        print(
            f"  OK: CL={s['CL']:+.5f}, CD={s['CD']:.5f} (CDf={s['CD_f']:.5f}, CDp={s['CD_p']:.5f}), "
            f"Cm={s['Cm']:+.5f}, x_tr=({s['x_tr_top']:.4f}, {s['x_tr_bot']:.4f}), "
            f"||R||={result['residual_norm']:.2e}"
        )

        # Sanity assertions
        if cid == "naca0012_symmetric":
            assert abs(s["CL"]) < 1e-4, f"Expected symmetric CL~0, got {s['CL']}"
            assert abs(s["Cm"]) < 1e-4, f"Expected symmetric Cm~0, got {s['Cm']}"
            assert abs(s["x_tr_top"] - s["x_tr_bot"]) < 1e-3, "Expected symmetric transition"
        assert abs(s["CD"] - (s["CD_f"] + s["CD_p"])) < 2e-5, "CD != CD_f + CD_p"

        cases_out.append(
            {
                "id": cid,
                "description": spec["description"],
                "input": spec["input"],
                "output": result,
            }
        )

    payload = {
        "schema_version": "1.0.0",
        "solver": {
            "name": "mfoil",
            "author": "Krzysztof J. Fidkowski",
            "version": "2023-06-28",
            "license": "MIT",
        },
        "conventions": {
            "length_unit": "chord (c = 1)",
            "angle_unit": "deg",
            "moment_reference": [0.25, 0.0],
            "surface_ordering": "stagnation_to_trailing_edge",
            "geometry_ordering": "clockwise_lower_TE_to_LE_to_upper_TE",
            "cp_plot_axis": "inverted_y (-Cp upwards)",
        },
        "cases": cases_out,
    }

    out_path = REPO_ROOT / "web_contract" / "validation_cases.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"\nWrote {len(cases_out)} validation cases to {out_path} ({size_kb:.1f} KB).")


if __name__ == "__main__":
    main()
