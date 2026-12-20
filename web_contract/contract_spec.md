# Web Aerodynamics Data Contract (`Jpescudero.github.io` — Phase 1)

This document defines the JSON input/output contract between the 2D coupled inviscid–viscous solver (`mfoil`) and the future interactive airfoil simulator on **`Jpescudero.github.io`**.

> Scope: **Phase 1 (2D subsonic aerodynamics and boundary-layer analysis only)**. No icing or ice protection system (IPS) fields are included in this schema.

---

## 1. Input Schema (`case.input`)

Each analysis request is a JSON object with the following fields:

```json
{
  "airfoil": {
    "type": "naca",
    "code": "4412"
  },
  "alpha_deg": 3.0,
  "Re": 300000.0,
  "Ma": 0.106667,
  "ncrit": 9.0,
  "npanel": 199,
  "viscous": true
}
```

### Supported `airfoil` Geometry Definitions

1. **NACA 4-digit or 5-digit**:
   ```json
   { "type": "naca", "code": "4412" }
   ```
   ```json
   { "type": "naca", "code": "23012" }
   ```
2. **Custom `.dat` file text (Selig or Lednicer format)** — recommended for browser file uploads and self-contained test suites:
   ```json
   {
     "type": "dat_text",
     "name": "Clark Y",
     "format": "selig",
     "source_file": "data/airfoils/clark_y.dat",
     "text": "CLARK Y AIRFOIL\n 1.000000 0.000600\n..."
   }
   ```
   - **Selig format**: single block ordered continuously from upper trailing edge $(1, y_{TE}^+) \to$ leading edge $(0, 0) \to$ lower trailing edge $(1, y_{TE}^-)$.
   - **Lednicer format**: header + optional `(N_upper, N_lower)` count line + upper surface $(0 \to 1)$ + blank line + lower surface $(0 \to 1)$. Automatically normalized to a continuous loop by `airfoil_io.parse_airfoil_dat_text`.
3. **Inline coordinate arrays**:
   ```json
   {
     "type": "coordinates",
     "name": "Custom Airfoil",
     "x": [1.0, 0.98, "..."],
     "y": [0.001, 0.005, "..."]
   }
   ```

### Operating & Solver Parameters

| Field | Type | Default | Units / Range | Description |
| :--- | :--- | :---: | :--- | :--- |
| `alpha_deg` | `number` | required | deg | Angle of attack $\alpha$ |
| `Re` | `number \| null` | required if `viscous` | dimensionless | Chord-based Reynolds number $Re_c = \rho_\infty V_\infty c / \mu_\infty$ |
| `Ma` | `number` | `0.0` | $0 \le M < M_{\text{crit}}$ | Freestream Mach number (Kármán–Tsien compressibility correction) |
| `ncrit` | `number` | `9.0` | dimensionless | Critical $e^N$ amplification factor for free transition |
| `npanel` | `integer` | `199` | panels | Number of airfoil surface panels ($N = \text{npanel} + 1$ nodes) |
| `viscous` | `boolean` | `true` | — | Enables coupled integral boundary-layer solver |

---

## 2. Output Schema (`case.output`)

```json
{
  "converged": true,
  "residual_norm": 4.872e-12,
  "scalars": {
    "CL": 0.803685,
    "CD": 0.009937,
    "CD_f": 0.00618,
    "CD_p": 0.003757,
    "Cm": -0.101523,
    "x_tr_top": 0.581089,
    "x_tr_bot": 1.0
  },
  "geometry": {
    "name": "NACA 4412",
    "n_nodes": 200,
    "x": [1.0, 0.995947, "..."],
    "y": [-0.00126, -0.001289, "..."]
  },
  "surfaces": {
    "upper": {
      "s": ["..."],
      "x": ["..."],
      "y": ["..."],
      "Cp": ["..."],
      "Cp_inviscid": ["..."],
      "Ue": ["..."],
      "delta_star": ["..."],
      "theta": ["..."],
      "Cf": ["..."],
      "H": ["..."],
      "Hk": ["..."],
      "Re_theta": ["..."],
      "regime": ["laminar", "...", "turbulent"]
    },
    "lower": {
      "s": ["..."],
      "x": ["..."],
      "y": ["..."],
      "Cp": ["..."],
      "Cp_inviscid": ["..."],
      "Ue": ["..."],
      "delta_star": ["..."],
      "theta": ["..."],
      "Cf": ["..."],
      "H": ["..."],
      "Hk": ["..."],
      "Re_theta": ["..."],
      "regime": ["laminar", "..."]
    }
  }
}
```

### Physical Conventions & Units

- All lengths are non-dimensionalized by the airfoil chord $c = 1$: `s`, `x`, `y`, `delta_star` ($\delta^*/c$), `theta` ($\theta/c$).
- `Ue` is the non-dimensional boundary-layer edge velocity $U_e / V_\infty$ (positive along the streamwise direction away from the stagnation point on each surface).
- `Cp` is the viscous pressure coefficient $(p - p_\infty) / q_\infty$. Web plots should follow the aerodynamic convention with the vertical axis **inverted** (`-Cp` upwards).
- `CL`, `CD`, `CD_f`, `CD_p`, `Cm`:
  - `CL`: lift coefficient from surface pressure integration.
  - `CD`: total drag coefficient from Squire–Young wake momentum formula (`CD = CD_f + CD_p`).
  - `CD_f`: skin-friction drag coefficient integrated along the airfoil surface.
  - `CD_p`: pressure (form) drag coefficient (`CD - CD_f`).
  - `Cm`: pitching moment coefficient about the quarter-chord reference point $(x_{\text{ref}}, y_{\text{ref}}) = (0.25, 0.0)$, positive nose-up.
- `x_tr_top`, `x_tr_bot`: chordwise transition location $x_{tr}/c \in [0, 1]$ on the upper and lower surfaces (`1.0` indicates the boundary layer remains laminar to the trailing edge).
- `H`: total shape factor $H = \delta^* / \theta$ (matching XFOIL `DUMP`). `Hk` is the kinematic shape factor $H_k$ (coincides with $H$ at $M = 0$).
- Surface ordering: both `surfaces.upper` and `surfaces.lower` run from the **leading-edge stagnation point** ($s \approx 0$) downstream to the **trailing edge** ($x = 1$).
- `geometry.x`, `geometry.y` store the closed/open paneled airfoil contour ordered clockwise from lower TE $\to$ LE $\to$ upper TE for direct SVG/Canvas/Plotly rendering.

---

## 3. Reference Test Suite (`web_contract/validation_cases.json`)

`web_contract/validation_cases.json` contains **5 converged reference cases** executed with `python/mfoil.py` via `python/generate_validation_cases.py`:

1. `naca4412_nominal` — NACA 4412, $\alpha = 3^\circ$, $Re = 3\times 10^5$, $M = 0.106667$ (XFOIL 6.99 benchmark point)
2. `naca0012_symmetric` — NACA 0012, $\alpha = 0^\circ$, $Re = 10^6$, $M = 0.0$ (symmetry control case)
3. `naca2412_moderate_re` — NACA 2412, $\alpha = 5^\circ$, $Re = 5\times 10^5$, $M = 0.15$ (cambered + compressibility)
4. `naca23012_5digit` — NACA 23012, $\alpha = 2^\circ$, $Re = 10^6$, $M = 0.20$ (5-digit NACA geometry)
5. `clark_y_custom_dat` — Clark Y (custom Selig `.dat`), $\alpha = 4^\circ$, $Re = 4\times 10^5$, $M = 0.0$ (`.dat` parser + custom geometry)

When porting or running the solver on `Jpescudero.github.io` (e.g., via Pyodide, WebAssembly, or a TypeScript port), verify every case in `validation_cases.json` against these tolerances:
- `|ΔCL| < 1e-4`, `|ΔCD| < 5e-5`, `|ΔCm| < 1e-4`, `|Δx_tr| < 1e-3`
- Surface `Cp(x)` RMSE `< 1e-3`, `delta*(x)` and `theta(x)` relative L2 `< 0.5%`.
