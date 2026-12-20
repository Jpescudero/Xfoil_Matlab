"""2D Thermal Boundary-Layer Solver Coupled to `mfoil` Airfoil Aerodynamics.

Solves the steady 2D incompressible (or low-Mach adiabatic-recovery) parabolic
energy equation along both the upper and lower surfaces of an arbitrary airfoil
(from the stagnation point to the trailing edge), supporting both:

- ``thermal_bc="const_temp"``: prescribed constant wall temperature ``T_wall`` [K]
- ``thermal_bc="const_flux"``: prescribed constant wall heat flux ``q_wall`` [W/m^2]

Physics & Numerics
------------------
1. **Hydrodynamic coupling (one-way from `mfoil`)**:
   Uses `mfoil`'s coupled inviscid–viscous surface distributions
   ``(s, x, y, Ue, delta_star, theta, Cf, Hk, turb)`` along each surface.
   - *Laminar region*: velocity profile reconstructed from an exact cached
     Falkner–Skan family table matched to the local kinematic shape factor
     ``Hk`` and momentum thickness ``theta`` (recovering exact Hiemenz
     stagnation flow ``beta = 1`` at the leading edge and exact Blasius flow
     ``beta = 0`` on a flat plate).
   - *Turbulent region*: composite Spalding inner law-of-the-wall + Coles wake
     profile matched to ``(Ue, Cf, theta)``, paired with a Cebeci–Smith
     eddy-viscosity model (van Driest inner + Clauser/Klebanoff outer) and
     constant turbulent Prandtl number ``Pr_t = 0.85``.
   - *Separated / LSB regions* (``Cf <= 0`` or ``Hk > 4.029``): uses a FLARE-like
     non-negative velocity floor (near-separation Falkner–Skan profile) and
     flags those stations explicitly in ``separated_mask``.

2. **Conservative finite-volume energy marching**:
   Integrated downstream from the exact Hiemenz stagnation thermal similarity
   solution (``s = 0``) on a stretched boundary-layer mesh ``(s, eta)`` using
   discrete streamfunction cell-face mass fluxes and Patankar's power-law
   convection–diffusion scheme (strictly M-matrix, unconditionally bounded,
   zero oscillations, and machine-precision discrete energy conservation).
   The wall-normal temperature field ``T(s, n)`` is then mapped orthogonally
   onto physical coordinates ``(X, Y)`` around the airfoil contour.

Defaults match ``Jpescudero/Laminar-Thermal-Flat-Plate/FreeStream.py``
(air at ``T_inf = 300 K``, ``P_inf = 101325 Pa``, ``Pr = 0.708``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq

ThermalBC = Literal["const_temp", "const_flux"]

_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


# ---------------------------------------------------------------------------
# Fluid properties (aligned with Laminar-Thermal-Flat-Plate/FreeStream.py)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FluidProperties:
    """Thermophysical fluid properties for thermal boundary-layer analysis."""

    T_inf: float = 300.0          # Static freestream temperature [K]
    P_inf: float = 101325.0       # Static freestream pressure [Pa]
    R: float = 287.0              # Specific gas constant [J/(kg*K)]
    cp: float = 1005.0            # Specific heat at constant pressure [J/(kg*K)]
    k: float = 0.0262             # Thermal conductivity [W/(m*K)]
    mu: float = 1.8459e-5         # Dynamic viscosity [Pa*s]
    rho: float = 1.1768           # Density [kg/m^3]
    nu: float = 1.5685e-5         # Kinematic viscosity [m^2/s]
    alpha: float = 2.215e-5       # Thermal diffusivity k/(rho*cp) [m^2/s]
    Pr: float = 0.708             # Prandtl number [-]

    @classmethod
    def air(
        cls,
        T_inf: float = 300.0,
        P_inf: float = 101325.0,
        Pr: float | None = None,
        k: float | None = None,
        cp: float = 1005.0,
        R: float = 287.0,
    ) -> FluidProperties:
        """Build ideal-gas air properties using Sutherland's viscosity law.

        If ``Pr`` is explicitly supplied (and ``k`` is ``None``), ``k`` is
        derived consistently as ``cp * mu / Pr``.
        """
        T = float(T_inf)
        P = float(P_inf)
        if T <= 0.0 or P <= 0.0:
            raise ValueError("T_inf and P_inf must be positive.")
        mu = (1.458e-6 * (T ** 1.5)) / (T + 110.4)
        rho = P / (R * T)
        nu = mu / rho
        if Pr is not None and k is None:
            pr_val = float(Pr)
            if pr_val <= 0.0:
                raise ValueError("Pr must be positive.")
            k_val = cp * mu / pr_val
        else:
            k_val = 0.0262 if k is None else float(k)
            if k_val <= 0.0:
                raise ValueError("k must be positive.")
            pr_val = (cp * mu / k_val) if Pr is None else float(Pr)
            if pr_val <= 0.0:
                raise ValueError("Pr must be positive.")
        alpha = k_val / (rho * cp)
        return cls(
            T_inf=T,
            P_inf=P,
            R=float(R),
            cp=float(cp),
            k=k_val,
            mu=mu,
            rho=rho,
            nu=nu,
            alpha=alpha,
            Pr=pr_val,
        )


# ---------------------------------------------------------------------------
# Cached Falkner–Skan laminar velocity profile library
# ---------------------------------------------------------------------------

def _solve_falkner_skan_ode(beta: float, eta_max: float = 10.0, n_pts: int = 401) -> dict[str, Any]:
    """Solve f''' + f*f'' + beta*(1 - f'^2) = 0 with f(0)=f'(0)=0, f'(inf)=1."""
    eta = np.linspace(0.0, eta_max, n_pts)
    d_eta = eta[1] - eta[0]

    def shoot(s: float) -> tuple[float, np.ndarray]:
        y = np.zeros((n_pts, 3))
        y[0, 2] = s
        for k in range(n_pts - 1):
            y0, y1, y2 = y[k]

            def rhs(a0: float, a1: float, a2: float) -> tuple[float, float, float]:
                return a1, a2, -a0 * a2 - beta * (1.0 - a1 * a1)

            k1 = rhs(y0, y1, y2)
            k2 = rhs(y0 + 0.5 * d_eta * k1[0], y1 + 0.5 * d_eta * k1[1], y2 + 0.5 * d_eta * k1[2])
            k3 = rhs(y0 + 0.5 * d_eta * k2[0], y1 + 0.5 * d_eta * k2[1], y2 + 0.5 * d_eta * k2[2])
            k4 = rhs(y0 + d_eta * k3[0], y1 + d_eta * k3[1], y2 + d_eta * k3[2])
            ny0 = y0 + (d_eta / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            ny1 = y1 + (d_eta / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            ny2 = y2 + (d_eta / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            if not (np.isfinite(ny0) and np.isfinite(ny1) and np.isfinite(ny2)):
                return (10.0 if ny1 >= 0 else -10.0), y
            # Stop early on non-physical negative-velocity or runaway overshoot branches
            if ny1 < -1e-3:
                return -10.0, y
            if ny1 > 1.0 + 1e-2 and ny2 > 0.0:
                return 10.0, y
            y[k + 1] = (ny0, ny1, ny2)
        return float(y[-1, 1] - 1.0), y

    # Monotone shooting residual in f''(0) for the attached branch (early stop removes rebound)
    if beta >= 0.0:
        s_est = 0.4696 + 0.76 * (beta ** 0.85) if beta > 0.0 else 0.4696
        lo = max(0.0, s_est - 0.5)
        hi = s_est + 0.6
    else:
        s_est = max(0.01, 0.4696 * np.sqrt(max(0.0, 1.0 + beta / 0.19884)))
        lo = 0.0
        hi = max(0.25, s_est + 0.25)

    f_lo, _ = shoot(lo)
    f_hi, _ = shoot(hi)
    step = 0
    while f_lo > 0.0 and lo > 0.0 and step < 10:
        lo = max(0.0, lo - 0.3)
        f_lo, _ = shoot(lo)
        step += 1
    step = 0
    while f_hi < 0.0 and step < 15:
        hi += 0.4
        f_hi, _ = shoot(hi)
        step += 1

    s_opt = brentq(lambda s: shoot(s)[0], lo, hi, xtol=1e-11, maxiter=120)
    _, y = shoot(s_opt)
    f = y[:, 0]
    fp = np.clip(y[:, 1], 0.0, 1.0)
    fpp = y[:, 2]

    disp = float((eta[-1] - f[-1]))
    mom = float(_TRAPZ(fp * (1.0 - fp), eta))
    H = disp / mom
    return {
        "beta": float(beta),
        "eta": eta,
        "f": f,
        "fp": fp,
        "fpp": fpp,
        "fdd0": float(fpp[0]),
        "disp": disp,
        "mom": mom,
        "H": float(H),
    }


def _solve_falkner_skan_thermal_exact(
    beta: float,
    Pr: float,
    thermal_bc: ThermalBC = "const_temp",
    eta_max_vel: float = 10.0,
) -> dict[str, Any]:
    """Exact Falkner–Skan similarity thermal solution (for validation & stagnation IC).

    For ``const_temp``: solves ``theta'' + Pr * f * theta' = 0`` via Pohlhausen
    quadrature (exact for all ``beta`` and ``Pr``).
    For ``const_flux``: solves ``phi'' + Pr * f * phi' - Pr * (1 - beta) * f' * phi = 0``
    with ``phi'(0) = -1, phi(inf) = 0`` via 2nd-order tridiagonal FD.
    """
    sol = _solve_falkner_skan_ode(beta, eta_max=eta_max_vel, n_pts=601)
    eta_vel = sol["eta"]
    f_vel = sol["f"]
    fd_vel = sol["fp"]

    eta_max_th = max(eta_max_vel, 14.0 / np.sqrt(max(Pr, 1e-4)))
    eta_inner = np.linspace(0.0, min(6.0, eta_max_th), 601)
    if eta_max_th > 6.0:
        n_out = max(400, int(40 * (eta_max_th - 6.0)))
        eta_outer = np.linspace(6.0, eta_max_th, n_out)[1:]
        eta_th = np.concatenate([eta_inner, eta_outer])
    else:
        eta_th = eta_inner

    f_th = np.where(
        eta_th <= eta_vel[-1],
        np.interp(eta_th, eta_vel, f_vel),
        f_vel[-1] + (eta_th - eta_vel[-1]),
    )
    fd_th = np.interp(eta_th, eta_vel, fd_vel)

    if thermal_bc == "const_temp":
        # Pohlhausen exact quadrature: theta'(eta) = theta'(0) * exp(-Pr * int_0^eta f ds)
        d_eta = np.diff(eta_th)
        int_f = np.concatenate([[0.0], np.cumsum(0.5 * (f_th[:-1] + f_th[1:]) * d_eta)])
        g = np.exp(-np.clip(Pr * int_f, -50.0, 500.0))
        int_g = np.concatenate([[0.0], np.cumsum(0.5 * (g[:-1] + g[1:]) * d_eta)])
        total = float(int_g[-1])
        theta = np.clip(1.0 - int_g / total, 0.0, 1.0)
        thetad0 = -1.0 / total
        nu_coeff = -thetad0 / np.sqrt(2.0 - beta)  # Nu_s / sqrt(Re_s)
        return {
            "eta_vel": eta_vel,
            "f": f_vel,
            "fp": fd_vel,
            "eta_th": eta_th,
            "theta": theta,
            "thetad0": float(thetad0),
            "nu_coeff": float(nu_coeff),
            "mom": sol["mom"],
            "disp": sol["disp"],
            "H": sol["H"],
            "fdd0": sol["fdd0"],
        }

    # const_flux similarity ODE: phi'' + Pr*f*phi' - Pr*(1 - beta)*f'*phi = 0
    n = len(eta_th)
    ab = np.zeros((3, n))
    rhs = np.zeros(n)
    h0 = eta_th[1] - eta_th[0]
    # 2nd-order Taylor ghost-free wall BC: phi'(0) = -1, phi''(0) = Pr*(1-beta)*f'(0)*phi(0) - Pr*f(0)*phi'(0) = 0
    ab[1, 0] = 1.0
    ab[0, 1] = -1.0
    rhs[0] = h0

    hm = eta_th[1:-1] - eta_th[:-2]
    hp = eta_th[2:] - eta_th[1:-1]
    hsum = hm + hp
    b = Pr * f_th[1:-1]
    c = Pr * (1.0 - beta) * fd_th[1:-1]

    idx = np.arange(1, n - 1)
    ab[2, idx - 1] = (2.0 - b * hp) / (hm * hsum)
    ab[1, idx] = -2.0 / (hm * hp) + b * (hp - hm) / (hm * hp) - c
    ab[0, idx + 1] = (2.0 + b * hm) / (hp * hsum)
    ab[1, n - 1] = 1.0
    rhs[n - 1] = 0.0

    phi = solve_banded((1, 1), ab, rhs)
    phi0 = float(phi[0])
    theta = np.clip(phi / phi0, 0.0, 1.0)
    thetad0 = -1.0 / phi0
    nu_coeff = -thetad0 / np.sqrt(2.0 - beta)  # Nu_s / sqrt(Re_s)
    return {
        "eta_vel": eta_vel,
        "f": f_vel,
        "fp": fd_vel,
        "eta_th": eta_th,
        "theta": theta,
        "thetad0": float(thetad0),
        "nu_coeff": float(nu_coeff),
        "mom": sol["mom"],
        "disp": sol["disp"],
        "H": sol["H"],
        "fdd0": sol["fdd0"],
    }


class _FalknerSkanTable:
    """Cached Falkner–Skan profiles sorted by kinematic shape factor ``Hk``."""

    def __init__(self) -> None:
        betas = np.array([
            -0.198, -0.195, -0.19, -0.18, -0.165, -0.15, -0.13, -0.10, -0.07,
            -0.04, 0.0, 0.05, 0.10, 0.18, 0.28, 0.40, 0.55, 0.75, 1.0,
            1.3, 1.6, 2.0,
        ])
        entries = [_solve_falkner_skan_ode(float(b), eta_max=10.0, n_pts=401) for b in betas]
        # Sort by ascending H (corresponding to descending beta)
        entries.sort(key=lambda e: e["H"])
        self.H = np.array([e["H"] for e in entries])
        self.beta = np.array([e["beta"] for e in entries])
        self.mom = np.array([e["mom"] for e in entries])
        self.disp = np.array([e["disp"] for e in entries])
        self.eta = entries[0]["eta"]
        self.fp = np.array([e["fp"] for e in entries])  # (n_beta, n_eta)
        self.fdd0 = np.array([e["fdd0"] for e in entries])
        self.H_min = float(self.H[0])
        self.H_max = float(self.H[-1])

    def velocity_profile(self, Hk: float, ue: float, theta: float, n: np.ndarray) -> tuple[np.ndarray, float, bool]:
        """Return ``(u(n), delta99, clamped_sep)`` matching ``(ue, theta, Hk)``."""
        clamped = False
        h_use = float(Hk)
        if h_use > self.H_max:
            h_use = self.H_max
            clamped = True
        elif h_use < self.H_min:
            h_use = self.H_min

        idx = int(np.searchsorted(self.H, h_use))
        if idx == 0:
            fp_prof = self.fp[0]
            mom_int = float(self.mom[0])
        elif idx >= len(self.H):
            fp_prof = self.fp[-1]
            mom_int = float(self.mom[-1])
        else:
            w = (h_use - self.H[idx - 1]) / (self.H[idx] - self.H[idx - 1])
            fp_prof = (1.0 - w) * self.fp[idx - 1] + w * self.fp[idx]
            mom_int = float((1.0 - w) * self.mom[idx - 1] + w * self.mom[idx])

        scale = max(float(theta), 1e-12) / max(mom_int, 1e-6)
        eta_loc = n / scale
        u = float(ue) * np.interp(eta_loc, self.eta, fp_prof, left=0.0, right=1.0)
        # 99% velocity thickness
        eta99 = float(np.interp(0.99, fp_prof, self.eta))
        delta99 = eta99 * scale
        return u, delta99, clamped


_FS_TABLE: _FalknerSkanTable | None = None


def _get_fs_table() -> _FalknerSkanTable:
    global _FS_TABLE
    if _FS_TABLE is None:
        _FS_TABLE = _FalknerSkanTable()
    return _FS_TABLE


# ---------------------------------------------------------------------------
# Turbulent composite velocity & Cebeci–Smith eddy-viscosity profiles
# ---------------------------------------------------------------------------

_KAPPA = 0.41
_B_LOG = 5.0
_A_PLUS = 26.0
_ALPHA_CLAUSER = 0.0168


def _spalding_u_plus(y_plus: np.ndarray) -> np.ndarray:
    """Invert Spalding's law of the wall via vectorized Newton iterations."""
    yp = np.maximum(np.asarray(y_plus, dtype=float), 0.0)
    ekt = np.exp(-_KAPPA * _B_LOG)
    # Initial guess smoothly blending linear sublayer and log law
    up = np.where(yp < 10.0, yp, np.log(np.maximum(yp, 1.0)) / _KAPPA + _B_LOG)
    for _ in range(7):
        ku = np.clip(_KAPPA * up, 0.0, 40.0)
        eku = np.exp(ku)
        f = up + ekt * (eku - 1.0 - ku - 0.5 * ku * ku - (ku ** 3) / 6.0) - yp
        df = 1.0 + _KAPPA * ekt * (eku - 1.0 - ku - 0.5 * ku * ku)
        step = np.clip(f / np.maximum(df, 1.0), -5.0, 5.0)
        up = np.maximum(up - step, 0.0)
    return up


def _turbulent_profile_and_nut(
    ue: float,
    ds: float,
    theta: float,
    cf: float,
    nu: float,
    n: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Composite Spalding + Coles wake velocity and Cebeci–Smith ``nu_t(n)``.

    Matches ``ue``, ``cf`` (wall shear), and ``theta`` (momentum thickness).
    """
    sep_flag = cf <= 1e-6
    cf_eff = max(float(cf), 1e-5)
    ue_eff = max(float(ue), 1e-9)
    u_tau = ue_eff * np.sqrt(0.5 * cf_eff)
    up_edge = ue_eff / u_tau

    # Estimate delta smoothly via the classic integral relation delta = theta*H*(H+1)/(H-1)
    # (exact for 1/n power-law profiles and avoids wake-clamp spikes past LSB reattachment)
    th_eff = max(float(theta), 1e-12)
    ds_eff = max(float(ds), th_eff)
    H_eff = float(np.clip(ds_eff / th_eff, 1.15, 3.8))
    delta = max(th_eff * H_eff * (H_eff + 1.0) / (H_eff - 1.0), 5.0 * nu / u_tau)

    def _profile_on(delta_val: float, y_arr: np.ndarray) -> tuple[np.ndarray, float]:
        delta_plus = max(delta_val * u_tau / nu, 1.0)
        up_inner_edge = float(_spalding_u_plus(np.array([delta_plus]))[0])
        pi_wake = max(0.0, 0.5 * _KAPPA * (up_edge - up_inner_edge))
        xi = np.clip(y_arr / max(delta_val, 1e-12), 0.0, 1.0)
        wake = (2.0 * pi_wake / _KAPPA) * (np.sin(0.5 * np.pi * xi) ** 2)
        up_in = _spalding_u_plus(y_arr * u_tau / nu)
        u_rat = np.where(y_arr < delta_val, np.clip((up_in + wake) / up_edge, 0.0, 1.0), 1.0)
        return u_rat, pi_wake

    u_rat, _ = _profile_on(delta, n)
    u = ue_eff * u_rat
    # Actual 99% velocity boundary-layer thickness on the stretched grid
    d99 = float(np.interp(0.99, u_rat, n)) if u_rat[-1] >= 0.99 else delta
    # Accurate velocity gradient du/dn on stretched grid
    dudn = np.gradient(u, n, edge_order=2)
    dudn[0] = (u_tau * u_tau) / nu  # exact wall shear slope tau_w / mu
    dudn = np.maximum(dudn, 0.0)

    y_plus = n * u_tau / nu
    l_mix = _KAPPA * n * (1.0 - np.exp(-y_plus / _A_PLUS))
    nu_t_in = (l_mix ** 2) * dudn
    gamma_k = 1.0 / (1.0 + 5.5 * (np.clip(n / max(delta, 1e-12), 0.0, 3.0) ** 6))
    nu_t_out = _ALPHA_CLAUSER * ue_eff * ds_eff * gamma_k
    nu_t = np.minimum(nu_t_in, nu_t_out)
    nu_t[0] = 0.0
    # Ensure nu_t vanishes smoothly outside the boundary layer
    nu_t = np.where(n < 2.0 * delta, nu_t, 0.0)
    return u, nu_t, d99, sep_flag


# ---------------------------------------------------------------------------
# Grid & finite-volume energy marching
# ---------------------------------------------------------------------------

def _make_stretched_eta(n_eta: int, d_eta_wall: float) -> np.ndarray:
    """Create a monotonically increasing geometric mesh ``eta`` on ``[0, 1]``."""
    m = n_eta - 1
    d0 = float(np.clip(d_eta_wall, 1e-6, 0.5 / m))

    def _sum_len(r: float) -> float:
        if abs(r - 1.0) < 1e-9:
            return d0 * m
        return d0 * (r ** m - 1.0) / (r - 1.0)

    if _sum_len(1.0) >= 1.0:
        return np.linspace(0.0, 1.0, n_eta)

    r = float(brentq(lambda rv: _sum_len(rv) - 1.0, 1.0 + 1e-7, 1.5, xtol=1e-10))
    d = d0 * (r ** np.arange(m))
    eta = np.concatenate([[0.0], np.cumsum(d)])
    eta[-1] = 1.0
    return eta


def _power_law_A(pe: np.ndarray) -> np.ndarray:
    """Patankar's power-law weighting A(|Pe|) = max(0, (1 - 0.1|Pe|)^5)."""
    return np.maximum(0.0, 1.0 - 0.1 * np.abs(pe)) ** 5


def _build_cell_faces(n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return face positions ``n_f`` (length M-1), node gaps ``dn_c``, and cell widths ``dn_v``."""
    n_f = 0.5 * (n[:-1] + n[1:])
    dn_c = np.diff(n)
    dn_v = np.empty_like(n)
    dn_v[0] = n_f[0] - n[0]
    dn_v[1:-1] = n_f[1:] - n_f[:-1]
    dn_v[-1] = n[-1] - n_f[-1]
    return n_f, dn_c, dn_v


def _streamfunction_at_faces(n: np.ndarray, u: np.ndarray, n_f: np.ndarray) -> np.ndarray:
    """Compute cumulative mass flow rate ``psi(n_f) = int_0^{n_f} u dn``."""
    dn_c = np.diff(n)
    # Cumulative psi at nodes
    psi_n = np.concatenate([[0.0], np.cumsum(0.5 * (u[:-1] + u[1:]) * dn_c)])
    # Midpoint integral from node j to face j+1/2 (linear u on cell [j, j+1])
    u_f = 0.5 * (u[:-1] + u[1:])
    psi_f = psi_n[:-1] + 0.5 * (u[:-1] + u_f) * (n_f - n[:-1])
    return psi_f


def _fv_march_step(
    T_prev: np.ndarray,
    psi_f_prev: np.ndarray,
    psi_f_curr: np.ndarray,
    dn_c_curr: np.ndarray,
    alpha_eff_curr: np.ndarray,
    ds_step: float,
    rho_cp: float,
    thermal_bc: ThermalBC,
    T_wall: float,
    q_wall: float,
    T_edge: float,
) -> tuple[np.ndarray, float]:
    """Advance one conservative Patankar power-law FV energy step."""
    M = len(T_prev)
    # Face conductances D_f = ds * alpha_eff_f / dn_c (length M-1, face between j and j+1)
    alpha_f = 0.5 * (alpha_eff_curr[:-1] + alpha_eff_curr[1:])
    D_f = ds_step * alpha_f / dn_c_curr

    # Mass flux leaving cell j across face j (north face of cell j)
    # Positive when flow moves outward (+eta), i.e., psi decreases downstream
    M_f = -(psi_f_curr - psi_f_prev)
    Pe_f = np.where(D_f > 1e-30, M_f / D_f, np.sign(M_f) * 1e6)
    A_f = _power_law_A(Pe_f)

    # Positive coupling coefficients between cell j and j+1
    c_N = D_f * A_f + np.maximum(-M_f, 0.0)   # multiplies (T_j - T_{j+1}) in eq j
    c_S_next = D_f * A_f + np.maximum(M_f, 0.0)  # multiplies (T_{j+1} - T_j) in eq j+1

    # Cell upstream mass flow rates F_W[j] = psi_{j+1/2}^prev - psi_{j-1/2}^prev
    F_W = np.empty(M)
    F_W[0] = psi_f_prev[0]
    F_W[1:-1] = np.diff(psi_f_prev)
    F_W[-1] = 0.0
    F_W = np.maximum(F_W, 0.0)

    ab = np.zeros((3, M))
    rhs = np.zeros(M)

    # Interior nodes j = 1 .. M-2
    j = np.arange(1, M - 1)
    ab[2, j - 1] = -c_S_next[j - 1]                  # lower diag
    ab[1, j] = F_W[j] + c_N[j] + c_S_next[j - 1]     # main diag
    ab[0, j + 1] = -c_N[j]                           # upper diag
    rhs[j] = F_W[j] * T_prev[j]

    # Wall node j = 0 (half control volume [0, n_f[0]])
    if thermal_bc == "const_temp":
        ab[1, 0] = 1.0
        ab[0, 1] = 0.0
        rhs[0] = T_wall
    else:
        ab[1, 0] = F_W[0] + c_N[0]
        ab[0, 1] = -c_N[0]
        rhs[0] = F_W[0] * T_prev[0] + ds_step * (q_wall / rho_cp)

    # Outer edge node j = M-1 (Dirichlet T = T_edge)
    ab[2, M - 2] = 0.0
    ab[1, M - 1] = 1.0
    rhs[M - 1] = T_edge

    T_curr = solve_banded((1, 1), ab, rhs)

    if thermal_bc == "const_temp":
        # Exact discrete wall heat flux from cell-0 energy balance
        q_w = (rho_cp / ds_step) * (
            (F_W[0] + c_N[0]) * T_curr[0] - c_N[0] * T_curr[1] - F_W[0] * T_prev[0]
        )
    else:
        q_w = q_wall

    # Exact discrete excess-enthalpy flux leaving at outer boundary (node M-2 -> M-1)
    q_outer = rho_cp / ds_step * (
        c_N[-1] * (T_curr[-2] - T_curr[-1]) + M_f[-1] * (T_curr[-2] - T_edge)
    )
    # Discrete cell-weighted enthalpy sum at curr: sum_{j=0}^{M-2} F_E[j] * (T_curr[j] - T_edge)
    F_E = np.empty(M - 1)
    F_E[0] = psi_f_curr[0]
    F_E[1:] = np.diff(psi_f_curr)
    E_curr_disc = float(rho_cp * np.sum(F_E * (T_curr[:-1] - T_edge)))

    return T_curr, float(q_w), float(q_outer), E_curr_disc


def _compute_delta_T99(n: np.ndarray, T: np.ndarray, T_wall: float, T_edge: float) -> float:
    """Compute 99% thermal boundary-layer thickness where (T - T_edge)/(T_wall - T_edge) = 0.01."""
    dT = T_wall - T_edge
    if abs(dT) < 1e-12:
        return 0.0
    theta = (T - T_edge) / dT
    # Locate first crossing below 0.01 from the wall outward
    below = np.where(theta <= 0.01)[0]
    if len(below) == 0:
        return float(n[-1])
    k = int(below[0])
    if k == 0:
        return 0.0
    t0, t1 = float(theta[k - 1]), float(theta[k])
    if abs(t1 - t0) < 1e-15:
        return float(n[k])
    w = (0.01 - t0) / (t1 - t0)
    return float(n[k - 1] + w * (n[k] - n[k - 1]))


def _refine_surface_stations(
    s: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    ue: np.ndarray,
    ds_bl: np.ndarray,
    th_bl: np.ndarray,
    cf: np.ndarray,
    hk: np.ndarray,
    turb: np.ndarray,
    substeps: int = 2,
) -> dict[str, np.ndarray]:
    """Subdivide each panel arc interval linearly for smooth marching."""
    if substeps <= 1 or len(s) < 2:
        return {
            "s": s.copy(), "x": x.copy(), "y": y.copy(),
            "ue": ue.copy(), "ds_bl": ds_bl.copy(), "th_bl": th_bl.copy(),
            "cf": cf.copy(), "hk": hk.copy(), "turb": turb.copy(),
        }
    parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("s", "x", "y", "ue", "ds_bl", "th_bl", "cf", "hk", "turb")
    }
    for i in range(len(s) - 1):
        t = np.linspace(0.0, 1.0, substeps, endpoint=False)
        for key, arr in (
            ("s", s), ("x", x), ("y", y), ("ue", ue),
            ("ds_bl", ds_bl), ("th_bl", th_bl), ("cf", cf), ("hk", hk),
        ):
            parts[key].append(arr[i] + t * (arr[i + 1] - arr[i]))
        # Keep turbulence regime piecewise constant from upstream station (matches mfoil onset)
        parts["turb"].append(np.full(substeps, bool(turb[i]), dtype=bool))
    for key, arr in (
        ("s", s), ("x", x), ("y", y), ("ue", ue),
        ("ds_bl", ds_bl), ("th_bl", th_bl), ("cf", cf), ("hk", hk), ("turb", turb),
    ):
        parts[key].append(np.array([arr[-1]], dtype=arr.dtype))
    return {k: np.concatenate(v) for k, v in parts.items()}


def _compute_outward_normals(x: np.ndarray, y: np.ndarray, is_upper: bool) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit outward surface normals pointing from the airfoil into the fluid.

    Both upper and lower surface arrays run from stagnation (LE) toward TE
    (tangent points roughly toward +x).
    - Upper surface: outward normal is left of tangent: ``(-ty, tx)``
    - Lower surface: outward normal is right of tangent: ``(ty, -tx)``
    """
    dx = np.gradient(x, edge_order=2)
    dy = np.gradient(y, edge_order=2)
    mag = np.maximum(np.hypot(dx, dy), 1e-12)
    tx, ty = dx / mag, dy / mag
    if is_upper:
        return -ty, tx
    return ty, -tx


# ---------------------------------------------------------------------------
# Public core solver for a single prescribed surface
# ---------------------------------------------------------------------------

def solve_thermal_surface(
    *,
    s: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    ue: np.ndarray,
    delta_star: np.ndarray,
    theta: np.ndarray,
    cf: np.ndarray,
    hk: np.ndarray,
    turb: np.ndarray,
    fluid: FluidProperties,
    thermal_bc: ThermalBC = "const_temp",
    T_wall: float = 320.0,
    q_wall: float = 500.0,
    Pr_t: float = 0.85,
    n_eta: int = 160,
    substeps: int = 2,
    is_upper: bool = True,
    stagnation_K: float | None = None,
    include_recovery: bool = False,
    initial_profile: dict[str, Any] | None = None,
    s_origin_offset: float = 0.0,
    subsample_to_input: bool = False,
) -> dict[str, Any]:
    """Solve the 2D thermal boundary layer along one surface from ``s[0]`` to ``s[-1]``.

    All input lengths (``s, x, y, delta_star, theta``) must be in physical meters,
    and ``ue`` in m/s.
    """
    if thermal_bc not in ("const_temp", "const_flux"):
        raise ValueError(f"thermal_bc must be 'const_temp' or 'const_flux', got {thermal_bc!r}.")
    if n_eta < 40:
        raise ValueError("n_eta must be >= 40.")

    s_in = np.asarray(s, dtype=float)
    x_in = np.asarray(x, dtype=float)
    y_in = np.asarray(y, dtype=float)
    ue_in = np.maximum(np.asarray(ue, dtype=float), 0.0)
    ds_in = np.maximum(np.asarray(delta_star, dtype=float), 1e-12)
    th_in = np.maximum(np.asarray(theta, dtype=float), 1e-12)
    cf_in = np.asarray(cf, dtype=float)
    hk_in = np.asarray(hk, dtype=float)
    turb_in = np.asarray(turb, dtype=bool)

    rho_cp = fluid.rho * fluid.cp
    Pr = fluid.Pr
    nu = fluid.nu
    alpha = fluid.alpha
    k_f = fluid.k
    T_inf = fluid.T_inf
    V_inf_sq = float(ue_in.max() ** 2)  # used only if include_recovery=True and not overridden

    # Estimate stagnation velocity gradient K = dUe/ds|_{s=0} if not given
    if stagnation_K is None:
        if s_in[0] > 0.0 and ue_in[0] > 0.0:
            K = float(ue_in[0] / s_in[0])
        elif len(s_in) >= 2 and s_in[1] > s_in[0]:
            K = float((ue_in[1] - ue_in[0]) / (s_in[1] - s_in[0]))
        else:
            K = 0.0
    else:
        K = float(stagnation_K)

    # Optionally insert stagnation node s = 0 when starting from an airfoil stagnation point
    has_stag_node = initial_profile is None and s_in[0] > 1e-12 and K > 0.0
    if has_stag_node:
        # Compute exact Hiemenz stagnation values at s = 0
        hiemenz = _solve_falkner_skan_thermal_exact(beta=1.0, Pr=Pr, thermal_bc="const_temp")
        ell_0 = np.sqrt(nu / K)
        th_0 = hiemenz["mom"] * ell_0
        ds_0 = hiemenz["disp"] * ell_0
        hk_0 = hiemenz["H"]
        s_work = np.concatenate([[0.0], s_in])
        x_work = np.concatenate([[x_in[0]], x_in])
        y_work = np.concatenate([[y_in[0]], y_in])
        ue_work = np.concatenate([[0.0], ue_in])
        ds_work = np.concatenate([[ds_0], ds_in])
        th_work = np.concatenate([[th_0], th_in])
        cf_work = np.concatenate([[0.0], cf_in])
        hk_work = np.concatenate([[hk_0], hk_in])
        turb_work = np.concatenate([[False], turb_in])
    else:
        s_work, x_work, y_work = s_in, x_in, y_in
        ue_work, ds_work, th_work = ue_in, ds_in, th_in
        cf_work, hk_work, turb_work = cf_in, hk_in, turb_in

    ref = _refine_surface_stations(
        s_work, x_work, y_work, ue_work, ds_work, th_work, cf_work, hk_work, turb_work, substeps=substeps
    )
    s_g = ref["s"]
    x_g = ref["x"]
    y_g = ref["y"]
    ue_g = ref["ue"]
    ds_g = ref["ds_bl"]
    th_g = ref["th_bl"]
    cf_g = ref["cf"]
    hk_g = ref["hk"]
    turb_g = ref["turb"]
    N_s = len(s_g)

    # Recovery edge temperature profile (equals T_inf when include_recovery=False)
    if include_recovery:
        r_fac = np.where(turb_g, Pr ** (1.0 / 3.0), np.sqrt(Pr))
        T_edge_g = T_inf + 0.5 * V_inf_sq / fluid.cp - (1.0 - r_fac) * 0.5 * (ue_g ** 2) / fluid.cp
    else:
        T_edge_g = np.full(N_s, T_inf)

    # Compute physically generous domain height H_dom(s) covering BOTH delta and delta_T
    pr_factor = max(1.0, 1.45 / np.sqrt(max(Pr, 1e-3)))
    fs_tbl = _get_fs_table()
    H_raw = np.empty(N_s)
    for i in range(N_s):
        if not turb_g[i]:
            h_use = float(np.clip(hk_g[i], fs_tbl.H_min, fs_tbl.H_max))
            mom_int = float(np.interp(h_use, fs_tbl.H, fs_tbl.mom))
            ell = th_g[i] / max(mom_int, 1e-6)
            delta_est = 7.0 * ell
        else:
            delta_est = max(12.0 * th_g[i], 3.5 * ds_g[i])
        H_raw[i] = max(1e-6, delta_est * pr_factor)
    # Keep domain height smooth and non-decreasing downstream to prevent outer clipping
    H_dom = np.maximum.accumulate(H_raw)

    # Stretched eta mesh: cluster tightly near wall (target y+ < 1 in turbulent high-Re flows)
    d_eta_wall = 2.5e-4 if not np.any(turb_g) else 3.0e-5
    if Pr > 5.0:
        d_eta_wall = min(d_eta_wall, 5.0e-5 / np.sqrt(Pr / 5.0))
    eta = _make_stretched_eta(n_eta, d_eta_wall)

    # Allocate output arrays on refined grid
    n_grid = np.empty((N_s, n_eta))
    u_grid = np.empty((N_s, n_eta))
    T_grid = np.empty((N_s, n_eta))
    alpha_eff_grid = np.empty((N_s, n_eta))
    delta99 = np.empty(N_s)
    delta_T = np.empty(N_s)
    qw_arr = np.empty(N_s)
    Tw_arr = np.empty(N_s)
    sep_mask = np.zeros(N_s, dtype=bool)
    psi_prev = None
    T_prev = None
    E_start_disc = 0.0
    E_end_disc = 0.0
    Q_outer_tot = 0.0

    # Build velocity + eddy-viscosity profiles and march energy equation
    for i in range(N_s):
        n_i = eta * H_dom[i]
        n_grid[i] = n_i
        if not turb_g[i]:
            u_i, d99_i, sep_i = fs_tbl.velocity_profile(hk_g[i], ue_g[i], th_g[i], n_i)
            nu_t_i = np.zeros(n_eta)
            if cf_g[i] <= 0.0 and i > 0:
                sep_i = True
        else:
            u_i, nu_t_i, d99_i, sep_i = _turbulent_profile_and_nut(
                ue_g[i], ds_g[i], th_g[i], cf_g[i], nu, n_i
            )
        u_grid[i] = u_i
        delta99[i] = d99_i
        sep_mask[i] = sep_i
        alpha_eff_i = alpha + nu_t_i / Pr_t
        alpha_eff_grid[i] = alpha_eff_i

        n_f, dn_c, _ = _build_cell_faces(n_i)
        psi_curr = _streamfunction_at_faces(n_i, u_i, n_f)

        if i == 0:
            if initial_profile is not None:
                # Prescribed exact similarity profile (e.g. Blasius flat-plate validation)
                eta_ic = initial_profile["eta_th"]
                th_ic = initial_profile["theta"]
                scale_ic = initial_profile["scale"]
                theta_0 = np.interp(n_i / scale_ic, eta_ic, th_ic, left=1.0, right=0.0)
                if thermal_bc == "const_temp":
                    T_0 = T_edge_g[0] + (T_wall - T_edge_g[0]) * theta_0
                    # Wall heat flux from exact similarity slope at s[0]
                    q_0 = -k_f * (T_wall - T_edge_g[0]) * float(initial_profile["thetad0"]) / scale_ic
                else:
                    # const_flux: -k * dT/dn(0) = q_wall => Tw - Te = q_wall * scale / (-k * thetad0)
                    dT_w0 = q_wall * scale_ic / (-k_f * float(initial_profile["thetad0"]))
                    T_0 = T_edge_g[0] + dT_w0 * theta_0
                    q_0 = q_wall
            else:
                # Exact Hiemenz 2D stagnation-point similarity profile (beta = 1.0)
                hiem = _solve_falkner_skan_thermal_exact(beta=1.0, Pr=Pr, thermal_bc="const_temp")
                ell_0 = np.sqrt(nu / max(K, 1e-12))
                theta_0 = np.interp(n_i / ell_0, hiem["eta_th"], hiem["theta"], left=1.0, right=0.0)
                h_0 = -k_f * float(hiem["thetad0"]) / ell_0
                if thermal_bc == "const_temp":
                    T_0 = T_edge_g[0] + (T_wall - T_edge_g[0]) * theta_0
                    q_0 = h_0 * (T_wall - T_edge_g[0])
                else:
                    dT_w0 = q_wall / h_0
                    T_0 = T_edge_g[0] + dT_w0 * theta_0
                    q_0 = q_wall

            T_grid[0] = T_0
            Tw_arr[0] = float(T_0[0])
            qw_arr[0] = float(q_0)
            delta_T[0] = _compute_delta_T99(n_i, T_0, Tw_arr[0], float(T_edge_g[0]))
            F_0 = np.empty(n_eta - 1)
            F_0[0] = psi_curr[0]
            F_0[1:] = np.diff(psi_curr)
            E_start_disc = float(rho_cp * np.sum(F_0 * (T_0[:-1] - T_edge_g[0])))
            E_end_disc = E_start_disc
            T_prev = T_0
            psi_prev = psi_curr
            continue

        ds_step = float(s_g[i] - s_g[i - 1])
        if ds_step <= 1e-15:
            T_curr = T_prev.copy()
            q_w = qw_arr[i - 1]
        else:
            T_curr, q_w, q_out, E_end_disc = _fv_march_step(
                T_prev=T_prev,
                psi_f_prev=psi_prev,
                psi_f_curr=psi_curr,
                dn_c_curr=dn_c,
                alpha_eff_curr=alpha_eff_i,
                ds_step=ds_step,
                rho_cp=rho_cp,
                thermal_bc=thermal_bc,
                T_wall=T_wall,
                q_wall=q_wall,
                T_edge=float(T_edge_g[i]),
            )
            Q_outer_tot += q_out * ds_step
        T_grid[i] = T_curr
        Tw_arr[i] = float(T_curr[0])
        qw_arr[i] = float(q_w)
        delta_T[i] = _compute_delta_T99(n_i, T_curr, Tw_arr[i], float(T_edge_g[i]))
        T_prev = T_curr
        psi_prev = psi_curr

    # Discrete global energy balance check (exact FV telescope) + independent trapezoidal check
    if not include_recovery:
        Q_in = float(np.sum(qw_arr[1:] * np.diff(s_g)))
        dE_disc = E_end_disc - E_start_disc
        denom_disc = max(abs(Q_in), abs(dE_disc), 1e-12)
        energy_balance_rel_err = abs((Q_in - Q_outer_tot) - dE_disc) / denom_disc

        E_start = float(rho_cp * _TRAPZ(u_grid[0] * (T_grid[0] - T_inf), n_grid[0]))
        E_end = float(rho_cp * _TRAPZ(u_grid[-1] * (T_grid[-1] - T_inf), n_grid[-1]))
        dE_trap = E_end - E_start
        denom_trap = max(abs(Q_in), abs(dE_trap), 1e-12)
        energy_trapz_rel_err = abs(Q_in - dE_trap) / denom_trap
    else:
        energy_balance_rel_err = float("nan")
        energy_trapz_rel_err = float("nan")

    # Derived convective coefficients
    dT_wall = Tw_arr - T_edge_g
    h_arr = np.zeros_like(qw_arr)
    np.divide(qw_arr, dT_wall, out=h_arr, where=np.abs(dT_wall) > 1e-12)
    s_eff = np.maximum(s_g + s_origin_offset, 1e-12)
    Nu_s = h_arr * s_eff / k_f
    Re_s = ue_g * s_eff / nu
    St = np.zeros_like(h_arr)
    np.divide(h_arr, rho_cp * ue_g, out=St, where=ue_g > 1e-9)

    # Enthalpy thickness Delta_2 = int (u/Ue) * ((T - Te)/(Tw - Te)) dn
    delta2 = np.empty(N_s)
    for i in range(N_s):
        if ue_g[i] > 1e-9 and abs(dT_wall[i]) > 1e-12:
            integrand = (u_grid[i] / ue_g[i]) * ((T_grid[i] - T_edge_g[i]) / dT_wall[i])
            delta2[i] = float(_TRAPZ(integrand, n_grid[i]))
        else:
            delta2[i] = 0.0

    # Physical 2D grid coordinates around the airfoil contour
    nx, ny = _compute_outward_normals(x_g, y_g, is_upper=is_upper)
    X_grid = x_g[:, None] + nx[:, None] * n_grid
    Y_grid = y_g[:, None] + ny[:, None] * n_grid

    # Optionally downsample back to original input stations (excluding prepended s=0 if desired)
    if subsample_to_input:
        idx_map = np.searchsorted(s_g, s_in)
        idx_map = np.clip(idx_map, 0, N_s - 1)
    else:
        idx_map = slice(None)

    Q_total = float(_TRAPZ(qw_arr, s_g))
    s_len = float(s_g[-1] - s_g[0])
    h_mean = float(_TRAPZ(h_arr, s_g) / s_len) if s_len > 0 else 0.0

    return {
        "thermal_bc": thermal_bc,
        "s": s_g[idx_map],
        "x": x_g[idx_map],
        "y": y_g[idx_map],
        "Ue": ue_g[idx_map],
        "Cf": cf_g[idx_map],
        "Hk": hk_g[idx_map],
        "turb": turb_g[idx_map],
        "separated_mask": sep_mask[idx_map],
        "T_wall": Tw_arr[idx_map],
        "T_edge": T_edge_g[idx_map],
        "q_wall": qw_arr[idx_map],
        "h": h_arr[idx_map],
        "Nu_s": Nu_s[idx_map],
        "Re_s": Re_s[idx_map],
        "St": St[idx_map],
        "delta99": delta99[idx_map],
        "delta_T": delta_T[idx_map],
        "delta2": delta2[idx_map],
        "n": n_grid[idx_map],
        "u": u_grid[idx_map],
        "T": T_grid[idx_map],
        "X": X_grid[idx_map],
        "Y": Y_grid[idx_map],
        "Q_per_span": Q_total,
        "h_mean": h_mean,
        "T_wall_max": float(np.max(Tw_arr)),
        "T_wall_min": float(np.min(Tw_arr)),
        "stagnation_K": K,
        "energy_balance_rel_err": float(energy_balance_rel_err),
        "energy_trapz_rel_err": float(energy_trapz_rel_err),
    }


# ---------------------------------------------------------------------------
# Public airfoil-level wrapper coupled directly to `mfoil` / web contract
# ---------------------------------------------------------------------------

def solve_airfoil_thermal_bl(
    aero_result: dict[str, Any],
    *,
    chord_m: float = 1.0,
    T_inf: float = 300.0,
    P_inf: float = 101325.0,
    Re: float,
    thermal_bc: ThermalBC = "const_temp",
    T_wall: float = 320.0,
    q_wall: float = 500.0,
    Pr: float | None = None,
    Pr_t: float = 0.85,
    n_eta: int = 160,
    substeps: int = 2,
    include_recovery: bool = False,
) -> dict[str, Any]:
    """Compute thermal boundary layer around both surfaces of a solved airfoil.

    Parameters
    ----------
    aero_result : dict
        Output dictionary from ``airfoil_io.solve_case(...)`` (must be viscous
        and contain ``surfaces.upper`` and ``surfaces.lower``).
    chord_m : float
        Physical chord length in meters (default ``1.0 m``).
    T_inf, P_inf : float
        Freestream static temperature [K] and pressure [Pa].
    Re : float
        Chord Reynolds number used in the ``mfoil`` solve; determines physical
        freestream velocity ``V_inf = Re * nu / chord_m``.
    thermal_bc : {"const_temp", "const_flux"}
        Wall thermal boundary condition.
    T_wall : float
        Constant wall temperature [K] when ``thermal_bc="const_temp"``.
    q_wall : float
        Constant wall heat flux [W/m^2] (positive = heating fluid) when
        ``thermal_bc="const_flux"``.
    Pr : float or None
        Optional Prandtl number override (default air ``~0.708`` at 300 K).
    Pr_t : float
        Turbulent Prandtl number (default ``0.85``).
    n_eta : int
        Number of stretched wall-normal grid nodes (default ``160``).
    substeps : int
        Streamwise subdivisions per panel interval (default ``2``).
    include_recovery : bool
        If ``True``, uses local adiabatic recovery temperature ``T_aw(s)`` at
        the edge (useful for higher subsonic Mach numbers). Default ``False``
        uses uniform ``T_inf`` matching incompressible flat-plate theory.
    """
    if not aero_result.get("converged", False):
        raise ValueError("Cannot compute thermal BL from an unconverged aerodynamic solution.")
    upper_in = aero_result["surfaces"]["upper"]
    lower_in = aero_result["surfaces"]["lower"]
    if not upper_in.get("theta") or not lower_in.get("theta"):
        raise ValueError("Aerodynamic result must be viscous (containing theta, delta_star, Cf, Hk).")

    fluid = FluidProperties.air(T_inf=T_inf, P_inf=P_inf, Pr=Pr)
    V_inf = float(Re) * fluid.nu / float(chord_m)

    # Consistent stagnation velocity gradient K = dUe/ds|_{s=0} averaged across upper & lower
    k_vals = []
    for sd in (upper_in, lower_in):
        s0 = float(sd["s"][0]) * chord_m
        u0 = float(sd["Ue"][0]) * V_inf
        if s0 > 1e-12 and u0 > 0.0:
            k_vals.append(u0 / s0)
    stag_K = float(np.mean(k_vals)) if k_vals else 0.0

    surfaces_out: dict[str, dict[str, Any]] = {}
    for side, sd, is_upper in (("upper", upper_in, True), ("lower", lower_in, False)):
        s_m = np.asarray(sd["s"], dtype=float) * chord_m
        x_m = np.asarray(sd["x"], dtype=float) * chord_m
        y_m = np.asarray(sd["y"], dtype=float) * chord_m
        ue_ms = np.asarray(sd["Ue"], dtype=float) * V_inf
        ds_m = np.asarray(sd["delta_star"], dtype=float) * chord_m
        th_m = np.asarray(sd["theta"], dtype=float) * chord_m
        cf = np.asarray(sd["Cf"], dtype=float)
        hk = np.asarray(sd["Hk"], dtype=float)
        turb = np.array([reg == "turbulent" for reg in sd["regime"]], dtype=bool)

        res = solve_thermal_surface(
            s=s_m,
            x=x_m,
            y=y_m,
            ue=ue_ms,
            delta_star=ds_m,
            theta=th_m,
            cf=cf,
            hk=hk,
            turb=turb,
            fluid=fluid,
            thermal_bc=thermal_bc,
            T_wall=T_wall,
            q_wall=q_wall,
            Pr_t=Pr_t,
            n_eta=n_eta,
            substeps=substeps,
            is_upper=is_upper,
            stagnation_K=stag_K,
            include_recovery=include_recovery,
        )
        res["Nu_c"] = res["h"] * float(chord_m) / fluid.k
        res["x_over_c"] = res["x"] / float(chord_m)
        res["s_over_c"] = res["s"] / float(chord_m)
        surfaces_out[side] = res

    up = surfaces_out["upper"]
    lo = surfaces_out["lower"]
    Q_total = up["Q_per_span"] + lo["Q_per_span"]
    L_total = float((up["s"][-1] - up["s"][0]) + (lo["s"][-1] - lo["s"][0]))
    h_avg = float(
        (_TRAPZ(up["h"], up["s"]) + _TRAPZ(lo["h"], lo["s"])) / max(L_total, 1e-12)
    )
    Nu_c_avg = h_avg * float(chord_m) / fluid.k

    warnings: list[str] = []
    for side in ("upper", "lower"):
        n_sep = int(np.sum(surfaces_out[side]["separated_mask"]))
        if n_sep > 0:
            warnings.append(
                f"{side} surface has {n_sep} separated/LSB stations (Cf<=0 or Hk>{_get_fs_table().H_max:.2f}); "
                "FLARE-like non-negative velocity clamping applied."
            )

    return {
        "airfoil": aero_result["geometry"]["name"],
        "thermal_bc": thermal_bc,
        "chord_m": float(chord_m),
        "Re": float(Re),
        "V_inf": V_inf,
        "T_wall_set": float(T_wall) if thermal_bc == "const_temp" else None,
        "q_wall_set": float(q_wall) if thermal_bc == "const_flux" else None,
        "Pr_t": float(Pr_t),
        "include_recovery": bool(include_recovery),
        "fluid": fluid,
        "geometry": {
            "x_m": np.asarray(aero_result["geometry"]["x"], dtype=float) * chord_m,
            "y_m": np.asarray(aero_result["geometry"]["y"], dtype=float) * chord_m,
        },
        "scalars_aero": dict(aero_result["scalars"]),
        "summary": {
            "Q_upper_W_per_m": up["Q_per_span"],
            "Q_lower_W_per_m": lo["Q_per_span"],
            "Q_total_W_per_m": Q_total,
            "h_mean_W_m2K": h_avg,
            "Nu_c_mean": Nu_c_avg,
            "h_stag_W_m2K": float(0.5 * (up["h"][0] + lo["h"][0])),
            "Nu_c_stag": float(0.5 * (up["Nu_c"][0] + lo["Nu_c"][0])),
            "T_wall_max_K": float(max(up["T_wall_max"], lo["T_wall_max"])),
            "T_wall_min_K": float(min(up["T_wall_min"], lo["T_wall_min"])),
            "energy_err_upper": up["energy_balance_rel_err"],
            "energy_err_lower": lo["energy_balance_rel_err"],
            "energy_trapz_err_upper": up["energy_trapz_rel_err"],
            "energy_trapz_err_lower": lo["energy_trapz_rel_err"],
        },
        "surfaces": surfaces_out,
        "warnings": warnings,
    }


def solve_thermal_from_mfoil(
    M: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper accepting a solved ``mfoil`` instance directly."""
    from airfoil_io import extract_mfoil_result

    aero_res = extract_mfoil_result(M)
    return solve_thermal_bl_from_aero(aero_res, Re=float(M.oper.Re), **kwargs)


def solve_thermal_bl_from_aero(aero_result: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Alias for ``solve_airfoil_thermal_bl``."""
    return solve_airfoil_thermal_bl(aero_result, **kwargs)
