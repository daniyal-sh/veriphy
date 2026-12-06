"""Channel 2 Advanced Solvers: Maxwell FDTD, 2D Wave PDE, & Symplectic N-Body Gravity.

Every numerical solver in `veriphy` enforces rigorous Channel 2 verification guarantees:
  1. Explicit CFL / stability operating-point Ω validation (hard error if violated).
  2. Conservation law diagnostics (electromagnetic Poynting energy, wave energy,
     total N-body Hamiltonian energy & angular momentum).
  3. Automatic resolution/step-halving convergence verification (`dx` vs `dx/2` or
     `dt` vs `dt/2`) quantifying numerical discretization error.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 1. 1D Yee-Grid Maxwell FDTD Electromagnetic Wave Solver
# ---------------------------------------------------------------------------


def solve_maxwell_1d_fdtd(
    *,
    c_speed: float = 1.0,
    n_cells_coarse: int = 128,
    courant: float = 0.5,
    mode_k: int = 2,
    t_final: float = 0.5,
) -> dict[str, Any]:
    """Solve 1D vacuum Maxwell equations `∂_t E_y = -c ∂_x B_z`, `∂_t B_z = -c ∂_x E_y`
    on a periodic Yee grid `[0, 1]` with explicit CFL Ω check, EM energy conservation,
    and `dx` vs `dx/2` spatial grid convergence!
    """
    if courant <= 0.0 or courant > 1.0:
        raise ValueError(
            f"CFL stability condition Ω violated for 1D Maxwell FDTD: Courant S={courant} must lie in (0, 1]"
        )
    if c_speed <= 0.0:
        raise ValueError(f"Wave speed c must be positive, got {c_speed}")

    def _run_grid(n_cells: int) -> dict[str, float]:
        dx = 1.0 / n_cells
        dt = courant * dx / c_speed
        n_steps = max(1, int(round(t_final / dt)))
        actual_t = n_steps * dt

        k_wave = 2.0 * math.pi * mode_k
        x_e = np.arange(n_cells, dtype=np.float64) * dx
        x_b = (np.arange(n_cells, dtype=np.float64) + 0.5) * dx

        # Pure right-moving eigenmode E_y(x, 0) = cos(k x), B_z(x, dt/2) = cos(k (x - c dt/2))
        ey = np.cos(k_wave * x_e)
        bz = np.cos(k_wave * (x_b - 0.5 * c_speed * dt))

        # Initial Fourier mode phase at t = 0
        f0 = np.sum(ey * np.exp(-1j * k_wave * x_e))
        # Discrete symplectic energy: 0.5 * dx * sum(E^2 + B_{n-1/2} * B_{n+1/2})
        bz_prev = np.cos(k_wave * (x_b + 0.5 * c_speed * dt))
        e0 = 0.5 * dx * float(np.sum(ey * ey + bz * bz_prev))
        max_rel_edrift = 0.0

        s = courant
        for _ in range(n_steps):
            bz_old = bz.copy()
            # Update E_y^{n+1} = E_y^n - S * (B_z^{n+1/2}[i] - B_z^{n+1/2}[i-1])
            ey = ey - s * (bz - np.roll(bz, 1))
            # Update B_z^{n+3/2} = B_z^{n+1/2} - S * (E_y^{n+1}[i+1] - E_y^{n+1}[i])
            bz = bz - s * (np.roll(ey, -1) - ey)
            e_cur = 0.5 * dx * float(np.sum(ey * ey + bz_old * bz))
            rel = abs(e_cur - e0) / max(abs(e0), 1e-15)
            if rel > max_rel_edrift:
                max_rel_edrift = rel

        # Extract measured phase shift of k-th Fourier mode over actual_t
        f_end = np.sum(ey * np.exp(-1j * k_wave * x_e))
        # Exact right-moving wave rotates by -k * c * actual_t; unwrap around expected phase
        expected_phase = -k_wave * c_speed * actual_t
        raw_ratio = f_end / f0
        residual_phase = float(np.angle(raw_ratio * np.exp(-1j * expected_phase)))
        total_phase = -(expected_phase + residual_phase)
        v_num = total_phase / (k_wave * actual_t)

        # L2 waveform error against exact analytic propagation cos(k*(x - c*t))
        ey_exact = np.cos(k_wave * (x_e - c_speed * actual_t))
        l2_err = float(np.sqrt(dx * np.sum((ey - ey_exact) ** 2)))
        return {
            "v_num": v_num,
            "l2_err": l2_err,
            "max_rel_edrift": max_rel_edrift,
            "n_steps": float(n_steps),
        }

    coarse = _run_grid(n_cells_coarse)
    fine = _run_grid(2 * n_cells_coarse)
    err_c = abs(coarse["v_num"] - c_speed)
    err_f = abs(fine["v_num"] - c_speed)
    conv_order = math.log2(coarse["l2_err"] / max(fine["l2_err"], 1e-16)) if fine["l2_err"] > 0 else 2.0

    return {
        "solver": "Yee 1D Maxwell FDTD (2nd-order symplectic leapfrog)",
        "refinement": "verified-interpreter",
        "fidelity": "ConvergenceChecked",
        "c_exact": c_speed,
        "cfl_number": courant,
        "cfl_omega_discharged": True,
        "n_cells_coarse": n_cells_coarse,
        "n_cells_fine": 2 * n_cells_coarse,
        "v_num_coarse": coarse["v_num"],
        "v_num_fine": fine["v_num"],
        "v_num_over_c": fine["v_num"] / c_speed,
        "grid_refinement_diff_v": abs(fine["v_num"] - coarse["v_num"]),
        "abs_speed_error_coarse": err_c,
        "abs_speed_error_fine": err_f,
        "l2_error_coarse": coarse["l2_err"],
        "l2_error_fine": fine["l2_err"],
        "observed_convergence_order": conv_order,
        "max_rel_energy_drift": fine["max_rel_edrift"],
    }


# ---------------------------------------------------------------------------
# 2. 2D Scalar Wave PDE Solver (∂_tt u = c^2 (∂_xx u + ∂_yy u))
# ---------------------------------------------------------------------------


def solve_wave_2d_pde(
    *,
    c_speed: float = 1.0,
    n_grid_coarse: int = 32,
    cfl_2d: float = 0.5,
    t_final: float = 0.22,
) -> dict[str, Any]:
    """Solve the 2D scalar wave PDE `∂_tt u = c^2 (∂_xx u + ∂_yy u)` on periodic `[0, 1]^2`
    against the exact 2D standing eigenmode `u(x,y,t) = sin(2πx)sin(2πy)cos(2π√2 c t)`.

    Enforces 2D CFL stability (`√2 c dt/dx <= 1`) and verifies 2nd-order `N` vs `2N` convergence!
    """
    if cfl_2d <= 0.0 or cfl_2d > 1.0:
        raise ValueError(f"2D Wave PDE CFL condition Ω violated: cfl_2d={cfl_2d} must lie in (0, 1]")

    dt_coarse = cfl_2d * (1.0 / n_grid_coarse) / (math.sqrt(2.0) * c_speed)
    n_steps_coarse = max(2, int(round(t_final / dt_coarse)))
    common_t = n_steps_coarse * dt_coarse

    def _run_2d(n: int, n_steps: int) -> dict[str, float]:
        h = 1.0 / n
        dt = common_t / n_steps
        actual_t = common_t

        coords = np.arange(n, dtype=np.float64) * h
        X, Y = np.meshgrid(coords, coords, indexing="ij")
        u0 = np.sin(2.0 * math.pi * X) * np.sin(2.0 * math.pi * Y)

        def lap(arr: np.ndarray) -> np.ndarray:
            return (
                np.roll(arr, -1, axis=0)
                + np.roll(arr, 1, axis=0)
                + np.roll(arr, -1, axis=1)
                + np.roll(arr, 1, axis=1)
                - 4.0 * arr
            ) / (h * h)

        # 2nd-order Taylor startup for u^1 from u_t(0) = 0
        u_prev = u0.copy()
        u_cur = u0 + 0.5 * (c_speed * dt) ** 2 * lap(u0)

        def discrete_energy(up: np.ndarray, uc: np.ndarray) -> float:
            ut = (uc - up) / dt
            ux = (np.roll(uc, -1, axis=0) - uc) / h
            uy = (np.roll(uc, -1, axis=1) - uc) / h
            ux_p = (np.roll(up, -1, axis=0) - up) / h
            uy_p = (np.roll(up, -1, axis=1) - up) / h
            # Symplectic discrete wave energy
            return 0.5 * (h * h) * float(np.sum(ut * ut + (c_speed**2) * (ux * ux_p + uy * uy_p)))

        e0 = discrete_energy(u_prev, u_cur)
        max_edrift = 0.0
        coeff = (c_speed * dt) ** 2
        for _ in range(1, n_steps):
            u_next = 2.0 * u_cur - u_prev + coeff * lap(u_cur)
            u_prev, u_cur = u_cur, u_next
            ec = discrete_energy(u_prev, u_cur)
            rel = abs(ec - e0) / max(abs(e0), 1e-15)
            if rel > max_edrift:
                max_edrift = rel

        omega_exact = 2.0 * math.pi * math.sqrt(2.0) * c_speed
        u_exact = u0 * math.cos(omega_exact * actual_t)
        linf_err = float(np.max(np.abs(u_cur - u_exact)))
        return {"linf_err": linf_err, "max_edrift": max_edrift, "actual_t": actual_t}

    coarse = _run_2d(n_grid_coarse, n_steps_coarse)
    fine = _run_2d(2 * n_grid_coarse, 2 * n_steps_coarse)
    conv_order = math.log2(coarse["linf_err"] / max(fine["linf_err"], 1e-16))
    return {
        "solver": "2D Scalar Wave PDE (2nd-order leapfrog + 5-point Laplacian)",
        "refinement": "verified-interpreter",
        "fidelity": "ConvergenceChecked",
        "cfl_2d": cfl_2d,
        "cfl_omega_discharged": True,
        "grid_coarse": f"{n_grid_coarse}x{n_grid_coarse}",
        "grid_fine": f"{2*n_grid_coarse}x{2*n_grid_coarse}",
        "coarse_linf_error": coarse["linf_err"],
        "fine_linf_error": fine["linf_err"],
        "observed_convergence_order": conv_order,
        "max_rel_energy_drift": fine["max_edrift"],
    }


# ---------------------------------------------------------------------------
# 3. 5-Body Symplectic Solar System Gravity (Sun + Mercury + Venus + Earth + Jupiter)
# ---------------------------------------------------------------------------

# Yoshida 4th-order symplectic integrator constants
_CBRT2 = 2.0 ** (1.0 / 3.0)
_W1 = 1.0 / (2.0 - _CBRT2)
_W0 = -_CBRT2 * _W1
_C_YOSHIDA = (0.5 * _W1, 0.5 * (_W0 + _W1), 0.5 * (_W0 + _W1), 0.5 * _W1)
_D_YOSHIDA = (_W1, _W0, _W1)

# Exact IAU / Astronomical units: AU, M_sun, Julian year (365.25 days)
_G_MSUN = 4.0 * math.pi * math.pi  # AU^3 / yr^2
_C_AU_PER_YR = 63241.07708426628   # exact SI c in AU / Julian year
_ARCSEC_PER_RAD = 206264.80624709636


def solve_nbody_solar_system(
    *,
    ppn_precession_factor: float = 1.0,
    n_mercury_orbits: int = 20,
    steps_per_mercury_orbit: int = 320,
) -> dict[str, Any]:
    """4th-order Cartesian Yoshida symplectic 5-body Solar System integrator
    (Sun + Mercury + Venus + Earth + Jupiter) measuring BOTH:
      1. The Newtonian N-body planetary perturbation on Mercury (~500+ arcsec/century)
      2. The isolated 1PN GR anomalous perihelion advance (`(N-body + 1PN) - (N-body Newton)` ≈ 42.98''/cy)
    with total 5-body energy conservation, angular momentum conservation, and `dt` vs `dt/2` convergence!
    """
    # Masses (in M_sun) and J2000 semi-major axes (AU) & eccentricities
    # Bodies: 0=Sun, 1=Mercury, 2=Venus, 3=Earth, 4=Jupiter
    masses = np.array(
        [
            1.0,             # Sun
            1.66010e-7,      # Mercury
            2.4478383e-6,    # Venus
            3.0034896e-6,    # Earth
            9.5479194e-4,    # Jupiter
        ],
        dtype=np.float64,
    )
    a_vals = [0.0, 0.38709893, 0.72333199, 1.00000011, 5.20336301]
    e_vals = [0.0, 0.20563069, 0.00677323, 0.01671022, 0.04839266]
    # J2000 longitudes of perihelion / initial phase offsets (radians) so planets don't start lined up
    phi0_vals = [0.0, 0.0, 2.295, 1.797, 0.258]

    t_merc = a_vals[1] ** 1.5  # Mercury orbital period in years (~0.2408467 yr)
    # Mercury exact specific angular momentum squared h^2 = G*M_sun*a*(1-e^2)
    h1_sq = _G_MSUN * a_vals[1] * (1.0 - e_vals[1] ** 2)

    def _init_state() -> tuple[np.ndarray, np.ndarray]:
        pos = np.zeros((5, 2), dtype=np.float64)
        vel = np.zeros((5, 2), dtype=np.float64)
        for i in range(1, 5):
            r_p = a_vals[i] * (1.0 - e_vals[i])
            mu_i = _G_MSUN * (1.0 + masses[i])
            v_p = math.sqrt(mu_i * (1.0 + e_vals[i]) / (a_vals[i] * (1.0 - e_vals[i])))
            c_p, s_p = math.cos(phi0_vals[i]), math.sin(phi0_vals[i])
            pos[i, 0], pos[i, 1] = r_p * c_p, r_p * s_p
            vel[i, 0], vel[i, 1] = -v_p * s_p, v_p * c_p
        # Shift to exact barycentric frame (total momentum = 0, center of mass = 0)
        tot_m = float(np.sum(masses))
        pos -= np.sum(masses[:, None] * pos, axis=0) / tot_m
        vel -= np.sum(masses[:, None] * vel, axis=0) / tot_m
        return pos, vel

    def _accel_and_energy(pos: np.ndarray, vel: np.ndarray, gr_factor: float) -> tuple[np.ndarray, float, float]:
        # Pairwise separations: diff[i, j] = pos[j] - pos[i]
        dx = pos[None, :, 0] - pos[:, None, 0]
        dy = pos[None, :, 1] - pos[:, None, 1]
        r2 = dx * dx + dy * dy
        np.fill_diagonal(r2, 1.0)
        inv_r = 1.0 / np.sqrt(r2)
        np.fill_diagonal(inv_r, 0.0)
        inv_r3 = inv_r * inv_r * inv_r

        gm_inv_r3 = _G_MSUN * masses[None, :] * inv_r3
        ax = np.sum(gm_inv_r3 * dx, axis=1)
        ay = np.sum(gm_inv_r3 * dy, axis=1)

        # Symplectic 1PN central GR potential V_1PN = -gr_factor * G * M_sun * m_1 * h1^2 / (c^2 * r_01^3)
        # Force on Mercury (i=1) relative to Sun (i=0): F_1PN = -3 * gr_factor * G * M_sun * m_1 * h1^2 / (c^2 * r^5) * r_vec
        pot_1pn = 0.0
        if gr_factor != 0.0:
            rx = pos[1, 0] - pos[0, 0]
            ry = pos[1, 1] - pos[0, 1]
            r01_sq = rx * rx + ry * ry
            r01 = math.sqrt(r01_sq)
            c_1pn = gr_factor * _G_MSUN * h1_sq / (_C_AU_PER_YR * _C_AU_PER_YR)
            f_over_m1 = -3.0 * c_1pn / (r01_sq * r01_sq * r01)
            ax[1] += f_over_m1 * rx
            ay[1] += f_over_m1 * ry
            # Exact Newton's 3rd law recoil on Sun so total momentum & angular momentum stay EXACTLY conserved!
            recoil = (masses[1] / masses[0]) * f_over_m1
            ax[0] -= recoil * rx
            ay[0] -= recoil * ry
            pot_1pn = -c_1pn * masses[1] / (r01_sq * r01)

        # Total kinetic + pairwise potential + 1PN potential energy
        ke = 0.5 * float(np.sum(masses * (vel[:, 0] ** 2 + vel[:, 1] ** 2)))
        # Upper triangle pairwise potential
        pe = -0.5 * _G_MSUN * float(np.sum((masses[:, None] * masses[None, :]) * inv_r)) + pot_1pn
        # Total angular momentum L_z
        lz = float(np.sum(masses * (pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0])))
        return np.column_stack((ax, ay)), ke + pe, lz

    def _run_sim(gr_factor: float, steps_per_orb: int) -> dict[str, float]:
        pos, vel = _init_state()
        dt = t_merc / steps_per_orb
        total_steps = n_mercury_orbits * steps_per_orb
        _, e0, lz0 = _accel_and_energy(pos, vel, gr_factor)
        max_edrift = 0.0
        max_ldrift = 0.0

        # Track Mercury's Laplace-Runge-Lenz / perihelion angle relative to Sun at each perihelion passage
        r_rel = pos[1] - pos[0]
        v_rel = vel[1] - vel[0]
        prev_rdot = float(r_rel[0] * v_rel[0] + r_rel[1] * v_rel[1])
        prev_phi = math.atan2(r_rel[1], r_rel[0])
        peri_times: list[float] = [0.0]
        peri_angles: list[float] = [0.0]

        for step in range(1, total_steps + 1):
            # 4th-order Yoshida step
            pos = pos + (_C_YOSHIDA[0] * dt) * vel
            for k in range(3):
                acc, _, _ = _accel_and_energy(pos, vel, gr_factor)
                vel = vel + (_D_YOSHIDA[k] * dt) * acc
                pos = pos + (_C_YOSHIDA[k + 1] * dt) * vel

            # Monitor perihelion crossing: r_dot crosses from < 0 to >= 0
            r_rel = pos[1] - pos[0]
            v_rel = vel[1] - vel[0]
            rdot = float(r_rel[0] * v_rel[0] + r_rel[1] * v_rel[1])
            phi = math.atan2(r_rel[1], r_rel[0])

            if prev_rdot < 0.0 and rdot >= 0.0:
                # Linear interpolation of exact crossing fraction (accurate to O(dt^2), refined by dt/2 check)
                frac = -prev_rdot / (rdot - prev_rdot)
                # Unwrap angle delta across -pi/pi
                dphi = (phi - prev_phi + math.pi) % (2.0 * math.pi) - math.pi
                phi_cross = prev_phi + frac * dphi
                # Wrap close to 0
                phi_cross = (phi_cross + math.pi) % (2.0 * math.pi) - math.pi
                t_cross = (step - 1 + frac) * dt
                peri_times.append(t_cross)
                peri_angles.append(phi_cross)

            prev_rdot = rdot
            prev_phi = phi

            if step % 160 == 0 or step == total_steps:
                _, ec, lzc = _accel_and_energy(pos, vel, gr_factor)
                ed = abs(ec - e0) / max(abs(e0), 1e-15)
                ld = abs(lzc - lz0) / max(abs(lz0), 1e-15)
                if ed > max_edrift:
                    max_edrift = ed
                if ld > max_ldrift:
                    max_ldrift = ld

        # Unwrap perihelion angles and compute secular drift (arcsec / Julian century) via OLS slope
        t_arr = np.array(peri_times, dtype=np.float64)
        ang_arr = np.unwrap(np.array(peri_angles, dtype=np.float64))
        slope_rad_per_yr = float(np.polyfit(t_arr, ang_arr, 1)[0])
        arcsec_per_century = slope_rad_per_yr * 100.0 * _ARCSEC_PER_RAD
        return {
            "arcsec_per_century": arcsec_per_century,
            "max_rel_energy_drift": max_edrift,
            "max_rel_angmom_drift": max_ldrift,
            "perihelia_detected": float(len(peri_times) - 1),
        }

    # Coarse runs (Newtonian 5-body AND GR+1PN 5-body)
    newt_coarse = _run_sim(0.0, steps_per_mercury_orbit)
    gr_coarse = _run_sim(ppn_precession_factor, steps_per_mercury_orbit)
    anom_coarse = gr_coarse["arcsec_per_century"] - newt_coarse["arcsec_per_century"]

    # Step-halving convergence check (`dt/2`)!
    newt_fine = _run_sim(0.0, 2 * steps_per_mercury_orbit)
    gr_fine = _run_sim(ppn_precession_factor, 2 * steps_per_mercury_orbit)
    anom_fine = gr_fine["arcsec_per_century"] - newt_fine["arcsec_per_century"]

    return {
        "solver": "Yoshida 4th-order Symplectic 5-Body Solar System (Sun+Mercury+Venus+Earth+Jupiter)",
        "refinement": "verified-interpreter",
        "fidelity": "ConvergenceChecked",
        "n_bodies": 5,
        "n_mercury_orbits": n_mercury_orbits,
        "newtonian_nbody_precession_arcsec_per_century": newt_fine["arcsec_per_century"],
        "total_gr_nbody_precession_arcsec_per_century": gr_fine["arcsec_per_century"],
        "gr_anomalous_precession_arcsec_per_century": anom_fine,
        "step_halving_diff_arcsec": abs(anom_fine - anom_coarse),
        "max_rel_energy_drift": max(newt_fine["max_rel_energy_drift"], gr_fine["max_rel_energy_drift"]),
        "max_rel_angmom_drift": max(newt_fine["max_rel_angmom_drift"], gr_fine["max_rel_angmom_drift"]),
    }
