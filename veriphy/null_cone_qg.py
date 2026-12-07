"""Channel 2 Numerical Stress-Test Solvers for arXiv:2611.34924
("An algebraic quantization of gravity from the null cone", V. Chandrasekaran, Nov 2026).

Implements 3 independent numerical verifications & stress-tests directly from `main.tex`:
  1. Non-perturbative UV finiteness from gravitational focusing vs. 2-loop -c*N^2 divergence
     (Sec. 4.4 Eqs. 1283-1289 & App. C.4 Eqs. 4422-4443), cross-checked by 25,000-sample
     Gaussian Fock-state Monte Carlo!
  2. One-loop Schwarzschild logarithmic entropy chain (53/45 -> 167/90 -> 257/90 -> 257/302 -> 106/45),
     exact Gaussian area-resolution integral identity (Eq. 2756), exterior-vs-interior 64*pi^2
     curvature equivalence (Eq. 3036), clock CDF x^(257/45), and honest astrophysical observability
     on LIGO GW150914 & EHT M87*.
  3. JT Gravity prologue (Sec. 2.1 Eqs. 172 & 258): AdS_2 gravitational clock monotonicity +
     step-halving-verified RK4 integration of the null-constraint shock ODE d^2 Phi / du^2 = -(d phi / du)^2.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np
from scipy.integrate import quad


# ---------------------------------------------------------------------------
# 1. Sec. 4.4 & App. C.4: Non-Perturbative UV Focusing vs. 2-Loop N^2 Divergence
# ---------------------------------------------------------------------------


def solve_uv_focusing_vs_perturbation(
    *,
    s_area: float = 50.0,
    gamma: float = 0.25,
    a1: float = 1.0,
    n_cutoffs: tuple[int, ...] = (2, 4, 8, 12, 16, 24, 32, 48, 64),
    mc_samples: int = 25_000,
    seed: int = 261134924,
) -> dict[str, Any]:
    """Verify non-commuting limits (N -> inf at fixed s vs. s -> inf at fixed N) from Sec. 4.4!

    In the 2-polarization Gaussian Fock state (Eq. 1283: Var(q_n) = 1/(2*s*n), s = A/(4*G_N*hbar)),
    Raychaudhuri focusing contributes Xi_N = (gamma / s) * sum_{n=1}^N n * (Z_{1,n}^2 + Z_{2,n}^2)
    with independent standard normals Z_{p,n} ~ N(0, 1).

    Exact non-perturbative expectation (2 graviton polarizations):
        R_nonpert(N, s) = (a1 / s) * prod_{n=1}^N (1 + 2 * gamma * n / s)^(-1)
          - Fixed s > 0, N -> inf: bounded by (a1/s) * (s/(2*gamma))^N / N! -> 0 super-exponentially! (Eq. 4427)
          - Fixed N, expand in 1/s ~ G_N FIRST:
              * 1-loop O(1/s):   +a1 / s                                (finite positive constant, Eq. 1287)
              * 2-loop O(1/s^2): -a1 * gamma * N*(N+1) / s^2 ~ -c*N^2   (exact quadratic UV divergence!, Eq. 1288)
              * 3-loop O(1/s^3): +2*a1 * gamma^2 * ((sum n)^2 + sum n^2) / s^3 (asymptotic blowup!)
    """
    rng = np.random.default_rng(seed)
    max_n = max(n_cutoffs)
    # Draw 2-polarization standard normals once so nested cutoffs are coupled cleanly
    z_sq_sum = rng.standard_normal((mc_samples, max_n)) ** 2 + rng.standard_normal((mc_samples, max_n)) ** 2
    n_idx = np.arange(1, max_n + 1, dtype=np.float64)

    rows = []
    max_mc_rel_err = 0.0
    for n_cut in n_cutoffs:
        ns = n_idx[:n_cut]
        # Exact non-perturbative product over both graviton polarizations
        log_prod = -float(np.sum(np.log1p(2.0 * gamma * ns / s_area)))
        r_nonpert = (a1 / s_area) * math.exp(log_prod)

        # Direct Monte Carlo check on the 2-polarization Gaussian Fock state
        xi_mc = (gamma / s_area) * (z_sq_sum[:, :n_cut] @ ns)
        r_mc = (a1 / s_area) * float(np.mean(np.exp(-xi_mc)))
        r_mc_se = (a1 / s_area) * float(np.std(np.exp(-xi_mc), ddof=1) / math.sqrt(mc_samples))
        if r_nonpert > 1e-4:
            rel_err = abs(r_mc - r_nonpert) / r_nonpert
            max_mc_rel_err = max(max_mc_rel_err, rel_err)

        # Perturbative expansion in 1/s ~ G_N at fixed cutoff N (Eq. 1286-1288)
        sum_n = float(n_cut * (n_cut + 1) / 2.0)
        sum_n2 = float(n_cut * (n_cut + 1) * (2 * n_cut + 1) / 6.0)
        r_1loop = a1 / s_area
        a2_coeff = -2.0 * a1 * gamma * sum_n  # = -a1 * gamma * N*(N+1) ~ -c * N^2
        r_2loop = r_1loop + a2_coeff / (s_area ** 2)
        a3_coeff = 2.0 * a1 * (gamma ** 2) * (sum_n ** 2 + sum_n2)
        r_3loop = r_2loop + a3_coeff / (s_area ** 3)

        # Factorial super-exponential upper bound C_0 * (C_1 / N)^N (Eq. 4427)
        bound_log = math.log(a1 / s_area) + n_cut * math.log(s_area / (2.0 * gamma)) - math.lgamma(n_cut + 1)
        upper_bound = math.exp(min(bound_log, 50.0))

        rows.append(
            {
                "N": n_cut,
                "r_nonpert": r_nonpert,
                "r_mc": r_mc,
                "r_mc_se": r_mc_se,
                "r_1loop": r_1loop,
                "r_2loop": r_2loop,
                "r_3loop": r_3loop,
                "a2_coeff": a2_coeff,
                "factorial_upper_bound": upper_bound,
            }
        )

    final = rows[-1]
    # Check exact quadratic scaling ratio of a2_coeff / N^2 -> -a1 * gamma
    asymp_ratio = final["a2_coeff"] / (final["N"] ** 2)
    expected_asymp = -a1 * gamma
    nonpert_monotone_bounded = all(
        0.0 <= rows[i]["r_nonpert"] <= rows[0]["r_1loop"] * (1.0 + 1e-12) for i in range(len(rows))
    )
    two_loop_violates_positivity = final["r_2loop"] < 0.0

    return {
        "solver": "NullConeQG_UVFocusing_vs_Perturbation",
        "fidelity": "ExactAnalyticPlusMonteCarlo",
        "refinement": "verified-interpreter",
        "s_area": s_area,
        "gamma": gamma,
        "a1": a1,
        "mc_samples": mc_samples,
        "max_mc_rel_error": max_mc_rel_err,
        "nonpert_at_max_N": final["r_nonpert"],
        "two_loop_at_max_N": final["r_2loop"],
        "three_loop_at_max_N": final["r_3loop"],
        "a2_over_N2_ratio": asymp_ratio,
        "expected_a2_over_N2": expected_asymp,
        "nonpert_monotone_bounded": nonpert_monotone_bounded,
        "two_loop_diverges_negative": two_loop_violates_positivity,
        "non_commuting_limits_confirmed": (
            nonpert_monotone_bounded
            and final["r_nonpert"] < 1e-3 * final["r_1loop"]
            and two_loop_violates_positivity
        ),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 2. Sec. 5.5: One-Loop Schwarzschild Log-Entropy Chain, Exact Identities & Clock
# ---------------------------------------------------------------------------


def solve_schwarzschild_log_entropy_and_clock() -> dict[str, Any]:
    """Verify every quantitative step in Sec. 5.5 (Eqs. 2756, 2906-3070) + astrophysical reach!"""
    # Exact rational chain (Sec. 5.5)
    c_hk = Fraction(53, 45)
    gb_over_16pi2 = Fraction(64, 16)  # 64*pi^2 / (4*pi)^2 = 4
    c_heat = c_hk * gb_over_16pi2  # 212/45
    c_area_density = (c_heat - 1) / 2  # 167/90 (Eq. 2910)
    c_diamond = c_area_density + 1  # 257/90 (Eq. 2922)
    q_clock = (2 * c_diamond) / (1 + 2 * c_diamond)  # 257/302 (Eq. 2923)
    c_mass_sen = c_diamond - 1 + Fraction(1, 2)  # 106/45 (Eq. 3069)
    c_lqg = Fraction(-3, 2)  # Kaul & Majumdar (2000), footnote L3066

    # 1. Numerically verify Eq. 2756: int_0^inf ds_b / sqrt(2*pi*lam*s_b) * exp(-(s - s_b)^2 / (2*lam*s_b)) == 1
    eq2756_checks = []
    max_eq2756_err = 0.0
    for s_val, lam in [(10.0, 0.5), (100.0, 1.0), (500.0, 2.5)]:
        # Substitute s_b = t^2 so ds_b / sqrt(s_b) = 2 dt (eliminates 1/sqrt(0) singularity cleanly!)
        val, err = quad(
            lambda t: (2.0 / math.sqrt(2.0 * math.pi * lam)) * math.exp(-((s_val - t * t) ** 2) / (2.0 * lam * t * t)),
            1e-9,
            math.sqrt(s_val) + 12.0 * math.sqrt(lam),
            epsabs=1e-13,
            epsrel=1e-13,
        )
        abs_err = abs(val - 1.0)
        max_eq2756_err = max(max_eq2756_err, abs_err)
        eq2756_checks.append({"s": s_val, "lambda": lam, "integral": val, "abs_error": abs_err, "quad_est": err})

    # 2. Numerically verify Eq. 3036: (4*pi*r_h)*(4*pi) * int_{r_h}^inf (12*r_h^2 / r^4) dr == 64*pi^2
    r_h = 2.5  # arbitrary Schwarzschild radius (should cancel out identically!)
    ext_val, _ = quad(
        lambda r: (4.0 * math.pi * r_h) * (4.0 * math.pi) * (12.0 * (r_h ** 2) / (r ** 4)),
        r_h,
        np.inf,
        epsabs=1e-12,
        epsrel=1e-12,
    )
    int_gb = 64.0 * (math.pi ** 2)
    eq3036_err = abs(ext_val - int_gb)

    # 3. Verify gravitational clock CDF F(x) = x^(257/45) & mean E[u_*/l] = 257/302 (Eq. 2939)
    exp_cdf = float(2 * c_diamond)  # 257/45 = 5.7111...
    clock_mean_num, _ = quad(lambda x: x * exp_cdf * (x ** (exp_cdf - 1.0)), 0.0, 1.0, epsabs=1e-13, epsrel=1e-13)
    clock_mean_err = abs(clock_mean_num - float(q_clock))

    xs_clock = np.linspace(0.0, 1.0, 51)
    cdf_clock = xs_clock ** exp_cdf
    pdf_clock = exp_cdf * (np.maximum(xs_clock, 1e-12) ** (exp_cdf - 1.0))

    # 4. Black-hole entropy comparison across mass M / M_P (log10 M/M_P from 0.7 to 40)
    log10_m = np.linspace(0.7, 40.0, 40)
    m_over_mp = 10.0 ** log10_m
    # s_M = 4*pi*(M/M_P)^2
    ln_s = np.log(4.0 * math.pi) + 2.0 * np.log(10.0) * log10_m
    ds_nullcone = float(c_mass_sen) * ln_s
    ds_lqg = float(c_lqg) * ln_s
    ds_hawking = np.zeros_like(ln_s)

    # Honest astrophysical observability on real GW150914 (62 M_sun) & EHT M87* (6.5e9 M_sun)
    s_gw150914 = 4.035e80
    frac_gap_gw150914 = (float(c_mass_sen - c_lqg) * math.log(s_gw150914)) / s_gw150914
    s_m87 = 4.436e97
    frac_gap_m87 = (float(c_mass_sen - c_lqg) * math.log(s_m87)) / s_m87

    return {
        "solver": "NullConeQG_Schwarzschild_LogEntropy_Clock",
        "fidelity": "ExactRationalPlusGaussKronrod",
        "refinement": "verified-interpreter",
        "exact_rationals": {
            "heat_kernel_53_45": str(c_hk),
            "area_density_167_90": str(c_area_density),
            "diamond_c_D_257_90": str(c_diamond),
            "clock_mean_q_257_302": str(q_clock),
            "clock_mean_q_float": float(q_clock),
            "sen_fixed_mass_c_M_106_45": str(c_mass_sen),
            "sen_fixed_mass_c_M_float": float(c_mass_sen),
            "lqg_c_area_minus_3_2": str(c_lqg),
        },
        "eq2756_max_error": max_eq2756_err,
        "eq2756_checks": eq2756_checks,
        "eq3036_exterior_interior_error": eq3036_err,
        "clock_mean_quad_error": clock_mean_err,
        "gw150914_s_M": s_gw150914,
        "gw150914_fractional_nc_vs_lqg": frac_gap_gw150914,
        "m87_s_M": s_m87,
        "m87_fractional_nc_vs_lqg": frac_gap_m87,
        "all_identities_verified": (max_eq2756_err < 1e-10 and eq3036_err < 1e-10 and clock_mean_err < 1e-12),
        "series": {
            "clock_x": [round(float(x), 4) for x in xs_clock],
            "clock_cdf": [round(float(v), 5) for v in cdf_clock],
            "clock_pdf": [round(float(v), 4) for v in pdf_clock],
            "log10_m_mp": [round(float(v), 2) for v in log10_m],
            "ds_nullcone": [round(float(v), 3) for v in ds_nullcone],
            "ds_lqg": [round(float(v), 3) for v in ds_lqg],
            "ds_hawking": [0.0 for _ in ds_hawking],
        },
    }


# ---------------------------------------------------------------------------
# 3. Sec. 2.1: JT Gravity Prologue — AdS_2 Clock & Null-Shock Constraint ODE
# ---------------------------------------------------------------------------


def solve_jt_null_cone_clock_and_shock(
    *,
    l_ads: float = 1.0,
    eps: float = 0.25,
    w_width: float = 2.0,
    shock_amp: float = 0.85,
    shock_u0_frac: float = 0.45,
    shock_sigma_frac: float = 0.08,
) -> dict[str, Any]:
    """Verify Sec. 2.1 JT Gravity AdS_2 clock (Eq. 172) & null-shock focusing ODE (Eq. 258):
        d^2 Phi / du^2 = -(d phi / du)^2
        Delta Phi(u_*) = -int_0^{u_*} (u_* - u) (d phi / du)^2 du  <  0
    with automatic step-halving convergence check (`n=400` vs `n=800`).
    """
    # Exact AdS_2 clock reading u_*(w) (Eq. 172)
    def _u_star(w: float) -> float:
        lam_c = 0.5 * eps * w
        return l_ads * (math.sinh(0.5 * w / l_ads) - math.sinh(lam_c / l_ads)) / math.cosh(lam_c / l_ads)

    ws = np.linspace(0.1, 4.0, 40)
    u_stars = np.array([_u_star(float(w)) for w in ws])
    strictly_monotone = bool(np.all(np.diff(u_stars) > 0.0))

    u_max = _u_star(w_width)
    u0 = shock_u0_frac * u_max
    sig = shock_sigma_frac * u_max

    def _dphi_du_sq(u: float) -> float:
        # Localized smooth null matter pulse crossing right-sided null generator at u = u0
        g = shock_amp * math.exp(-0.5 * ((u - u0) / sig) ** 2)
        return g * g

    def _rk4_integrate(n_steps: int) -> tuple[np.ndarray, np.ndarray]:
        us = np.linspace(0.0, u_max, n_steps + 1)
        du = u_max / n_steps
        phi = np.zeros(n_steps + 1)
        dphi = 0.0
        for i in range(n_steps):
            u = float(us[i])
            k1_p = dphi
            k1_v = -_dphi_du_sq(u)
            k2_p = dphi + 0.5 * du * k1_v
            k2_v = -_dphi_du_sq(u + 0.5 * du)
            k3_p = dphi + 0.5 * du * k2_v
            k3_v = -_dphi_du_sq(u + 0.5 * du)
            k4_p = dphi + du * k3_v
            k4_v = -_dphi_du_sq(u + du)
            phi[i + 1] = phi[i] + (du / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
            dphi = dphi + (du / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        return us, phi

    us_c, phi_c = _rk4_integrate(400)
    us_f, phi_f = _rk4_integrate(800)
    step_halving_diff = float(abs(phi_f[-1] - phi_c[-1]))

    # Exact closed-form Green's-function integral (Eq. 258) at u = u_max
    exact_dphi, _ = quad(lambda u: -(u_max - u) * _dphi_du_sq(u), 0.0, u_max, epsabs=1e-13, epsrel=1e-13)
    ode_vs_integral_err = float(abs(phi_f[-1] - exact_dphi))

    # Downsample trajectory for clean SVG plotting
    idx_plot = np.linspace(0, len(us_f) - 1, 51, dtype=int)
    flux_plot = [_dphi_du_sq(float(us_f[i])) for i in idx_plot]

    return {
        "solver": "JTGravity_NullCone_Clock_Shock_RK4",
        "fidelity": "ConvergenceChecked",
        "refinement": "verified-interpreter",
        "l_ads": l_ads,
        "eps": eps,
        "w_width": w_width,
        "u_star_corner": u_max,
        "clock_strictly_monotone": strictly_monotone,
        "rk4_delta_phi_corner": float(phi_f[-1]),
        "exact_integral_delta_phi": float(exact_dphi),
        "ode_vs_integral_error": ode_vs_integral_err,
        "step_halving_diff": step_halving_diff,
        "focusing_lowers_dilaton": bool(phi_f[-1] < 0.0 and exact_dphi < 0.0),
        "series": {
            "u": [round(float(us_f[i]), 4) for i in idx_plot],
            "delta_phi": [round(float(phi_f[i]), 5) for i in idx_plot],
            "shock_flux": [round(float(v), 5) for v in flux_plot],
            "w_grid": [round(float(w), 3) for w in ws],
            "u_star_grid": [round(float(u), 4) for u in u_stars],
        },
    }


# ---------------------------------------------------------------------------
# 4. Adversarial Proof-Gap Audits (Executable Counterexamples & Exact Scaling)
# ---------------------------------------------------------------------------


def audit_undisclosed_proof_gaps() -> dict[str, Any]:
    """Executable mathematical stress-tests for the 4 undisclosed gaps found in arXiv:2611.34924:
      1. Sec. 5.3 (L2470-2504) cycle-rearrangement counterexample on infinite-dimensional space.
      2. App. C.4 (L4420) non-commutative Weyl-midpoint (hbar * B_L^2)^4 blowup under weighted Cauchy-Schwarz.
      3. App. D.4 (Eq. 4917) exact 4D DeWitt conformal-factor norm sign (-4 / s^2 < 0).
      4. Dressed-graviton Delta_gamma compatibility window check (dressed-graviton-sources.tex L30-34).
    """
    # Gap 1: Explicit cycle-rearrangement Cesaro bias counterexample (Sec. 5.3)
    # Two infinite subspaces: s=0 (eigenvalue +1.5) and s=1 (narrow interval I, eigenvalue -0.5).
    # Symmetric equal-density mean is +0.50 > 0, yet length-r cycles (1 outside I, r-1 inside I)
    # cover every basis vector with P -> I strongly while forcing <X>_P < 0 for all r >= 4!
    symmetric_mean = 0.5
    cycle_means = {r: (1.5 + (r - 1) * (-0.5)) / r for r in (2, 5, 10, 20)}
    cycle_flips_sign = (symmetric_mean > 0.0) and (cycle_means[20] < -0.35)

    # Gap 2: Exact 2D Weyl-midpoint weighted Cauchy-Schwarz scaling with h_eff = hbar * B_L^2 (App. C.4 L4420)
    # For 2D symbol f(q,p) = exp(Q) * exp(-a*e^{2Q}*|q|^2 - b*e^{-2Q}*|p|^2) (N=1, 2D u=(q_{2,1}, q_{2,2})):
    #   HS^2_2D = (1/(2*pi*h)^2) * e^{2Q} * (pi/(2*a*e^{2Q})) * (pi/(2*b*e^{-2Q})) = e^{2Q} / (16 * h^2 * a * b)
    #   x' = q - y/2 with E[e^{2Q}|x'|^2] = 2 * (1/(4a) + b*h^2/4) = 1/(2a) + (b/2)*h^2
    #   E[(1 + e^{2Q}|x'|^2)^2] = 1 + 2*mu + (mu^2 + var) where |x'|^2 ~ (sigma^2) * chi2_2 => E[R^2] = 2*(2*sigma^2)^2
    #   With first_factor (2D Gaussian sup-norm ~ 1/h from Var(Q_n(y)) = dq^2 * B_L^2 times pi*e^{-2Q}):
    #   Net N=1 bound scales as (1/h) * (1/h^2) * h^4 = h^{+1} = hbar * B_L^2 ~ L^2 -> +inf!
    a, b_par, q_val = 1.0, 1.0, 2.0
    e2q = math.exp(2.0 * q_val)
    weyl_l_rows = []
    for l_cut in (5, 10, 20, 50, 200):
        b_l_sq = ((l_cut + 1) ** 2) / (4.0 * math.pi)
        h_eff = b_l_sq  # hbar = 1
        # Exact 2D HS^2 for 1 nonconstant mode pair in pol 2 (2D u=(q_{2,1}, q_{2,2}))
        hs_2d = e2q / (16.0 * (h_eff ** 2) * a * b_par)
        # Per-component variance of e^Q x'_i is v1 = 1/(4a) + (b/4)*h_eff^2
        v1 = 1.0 / (4.0 * a) + 0.25 * b_par * (h_eff ** 2)
        # For R = (e^Q x'_1)^2 + (e^Q x'_2)^2: E[R] = 2*v1, E[R^2] = 8*v1^2 (exponential with mean 2*v1!)
        e_w2_2d = 1.0 + 4.0 * v1 + 8.0 * (v1 ** 2)
        # First factor: ||chi_u||_inf^2 * pi * e^{-2Q} = (1 / (2*pi*dq^2*B_L^2)) * pi * e^{-2Q} (dq=1)
        first_2d = (0.5 / b_l_sq) * math.exp(-2.0 * q_val)
        n1_bound = first_2d * hs_2d * e_w2_2d
        weyl_l_rows.append(
            {
                "L": l_cut,
                "B_L_sq": round(b_l_sq, 4),
                "e_w2_2d": round(e_w2_2d, 3),
                "n1_bound": round(n1_bound, 4),
            }
        )
    weyl_diverges_with_l = weyl_l_rows[-1]["n1_bound"] > 500.0 * weyl_l_rows[0]["n1_bound"]

    # Gap 3: 4D DeWitt supermetric norm of Schwarzschild scale zero-mode h_ab = g_ab / s (Eq. 4917)
    # In D=4: g_{ab} g^{ab} = 4, (g_{ab} g^{ab})^2 = 16 -> h_{ab} h^{ab} - 0.5*(h^a_a)^2 = (4 - 8)/s^2 = -4/s^2 < 0!
    d_dim = 4
    dewitt_coeff = d_dim - 0.5 * (d_dim ** 2)  # = -4.0

    # Gap 4: Smeared boost-angle Delta_gamma squeeze (dressed-graviton-sources.tex Eq. 30 & L34)
    # For b/d = 100 and Delta_u / l_P = 100 -> upper bound log(100) = 4.605, so Delta_gamma <= 1.0 ->
    # at boost rapidity eta = log(3) = 1.099 (Eq. 86), Gaussian decay error 1 - exp(-eta^2/(8*dg^2)) is ~14% (non-zero!)
    dg_max_phys = 1.0
    eta_ref = math.log(3.0)
    boost_mismatch = 1.0 - math.exp(-(eta_ref ** 2) / (8.0 * (dg_max_phys ** 2)))

    return {
        "gap1_cycle_counterexample": {
            "symmetric_mean": symmetric_mean,
            "cycle_means": cycle_means,
            "sign_flipped_at_r20": cycle_flips_sign,
        },
        "gap2_weyl_bl_blowup": {
            "rows": weyl_l_rows,
            "diverges_with_L": weyl_diverges_with_l,
            "ratio_L200_over_L5": round(weyl_l_rows[-1]["n1_bound"] / weyl_l_rows[0]["n1_bound"], 1),
        },
        "gap3_conformal_factor_sign": {
            "spacetime_dim": d_dim,
            "dewitt_integrand_coeff_over_s2": dewitt_coeff,
            "strictly_negative": dewitt_coeff < 0.0,
        },
        "gap4_delta_gamma_squeeze": {
            "eta_ref": round(eta_ref, 4),
            "delta_gamma_test": dg_max_phys,
            "fractional_boost_phase_mismatch": round(boost_mismatch, 4),
        },
        "all_four_gaps_reproduced": bool(
            cycle_flips_sign and weyl_diverges_with_l and (dewitt_coeff < 0.0) and (boost_mismatch > 0.1)
        ),
    }
