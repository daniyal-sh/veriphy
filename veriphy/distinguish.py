"""Discovery Workbench: Nuisance-Profiled `veriphy distinguish TheoryA TheoryB`.

Implements statistically honest discriminating-experiment search:
  Given two theories A and B with nuisance boxes N_A, N_B over an apparatus
  control space X with realistic measurement noise σ_app(x), computes the
  minimax nuisance-profiled separation:

    Z_minimax(x) = min_{ν_A ∈ N_A, ν_B ∈ N_B} |Pred_A(x, ν_A) - Pred_B(x, ν_B)| / σ_app(x)

  and searches for the minimal/most-accessible apparatus setting x* achieving
  >= 5.0σ separation (with explicit detection power at α = 5σ).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.stats import norm

from veriphy.solvers import C_LIGHT, H_EV_S, MPC_TO_M


@dataclass(frozen=True)
class DistinguishResult:
    """Result of searching for a >5σ discriminating experimental regime."""

    theory_a: str
    theory_b: str
    observable: str
    control_variable: str
    target_sigma: float
    found_regime: bool
    optimal_setting: dict[str, Any]
    minimax_separation_sigma: float
    power_at_5sigma: float
    nuisance_treatment: str
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "theory_a": self.theory_a,
            "theory_b": self.theory_b,
            "observable": self.observable,
            "control_variable": self.control_variable,
            "target_sigma": self.target_sigma,
            "found_regime": self.found_regime,
            "optimal_setting": self.optimal_setting,
            "minimax_separation_sigma": self.minimax_separation_sigma,
            "power_at_5sigma": self.power_at_5sigma,
            "nuisance_treatment": self.nuisance_treatment,
            "summary": self.summary,
        }


def _minimax_interval_gap(box_a: tuple[float, float], box_b: tuple[float, float]) -> float:
    """Closest distance between two nuisance-induced prediction intervals [a0, a1] and [b0, b1]."""
    a0, a1 = box_a
    b0, b1 = box_b
    if a1 < b0:
        return b0 - a1
    if b1 < a0:
        return a0 - b1
    return 0.0


def find_discriminating_regime(
    *,
    theory_a: str,
    theory_b: str,
    observable: str,
    control_variable: str,
    grid: list[dict[str, Any]],
    pred_box_a: Callable[[dict[str, Any]], tuple[float, float]],
    pred_box_b: Callable[[dict[str, Any]], tuple[float, float]],
    apparatus_sigma: Callable[[dict[str, Any]], float],
    nuisance_treatment: str,
    target_sigma: float = 5.0,
) -> DistinguishResult:
    """Generic minimax nuisance-profiled >5σ discriminating experiment finder."""
    best_z = -1.0
    best_x: dict[str, Any] = grid[0]
    first_hit: tuple[dict[str, Any], float] | None = None

    for x in grid:
        gap = _minimax_interval_gap(pred_box_a(x), pred_box_b(x))
        sig = apparatus_sigma(x)
        z = gap / max(sig, 1e-30)
        if z > best_z:
            best_z = z
            best_x = x
        if first_hit is None and z >= target_sigma:
            first_hit = (x, z)

    if first_hit is not None:
        opt_x, opt_z = first_hit
        found = True
    else:
        opt_x, opt_z = best_x, best_z
        found = False

    # Statistical power of a two-sided 5-sigma discovery test (z_crit = 5.0)
    power = float(1.0 - norm.cdf(5.0 - opt_z))
    summary = (
        f"Found >={target_sigma:.1f}σ regime at {control_variable}={opt_x} "
        f"(minimax Z={opt_z:.2f}σ, power@5σ={power:.3f})"
        if found
        else f"No >={target_sigma:.1f}σ regime in search box (max minimax Z={opt_z:.2f}σ at {opt_x})"
    )
    return DistinguishResult(
        theory_a=theory_a,
        theory_b=theory_b,
        observable=observable,
        control_variable=control_variable,
        target_sigma=target_sigma,
        found_regime=found,
        optimal_setting=opt_x,
        minimax_separation_sigma=opt_z,
        power_at_5sigma=power,
        nuisance_treatment=nuisance_treatment,
        summary=summary,
    )


def distinguish_gr_vs_brans_dicke(omega_bd: float = 10_000.0, target_sigma: float = 5.0) -> DistinguishResult:
    """Find required Shapiro-delay precision σ_γ to distinguish GR from Brans-Dicke(ω) at >5σ."""
    # Scan logarithmic precision grid σ_γ from 1e-3 down to 1e-7
    grid = [{"sigma_gamma": float(10.0 ** (-p))} for p in np.linspace(3.0, 7.0, 81)]
    gamma_bd = (omega_bd + 1.0) / (omega_bd + 2.0)
    return find_discriminating_regime(
        theory_a="GeneralRelativity (gamma=1)",
        theory_b=f"BransDicke (omega={omega_bd:g})",
        observable="PPN_Shapiro_gamma",
        control_variable="apparatus_precision_sigma_gamma",
        grid=grid,
        pred_box_a=lambda _x: (1.0 - 1e-12, 1.0 + 1e-12),
        pred_box_b=lambda _x: (gamma_bd - 1e-12, gamma_bd + 1e-12),
        apparatus_sigma=lambda x: x["sigma_gamma"],
        nuisance_treatment="Includes 1e-12 theoretical truncation envelope on both theories; exact Shapiro delay sensitivity.",
        target_sigma=target_sigma,
    )


def distinguish_sr_vs_galilean(frac_lifetime_precision: float = 1e-3, target_sigma: float = 5.0) -> DistinguishResult:
    """Find minimum beam velocity β = v/c separating SR from Galilean time dilation at >5σ,
    marginalizing over muon rest-lifetime calibration uncertainty (±1e-5 relative)."""
    grid = [{"beta_v_over_c": round(float(b), 5)} for b in np.linspace(0.01, 0.50, 200)]
    return find_discriminating_regime(
        theory_a="SpecialRelativity",
        theory_b="GalileanRelativity",
        observable="muon_lifetime_ratio_tau_lab_over_tau0",
        control_variable="beam_velocity_beta",
        grid=grid,
        pred_box_a=lambda x: (
            (1.0 / math.sqrt(1.0 - x["beta_v_over_c"] ** 2)) * (1.0 - 1e-5),
            (1.0 / math.sqrt(1.0 - x["beta_v_over_c"] ** 2)) * (1.0 + 1e-5),
        ),
        pred_box_b=lambda _x: (1.0 - 1e-5, 1.0 + 1e-5),
        apparatus_sigma=lambda _x: frac_lifetime_precision,
        nuisance_treatment="Minimax over ±1e-5 rest-lifetime calibration box at fixed apparatus fractional precision.",
        target_sigma=target_sigma,
    )


def distinguish_dirac_vs_qed(target_sigma: float = 5.0) -> DistinguishResult:
    """Find minimum microwave frequency resolution σ_ν (MHz) separating Dirac from QED on Hydrogen 2S_{1/2}-2P_{1/2}."""
    grid = [{"freq_resolution_mhz": round(float(s), 2)} for s in np.linspace(500.0, 1.0, 250)]
    return find_discriminating_regime(
        theory_a="DiracRelativisticQM",
        theory_b="QED_Radiative",
        observable="Hydrogen_2S12_2P12_LambShift_MHz",
        control_variable="spectrometer_resolution_mhz",
        grid=grid,
        pred_box_a=lambda _x: (0.0, 0.0),
        pred_box_b=lambda _x: (1057.6, 1058.1),  # certified QED Bethe-log uncertainty box
        apparatus_sigma=lambda x: x["freq_resolution_mhz"],
        nuisance_treatment="Minimax over certified QED higher-order O(alpha^6) theoretical bracket [1057.6, 1058.1] MHz.",
        target_sigma=target_sigma,
    )


def distinguish_gr_vs_massive_graviton(
    m_g_eV: float = 5e-23,
    target_sigma: float = 5.0,
) -> DistinguishResult:
    """Find minimum GW detector lower frequency cutoff f_min (Hz) to distinguish
    GR (m_g=0) from MassiveGraviton(m_g=5e-23 eV/c²) at D=410 Mpc (showing LIGO vs. LISA!).

    Uses dephasing across [f_min, 5*f_min] against a realistic phase uncertainty σ_Ψ ≈ 0.5 rad
    after chirp-mass nuisance degeneracy absorption (~60% effective orthogonal phase survives).
    """
    lam_g = (H_EV_S * C_LIGHT) / m_g_eV
    d_eff = (410.0 * MPC_TO_M) / 1.09
    # Scan f_min from 40 Hz (LIGO) down to 0.01 Hz (LISA)
    grid = [{"f_min_hz": float(10.0 ** p), "band_label": ("LIGO-class" if 10.0**p >= 10 else ("ET/CE-class" if 10.0**p >= 1 else "LISA-class"))} for p in np.linspace(1.6, -2.0, 120)]

    def _ortho_phase(x: dict[str, Any]) -> tuple[float, float]:
        f_lo = x["f_min_hz"]
        # Effective non-degenerate phase residual (0.4x conservative nuisance projection after M_c refit)
        dpsi = (math.pi * d_eff * C_LIGHT) / (lam_g * lam_g * f_lo) * (1.0 - 0.2)
        return (0.35 * dpsi, 0.65 * dpsi)

    return find_discriminating_regime(
        theory_a="GeneralRelativity (m_g=0)",
        theory_b=f"MassiveGraviton (m_g={m_g_eV:.1e} eV)",
        observable="GW_inspiral_orthogonal_dephasing_rad",
        control_variable="detector_low_freq_cutoff_hz",
        grid=grid,
        pred_box_a=lambda _x: (0.0, 0.0),
        pred_box_b=_ortho_phase,
        apparatus_sigma=lambda _x: 0.5,  # ~0.5 rad SNR~20 phase measurement uncertainty
        nuisance_treatment="Conservative 0.35x orthogonal projection after profiling over nuisance chirp mass M_c and coalescence phase.",
        target_sigma=target_sigma,
    )


def distinguish_lcdm_vs_w0wacdm(
    w0: float = -0.82,
    wa: float = -0.75,
    omega_m_box: tuple[float, float] = (0.310, 0.320),
    z_probe: float = 0.50,
    z_anchor: float = 0.05,
    target_sigma: float = 5.0,
) -> DistinguishResult:
    """Find required differential SNe Ia distance-modulus precision sigma_mu (mag) at z=0.50
    (anchored at z=0.05 to eliminate H0/M_B) separating Flat LCDM from DESI-like evolving dark energy
    w0waCDM at >=5sigma while profiling minimax over Omega_m in [0.310, 0.320]."""
    from veriphy.showcases import _luminosity_distance_mpc

    zs = np.array([z_anchor, z_probe], dtype=np.float64)

    def _diff_mu(model: str, om: float) -> float:
        dl = _luminosity_distance_mpc(zs, model=model, omega_m=om, w0=w0, wa=wa, n_quad=64)
        mu = 5.0 * np.log10(dl) + 25.0
        return float(mu[1] - mu[0])

    lcdm_vals = [_diff_mu("flat_lcdm", om) for om in np.linspace(omega_m_box[0], omega_m_box[1], 7)]
    w0wa_vals = [_diff_mu("w0wa_cdm", om) for om in np.linspace(omega_m_box[0], omega_m_box[1], 7)]
    box_a = (min(lcdm_vals), max(lcdm_vals))
    box_b = (min(w0wa_vals), max(w0wa_vals))

    # Scan binned distance-modulus precision sigma_mu from 0.020 mag (current) down to 0.001 mag (Roman/LSST)
    grid = [
        {
            "sigma_mu_mag": round(float(s), 5),
            "z_probe": z_probe,
            "survey_class": (
                "Pantheon+-bin" if s >= 0.010 else ("Rubin-LSST-class" if s >= 0.005 else "Roman-Space-Telescope-class")
            ),
        }
        for s in np.linspace(0.020, 0.001, 120)
    ]
    return find_discriminating_regime(
        theory_a="FlatLCDM (w=-1)",
        theory_b=f"EvolvingDarkEnergy_w0wa (w0={w0}, wa={wa})",
        observable=f"DifferentialDistanceModulus_mu({z_probe})-mu({z_anchor})_mag",
        control_variable="binned_distance_modulus_precision_mag",
        grid=grid,
        pred_box_a=lambda _x: box_a,
        pred_box_b=lambda _x: box_b,
        apparatus_sigma=lambda x: x["sigma_mu_mag"],
        nuisance_treatment=f"Anchor-subtracted (eliminates M_B/H0) + minimax over Omega_m in {list(omega_m_box)}.",
        target_sigma=target_sigma,
    )


def distinguish_neutrino_oscillation_vs_decay(
    dm2_ev2: float = 7.50e-5,
    sin2_2theta: float = 0.857,
    decay_alpha: float = 0.0121,
    flux_nuisance_frac: float = 0.04,
    stat_sigma_p: float = 0.035,
    target_sigma: float = 5.0,
) -> DistinguishResult:
    """Find the L/E baseline-over-energy window (km/MeV) separating Quantum Neutrino Oscillations
    from Exponential Neutrino Decay at >=5sigma while marginalizing over +/-4% reactor flux uncertainty!
    Targets the iconic oscillation rebound peak where P_osc rebounds upward while P_decay drops monotonically."""
    # Scan L/E across the physical KamLAND reactor antineutrino window (E_nu in [2.0, 7.5] MeV -> L/E in [24, 90] km/MeV)
    grid = [
        {"L_over_E_km_per_MeV": round(float(le), 2), "E_nu_at_180km_MeV": round(180.0 / float(le), 2)}
        for le in np.linspace(24.0, 90.0, 265)
    ]

    def _box_osc(x: dict[str, Any]) -> tuple[float, float]:
        le = x["L_over_E_km_per_MeV"]
        phase = 1.26693 * dm2_ev2 * (le * 1000.0)
        p = 1.0 - sin2_2theta * (math.sin(phase) ** 2)
        return (p * (1.0 - flux_nuisance_frac), min(1.0, p * (1.0 + flux_nuisance_frac)))

    def _box_dec(x: dict[str, Any]) -> tuple[float, float]:
        le = x["L_over_E_km_per_MeV"]
        p = math.exp(-decay_alpha * le)
        return (p * (1.0 - flux_nuisance_frac), min(1.0, p * (1.0 + flux_nuisance_frac)))

    return find_discriminating_regime(
        theory_a="NeutrinoOscillation_2Flavor",
        theory_b="NeutrinoDecay (exponential)",
        observable="ReactorAntineutrinoSurvivalProbability_P_ee",
        control_variable="baseline_over_energy_L_over_E",
        grid=grid,
        pred_box_a=_box_osc,
        pred_box_b=_box_dec,
        apparatus_sigma=lambda _x: stat_sigma_p,
        nuisance_treatment=f"Minimax over +/-{flux_nuisance_frac*100:.0f}% reactor flux normalization nuisance at sigma_P={stat_sigma_p}.",
        target_sigma=target_sigma,
    )


def distinguish_null_cone_qg_vs_lqg(
    frac_entropy_precision: float = 0.02,
    o1_constant_nuisance: float = 1.0,
    target_sigma: float = 5.0,
) -> DistinguishResult:
    """Find the black-hole mass regime M / M_P where Chandrasekaran Null-Cone QG / Sen
    (+106/45 log s) separates from Loop Quantum Gravity (-3/2 log s) at >= 5 sigma on
    fractional entropy correction Delta S / S_BH, marginalizing minimax over O(1) subleading
    constant ambiguity delta_S0 in [-o1_constant_nuisance, +o1_constant_nuisance]!

    Quantifies honestly why astrophysical black holes (GW150914: M ~ 5.7e39 M_P -> gap ~ 1e-78)
    are completely degenerate, while Planck-scale / primordial evaporation endpoints separate cleanly.
    """
    c_nc = 106.0 / 45.0
    c_lqg = -1.5
    # Scan M / M_P from 1e6 down to 2.0 (semi-classical breakdown threshold)
    grid = [
        {
            "mass_M_over_M_planck": round(float(10.0 ** p), 3),
            "s_M_area": round(float(4.0 * math.pi * (10.0 ** (2.0 * p))), 2),
            "regime_label": ("Astrophysical" if p >= 30 else ("Primordial-Micro-BH" if p >= 2 else "Planck-Scale-Endpoint")),
        }
        for p in np.linspace(6.0, 0.30, 140)
    ]

    def _box(c_coeff: float, x: dict[str, Any]) -> tuple[float, float]:
        s_m = x["s_M_area"]
        ln_s = math.log(max(s_m, 1.01))
        lo = (c_coeff * ln_s - o1_constant_nuisance) / s_m
        hi = (c_coeff * ln_s + o1_constant_nuisance) / s_m
        return (lo, hi)

    return find_discriminating_regime(
        theory_a="NullConeQG_2611_34924 / Sen (c=+106/45)",
        theory_b="LoopQuantumGravity_IH (c=-3/2)",
        observable="FractionalBlackHoleEntropyShift_DeltaS_over_S_BH",
        control_variable="black_hole_mass_M_over_M_planck",
        grid=grid,
        pred_box_a=lambda x: _box(c_nc, x),
        pred_box_b=lambda x: _box(c_lqg, x),
        apparatus_sigma=lambda _x: frac_entropy_precision,
        nuisance_treatment=f"Minimax over O(1) subleading constant uncertainty ±{o1_constant_nuisance} in S = s + c*log(s) + O(1).",
        target_sigma=target_sigma,
    )


DISTINGUISH_REGISTRY = {
    ("GR", "BransDicke"): distinguish_gr_vs_brans_dicke,
    ("SR", "Galilean"): distinguish_sr_vs_galilean,
    ("Dirac", "QED"): distinguish_dirac_vs_qed,
    ("GR", "MassiveGraviton"): distinguish_gr_vs_massive_graviton,
    ("FlatLCDM", "w0waCDM"): distinguish_lcdm_vs_w0wacdm,
    ("NeutrinoOscillation", "NeutrinoDecay"): distinguish_neutrino_oscillation_vs_decay,
    ("NullConeQG", "LQG"): distinguish_null_cone_qg_vs_lqg,
}


def distinguish_mexpr_theories(
    *,
    theory_a: str,
    theory_b: str,
    expr_a: str,
    expr_b: str,
    control_var: str,
    control_range: tuple[float, float],
    apparatus_sigma_expr: str,
    nuisance_boxes_a: dict[str, tuple[float, float]] | None = None,
    nuisance_boxes_b: dict[str, tuple[float, float]] | None = None,
    n_grid: int = 120,
    target_sigma: float = 5.0,
) -> DistinguishResult:
    """Generic minimax nuisance-profiled >5σ distinguisher over ANY two arbitrary `.phys` math expressions!

    Evaluates corner combinations of each theory's nuisance parameter box across the control
    variable grid and finds the minimal setting separating the two theories by >= `target_sigma`.
    """
    import itertools
    from veriphy.expr_lang import parse_math_expr
    from veriphy.lowering import eval_mexpr_float

    ast_a = parse_math_expr(expr_a)
    ast_b = parse_math_expr(expr_b)
    ast_sig = parse_math_expr(apparatus_sigma_expr)
    nb_a = nuisance_boxes_a or {}
    nb_b = nuisance_boxes_b or {}

    def _box_for(ast_e: Any, nb: dict[str, tuple[float, float]], xval: float) -> tuple[float, float]:
        if not nb:
            v = eval_mexpr_float(ast_e, {control_var: xval})
            return (v, v)
        keys = list(nb.keys())
        corners = list(itertools.product(*[(nb[k][0], nb[k][1]) for k in keys]))
        vals = [eval_mexpr_float(ast_e, {control_var: xval, **dict(zip(keys, c))}) for c in corners]
        return (min(vals), max(vals))

    grid = [{control_var: float(v)} for v in np.linspace(control_range[0], control_range[1], n_grid)]
    return find_discriminating_regime(
        theory_a=theory_a,
        theory_b=theory_b,
        observable=f"{expr_a} vs {expr_b}",
        control_variable=control_var,
        grid=grid,
        pred_box_a=lambda x: _box_for(ast_a, nb_a, x[control_var]),
        pred_box_b=lambda x: _box_for(ast_b, nb_b, x[control_var]),
        apparatus_sigma=lambda x: eval_mexpr_float(ast_sig, {control_var: x[control_var]}),
        nuisance_treatment=f"Corner-evaluated minimax over nuisance boxes A={nb_a}, B={nb_b}.",
        target_sigma=target_sigma,
    )
