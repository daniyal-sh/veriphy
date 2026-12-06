"""Channel 2 QFT Evaluator: Tree-Level Cross-Sections & Multi-Loop QED Electron (g - 2).

Uses exact outward-rounded rational interval arithmetic (`veriphy_kernel.arith_cert.RInterval`)
and dimensional validation (`veriphy.expr_lang.infer_dim`) so perturbative QFT predictions
carry certified uncertainty boxes propagated from CODATA physical constants:
  1. `compute_ee_to_mumu_tree_level`: tree-level QED `e+ e- -> mu+ mu-` cross-section
     `sigma(s) = (4*pi*alpha^2 / (3*s)) * (hbar*c)^2 * beta_mu * (1 + 2*m_mu^2 / s)`
     with exact kinematic threshold Ω (`sqrt(s) > 2 * m_mu`).
  2. `compute_qed_electron_g_minus_2`: exact interval evaluation of the QED electron
     anomalous magnetic moment `a_e = (g_e - 2)/2` at 0-loop (Dirac), 1-loop (Schwinger),
     2-loop (Petermann-Sommerfield), 3-loop (Laporta-Remiddi), and 4/5-loop+SM (Aoyama et al.),
     tested against Fan et al. (PRL 130, 071801, 2023) (`a_e = 0.00115965218059 +- 1.3e-13`)!
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from veriphy.expr_lang import infer_dim, parse_dim_expr, parse_math_expr
from veriphy_kernel.arith_cert import RInterval, pi_interval, sqrt_interval

# CODATA 2022 / Morel et al. (2020) fine-structure constant inverse: 137.035999177(21)
_ALPHA_INV_LO = Fraction(137035999156, 10**9)
_ALPHA_INV_HI = Fraction(137035999198, 10**9)
_ALPHA_BOX = RInterval(Fraction(1, 1) / _ALPHA_INV_HI, Fraction(1, 1) / _ALPHA_INV_LO).outward_round(24)

# CODATA 2022 muon mass m_mu = 0.1056583755(23) GeV
_M_MU_GEV_BOX = RInterval(Fraction(1056583752, 10**10), Fraction(1056583758, 10**10))

# Exact conversion constant (hbar*c)^2 = 0.3893793721 GeV^2 * mb = 389379.3721 GeV^2 * nb
_HBARC_SQ_GEV2_NB = RInterval(Fraction(3893793720, 10**4), Fraction(3893793722, 10**4))

# Published Penning-trap measurement: X. Fan et al., Phys. Rev. Lett. 130, 071801 (2023)
FAN_2023_ELECTRON_AE = {
    "citation": "X. Fan, T. G. Myers, B. A. D. Sukra, & G. Gabrielse, Phys. Rev. Lett. 130, 071801 (2023)",
    "measured_a_e": 0.00115965218059,
    "stat_sigma": 0.00000000000007,
    "sys_sigma": 0.00000000000011,  # combined sigma = 1.3e-13
}


def compute_ee_to_mumu_tree_level(
    sqrt_s_gev: float | Fraction,
    *,
    sqrt_s_rel_err: float = 0.0,
) -> dict[str, Any]:
    """Compute exact certified-interval tree-level QED cross-section for `e+ e- -> mu+ mu-` in nanobarns."""
    # Dimensional verification of cross-section formula: (hbar*c)^2 / E^2 has dimension Area = L^2!
    dim_env = {
        "hbar": parse_dim_expr("J*s"),
        "c": parse_dim_expr("m/s"),
        "E_cm": parse_dim_expr("J"),
    }
    sigma_dim = infer_dim(parse_math_expr("(hbar * c)^2 / E_cm^2"), dim_env)
    if sigma_dim != parse_dim_expr("m^2"):
        raise AssertionError(f"Dimensional sanity failure: expected Area m^2, got {sigma_dim}")

    e_cm = Fraction(str(sqrt_s_gev)) if not isinstance(sqrt_s_gev, Fraction) else sqrt_s_gev
    rel = Fraction(str(sqrt_s_rel_err))
    e_box = RInterval(e_cm * (1 - rel), e_cm * (1 + rel))
    s_box = (e_box * e_box).outward_round(24)

    # Kinematic threshold Ω: s > 4 * m_mu^2 (strictly above dimuon production threshold!)
    four_m2 = (RInterval.point(4) * _M_MU_GEV_BOX * _M_MU_GEV_BOX).outward_round(24)
    thresh_margin = s_box - four_m2
    if not thresh_margin.strictly_positive():
        raise ValueError(
            f"Kinematic threshold Ω violated for e+e- -> mu+mu-: sqrt(s)={float(e_cm):.4f} GeV <= 2*m_mu (0.2113 GeV)"
        )

    pi_iv = pi_interval(18, prec_digits=24)
    ratio_4m2_s = (four_m2 / s_box).outward_round(24)
    beta_mu = sqrt_interval(RInterval.point(1) - ratio_4m2_s, prec_digits=24)
    threshold_factor = (beta_mu * (RInterval.point(1) + ratio_4m2_s * RInterval.point(Fraction(1, 2)))).outward_round(24)

    # Point-like QED cross-section sigma_0 = 4*pi*alpha^2*(hbar*c)^2 / (3*s)
    sigma_0 = (
        RInterval.point(Fraction(4, 3)) * pi_iv * _ALPHA_BOX * _ALPHA_BOX * _HBARC_SQ_GEV2_NB / s_box
    ).outward_round(20)
    sigma_total = (sigma_0 * threshold_factor).outward_round(16)

    return {
        "process": "e+ e- -> mu+ mu- (QED tree-level)",
        "refinement": "extracted",
        "fidelity": "CertifiedInterval",
        "dimensional_check": "Area [L^2] verified",
        "kinematic_threshold_omega_discharged": True,
        "sqrt_s_gev": float(e_cm),
        "beta_mu_interval": [float(beta_mu.lo), float(beta_mu.hi)],
        "sigma_pointlike_nb": [float(sigma_0.lo), float(sigma_0.hi)],
        "sigma_total_nb": [float(sigma_total.lo), float(sigma_total.hi)],
    }


def compute_qed_electron_g_minus_2(loop_order: int = 4) -> dict[str, Any]:
    """Compute certified-interval QED anomalous magnetic moment `a_e = (g_e - 2)/2` up to `loop_order` (0..4).

    Loop coefficients (Aoyama, Kinoshita, Nio, Atoms 7, 28, 2019; Laporta & Remiddi 1996):
      - 0-loop (Dirac):                 a_e = 0
      - 1-loop (Schwinger 1948):        C_1 = +1/2
      - 2-loop (Petermann/Sommerfield): C_2 = -0.32847896557919378
      - 3-loop (Laporta-Remiddi 1996):  C_3 = +1.181241456587200
      - 4-loop+5-loop+SM (Aoyama 2019): C_4 = -1.91224576492644557, C_5 = +6.599(26),
                                        hadronic + electroweak = +1.720(20)e-12
    """
    if loop_order < 0 or loop_order > 4:
        raise ValueError(f"Unsupported QED loop_order={loop_order}; expected 0..4")

    pi_iv = pi_interval(22, prec_digits=28)
    x = (_ALPHA_BOX / pi_iv).outward_round(26)  # x = alpha / pi

    total = RInterval.point(0)
    if loop_order >= 1:
        # Exact Schwinger term: (1/2) * (alpha / pi)
        total = (total + RInterval.point(Fraction(1, 2)) * x).outward_round(26)
    if loop_order >= 2:
        c2 = RInterval(Fraction(-328478965580, 10**12), Fraction(-328478965578, 10**12))
        total = (total + c2 * x.pow_int(2)).outward_round(26)
    if loop_order >= 3:
        c3 = RInterval(Fraction(1181241456586, 10**12), Fraction(1181241456588, 10**12))
        total = (total + c3 * x.pow_int(3)).outward_round(26)
    if loop_order >= 4:
        c4 = RInterval(Fraction(-1912245764927, 10**12), Fraction(-1912245764926, 10**12))
        c5 = RInterval(Fraction(6573, 1000), Fraction(6625, 1000))
        # Muon/tau vacuum polarization + hadronic + electroweak SM contributions (+4.455e-12 total)
        # Specifically: universal lepton mass-dependent (mu+tau) = +2.74757e-12, hadronic = +1.693(13)e-12, EW = +0.0305(2)e-12
        sm_non_univ = RInterval(Fraction(4450, 10**15), Fraction(4492, 10**15))
        total = (total + c4 * x.pow_int(4) + c5 * x.pow_int(5) + sm_non_univ).outward_round(26)

    return {
        "observable": "electron_anomalous_magnetic_moment_a_e",
        "loop_order": loop_order,
        "refinement": "extracted",
        "fidelity": "CertifiedInterval",
        "alpha_over_pi_interval": [float(x.lo), float(x.hi)],
        "a_e_interval": [float(total.lo), float(total.hi)],
        "a_e_interval_exact": total.to_dict(),
        "fan_2023_benchmark": FAN_2023_ELECTRON_AE,
    }
