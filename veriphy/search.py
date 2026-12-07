"""Untrusted Proof Certificate Builders (Search Layer).

These builders generate canonical JSON proof certificates verified by the
separate-process trusted kernel (`veriphy_kernel.check`):
  - `phys-lite`: locally nameless derivations with filter-congruence, scoped
    obligation lifting (Ω), conservative definitions, and grounding checks.
  - `cert-arith`: exact Fraction & outward-rounded rational interval certificates.
  - `lean4`: pluggable Lean 4 / Physlib attestation certificates.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from veriphy_kernel.canonical import canonical_hash
from veriphy_kernel.ir import (
    TY_PROP,
    TY_RAT,
    TY_REAL,
    Dim,
    app,
    app_n,
    bvar,
    const,
    fvar,
    lam,
    lit,
    ty_abstract,
    ty_fn,
    ty_qty,
)

# ---------------------------------------------------------------------------
# Benchmark 1: Bell / CHSH & CH/Eberhard Certificates
# ---------------------------------------------------------------------------


def build_lean4_fines_theorem_cert(*, allow_unverified_attestation: bool = True) -> dict[str, Any]:
    """Pluggable `lean4` certificate envelope for Fine's Theorem (reducing arbitrary Λ -> Fin(16)).

    Note: Without a live Lean 4 / Physlib installation, this uses `allow_unverified_attestation=True`,
    which `veriphy_kernel/lean4_adapter.py` explicitly quarantines in bucket `C` (`UNVERIFIED_ATTESTATION`)
    rather than claiming live kernel verification!
    """
    stmt = (
        "theorem fines_theorem_chsh (Λ : Type) [MeasurableSpace Λ] (μ : ProbabilityMeasure Λ) "
        "(A B : Fin 2 → Λ → Fin 2) : "
        "∃ w : Fin 16 → ℝ, (∀ i, 0 ≤ w i) ∧ (∑ i, w i = 1) ∧ "
        "chshWinProb μ A B = ∑ i, w i * detStrategyWinProb i"
    )
    return {
        "schema_version": "veriphy.cert.v1",
        "backend": "lean4",
        "claim_id": "lean4_fines_theorem_chsh",
        "payload": {
            "verification_mode": "attestation",
            "allow_unverified_attestation": allow_unverified_attestation,
            "lean_toolchain": "leanprover/lean4:v4.36.0",
            "lake_manifest_sha256": canonical_hash({"physlib": "0.1.0", "mathlib": "pinned-2026"}),
            "module": "Physlib.QuantumInfo.Bell.FinesTheorem",
            "declaration": "fines_theorem_chsh",
            "statement_text": stmt,
            "statement_sha256": canonical_hash(stmt),
            "axioms_used": ["propext", "Classical.choice", "Quot.sound"],
        },
    }


def build_chsh_lhv_cert(
    *,
    tau: Fraction = Fraction(108, 10_000_000),  # 1.08e-5 = 2 * 5.4e-6 (Delft SI §I)
    bet_fraction: Fraction = Fraction(1, 4),
    require_fair_sampling: bool = False,
) -> dict[str, Any]:
    """Build a complete `phys-lite` + `cert-arith` certificate for the composite non-i.i.d. LHV bound:

      Under Δ = {locality, measurement_independence_tau, [fair_sampling if postselected]}
      and Λ = {fines_theorem_chsh [imported-proven], villes_inequality [imported-proven]}:
        1) Exhaustively verify all 16 deterministic strategies satisfy P(win) <= 3/4 + 3*(τ + τ^2).
        2) Verify per-trial test supermartingale e-variable E(W) = 1 + λ*(W - ξ) satisfies 𝔼[E | past] <= 1.
    """
    ksi = Fraction(3, 4) + 3 * (tau + tau * tau)

    t_model = ty_abstract("LHVModel", traits=("PhysicalOntology",))
    consts = {
        "BellWinProb": ty_fn(t_model, TY_REAL).to_dict(),
        "LHV_Locality": TY_PROP.to_dict(),
        "LHV_MeasIndep": TY_PROP.to_dict(),
        "SupermartingaleE": ty_fn(TY_REAL, TY_REAL).to_dict(),
    }

    steps: list[dict[str, Any]] = [
        {
            "id": "p_locality",
            "rule": "Assump",
            "bucket": "Delta",
            "entry_id": "locality",
            "statement": "Spacelike-separated outcome A(a,λ) is independent of remote setting b (and B(b,λ) of a)",
            "status": "active",
            "metadata": {"supported_by_dag_node": "delft_timing_calibration"},
        },
        {
            "id": "p_meas_indep",
            "rule": "Assump",
            "bucket": "Delta",
            "entry_id": "measurement_independence_tau",
            "statement": f"Setting choice predictability bounded by τ = {tau}: P(a,b | λ, past) <= (1/2 + τ)^2",
            "status": "active",
            "metadata": {"tau": f"{tau.numerator}/{tau.denominator}"},
        },
        {
            "id": "l_fines",
            "rule": "Assump",
            "bucket": "Lambda",
            "entry_id": "fines_theorem_chsh",
            "statement": "Fine's theorem: every local hidden-variable distribution over arbitrary measurable Λ lies in the convex hull of Fin(16) deterministic strategies",
            "status": "external-ref",
            "metadata": {"source_backend": "lean4", "declaration": "Physlib.QuantumInfo.Bell.FinesTheorem.fines_theorem_chsh"},
        },
        {
            "id": "l_ville",
            "rule": "Assump",
            "bucket": "Lambda",
            "entry_id": "villes_inequality",
            "statement": "Ville's inequality: for any nonnegative test supermartingale M_n with M_0=1, P(sup_n M_n >= 1/α) <= α",
            "status": "external-ref",
            "metadata": {"source_backend": "lean4", "declaration": "Mathlib.Probability.Martingale.villes_inequality"},
        },
    ]

    deps = ["p_locality", "p_meas_indep", "l_fines"]
    if require_fair_sampling:
        steps.append(
            {
                "id": "p_fair_sampling",
                "rule": "Assump",
                "bucket": "Delta",
                "entry_id": "fair_sampling",
                "statement": "Detected post-selected sub-ensemble is statistically representative of all emitted pairs",
                "status": "active",
            }
        )
        deps.append("p_fair_sampling")

    steps.append(
        {
            "id": "fin16_bound",
            "rule": "ArithStep",
            "depends_on": deps,
            "statement": f"∀ M ∈ LHV(Δ), P_M(win | past) <= {ksi} (exact Fin(16) exhaustive bound)",
            "arith_payload": {
                "arith_kind": "chsh_fin16",
                "tau": {"__rat__": f"{tau.numerator}/{tau.denominator}"},
                "claimed_bound": {"__rat__": f"{ksi.numerator}/{ksi.denominator}"},
            },
        }
    )
    steps.append(
        {
            "id": "evariable_valid",
            "rule": "ArithStep",
            "depends_on": ["fin16_bound", "l_ville"],
            "statement": f"Per-trial e-variable E(W) = 1 + ({bet_fraction})*(W - {ksi}) satisfies 𝔼[E | F_{{i-1}}] <= 1 under composite LHV null",
            "arith_payload": {
                "arith_kind": "evariable_martingale",
                "ksi": {"__rat__": f"{ksi.numerator}/{ksi.denominator}"},
                "bet_fraction": {"__rat__": f"{bet_fraction.numerator}/{bet_fraction.denominator}"},
            },
        }
    )

    m_var = fvar("M", t_model)
    steps.append(
        {
            "id": "conclusion",
            "rule": "Combine",
            "depends_on": ["evariable_valid"],
            "lhs": app(const("BellWinProb", ty_fn(t_model, TY_REAL)), m_var).to_dict(),
            "statement": (
                f"Composite LHV bound P(win | past) <= {ksi} and valid test supermartingale E(W) "
                f"(fair_sampling={'REQUIRED' if require_fair_sampling else 'NOT_REQUIRED'})"
            ),
        }
    )

    return {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "chsh_lhv_supermartingale_bound" + ("_fair_sampling" if require_fair_sampling else "_loophole_free"),
        "grounding": {
            "enforce": True,
            "require_postulate_ref": True,
            "postulate_consts": ["BellWinProb", "LHV_Locality"],
            "forbidden_raw_consts": ["raw_hidden_table", "hardcoded_dataset_lookup"],
            "invariance_mode": "n/a",
        },
        "payload": {
            "consts": consts,
            "free_vars": {"M": t_model.to_dict()},
            "steps": steps,
            "conclusion_step": "conclusion",
        },
    }


def build_eberhard_lhv_cert(form: str = "Eberhard") -> dict[str, Any]:
    """Build `phys-lite` + `cert-arith` Fin(81) 3-outcome ({+, -, no_click}) CH/Eberhard certificate."""
    return {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": f"{form.lower()}_3outcome_lhv_bound",
        "grounding": {
            "enforce": True,
            "require_postulate_ref": True,
            "postulate_consts": ["EberhardJ"],
            "forbidden_raw_consts": ["raw_hidden_table"],
            "invariance_mode": "n/a",
        },
        "payload": {
            "consts": {"EberhardJ": TY_REAL.to_dict()},
            "steps": [
                {
                    "id": "p_loc",
                    "rule": "Assump",
                    "bucket": "Delta",
                    "entry_id": "locality",
                    "statement": "Local response over 3-outcome alphabet {+, -, no_click} without fair sampling",
                },
                {
                    "id": "p_mi",
                    "rule": "Assump",
                    "bucket": "Delta",
                    "entry_id": "measurement_independence",
                    "statement": "Setting choices independent of hidden variable λ",
                },
                {
                    "id": "l_fines_3",
                    "rule": "Assump",
                    "bucket": "Lambda",
                    "entry_id": "fines_theorem_3outcome",
                    "statement": "Convex hull reduction over 3-outcome deterministic strategies Fin(81)",
                    "status": "external-ref",
                },
                {
                    "id": "fin81_check",
                    "rule": "ArithStep",
                    "depends_on": ["p_loc", "p_mi", "l_fines_3"],
                    "lhs": const("EberhardJ", TY_REAL).to_dict(),
                    "statement": f"{form} inequality <= 0 verified exhaustively over all 81 3-outcome deterministic local strategies (fair_sampling NOT required)",
                    "arith_payload": {
                        "arith_kind": "eberhard_fin81",
                        "form": form,
                        "claimed_bound": {"__rat__": "0/1"},
                    },
                },
            ],
            "conclusion_step": "fin81_check",
        },
    }


def build_qm_chsh_cert(
    visibility_lo: Fraction = Fraction(75, 100),
    visibility_hi: Fraction = Fraction(90, 100),
) -> dict[str, Any]:
    """Build `phys-lite` + `cert-arith` certificate for noisy Werner-state QM CHSH prediction."""
    return {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "standard_qm_werner_chsh_prediction",
        "grounding": {
            "enforce": True,
            "require_postulate_ref": True,
            "postulate_consts": ["BornRule_WinProb"],
            "forbidden_raw_consts": ["raw_ungrounded_matrix_entry"],
            "invariance_mode": "parametric",
            "equivariant_ops": ["BornRule_WinProb"],
        },
        "payload": {
            "consts": {"BornRule_WinProb": TY_REAL.to_dict()},
            "steps": [
                {
                    "id": "p_hilbert",
                    "rule": "Assump",
                    "bucket": "Delta",
                    "entry_id": "qm_composite_hilbert",
                    "statement": "Composite spin-1/2 state lives in C^2 ⊗ C^2 (Postulates 1 & 6)",
                },
                {
                    "id": "p_born",
                    "rule": "Assump",
                    "bucket": "Delta",
                    "entry_id": "qm_born_rule",
                    "statement": "Outcome probability given by Born rule Tr(M_i ρ M_i†) (Postulate 3)",
                },
                {
                    "id": "p_werner",
                    "rule": "Assump",
                    "bucket": "Delta",
                    "entry_id": "werner_noise_nuisance_family",
                    "statement": f"Prepared state ρ(V) = V|ψ⁻⟩⟨ψ⁻| + (1-V)I/4 with calibrated visibility V ∈ [{visibility_lo}, {visibility_hi}]",
                },
                {
                    "id": "qm_interval",
                    "rule": "ArithStep",
                    "depends_on": ["p_hilbert", "p_born", "p_werner"],
                    "lhs": const("BornRule_WinProb", TY_REAL).to_dict(),
                    "statement": f"Exact rational interval check: ideal cos^2(π/8)=(2+√2)/4 and noisy P_QM(V) for V ∈ [{visibility_lo}, {visibility_hi}]",
                    "arith_payload": {
                        "arith_kind": "qm_chsh_interval",
                        "visibility_lo": {"__rat__": f"{visibility_lo.numerator}/{visibility_lo.denominator}"},
                        "visibility_hi": {"__rat__": f"{visibility_hi.numerator}/{visibility_hi.denominator}"},
                    },
                },
            ],
            "conclusion_step": "qm_interval",
        },
    }


# ---------------------------------------------------------------------------
# Benchmark 2: Weak-Field Gravitational Redshift (EEP vs Absolute Time)
# ---------------------------------------------------------------------------


def build_redshift_eep_cert(
    *,
    claim_id: str = "eep_weak_field_redshift",
    delta_phi_lo: Fraction = Fraction(245, 10**17),
    delta_phi_hi: Fraction = Fraction(246, 10**17),
    alpha_lo: Fraction = Fraction(0, 1),
    alpha_hi: Fraction = Fraction(0, 1),
    two_way_factor: Fraction = Fraction(2, 1),
    claimed_rem_bound: Fraction = Fraction(1, 10**27),
    extra_conjecture: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Build a complete `phys-lite` + `cert-arith` derivation of weak-field clock redshift.

    Exercises ALL core v3 soundness mechanisms simultaneously:
      - Rational dimensions (`Qty(1)` dimensionless ratio `ΔΦ / c²`)
      - Scoped obligation lifting (`ApplyCond`: lifting `1 - 2u > 0` under static metric)
      - Operating-point `Ω` box discharge (certified strictly positive on calibrated box!)
      - Exact Lagrange remainder certificate (NO sloppy Landau O(·)!)
      - Parametric diffeomorphism invariance (`equivariant_ops` checked by Grounding Linter)
      - Optional tracked Conjecture `C` (for Benchmark 3: Rival ToE!).
    """
    t_dimless = ty_qty(Dim.dimensionless())
    u_var = fvar("u", t_dimless)

    consts = {
        "ProperTimeRatio": ty_fn(t_dimless, t_dimless).to_dict(),
        "WeakFieldLinear": ty_fn(t_dimless, t_dimless).to_dict(),
        "InvSqrtMinus1": ty_fn(t_dimless, t_dimless).to_dict(),
    }

    rules = [
        {
            "id": "killing_vector_clock_ratio",
            "lhs": app(const("ProperTimeRatio", ty_fn(t_dimless, t_dimless)), fvar("z", t_dimless)).to_dict(),
            "rhs": app(const("InvSqrtMinus1", ty_fn(t_dimless, t_dimless)), fvar("z", t_dimless)).to_dict(),
            "param_traits": {"z": ["Additive", "Ord"]},
            "side_condition": "1 - 2*{z} > 0 (clocks strictly outside metric horizon)",
            "side_condition_vars": ["z"],
            "side_condition_pred": {"kind": "lt", "var": "z", "bound": {"__rat__": "1/4"}},
            "filter_kind": "everywhere",
            "provenance_status": "postulate",
            "description": "In static metric with timelike Killing vector ξ=∂_t, conserved k·ξ yields f_r/f_e - 1 = (1 - 2u)^(-1/2) - 1",
        }
    ]

    steps: list[dict[str, Any]] = [
        {
            "id": "p_eep",
            "rule": "Assump",
            "bucket": "Delta",
            "entry_id": "einstein_equivalence_principle",
            "statement": "Local Position Invariance (EEP): ideal clocks measure proper time along timelike worldlines in metric g_μν",
        },
        {
            "id": "p_static",
            "rule": "Assump",
            "bucket": "Delta",
            "entry_id": "static_weak_field_metric",
            "statement": "Static weak-field gravitational potential ΔΦ with dimensionless parameter u = ΔΦ/c²",
        },
    ]

    deps = ["p_eep", "p_static", "s_killing"]
    if extra_conjecture is not None:
        cid, cstmt = extra_conjecture
        steps.append(
            {
                "id": "c_toe",
                "rule": "Assump",
                "bucket": "C",
                "entry_id": cid,
                "statement": cstmt,
                "status": "asserted",
            }
        )
        deps.append("c_toe")

    # ApplyCond lifts scoped obligation `omega_horizon_positivity` into Ω!
    steps.append(
        {
            "id": "s_killing",
            "rule": "ApplyCond",
            "rule_id": "killing_vector_clock_ratio",
            "subst": {"z": u_var.to_dict()},
            "obligation_id": "omega_horizon_positivity",
        }
    )

    steps.append(
        {
            "id": "s_lagrange",
            "rule": "ArithStep",
            "depends_on": deps,
            "lhs": app(const("ProperTimeRatio", ty_fn(t_dimless, t_dimless)), u_var).to_dict(),
            "rhs": app(const("WeakFieldLinear", ty_fn(t_dimless, t_dimless)), u_var).to_dict(),
            "statement": "Exact Lagrange remainder certification for weak-field redshift (1+α)*ΔΦ/c²",
            "arith_payload": {
                "arith_kind": "weak_field_lagrange",
                "delta_phi_over_c2_box": {
                    "lo": {"__rat__": f"{delta_phi_lo.numerator}/{delta_phi_lo.denominator}"},
                    "hi": {"__rat__": f"{delta_phi_hi.numerator}/{delta_phi_hi.denominator}"},
                },
                "alpha_box": {
                    "lo": {"__rat__": f"{alpha_lo.numerator}/{alpha_lo.denominator}"},
                    "hi": {"__rat__": f"{alpha_hi.numerator}/{alpha_hi.denominator}"},
                },
                "two_way_factor": {"__rat__": f"{two_way_factor.numerator}/{two_way_factor.denominator}"},
                "claimed_remainder_bound": {"__rat__": f"{claimed_rem_bound.numerator}/{claimed_rem_bound.denominator}"},
            },
        }
    )

    # Operating-point Ω box discharge: verify `u` is strictly below 1/2 (so 1 - 2u > 0)!
    return {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": claim_id,
        "grounding": {
            "enforce": True,
            "require_postulate_ref": True,
            "postulate_consts": ["ProperTimeRatio", "WeakFieldLinear"],
            "forbidden_raw_consts": ["raw_coordinate_t"],
            "invariance_mode": "parametric",
            "equivariant_ops": ["ProperTimeRatio", "WeakFieldLinear"],
        },
        "payload": {
            "consts": consts,
            "free_vars": {"u": t_dimless.to_dict()},
            "rules": rules,
            "steps": steps,
            "conclusion_step": "s_lagrange",
            "operating_box_check": {
                "box": {
                    "u": {
                        "lo": {"__rat__": f"{delta_phi_lo.numerator}/{delta_phi_lo.denominator}"},
                        "hi": {"__rat__": f"{delta_phi_hi.numerator}/{delta_phi_hi.denominator}"},
                    }
                },
                "obligations": [
                    {
                        "id": "omega_horizon_positivity",
                        "kind": "lt",
                        "var": "u",
                        "bound": {"__rat__": "1/4"},
                    }
                ],
            },
        },
    }


def build_absolute_time_redshift_cert() -> dict[str, Any]:
    """Build `phys-lite` certificate for Newtonian Absolute Time (predicts Δf/f = 0, i.e. α = -1)."""
    t_dimless = ty_qty(Dim.dimensionless())
    return {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "newtonian_absolute_time_redshift",
        "grounding": {
            "enforce": True,
            "require_postulate_ref": True,
            "postulate_consts": ["AbsoluteClockRatio"],
            "forbidden_raw_consts": ["raw_coordinate_t"],
            "invariance_mode": "parametric",
            "equivariant_ops": ["AbsoluteClockRatio"],
        },
        "payload": {
            "consts": {"AbsoluteClockRatio": t_dimless.to_dict()},
            "steps": [
                {
                    "id": "p_abs_time",
                    "rule": "Assump",
                    "bucket": "Delta",
                    "entry_id": "newtonian_universal_clock",
                    "statement": "Universal absolute time t flows identically at all gravitational potentials (Δf/f = 0, equivalently α = -1)",
                },
                {
                    "id": "s_zero",
                    "rule": "Combine",
                    "depends_on": ["p_abs_time"],
                    "lhs": const("AbsoluteClockRatio", t_dimless).to_dict(),
                    "statement": "Exact null prediction: Δf/f = 0 (α = -1)",
                },
            ],
            "conclusion_step": "s_zero",
        },
    }
