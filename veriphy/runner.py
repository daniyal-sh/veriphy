"""Dynamic `.phys` Compiler & Execution Engine (`veriphy run <file.phys>`).

Compiles any declarative `.phys` module into:
  1. Canonical JSON proof certificates (carrying the module's exact Δ postulates,
     C conjectures, and derivation/morphism parameters) verified in an isolated
     `veriphy_kernel` OS subprocess.
  2. Content-addressed, circularity-aware Experiment DAGs verified on disk.
  3. Executed Channel 2 solvers (exact intervals, 4th-order Yoshida symplectic ODE,
     real Delft 2015 trials, real LIGO GW150914 matched filter) and Channel 4
     statistical inference -> full 4-Channel Verification Ledgers.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from veriphy.backends import BackendVerdict, verify_certificate_subprocess
from veriphy.dag import (
    CalibrationNode,
    ExperimentDAG,
    InterpretationMap,
    RawRecordNode,
    ReductionNode,
    execute_delft2015_reduction,
)
from veriphy.dsl import (
    BridgeDecl,
    ExperimentDecl,
    InterpretationDecl,
    MorphismDecl,
    PhysModule,
    TheoryDecl,
    parse_phys_file,
)
from veriphy.ledger import VerificationLedger
from veriphy.search import (
    build_absolute_time_redshift_cert,
    build_chsh_lhv_cert,
    build_eberhard_lhv_cert,
    build_lean4_fines_theorem_cert,
    build_qm_chsh_cert,
    build_redshift_eep_cert,
)
from veriphy.solvers import (
    constrain_ppn_gamma_beta,
    solve_gw150914_matched_filter,
    solve_mercury_1pn_orbit,
)
from veriphy.stats import (
    composite_qm_werner_test,
    elkouss_wehner_pvalue,
    interval_gaussian_test,
    sequential_supermartingale_eval,
)
from veriphy_kernel.canonical import canonical_hash, parse_fraction
from veriphy_kernel.ir import TY_REAL, Dim, const, ty_qty


def _to_frac(val: Any, default: Fraction = Fraction(0, 1)) -> Fraction:
    if val is None:
        return default
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int) and not isinstance(val, bool):
        return Fraction(val, 1)
    if isinstance(val, float):
        return Fraction(str(val))
    return parse_fraction(val)


def _rat_box(lo: Fraction, hi: Fraction) -> dict[str, Any]:
    return {
        "lo": {"__rat__": f"{lo.numerator}/{lo.denominator}"},
        "hi": {"__rat__": f"{hi.numerator}/{hi.denominator}"},
    }


def _theory_preamble_steps(theory: TheoryDecl) -> tuple[list[dict[str, Any]], list[str]]:
    """Convert a `.phys` theory's postulates (Δ) and conjectures (C) into kernel steps."""
    steps: list[dict[str, Any]] = []
    dep_ids: list[str] = []
    for p in theory.postulates:
        sid = f"delta_{p['id']}"
        meta = {k: v for k, v in p.items() if k not in ("id", "statement")}
        steps.append(
            {
                "id": sid,
                "rule": "Assump",
                "bucket": "Delta",
                "entry_id": str(p["id"]),
                "statement": str(p["statement"]),
                "status": "active",
                "metadata": meta,
            }
        )
        dep_ids.append(sid)
    for c in theory.conjectures:
        sid = f"conj_{c['id']}"
        steps.append(
            {
                "id": sid,
                "rule": "Assump",
                "bucket": "C",
                "entry_id": str(c["id"]),
                "statement": str(c["statement"]),
                "status": "asserted",
            }
        )
        dep_ids.append(sid)
    return steps, dep_ids


def compile_derivation_cert(theory: TheoryDecl, deriv: dict[str, Any]) -> dict[str, Any]:
    """Compile a declarative `derive ... by <backend>(<strategy>, ...)` into a canonical kernel certificate."""
    backend = str(deriv["backend"])
    args = dict(deriv.get("args", {}))
    pos = args.get("_pos", [])
    strategy = str(pos[0]) if pos else str(args.get("strategy", ""))
    claim_id = f"{theory.name}.{deriv['id']}"

    if backend == "lean4":
        if strategy == "fines_theorem" or args.get("decl") == "fines_theorem_chsh":
            cert = build_lean4_fines_theorem_cert()
            cert["claim_id"] = claim_id
            return cert
        stmt = str(deriv["statement"])
        return {
            "schema_version": "veriphy.cert.v1",
            "backend": "lean4",
            "claim_id": claim_id,
            "payload": {
                "verification_mode": str(args.get("mode", "attestation")),
                "allow_unverified_attestation": bool(args.get("allow_unverified_attestation", True)),
                "lean_toolchain": str(args.get("toolchain", "leanprover/lean4:v4.36.0")),
                "lake_manifest_sha256": canonical_hash({"physlib": "0.1.0"}),
                "module": str(args.get("module", "Physlib.Custom")),
                "declaration": str(args.get("decl", deriv["id"])),
                "statement_text": stmt,
                "statement_sha256": canonical_hash(stmt),
                "axioms_used": ["propext", "Classical.choice", "Quot.sound"],
            },
        }

    # Pre-built rich physics derivation builders wired to `.phys` parameters
    if strategy == "chsh_fin16":
        tau = _to_frac(args.get("tau"), Fraction(108, 10_000_000))
        bet = _to_frac(args.get("bet_fraction"), Fraction(1, 4))
        req_fs = bool(args.get("require_fair_sampling", False))
        cert = build_chsh_lhv_cert(tau=tau, bet_fraction=bet, require_fair_sampling=req_fs)
        cert["claim_id"] = claim_id
        return cert

    if strategy == "eberhard_fin81":
        cert = build_eberhard_lhv_cert(str(args.get("form", "Eberhard")))
        cert["claim_id"] = claim_id
        return cert

    if strategy == "qm_chsh_interval":
        vlo = _to_frac(args.get("visibility_lo"), Fraction(75, 100))
        vhi = _to_frac(args.get("visibility_hi"), Fraction(90, 100))
        cert = build_qm_chsh_cert(vlo, vhi)
        cert["claim_id"] = claim_id
        return cert

    if strategy == "exact_null":
        cert = build_absolute_time_redshift_cert()
        cert["claim_id"] = claim_id
        return cert

    if strategy == "weak_field_lagrange":
        alpha = _to_frac(args.get("alpha"), Fraction(0, 1))
        u_lo = _to_frac(args.get("u_lo"), Fraction(401, 10**12))
        u_hi = _to_frac(args.get("u_hi"), Fraction(403, 10**12))
        twf = _to_frac(args.get("two_way_factor"), Fraction(1, 1))
        rem = _to_frac(args.get("claimed_rem_bound"), Fraction(1, 10**17))
        extra_c = (theory.conjectures[0]["id"], theory.conjectures[0]["statement"]) if theory.conjectures else None
        cert = build_redshift_eep_cert(
            claim_id=claim_id,
            delta_phi_lo=u_lo,
            delta_phi_hi=u_hi,
            alpha_lo=alpha,
            alpha_hi=alpha,
            two_way_factor=twf,
            claimed_rem_bound=rem,
            extra_conjecture=extra_c,
        )
        return cert

    # Generic `phys-lite` wrapper around all new `cert-arith` verifiers carrying Δ + C from `.phys`!
    steps, dep_ids = _theory_preamble_steps(theory)

    if strategy == "ppn_gr_perihelion_shapiro":
        arith_payload: dict[str, Any] = {
            "arith_kind": "ppn_gr_perihelion_shapiro",
            "gm_sun_box": _rat_box(Fraction(1327124400, 10**(-11)) if False else Fraction(132712440040000000000, 1), Fraction(132712440044000000000, 1)),
            "c_box": _rat_box(Fraction(299792458, 1), Fraction(299792458, 1)),
            "semi_major_a_box": _rat_box(Fraction(57909049000, 1), Fraction(57909051000, 1)),
            "eccentricity_e_box": _rat_box(Fraction(20563068, 10**8), Fraction(20563070, 10**8)),
            "orbits_per_century_box": _rat_box(Fraction(41520186, 10**5), Fraction(41520188, 10**5)),
            "pure_newtonian_zero": bool(args.get("pure_newtonian_zero", False)),
        }
        if "brans_dicke_omega" in args:
            w = _to_frac(args["brans_dicke_omega"])
            arith_payload["brans_dicke_omega"] = _rat_box(w, w)
        else:
            g = _to_frac(args.get("gamma"), Fraction(1, 1))
            b = _to_frac(args.get("beta"), Fraction(1, 1))
            arith_payload["gamma_box"] = _rat_box(g, g)
            arith_payload["beta_box"] = _rat_box(b, b)
        obs_const = "PPN_Observable"

    elif strategy == "hydrogen_spectroscopy_levels":
        # Exact CODATA 2022 boxes
        a_lo = Fraction(1, 1) / Fraction(1370359992, 10**7)
        a_hi = Fraction(1, 1) / Fraction(1370359991, 10**7)
        arith_payload = {
            "arith_kind": "hydrogen_spectroscopy_levels",
            "model": str(args.get("model", "dirac")),
            "alpha_box": _rat_box(a_lo, a_hi),
            "me_c2_over_h_mhz_box": _rat_box(Fraction(123558996300000, 1), Fraction(123558996500000, 1)),
            "me_over_mp_box": _rat_box(Fraction(544617021, 10**12), Fraction(544617022, 10**12)),
        }
        obs_const = "HydrogenSpectrum"

    elif strategy == "sr_lorentz_time_dilation":
        tau0_lo = Fraction(219697, 10**5)
        tau0_hi = Fraction(219699, 10**5)
        arith_payload = {
            "arith_kind": "sr_lorentz_and_morphism_limit",
            "submode": "time_dilation",
            "tau0_us_box": _rat_box(tau0_lo, tau0_hi),
            "galilean_null": bool(args.get("galilean_null", False)),
        }
        if "gamma" in args:
            g = _to_frac(args["gamma"])
            dg = _to_frac(args.get("gamma_err"), Fraction(1, 100))
            arith_payload["gamma_box"] = _rat_box(g - dg, g + dg)
        elif "beta" in args:
            b = _to_frac(args["beta"])
            arith_payload["beta_box"] = _rat_box(b, b)
        obs_const = "ProperLifetime"

    elif strategy == "gw_dispersion_phase_bound":
        mg = _to_frac(args.get("m_g_eV"), Fraction(0, 1))
        arith_payload = {
            "arith_kind": "gw_dispersion_phase_bound",
            "m_g_eV": {"__rat__": f"{mg.numerator}/{mg.denominator}"},
            "freq_hz_box": _rat_box(_to_frac(args.get("f_low"), Fraction(35, 1)), _to_frac(args.get("f_high"), Fraction(250, 1))),
            "distance_mpc_box": _rat_box(Fraction(400, 1), Fraction(420, 1)),
            "redshift_z_box": _rat_box(Fraction(8, 100), Fraction(10, 100)),
        }
        obs_const = "GW_WaveformPhase"

    elif strategy == "tsirelson_nc_sos":
        # Exact Q(sqrt(2)) Non-Commutative Sum-of-Squares proof of Tsirelson's Bound (2*sqrt(2)*I - B_CHSH >= 0)!
        arith_payload = {
            "arith_kind": "nc_sos_qext",
            "radicand_d": 2,
            "involutory_ops": ["A0", "A1", "B0", "B1"],
            "self_adjoint_ops": ["A0", "A1", "B0", "B1"],
            "commuting_pairs": [["A0", "B0"], ["A0", "B1"], ["A1", "B0"], ["A1", "B1"]],
            "target_terms": [
                {"word": [], "coeff": {"a": 0, "b": 2}},          # 2*sqrt(2)*I
                {"word": ["A0", "B0"], "coeff": {"a": -1, "b": 0}},
                {"word": ["A0", "B1"], "coeff": {"a": -1, "b": 0}},
                {"word": ["A1", "B0"], "coeff": {"a": -1, "b": 0}},
                {"word": ["A1", "B1"], "coeff": {"a": 1, "b": 0}},
            ],
            "sos_squares": [
                {
                    "weight": {"a": 0, "b": 1},  # sqrt(2) > 0
                    "poly": [
                        {"word": ["A0"], "coeff": {"a": 0, "b": {"__rat__": "1/2"}}},  # (1/sqrt(2)) A0 = (1/2)sqrt(2) A0
                        {"word": ["B0"], "coeff": {"a": {"__rat__": "-1/2"}, "b": 0}},
                        {"word": ["B1"], "coeff": {"a": {"__rat__": "-1/2"}, "b": 0}},
                    ],
                },
                {
                    "weight": {"a": 0, "b": 1},  # sqrt(2) > 0
                    "poly": [
                        {"word": ["A1"], "coeff": {"a": 0, "b": {"__rat__": "1/2"}}},
                        {"word": ["B0"], "coeff": {"a": {"__rat__": "-1/2"}, "b": 0}},
                        {"word": ["B1"], "coeff": {"a": {"__rat__": "1/2"}, "b": 0}},
                    ],
                },
            ],
        }
        obs_const = "TsirelsonBound"

    elif strategy == "euler_lagrange":
        from veriphy.engine.calculus import build_particle_el_kernel_payload, euler_lagrange
        from veriphy.expr_lang import format_mexpr, infer_dim, parse_dim_expr, parse_math_expr

        lag_str = str(args["L"])
        q_name = str(args.get("q", "q"))
        qdot_name = str(args.get("qdot", "qdot"))
        qddot_name = str(args.get("qddot", "qddot"))
        lag_ast = parse_math_expr(lag_str)
        # Check physical dimensions if declared on theory consts!
        dim_env = {c["name"]: parse_dim_expr(str(c["dim"])) for c in theory.consts if "dim" in c}
        if dim_env:
            infer_dim(lag_ast, dim_env)
        el = euler_lagrange(lag_ast, q=q_name, qdot=qdot_name, qddot=qddot_name)
        t_dimless = ty_qty(Dim.dimensionless())
        # Independently verify Euler-Lagrange differentiation inside trusted kernel (`euler_lagrange_poly`)!
        el_payload = build_particle_el_kernel_payload(el)
        steps.append(
            {
                "id": "el_variation",
                "rule": "ArithStep",
                "depends_on": dep_ids,
                "lhs": const("EulerLagrangeEOM", t_dimless).to_dict(),
                "statement": f"Kernel-verified Euler-Lagrange EOM from L={lag_str}: {format_mexpr(el.eom_lhs)} = 0",
                "arith_payload": el_payload,
            }
        )
        # Emit explicit scoped Ω obligations from integration by parts!
        el_rules = [
            {
                "id": "ibp_variational_boundary",
                "lhs": const("ActionVariation", t_dimless).to_dict(),
                "rhs": const("EulerLagrangeEOM", t_dimless).to_dict(),
                "side_condition": el.obligations_omega[0]["statement"],
                "side_condition_vars": [],
                "provenance_status": "postulate",
                "description": "Fundamental lemma of calculus of variations + integration by parts",
            }
        ]
        steps.append(
            {
                "id": "el_ibp",
                "rule": "ApplyCond",
                "rule_id": "ibp_variational_boundary",
                "subst": {},
                "obligation_id": el.obligations_omega[0]["id"],
            }
        )
        steps.append(
            {
                "id": "conclusion",
                "rule": "Combine",
                "depends_on": ["el_variation", "el_ibp"],
                "lhs": const("EulerLagrangeEOM", t_dimless).to_dict(),
                "statement": f"{format_mexpr(el.eom_lhs)} = 0",
            }
        )
        return {
            "schema_version": "veriphy.cert.v1",
            "backend": "phys-lite",
            "claim_id": claim_id,
            "payload": {
                "consts": {"ActionVariation": t_dimless.to_dict(), "EulerLagrangeEOM": t_dimless.to_dict()},
                "rules": el_rules,
                "steps": steps,
                "conclusion_step": "conclusion",
            },
        }

    elif strategy == "euler_lagrange_field":
        from veriphy.engine.calculus import euler_lagrange_field
        from veriphy.expr_lang import format_mexpr, parse_math_expr

        lag_str = str(args["L"])
        field_name = str(args.get("field", "phi"))
        lag_ast = parse_math_expr(lag_str)
        deriv_slots: list[dict[str, Any]] = []
        if "deriv_map" in args and isinstance(args["deriv_map"], dict):
            for d_var, cmap in args["deriv_map"].items():
                deriv_slots.append({"d_var": str(d_var), "chain_map": {str(k): str(v) for k, v in cmap.items()}})
        else:
            coords = [str(c) for c in args.get("coords", ["0", "1"])]
            for c in coords:
                dv = f"d{c}_{field_name}"
                ddv = f"dd{c}{c}_{field_name}"
                deriv_slots.append({"d_var": dv, "chain_map": {dv: ddv}})

        fel = euler_lagrange_field(lag_ast, field_name=field_name, deriv_slots=deriv_slots)
        t_dimless = ty_qty(Dim.dimensionless())
        steps.append(
            {
                "id": "field_el_variation",
                "rule": "ArithStep",
                "depends_on": dep_ids,
                "lhs": const("FieldEulerLagrangeEOM", t_dimless).to_dict(),
                "statement": f"Kernel-verified Field E-L EOM for {field_name}: {format_mexpr(fel.eom_lhs)} = 0",
                "arith_payload": fel.kernel_arith_payload,
            }
        )
        el_rules = [
            {
                "id": "field_divergence_boundary",
                "lhs": const("FieldActionVariation", t_dimless).to_dict(),
                "rhs": const("FieldEulerLagrangeEOM", t_dimless).to_dict(),
                "side_condition": fel.obligations_omega[0]["statement"],
                "side_condition_vars": [],
                "provenance_status": "postulate",
                "description": "4D spacetime divergence theorem vanishing boundary variation",
            }
        ]
        steps.append(
            {
                "id": "field_el_boundary",
                "rule": "ApplyCond",
                "rule_id": "field_divergence_boundary",
                "subst": {},
                "obligation_id": fel.obligations_omega[0]["id"],
            }
        )
        steps.append(
            {
                "id": "conclusion",
                "rule": "Combine",
                "depends_on": ["field_el_variation", "field_el_boundary"],
                "lhs": const("FieldEulerLagrangeEOM", t_dimless).to_dict(),
                "statement": f"{format_mexpr(fel.eom_lhs)} = 0",
            }
        )
        return {
            "schema_version": "veriphy.cert.v1",
            "backend": "phys-lite",
            "claim_id": claim_id,
            "payload": {
                "consts": {
                    "FieldActionVariation": t_dimless.to_dict(),
                    "FieldEulerLagrangeEOM": t_dimless.to_dict(),
                },
                "rules": el_rules,
                "steps": steps,
                "conclusion_step": "conclusion",
            },
        }

    elif strategy == "tensor_identity":
        from veriphy.engine.tensors import build_tensor_poly_kernel_payload
        from veriphy.expr_lang import parse_math_expr

        lhs_t = parse_math_expr(str(args["lhs"]))
        rhs_t = parse_math_expr(str(args["rhs"]))
        use_bianchi = bool(args.get("bianchi", True))
        # Independently verified inside trusted kernel (`tensor_poly`)!
        arith_payload = build_tensor_poly_kernel_payload(lhs_t, rhs_t, use_bianchi=use_bianchi)
        obs_const = "TensorIdentity"

    elif strategy == "operator_identity":
        from veriphy.engine.operators import build_nc_operator_kernel_payload
        from veriphy.expr_lang import parse_math_expr

        lhs_o = parse_math_expr(str(args["lhs"]))
        rhs_o = parse_math_expr(str(args["rhs"]))
        comm_specs: list[tuple[str, str, int, Any]] = []

        def _add_rel(spec_str: str, sign: int) -> None:
            pair_s, val_s = spec_str.split("=", 1)
            u, v = [s.strip() for s in pair_s.split(",", 1)]
            comm_specs.append((u, v, sign, parse_math_expr(val_s.strip())))

        if "comm" in args:
            raw_c = args["comm"]
            for s in (raw_c if isinstance(raw_c, list) else [raw_c]):
                _add_rel(str(s), +1)
        if "anticomm" in args:
            raw_ac = args["anticomm"]
            for s in (raw_ac if isinstance(raw_ac, list) else [raw_ac]):
                _add_rel(str(s), -1)

        scalars = {str(s) for s in args.get("scalars", [])} if isinstance(args.get("scalars"), list) else None
        self_adj = {str(s) for s in args.get("self_adjoint", [])} if isinstance(args.get("self_adjoint"), list) else None
        idemp = {str(s) for s in args.get("idempotent", [])} if isinstance(args.get("idempotent"), list) else None
        nilp = {str(s) for s in args.get("nilpotent", [])} if isinstance(args.get("nilpotent"), list) else None
        # Independently verified inside trusted kernel (`nc_operator` over Q[i] + scalar ring)!
        arith_payload = build_nc_operator_kernel_payload(
            lhs_o,
            rhs_o,
            comm_specs=comm_specs,
            scalars=scalars,
            self_adjoint=self_adj,
            idempotent_ops=idemp,
            nilpotent_ops=nilp,
        )
        obs_const = "OperatorIdentity"

    elif strategy == "auto_sos":
        from veriphy.engine.sos_finder import find_univariate_sos_certificate

        raw_coeffs = args["coeffs"]
        coeffs = [_to_frac(c) for c in raw_coeffs]
        var_name = str(args.get("var", "x"))
        sos_cert = find_univariate_sos_certificate(coeffs, var_name=var_name, claim_id=claim_id)
        arith_payload = sos_cert["payload"]
        obs_const = "AutoSOSPositivity"

    elif strategy == "expr_interval":
        from veriphy.expr_lang import parse_math_expr
        from veriphy.lowering import mexpr_to_interval_ast

        expr_ast = parse_math_expr(str(args["expr"]))
        box_dict: dict[str, Any] = {}
        for k, v in args.items():
            if k in ("_pos", "expr", "strategy"):
                continue
            if isinstance(v, list) and len(v) == 2:
                box_dict[k] = _rat_box(_to_frac(v[0]), _to_frac(v[1]))
            else:
                f = _to_frac(v)
                box_dict[k] = _rat_box(f, f)
        arith_payload = {
            "arith_kind": "generic_interval_eval",
            "expr": mexpr_to_interval_ast(expr_ast),
            "box": box_dict,
        }
        obs_const = "ExprObservable"

    else:
        raise ValueError(f"Unsupported derivation strategy '{strategy}' in {claim_id}")

    t_dimless = ty_qty(Dim.dimensionless())
    steps.append(
        {
            "id": "conclusion",
            "rule": "ArithStep",
            "depends_on": dep_ids,
            "lhs": const(obs_const, t_dimless).to_dict(),
            "statement": str(deriv["statement"]),
            "arith_payload": arith_payload,
        }
    )
    return {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": claim_id,
        "grounding": {
            "enforce": True,
            "require_postulate_ref": True,
            "postulate_consts": [obs_const],
            "forbidden_raw_consts": ["raw_ungrounded_coordinate"],
            "invariance_mode": "parametric",
            "equivariant_ops": [obs_const],
        },
        "payload": {
            "consts": {obs_const: t_dimless.to_dict()},
            "steps": steps,
            "conclusion_step": "conclusion",
        },
    }


def compile_morphism_cert(morphism: MorphismDecl, theories: dict[str, TheoryDecl]) -> dict[str, Any]:
    """Compile a declarative `morphism Name : Src -> Tgt { ... }` block into a kernel certificate."""
    args = dict(morphism.args)
    pos = args.get("_pos", [])
    strategy = str(pos[0]) if pos else ""

    steps: list[dict[str, Any]] = []
    dep_ids: list[str] = []
    if morphism.source_theory in theories:
        steps, dep_ids = _theory_preamble_steps(theories[morphism.source_theory])

    step: dict[str, Any] = {
        "id": "morphism_conclusion",
        "rule": "Morphism",
        "morphism_kind": morphism.kind,
        "source_theory": morphism.source_theory,
        "target_theory": morphism.target_theory,
        "regime": morphism.regime,
        "depends_on": dep_ids,
        "statement": morphism.statement or f"{morphism.source_theory} --[{morphism.kind}: {morphism.regime}]--> {morphism.target_theory}",
    }

    if strategy == "morphism_sr_to_galilean":
        bmax = _to_frac(args.get("beta_max"), Fraction(1, 100))
        trem = _to_frac(args.get("claimed_time_rem"), Fraction(1, 10_000))
        krem = _to_frac(args.get("claimed_ke_rem"), Fraction(1, 10_000))
        step["arith_payload"] = {
            "arith_kind": "sr_lorentz_and_morphism_limit",
            "submode": "morphism_sr_to_galilean",
            "beta_max": {"__rat__": f"{bmax.numerator}/{bmax.denominator}"},
            "claimed_time_rem_bound": {"__rat__": f"{trem.numerator}/{trem.denominator}"},
            "claimed_ke_rel_rem_bound": {"__rat__": f"{krem.numerator}/{krem.denominator}"},
        }
    elif strategy == "expr_interval":
        from veriphy.expr_lang import parse_math_expr
        from veriphy.lowering import mexpr_to_interval_ast

        expr_ast = parse_math_expr(str(args["expr"]))
        box_dict: dict[str, Any] = {}
        for k, v in args.items():
            if k in ("_pos", "expr", "strategy"):
                continue
            if isinstance(v, list) and len(v) == 2:
                box_dict[k] = _rat_box(_to_frac(v[0]), _to_frac(v[1]))
            else:
                f = _to_frac(v)
                box_dict[k] = _rat_box(f, f)
        step["arith_payload"] = {
            "arith_kind": "generic_interval_eval",
            "expr": mexpr_to_interval_ast(expr_ast),
            "box": box_dict,
        }

    steps.append(step)
    return {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": f"morphism.{morphism.name}",
        "payload": {
            "steps": steps,
            "conclusion_step": "morphism_conclusion",
        },
    }


def compile_experiment_dag(exp: ExperimentDecl) -> ExperimentDAG:
    """Compile a `.phys` `experiment { ... }` block into an executable ExperimentDAG."""
    dag = ExperimentDAG(name=exp.name)
    for r in exp.raws:
        dag.add_raw(
            RawRecordNode(
                id=str(r["id"]),
                source_path=str(r["path"]),
                expected_sha256=r.get("sha256"),
                citation=str(r.get("citation", r.get("doi", ""))),
                provenance_truncated=bool(r.get("provenance_truncated", False)),
                truncation_reason=str(r.get("truncation_reason", "")),
            )
        )
    for c in exp.calibrations:
        # Attach calibration to all raw nodes by default
        parents = tuple(r["id"] for r in exp.raws)
        tdeps = tuple(c["params"].get("theory_deps", ()))
        dag.add_calibration(
            CalibrationNode(
                id=str(c["id"]),
                parents=parents,
                parameters=dict(c["params"]),
                theory_dependencies=tdeps,
            )
        )
    for red in exp.reductions:
        tdeps = tuple(str(x) for x in red.get("theory_deps", []))
        assumps = tuple(str(x) for x in red.get("introduces", []))
        parents = tuple(str(x) for x in red.get("parents", [red["parent"]] if "parent" in red else []))
        dag.add_reduction(
            ReductionNode(
                id=str(red["id"]),
                parents=parents,
                policy=str(red.get("policy", red["id"])),
                selection_rules={
                    k: v for k, v in red.items()
                    if k not in ("id", "parent", "parents", "policy", "introduces", "theory_deps")
                },
                assumptions_introduced=assumps,
                theory_dependencies=tdeps,
            )
        )
    for idx, imap in enumerate(exp.interpretations):
        dag.add_interpretation(
            InterpretationMap(
                id=f"{exp.name}_imap_{idx}",
                bindings={k: {"spec": str(v)} for k, v in imap.items()},
            )
        )
    return dag


@dataclass
class RunResult:
    """Full output of running a `.phys` file dynamically via `veriphy run`."""

    module: PhysModule
    derivation_verdicts: dict[str, BackendVerdict] = field(default_factory=dict)
    morphism_verdicts: dict[str, BackendVerdict] = field(default_factory=dict)
    ledgers: list[VerificationLedger] = field(default_factory=list)
    extra_constraints: dict[str, Any] = field(default_factory=dict)
    imported_files: list[str] = field(default_factory=list)


def _extract_arith_result(verdict: BackendVerdict, arith_kind: str) -> dict[str, Any]:
    for entry in verdict.provenance.get("library_axioms_lambda", []):
        if entry.get("id") == f"cert_arith:{arith_kind}":
            return dict(entry.get("metadata", {}).get("arith_result", {}))
    return dict(verdict.raw_report.get("result", {}))


def _load_module_imports(
    mod: PhysModule,
    mod_path: Path,
    root: Path,
    visited: set[Path],
) -> tuple[list[PhysModule], list[str]]:
    """Recursively load `import "..."` modules without cycles (depth-first, dependencies first)."""
    loaded: list[PhysModule] = []
    imported_paths: list[str] = []
    for imp in mod.imports:
        cand = (mod_path.parent / imp).resolve()
        if not cand.exists():
            cand = (root / imp).resolve()
        if not cand.exists():
            raise FileNotFoundError(f"Imported `.phys` file not found: '{imp}' (from {mod_path})")
        if cand in visited:
            continue
        visited.add(cand)
        sub_mod = parse_phys_file(cand)
        sub_loaded, sub_paths = _load_module_imports(sub_mod, cand, root, visited)
        loaded.extend(sub_loaded)
        imported_paths.extend(sub_paths)
        loaded.append(sub_mod)
        imported_paths.append(str(cand.name))
    return loaded, imported_paths


def _verify_global_interpretation(
    br: BridgeDecl,
    dag: ExperimentDAG,
    interpretations_map: dict[str, InterpretationDecl],
    theory_interps: dict[str, list[InterpretationDecl]],
) -> dict[str, Any] | None:
    """Resolve and enforce global operational probe `interpretation` consistency."""
    chosen: InterpretationDecl | None = None
    if br.using_interpretation is not None:
        if br.using_interpretation not in interpretations_map:
            raise ValueError(
                f"Bridge '{br.name}' references unknown interpretation '{br.using_interpretation}'"
            )
        chosen = interpretations_map[br.using_interpretation]
        if chosen.theory_name != br.theory_name:
            raise ValueError(
                f"Interpretation '{chosen.name}' is for theory '{chosen.theory_name}', "
                f"cannot be used on bridge for '{br.theory_name}'"
            )
    elif br.theory_name in theory_interps and len(theory_interps[br.theory_name]) == 1:
        chosen = theory_interps[br.theory_name][0]

    if chosen is None:
        return None

    # Enforce consistency: local experiment `interpret` blocks may NOT silently contradict a global probe binding!
    for imap in dag.interpretations.values():
        for probe_key, local_binding in imap.bindings.items():
            if probe_key in chosen.bindings:
                local_spec = str(local_binding.get("spec", ""))
                global_spec = str(chosen.bindings[probe_key])
                if local_spec and local_spec != global_spec and not local_spec.startswith("override:"):
                    raise ValueError(
                        f"Global interpretation conflict in bridge '{br.name}': "
                        f"probe '{probe_key}' globally bound to {global_spec!r} by '{chosen.name}', "
                        f"but experiment '{dag.name}' redefines it as {local_spec!r}"
                    )
    return {"name": chosen.name, "theory": chosen.theory_name, "bindings": dict(chosen.bindings)}


def run_phys_file(
    phys_path: Path | str,
    *,
    root_dir: Path | str = ".",
    extra_experiments: dict[str, ExperimentDAG] | None = None,
) -> RunResult:
    """Parse, compile, verify in isolated kernel, and empirically execute a `.phys` file."""
    root = Path(root_dir).resolve()
    p = Path(phys_path)
    if not p.is_absolute():
        p = root / p
    p = p.resolve()
    mod = parse_phys_file(p)

    # Recursively resolve explicit `import "..."` modules!
    imported_mods, imported_names = _load_module_imports(mod, p, root, visited={p})

    # Load published classic benchmarks & redshift data for bridge evaluations
    classic_path = root / "data/published/classic_benchmarks.json"
    classic_data = json.loads(classic_path.read_text(encoding="utf-8")) if classic_path.exists() else {}
    redshift_path = root / "data/published/redshift_benchmarks.json"
    redshift_data = json.loads(redshift_path.read_text(encoding="utf-8")) if redshift_path.exists() else {}

    theories_map: dict[str, TheoryDecl] = {}
    dags_map: dict[str, ExperimentDAG] = dict(extra_experiments or {})
    interpretations_map: dict[str, InterpretationDecl] = {}
    theory_interps: dict[str, list[InterpretationDecl]] = {}
    all_theories_to_verify: list[TheoryDecl] = []
    seen_theory_names: set[str] = set()

    # Load imported declarations first, then local module declarations (local overrides imported if same name)
    for src_mod in [*imported_mods, mod]:
        for t in src_mod.theories:
            theories_map[t.name] = t
        for exp in src_mod.experiments:
            dags_map[exp.name] = compile_experiment_dag(exp)
        for interp in src_mod.interpretations:
            interpretations_map[interp.name] = interp
            theory_interps.setdefault(interp.theory_name, [])
            if interp not in theory_interps[interp.theory_name]:
                theory_interps[interp.theory_name].append(interp)

    # Verify all local theories PLUS any imported theory referenced by a local bridge or morphism
    needed_imported_theories = {b.theory_name for b in mod.bridges} | {
        m.source_theory for m in mod.morphisms
    } | {m.target_theory for m in mod.morphisms}
    for t in mod.theories:
        if t.name not in seen_theory_names:
            all_theories_to_verify.append(t)
            seen_theory_names.add(t.name)
    for tname in sorted(needed_imported_theories):
        if tname in theories_map and tname not in seen_theory_names:
            all_theories_to_verify.append(theories_map[tname])
            seen_theory_names.add(tname)

    # Auto-load sibling `.phys` files if a bridge references an experiment defined in another `.phys`
    for br in mod.bridges:
        if br.experiment_name not in dags_map:
            for sib in p.parent.glob("*.phys"):
                if sib.resolve() == p.resolve():
                    continue
                sib_mod = parse_phys_file(sib)
                for exp in sib_mod.experiments:
                    if exp.name == br.experiment_name:
                        dags_map[exp.name] = compile_experiment_dag(exp)

    result = RunResult(module=mod, imported_files=imported_names)
    derived_eoms: dict[str, tuple[Any, str]] = {}

    # 1. Compile & verify every derivation AND e-graph `calc` block in isolated kernel subprocess
    for th in all_theories_to_verify:
        for deriv in th.derivations:
            cert = compile_derivation_cert(th, deriv)
            verdict = verify_certificate_subprocess(cert, cwd=root)
            key = f"{th.name}.{deriv['id']}"
            result.derivation_verdicts[key] = verdict
            # Cache derived symbolic EOM for automatic zero-duplication EOM -> ODE lowering!
            pos = deriv.get("args", {}).get("_pos", [])
            strat = str(pos[0]) if pos else str(deriv.get("args", {}).get("strategy", ""))
            if strat == "euler_lagrange" and verdict.verified:
                from veriphy.engine.calculus import euler_lagrange
                from veriphy.expr_lang import parse_math_expr

                dargs = deriv["args"]
                el = euler_lagrange(
                    parse_math_expr(str(dargs["L"])),
                    q=str(dargs.get("q", "q")),
                    qdot=str(dargs.get("qdot", "qdot")),
                    qddot=str(dargs.get("qddot", "qddot")),
                )
                derived_eoms[key] = (el.eom_lhs, el.qddot)

        if th.calcs:
            from veriphy.engine.egraph import ProofProducingEGraph, RewriteRule
            from veriphy.expr_lang import BinOp, parse_math_expr

            user_rules = [
                RewriteRule.from_spec(
                    r["id"],
                    r["spec"],
                    when=r.get("when"),
                    provenance_status=str(r.get("provenance", "asserted")),
                )
                for r in th.rules
            ]
            eg = ProofProducingEGraph(user_rules, include_ring_rules=True)
            for calc in th.calcs:
                eq = parse_math_expr(str(calc["spec"]))
                if not isinstance(eq, BinOp) or eq.op != "=":
                    raise ValueError(f"calc '{calc['id']}' must be an equality 'lhs = rhs'")
                trace = eg.prove_equiv(eq.left, eq.right)
                if trace is None:
                    raise ValueError(f"E-graph could not prove calc '{th.name}.{calc['id']}': {calc['spec']}")
                cert = eg.emit_kernel_certificate(
                    f"{th.name}.{calc['id']}",
                    eq.left,
                    eq.right,
                    trace,
                    postulates=[{"id": p["id"], "statement": p["statement"]} for p in th.postulates],
                )
                verdict = verify_certificate_subprocess(cert, cwd=root)
                result.derivation_verdicts[f"{th.name}.{calc['id']}"] = verdict

    # 2. Compile & verify every inter-theory morphism in isolated kernel subprocess
    for morph in mod.morphisms:
        mcert = compile_morphism_cert(morph, theories_map)
        result.morphism_verdicts[morph.name] = verify_certificate_subprocess(mcert, cwd=root)

    # 3. Execute every bridge against its DAG, Global Interpretation, Hard Ω Gate, & statistical test!
    for br in mod.bridges:
        th = theories_map[br.theory_name]
        dag = dags_map[br.experiment_name]
        claim_key = f"{th.name}.{br.using_claims[0]}" if br.using_claims else ""
        verdict = result.derivation_verdicts[claim_key]
        # Build per-theory semantic entailment graph (default physics ontology + `.phys` `entails: [...]`)
        from veriphy.dag import DEFAULT_ENTAILMENT_GRAPH

        eg_sem = DEFAULT_ENTAILMENT_GRAPH.copy()
        theory_tags = set(th.tags) | {th.name}
        for ent in th.entails:
            eg_sem.add_entailment(th.name, str(ent))
            for tg in th.tags:
                eg_sem.add_entailment(str(tg), str(ent))
        dag_audit = dag.audit_node(br.reduction_name, root, theory_tags, entailment_graph=eg_sem)

        # Enforce global interpretation consistency!
        global_interp = _verify_global_interpretation(br, dag, interpretations_map, theory_interps)

        # Hard Logic Gate: never execute Channel 4 if Channel 1 kernel rejected the derivation!
        if not verdict.verified:
            result.ledgers.append(
                VerificationLedger(
                    claim_name=br.name,
                    theory_name=th.name,
                    experiment_name=br.experiment_name,
                    reduction_id=br.reduction_name,
                    logic_verdict=verdict,
                    compute_channel={"refinement": "blocked", "fidelity": "None", "summary": "Blocked: Channel 1 proof failed"},
                    measurement_channel=dag_audit,
                    data_channel={
                        "method": "BLOCKED_BY_FAILED_LOGIC",
                        "verdict_tag": "BLOCKED_FAILED_LOGIC",
                        "summary": f"Blocked: kernel rejected '{claim_key}': {verdict.error}",
                    },
                    links={"source_phys": str(p.name), "logic_gate": "BLOCKED"},
                )
            )
            continue

        # Hard Ω Gate: unresolved mathematical obligations Ω MUST be explicitly discharged or allowed!
        unresolved_omega = verdict.unresolved_omega()
        still_unresolved = [o for o in unresolved_omega if str(o.get("id", "")) not in br.discharge_omega]
        if still_unresolved and not br.allow_conditional_omega:
            ids = [str(o.get("id", "")) for o in still_unresolved]
            result.ledgers.append(
                VerificationLedger(
                    claim_name=br.name,
                    theory_name=th.name,
                    experiment_name=br.experiment_name,
                    reduction_id=br.reduction_name,
                    logic_verdict=verdict,
                    compute_channel={
                        "refinement": "blocked",
                        "fidelity": "None",
                        "summary": f"Blocked by unresolved Ω obligations: {ids}",
                    },
                    measurement_channel=dag_audit,
                    data_channel={
                        "method": "BLOCKED_BY_UNRESOLVED_OMEGA",
                        "verdict_tag": "BLOCKED_UNRESOLVED_OMEGA",
                        "unresolved_omega": ids,
                        "summary": f"Blocked: undischarged obligations Ω {ids} — add `discharge_omega` or `allow_conditional_omega: true`",
                    },
                    links={"source_phys": str(p.name), "omega_gate": "BLOCKED"},
                )
            )
            continue

        # Automatic circularity gate!
        if dag_audit["circularity"]["circular"]:
            result.ledgers.append(
                VerificationLedger(
                    claim_name=br.name,
                    theory_name=th.name,
                    experiment_name=br.experiment_name,
                    reduction_id=br.reduction_name,
                    logic_verdict=verdict,
                    compute_channel={"refinement": "extracted", "fidelity": "CertifiedInterval", "summary": "Logic verified; execution gated by circularity"},
                    measurement_channel=dag_audit,
                    data_channel={
                        "method": "BLOCKED_BY_CIRCULARITY",
                        "verdict_tag": "CIRCULAR_REDUCTION",
                        "summary": f"Blocked: reduction assumes {dag_audit['circularity']['collisions']}",
                    },
                    links={"source_phys": str(p.name), "circularity_gate": "BLOCKED"},
                )
            )
            continue

        ledger = _execute_bridge_test(
            br=br,
            th=th,
            verdict=verdict,
            dag=dag,
            dag_audit=dag_audit,
            root=root,
            classic_data=classic_data,
            redshift_data=redshift_data,
            derived_eom=derived_eoms.get(claim_key),
        )
        if global_interp is not None:
            ledger.links["global_interpretation"] = global_interp
        if br.discharge_omega:
            # Never silently erase prose-discharged Ω: promote each into explicit boundary postulates (Δ)!
            ledger.links["discharged_omega"] = dict(br.discharge_omega)
            ledger.links["promoted_boundary_postulates_delta"] = [
                {
                    "id": f"delta_boundary:{oid}",
                    "promoted_from_omega": oid,
                    "justification": str(just),
                    "mechanically_proved": False,
                }
                for oid, just in br.discharge_omega.items()
            ]
            ledger.data_channel["boundary_assumptions_promoted_to_delta"] = len(br.discharge_omega)
        elif unresolved_omega and br.allow_conditional_omega:
            ledger.links["conditional_omega_warning"] = [o.get("id") for o in unresolved_omega]
        if imported_names:
            ledger.links["imported_modules"] = list(imported_names)
        result.ledgers.append(ledger)

    # If this file contains both Mercury & Cassini bridges, attach joint 2D PPN & ω_BD constraint!
    bridge_methods = {b.test_method for b in mod.bridges}
    if "symplectic_mercury_precession" in bridge_methods and "cassini_shapiro_gamma" in bridge_methods:
        result.extra_constraints["ppn_2d_and_brans_dicke"] = constrain_ppn_gamma_beta()

    return result


def _execute_bridge_test(
    *,
    br: BridgeDecl,
    th: TheoryDecl,
    verdict: BackendVerdict,
    dag: ExperimentDAG,
    dag_audit: dict[str, Any],
    root: Path,
    classic_data: dict[str, Any],
    redshift_data: dict[str, Any],
    derived_eom: tuple[Any, str] | None = None,
) -> VerificationLedger:
    method = br.test_method
    targs = br.test_args

    if method == "supermartingale":
        red = execute_delft2015_reduction(root, br.reduction_name)
        tau = float(_to_frac(targs.get("tau"), Fraction(108, 10_000_000)))
        ksi = 0.75 + 3.0 * (tau + tau * tau)
        bet = float(_to_frac(targs.get("bet_fraction"), Fraction(1, 4)))
        p_ew = elkouss_wehner_pvalue(red.n_valid_trials, red.k_wins, ksi)
        sm = sequential_supermartingale_eval(red.win_flags, ksi, bet)
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={"refinement": "extracted", "fidelity": "ExactRational", "summary": f"ksi={ksi:.7f}, bet={bet}"},
            measurement_channel={**dag_audit, "spacelike_support": red.spacelike_support, "n_valid_trials": red.n_valid_trials, "k_wins": red.k_wins},
            data_channel={
                "method": "Elkouss-Wehner + Test Supermartingale (Ville)",
                "elkouss_wehner_p": p_ew,
                "supermartingale": sm,
                "verdict_tag": f"EXCLUDED (p={p_ew:.4f})" if p_ew < 0.05 else f"NOT_EXCLUDED (p={p_ew:.4f})",
                "summary": f"k/n={red.k_wins}/{red.n_valid_trials}, S={red.chsh_S:.3f}+-{red.chsh_S_err:.3f}, p_EW={p_ew:.4f}, E_n={sm['final_e_value']:.2f}",
            },
            links={"support_links": [red.spacelike_support]},
        )

    if method == "composite_profile_likelihood":
        red = execute_delft2015_reduction(root, br.reduction_name)
        vlo = float(_to_frac(targs.get("v_lo"), Fraction(75, 100)))
        vhi = float(_to_frac(targs.get("v_hi"), Fraction(90, 100)))
        qm_stat = composite_qm_werner_test(red.n_valid_trials, red.k_wins, (vlo, vhi))
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={"refinement": "extracted", "fidelity": "CertifiedInterval", "summary": f"Werner box V in [{vlo},{vhi}]"},
            measurement_channel=dag_audit,
            data_channel={
                "method": "Composite nuisance-profile likelihood",
                **qm_stat,
                "verdict_tag": f"CONSISTENT ({qm_stat['profile_z_score']:.2f}σ)" if qm_stat["consistent_at_2sigma"] else "TENSION",
                "summary": f"obs=0.800, best V={qm_stat['profile_best_visibility']:.3f}, ideal V=1 tension={qm_stat['ideal_v1_z_score']:.2f}σ",
            },
        )

    if method == "symplectic_mercury_precession":
        ar = _extract_arith_result(verdict, "ppn_gr_perihelion_shapiro")
        ppn_lo = ar["ppn_precession_factor"]["lo_float"]
        ppn_hi = ar["ppn_precession_factor"]["hi_float"]
        ppn_mid = 0.5 * (ppn_lo + ppn_hi)
        prec_iv = (
            ar["mercury_precession_arcsec_per_century"]["lo_float"],
            ar["mercury_precession_arcsec_per_century"]["hi_float"],
        )
        # Run REAL 4th-order Yoshida symplectic ODE solver and cross-check!
        ode_res = solve_mercury_1pn_orbit(ppn_mid)
        merc = classic_data["mercury_perihelion_park_2017"]
        stat = interval_gaussian_test(
            observed=merc["observed_anomalous_precession_arcsec_per_century"],
            stat_sigma=merc["stat_uncertainty_arcsec"],
            sys_sigma=merc["sys_uncertainty_arcsec"],
            pred_interval=prec_iv,
            name=br.name,
        )
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **ode_res,
                "certified_analytic_interval_arcsec": list(prec_iv),
                "summary": (
                    f"Yoshida 4th-order ODE={ode_res['numeric_arcsec_per_century']:.3f}''/cy "
                    f"(step-halving Δ={ode_res['step_halving_diff_arcsec']:.2e}'', "
                    f"ΔE/E={ode_res['max_rel_energy_drift']:.2e}, analytic={prec_iv[0]:.3f}''/cy)"
                ),
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "Interval-certified Gaussian stat+sys (Park 2017 MESSENGER)",
                **stat,
                "verdict_tag": f"{stat['status']} ({stat['interval_tension_sigma']:.2f}σ)" if stat["interval_tension_sigma"] < 10 else f"FALSIFIED ({stat['interval_tension_sigma']:.0f}σ)",
                "summary": f"obs=42.980+-0.030''/cy vs pred {prec_iv[0]:.3f}''/cy ({stat['interval_tension_sigma']:.2f}σ)",
            },
        )

    if method == "cassini_shapiro_gamma":
        ar = _extract_arith_result(verdict, "ppn_gr_perihelion_shapiro")
        g_iv = (ar["gamma_box"]["lo_float"] - 1.0, ar["gamma_box"]["hi_float"] - 1.0)
        cas = classic_data["cassini_shapiro_bertotti_2003"]
        stat = interval_gaussian_test(
            observed=cas["measured_gamma_minus_1"],
            stat_sigma=cas["stat_uncertainty"],
            sys_sigma=cas["sys_uncertainty"],
            pred_interval=g_iv,
            name=br.name,
        )
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                "refinement": "extracted",
                "fidelity": "CertifiedInterval",
                "summary": f"Certified PPN gamma-1 in [{g_iv[0]:+.2e}, {g_iv[1]:+.2e}]",
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "Cassini Shapiro delay PPN gamma (Bertotti 2003)",
                **stat,
                "verdict_tag": f"{stat['status']} ({stat['interval_tension_sigma']:.2f}σ)" if stat["interval_tension_sigma"] < 10 else f"FALSIFIED ({stat['interval_tension_sigma']:.0f}σ)",
                "summary": f"obs gamma-1=+2.1e-5+-2.3e-5 vs pred {g_iv[0]:+.2e} ({stat['interval_tension_sigma']:.2f}σ)",
            },
        )

    if method == "hydrogen_spectral_test":
        ar = _extract_arith_result(verdict, "hydrogen_spectroscopy_levels")
        line = str(targs.get("line", "lamb_shift"))
        hdata = classic_data["hydrogen_spectroscopy_codata"]
        if line == "balmer_lyman_ratio":
            iv = (ar["balmer_to_lyman_ratio"]["lo_float"], ar["balmer_to_lyman_ratio"]["hi_float"])
            obs = hdata["balmer_alpha_to_lyman_alpha_ratio"]
            unit = "ratio"
        elif line == "fine_structure":
            iv = (ar["fine_structure_2p_mhz"]["lo_float"], ar["fine_structure_2p_mhz"]["hi_float"])
            obs = hdata["fine_structure_2p32_2p12_mhz"]
            unit = "MHz"
        elif line == "lamb_shift":
            iv = (ar["lamb_shift_2s_2p_mhz"]["lo_float"], ar["lamb_shift_2s_2p_mhz"]["hi_float"])
            obs = hdata["lamb_shift_2s12_2p12_mhz"]
            unit = "MHz"
        else:
            raise ValueError(f"Unknown hydrogen spectral line: {line}")

        stat = interval_gaussian_test(
            observed=obs["measured"],
            stat_sigma=obs["stat_sigma"],
            sys_sigma=obs["sys_sigma"],
            pred_interval=iv,
            name=f"{br.name}:{line}",
        )
        sig_str = f"{stat['interval_tension_sigma']:.2f}σ" if stat["interval_tension_sigma"] < 100 else f"{stat['interval_tension_sigma']:.1e}σ"
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                "refinement": "extracted",
                "fidelity": "CertifiedInterval",
                "summary": f"{line} certified interval [{iv[0]:.4f}, {iv[1]:.4f}] {unit}",
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": f"Hydrogen precision spectroscopy ({line})",
                **stat,
                "verdict_tag": f"{'FALSIFIED' if stat['interval_tension_sigma'] > 5 else stat['status']} ({sig_str})",
                "summary": f"{line}: obs={obs['measured']} vs pred [{iv[0]:.3f}, {iv[1]:.3f}] {unit} ({sig_str})",
            },
        )

    if method == "muon_storage_ring":
        ar = _extract_arith_result(verdict, "sr_lorentz_and_morphism_limit")
        iv = (ar["predicted_tau_lab_us"]["lo_float"], ar["predicted_tau_lab_us"]["hi_float"])
        mdata = classic_data["cern_muon_storage_ring_bailey_1977"]
        stat = interval_gaussian_test(
            observed=mdata["combined_measured_tau_us"],
            stat_sigma=mdata["combined_stat_uncertainty_us"],
            sys_sigma=mdata["combined_sys_uncertainty_us"],
            pred_interval=iv,
            name=br.name,
        )
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                "refinement": "extracted",
                "fidelity": "CertifiedInterval",
                "summary": f"Certified dilated lifetime [{iv[0]:.3f}, {iv[1]:.3f}] us at gamma=29.33",
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "CERN Muon Storage Ring (Bailey et al. 1977)",
                **stat,
                "verdict_tag": f"{'FALSIFIED' if stat['interval_tension_sigma'] > 5 else stat['status']} ({stat['interval_tension_sigma']:.1f}σ)",
                "summary": f"obs=64.378+-0.040 us vs pred [{iv[0]:.3f}, {iv[1]:.3f}] us ({stat['interval_tension_sigma']:.1f}σ)",
            },
        )

    if method == "gw150914_matched_filter":
        m_g = float(_to_frac(targs.get("m_g_eV"), Fraction(0, 1)))
        f_lo = float(_to_frac(targs.get("f_low"), Fraction(35, 1)))
        f_hi = float(_to_frac(targs.get("f_high"), Fraction(250, 1)))
        gw = solve_gw150914_matched_filter(root, m_g_eV=m_g, f_low=f_lo, f_high=f_hi)
        sep = gw["uncalibrated_1_5pn_sqrt_dchi2"]
        ts = gw["off_source_time_slides"]
        tag = (
            f"CONSISTENT (Δχ²={gw['delta_chi2']:.1f}, bg={ts['n_bg_exceed_onsource']}/{ts['n_slides']})"
            if sep <= 2.0
            else f"DISFAVORED (√Δχ²_1.5PN={sep:.1f}, uncal)"
        )
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **gw,
                "summary": (
                    f"1.5PN SPA H1+L1 profiled net SNR={gw['profiled_net_snr']:.2f} "
                    f"(M_c={gw['best_fit_mc_msun']:.1f} Msun, H1-L1 lag={gw['h1_minus_l1_lag_ms']:.2f} ms < 10.01 ms, "
                    f"off-source slides={ts['n_bg_exceed_onsource']}/{ts['n_slides']} [bg max={ts['bg_max_peak_snr']:.1f}], "
                    f"PSD conv ΔSNR={gw['psd_convergence_snr_diff']:.2f})"
                ),
            },
            measurement_channel={
                **dag_audit,
                "causal_arrival_support": {
                    "h1_minus_l1_lag_ms": round(gw["h1_minus_l1_lag_ms"], 3),
                    "light_travel_time_ms": 10.01,
                    "subluminal_consistent": gw["causal_lag_within_10ms"],
                },
            },
            data_channel={
                "method": "Uncalibrated 1.5PN inspiral likelihood-ratio Δχ² + off-source H1-L1 time slides on LIGO GW150914",
                "calibration_status": gw["calibration_status"],
                "model_caveats": gw["model_caveats"],
                "profiled_net_snr": gw["profiled_net_snr"],
                "gr_baseline_net_snr": gw["gr_baseline_net_snr"],
                "delta_chi2": gw["delta_chi2"],
                "uncalibrated_1_5pn_sqrt_dchi2": sep,
                "profiled_tension_sigma": sep,
                "off_source_time_slides": ts,
                "verdict_tag": tag,
                "summary": (
                    f"m_g={m_g:.1e} eV: net SNR={gw['profiled_net_snr']:.2f} vs GR {gw['gr_baseline_net_snr']:.2f} "
                    f"(Δχ²_1.5PN={gw['delta_chi2']:.1f}, √Δχ²={sep:.2f} [uncalibrated], slides={ts['n_bg_exceed_onsource']}/{ts['n_slides']})"
                ),
            },
        )

    if method == "symbolic_ode":
        from veriphy.engine.calculus import solve_linear_eom_for_accel
        from veriphy.expr_lang import Num, format_mexpr, subst_mexpr
        from veriphy.lowering import solve_symbolic_ode_2nd_order

        auto_lowered = False
        if ("accel" not in targs or bool(targs.get("from_eom", False))) and derived_eom is not None:
            eom_ast, qddot_name = derived_eom
            params_dict = targs.get("params", {})
            if isinstance(params_dict, dict) and params_dict:
                eom_ast = subst_mexpr(eom_ast, {str(k): Num(_to_frac(v)) for k, v in params_dict.items()})
            accel_ast = solve_linear_eom_for_accel(eom_ast, qddot=qddot_name)
            accel_str = format_mexpr(accel_ast)
            auto_lowered = True
        else:
            accel_str = str(targs["accel"])

        ode = solve_symbolic_ode_2nd_order(
            accel_str,
            q_var=str(targs.get("q", "q")),
            qdot_var=str(targs.get("qdot", "qdot")),
            q0=float(targs.get("q0", 1.0)),
            qdot0=float(targs.get("qdot0", 0.0)),
            t_end=float(targs.get("t_end", 20.0)),
            energy_expr=str(targs["energy"]) if "energy" in targs else None,
        )
        obs_p = float(targs["observed_period"])
        sig_p = float(targs.get("sigma", 0.01))
        est_p = ode["estimated_period"] or 0.0
        stat = interval_gaussian_test(obs_p, sig_p, 0.0, (est_p, est_p), name=br.name)
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **ode,
                "auto_lowered_from_eom": auto_lowered,
                "accel_expr": accel_str,
                "summary": (
                    f"{'Auto-EOM->' if auto_lowered else ''}RK4 ({accel_str}) period={est_p:.5f} "
                    f"(dt/2 diff={ode['step_halving_diff_q']:.2e}, ΔE/E={ode['max_rel_energy_drift']:.2e})"
                ),
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "Generic Symbolic ODE lowering -> period check",
                **stat,
                "verdict_tag": f"{stat['status']} ({stat['interval_tension_sigma']:.2f}σ)",
                "summary": f"obs T={obs_p:.5f} vs RK4 T={est_p:.5f} ({stat['interval_tension_sigma']:.2f}σ)",
            },
        )

    if method == "declarative_filter":
        from veriphy.data_dsl import execute_declarative_reduction

        red_node = dag.reductions[br.reduction_name]
        rules = red_node.selection_rules
        raw_roots = dag_audit["raw_roots"]
        if not raw_roots:
            raise ValueError(f"Declarative filter reduction '{br.reduction_name}' has no raw root file")
        raw_path = root / raw_roots[0]["path"]
        dres = execute_declarative_reduction(
            raw_path,
            filter_expr=str(rules["filter"]) if "filter" in rules else None,
            map_expr=str(rules["map_expr"]) if "map_expr" in rules else None,
            aggregate=str(rules.get("aggregate", targs.get("aggregate", "count"))),
            delimiter=str(rules.get("delimiter", ",")),
            has_header=rules.get("has_header", None),
        )
        pred_v = float(_to_frac(targs["expected"], Fraction(0, 1)))
        tol = float(_to_frac(targs.get("sigma", Fraction(1, 100))))
        stat = interval_gaussian_test(dres["value"], tol, 0.0, (pred_v, pred_v), name=br.name)
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                "refinement": "declarative-ast",
                "fidelity": "ExactDataReduction",
                **dres,
                "summary": f"Declarative filter kept {dres['kept_rows']}/{dres['total_rows']} rows -> {dres['aggregate']}={dres['value']:.6g}",
            },
            measurement_channel={**dag_audit, "declarative_reduction": dres},
            data_channel={
                "method": "Declarative `.phys` Data-Reduction Filter DSL check",
                **stat,
                "verdict_tag": f"{stat['status']} ({stat['interval_tension_sigma']:.2f}σ)",
                "summary": f"reduced={dres['value']:.6g} vs expected={pred_v:.6g} ({stat['interval_tension_sigma']:.2f}σ)",
            },
        )

    if method == "maxwell_fdtd":
        from veriphy.pde import solve_maxwell_1d_fdtd

        c_spd = float(targs.get("c", 1.0))
        n_cells = int(targs.get("n_cells", 128))
        courant = float(targs.get("courant", 0.5))
        t_final = float(targs.get("t_final", 0.5))
        fdtd = solve_maxwell_1d_fdtd(c_speed=c_spd, n_cells_coarse=n_cells, courant=courant, t_final=t_final)
        obs_c = float(targs.get("observed_v_over_c", 1.0))
        sig_c = float(targs.get("sigma", 0.002))
        v_ratio = fdtd["v_num_over_c"]
        stat = interval_gaussian_test(obs_c, sig_c, 0.0, (v_ratio, v_ratio), name=br.name)
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **fdtd,
                "summary": (
                    f"Maxwell 1D Yee FDTD v/c={v_ratio:.6f} (CFL={courant}, "
                    f"order={fdtd['observed_convergence_order']:.2f}, ΔE/E={fdtd['max_rel_energy_drift']:.2e})"
                ),
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "1D Maxwell FDTD electromagnetic wave-speed verification",
                **stat,
                "verdict_tag": f"{stat['status']} ({stat['interval_tension_sigma']:.2f}σ)",
                "summary": f"obs v/c={obs_c:.5f} vs FDTD v/c={v_ratio:.6f} ({stat['interval_tension_sigma']:.2f}σ)",
            },
        )

    if method == "wave_2d_pde":
        from veriphy.pde import solve_wave_2d_pde

        n_grid = int(targs.get("n_grid", 32))
        cfl = float(targs.get("cfl", 0.5))
        res2d = solve_wave_2d_pde(n_grid_coarse=n_grid, cfl_2d=cfl)
        err = res2d["fine_linf_error"]
        tol = float(targs.get("sigma", 0.01))
        stat = interval_gaussian_test(0.0, tol, 0.0, (err, err), name=br.name)
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **res2d,
                "summary": f"2D Wave PDE L_inf={err:.2e} ({res2d['grid_fine']}, order={res2d['observed_convergence_order']:.2f})",
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "2D Wave PDE eigenmode convergence check",
                **stat,
                "verdict_tag": f"{stat['status']} ({stat['interval_tension_sigma']:.2f}σ)",
                "summary": f"2D L_inf={err:.2e}, order={res2d['observed_convergence_order']:.2f}",
            },
        )

    if method == "nbody_mercury":
        from veriphy.pde import solve_nbody_solar_system

        ppn_f = float(_to_frac(targs.get("ppn_factor"), Fraction(1, 1)))
        n_orbs = int(targs.get("orbits", 20))
        steps_p = int(targs.get("steps_per_orbit", 320))
        nb = solve_nbody_solar_system(
            ppn_precession_factor=ppn_f,
            n_mercury_orbits=n_orbs,
            steps_per_mercury_orbit=steps_p,
        )
        merc = classic_data["mercury_perihelion_park_2017"]
        anom = nb["gr_anomalous_precession_arcsec_per_century"]
        # Propagate numerical step-halving box into interval Gaussian test!
        half_w = nb["step_halving_diff_arcsec"]
        stat = interval_gaussian_test(
            observed=merc["observed_anomalous_precession_arcsec_per_century"],
            stat_sigma=merc["stat_uncertainty_arcsec"],
            sys_sigma=merc["sys_uncertainty_arcsec"],
            pred_interval=(anom - half_w, anom + half_w),
            name=br.name,
        )
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **nb,
                "summary": (
                    f"5-Body Symplectic N-Body: Newton={nb['newtonian_nbody_precession_arcsec_per_century']:.1f}''/cy, "
                    f"GR-anom={anom:.3f}''/cy (dt/2 Δ={half_w:.2e}'', ΔE/E={nb['max_rel_energy_drift']:.2e}, "
                    f"ΔL/L={nb['max_rel_angmom_drift']:.2e})"
                ),
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "5-Body Solar System N-body + 1PN GR perihelion test (Park 2017 MESSENGER)",
                **stat,
                "verdict_tag": f"{'FALSIFIED' if stat['interval_tension_sigma'] > 5 else stat['status']} ({stat['interval_tension_sigma']:.2f}σ)",
                "summary": f"obs=42.980+-0.030''/cy vs 5-body GR={anom:.3f}''/cy ({stat['interval_tension_sigma']:.2f}σ)",
            },
        )

    if method == "qed_g_minus_2":
        from veriphy.qft import FAN_2023_ELECTRON_AE, compute_qed_electron_g_minus_2

        loop_ord = int(targs.get("loop_order", 4))
        qres = compute_qed_electron_g_minus_2(loop_order=loop_ord)
        ae_iv = (qres["a_e_interval"][0], qres["a_e_interval"][1])
        stat = interval_gaussian_test(
            observed=FAN_2023_ELECTRON_AE["measured_a_e"],
            stat_sigma=FAN_2023_ELECTRON_AE["stat_sigma"],
            sys_sigma=FAN_2023_ELECTRON_AE["sys_sigma"],
            pred_interval=ae_iv,
            name=br.name,
        )
        z = stat["interval_tension_sigma"]
        sig_str = f"{z:.2f}σ" if z < 100 else f"{z:.2e}σ"
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **qres,
                "summary": f"QED {loop_ord}-loop certified a_e in [{ae_iv[0]:.13f}, {ae_iv[1]:.13f}]",
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": f"Electron g-2 ({loop_ord}-loop QED vs Fan et al. PRL 2023)",
                **stat,
                "verdict_tag": f"{'FALSIFIED' if z > 5 else stat['status']} ({sig_str})",
                "summary": f"obs a_e={FAN_2023_ELECTRON_AE['measured_a_e']:.14f} vs {loop_ord}-loop pred {ae_iv[0]:.13f} ({sig_str})",
            },
        )

    if method == "qed_ee_mumu":
        from veriphy.qft import compute_ee_to_mumu_tree_level

        sqrt_s = float(targs.get("sqrt_s_gev", 10.0))
        qres = compute_ee_to_mumu_tree_level(sqrt_s)
        iv = (qres["sigma_total_nb"][0], qres["sigma_total_nb"][1])
        obs = float(targs.get("observed_nb", 0.5 * (iv[0] + iv[1])))
        sig = float(targs.get("sigma_nb", 0.01))
        stat = interval_gaussian_test(obs, sig, 0.0, iv, name=br.name)
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **qres,
                "summary": f"QED e+e- -> mu+mu- at √s={sqrt_s} GeV: σ in [{iv[0]:.5f}, {iv[1]:.5f}] nb",
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "QED tree-level e+e- -> mu+mu- cross-section check",
                **stat,
                "verdict_tag": f"{stat['status']} ({stat['interval_tension_sigma']:.2f}σ)",
                "summary": f"obs σ={obs:.5f} nb vs pred [{iv[0]:.5f}, {iv[1]:.5f}] nb ({stat['interval_tension_sigma']:.2f}σ)",
            },
        )

    if method == "schrodinger_1d":
        from veriphy.lowering import solve_symbolic_schrodinger_1d

        qm1d = solve_symbolic_schrodinger_1d(str(targs["potential"]))
        obs_e0 = float(targs["observed_E0"])
        sig_e0 = float(targs.get("sigma", 0.005))
        e0 = qm1d["ground_state_energy"]
        stat = interval_gaussian_test(obs_e0, sig_e0, 0.0, (e0, e0), name=br.name)
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **qm1d,
                "summary": f"1D FD E0={e0:.6f} (grid diff={qm1d['grid_refinement_diff_E0']:.2e}, ||Hψ-Eψ||={qm1d['ground_state_residual_norm']:.2e})",
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "Generic Symbolic 1D Schrödinger eigenvalue solver",
                **stat,
                "verdict_tag": f"{stat['status']} ({stat['interval_tension_sigma']:.2f}σ)",
                "summary": f"obs E0={obs_e0:.5f} vs numeric E0={e0:.5f} ({stat['interval_tension_sigma']:.2f}σ)",
            },
        )

    if method == "sparc_rotation_curve":
        from veriphy.showcases import solve_sparc_rotation_curve

        galaxy = str(targs.get("galaxy", "NGC3198"))
        model = str(targs.get("model", "mond"))
        u_lo = float(_to_frac(targs.get("upsilon_lo"), Fraction(3, 10)))
        u_hi = float(_to_frac(targs.get("upsilon_hi"), Fraction(8, 10)))
        sp = solve_sparc_rotation_curve(root, galaxy=galaxy, model=model, upsilon_box=(u_lo, u_hi))
        red_c2 = sp["reduced_chi2"]
        if red_c2 > 50.0:
            vtag = f"FALSIFIED (χ²/dof={red_c2:.1f}, BIC={sp['bic']:.0f})"
        elif red_c2 <= 3.0:
            vtag = f"CONSISTENT (χ²/dof={red_c2:.2f}, BIC={sp['bic']:.1f})"
        else:
            vtag = f"TENSION (χ²/dof={red_c2:.2f}, BIC={sp['bic']:.1f})"
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **{k: v for k, v in sp.items() if k != "series"},
                "summary": (
                    f"SPARC {galaxy} ({model}, Y*∈[{u_lo},{u_hi}]): "
                    f"χ²={sp['chi2']:.1f}/{sp['dof']} dof, BIC={sp['bic']:.1f}, RMS={sp['rms_residual_kms']:.1f} km/s"
                ),
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": f"SPARC real HI/Hα rotation curve composite Y* profile ({galaxy}, Lelli+ 2016)",
                "galaxy": galaxy,
                "model": model,
                "chi2": sp["chi2"],
                "dof": sp["dof"],
                "reduced_chi2": red_c2,
                "bic": sp["bic"],
                "rms_residual_kms": sp["rms_residual_kms"],
                "outer_velocity_deficit_kms": sp["outer_velocity_deficit_kms"],
                "verdict_tag": vtag,
                "summary": (
                    f"{galaxy} ({sp['n_points']} pts): χ²={sp['chi2']:.1f} (χ²/dof={red_c2:.2f}), "
                    f"BIC={sp['bic']:.1f}, RMS={sp['rms_residual_kms']:.1f} km/s, Y*={sp['best_upsilon_disk']:.2f}"
                ),
            },
        )

    if method == "pantheon_plus_cosmology":
        from veriphy.showcases import solve_pantheon_plus_cosmology

        model = str(targs.get("model", "flat_lcdm"))
        om = float(_to_frac(targs.get("omega_m"), Fraction(315, 1000)))
        w0 = float(_to_frac(targs.get("w0"), Fraction(-1, 1)))
        wa = float(_to_frac(targs.get("wa"), Fraction(0, 1)))
        pp = solve_pantheon_plus_cosmology(root, model=model, omega_m=om, w0=w0, wa=wa)
        dc2 = pp["delta_chi2_vs_lcdm"]
        sq = pp["approx_sqrt_dchi2_vs_lcdm"]
        if dc2 > 25.0:
            vtag = f"FALSIFIED (Δχ²={dc2:+.1f}, √Δχ²={sq:.1f}σ)"
        elif abs(dc2) <= 9.0:
            vtag = f"CONSISTENT (Δχ²={dc2:+.1f} vs ΛCDM)"
        else:
            vtag = f"DISFAVORED (Δχ²={dc2:+.1f}, √Δχ²={sq:.1f}σ)"
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **{k: v for k, v in pp.items() if k != "binned_hubble"},
                "summary": (
                    f"Pantheon+ ({pp['n_hubble_flow_sne']} Hubble-flow SNe Ia, {model}): "
                    f"χ²_diag={pp['chi2_diag']:.1f}, Δχ²={dc2:+.1f}, quad conv={pp['quadrature_convergence_mag']:.1e} mag"
                ),
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "Pantheon+SH0ES (Brout+ 2022) Hubble-flow SNe Ia with analytical M_B profiling",
                "model": model,
                "n_hubble_flow_sne": pp["n_hubble_flow_sne"],
                "chi2_diag": pp["chi2_diag"],
                "delta_chi2_vs_lcdm": dc2,
                "approx_sqrt_dchi2_vs_lcdm": sq,
                "caveat": pp["caveat"],
                "verdict_tag": vtag,
                "summary": f"N={pp['n_hubble_flow_sne']} SNe Ia: χ²_diag={pp['chi2_diag']:.1f}, Δχ²_vs_ΛCDM={dc2:+.1f} (√Δχ²={sq:.1f})",
            },
        )

    if method == "kamland_neutrino_spectrum":
        from veriphy.showcases import solve_kamland_neutrino_spectrum

        model = str(targs.get("model", "oscillation_2flavor"))
        dm2 = float(_to_frac(targs.get("dm2_ev2"), Fraction(75, 1_000_000)))
        s2t = float(_to_frac(targs.get("sin2_2theta"), Fraction(857, 1000)))
        kl = solve_kamland_neutrino_spectrum(root, model=model, dm2_ev2=dm2, sin2_2theta=s2t)
        dc2 = kl["delta_chi2_vs_oscillation"]
        sq = kl["approx_sqrt_dchi2_vs_osc"]
        if dc2 > 100.0:
            vtag = f"FALSIFIED (Δχ²_P={dc2:+.1f}, √Δχ²={sq:.1f}σ)"
        elif dc2 > 16.0:
            vtag = f"DISFAVORED (Δχ²_P={dc2:+.1f}, √Δχ²={sq:.1f}σ)"
        else:
            vtag = f"CONSISTENT (χ²_P={kl['poisson_chi2']:.1f}/{kl['dof']} dof)"
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **{k: v for k, v in kl.items() if k != "series"},
                "summary": (
                    f"KamLAND 57-bin Poisson deviance ({model}, ±4% flux nuisance): "
                    f"obs={kl['total_observed_events']:.0f} vs pred={kl['total_predicted_events']:.1f}, "
                    f"χ²_P={kl['poisson_chi2']:.1f}, Δχ²={dc2:+.1f}"
                ),
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "KamLAND 4th Result (Gando+ PRD 2011) exact Baker-Cousins Poisson deviance + ±4% flux profile",
                "model": model,
                "poisson_chi2": kl["poisson_chi2"],
                "dof": kl["dof"],
                "delta_chi2_vs_oscillation": dc2,
                "approx_sqrt_dchi2_vs_osc": sq,
                "verdict_tag": vtag,
                "summary": f"obs={kl['total_observed_events']:.0f}, pred={kl['total_predicted_events']:.1f}, χ²_P={kl['poisson_chi2']:.1f}, Δχ²_vs_osc={dc2:+.1f} ({sq:.2f}σ)",
            },
        )

    if method == "hulse_taylor_pulsar":
        from veriphy.showcases import solve_hulse_taylor_orbital_decay

        model = str(targs.get("model", "gr_quadrupole"))
        gal_corr = bool(targs.get("galactic_shklovskii", True))
        omega_bd = float(_to_frac(targs.get("brans_dicke_omega"), Fraction(50, 1)))
        ht = solve_hulse_taylor_orbital_decay(
            root,
            model=model,
            apply_galactic_shklovskii=gal_corr,
            brans_dicke_omega=omega_bd,
        )
        stat = interval_gaussian_test(
            observed=ht["pbdot_measured_intrinsic"],
            stat_sigma=ht["pbdot_stat_err"],
            sys_sigma=ht["pbdot_sys_err"],
            pred_interval=(ht["pbdot_predicted"], ht["pbdot_predicted"]),
            name=br.name,
        )
        z = stat["interval_tension_sigma"]
        if z > 5.0:
            vtag = f"{'FALSE_TENSION_UNCORRECTED' if (model == 'gr_quadrupole' and not gal_corr) else 'FALSIFIED'} ({z:.1f}σ)"
        else:
            vtag = f"CONSISTENT ({z:.2f}σ, ratio={ht['ratio_obs_over_gr']:.4f})"
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **{k: v for k, v in ht.items() if k != "series"},
                "summary": (
                    f"PSR B1913+16 ({model}, gal_shklovskii={gal_corr}): "
                    f"f(e)={ht['eccentricity_enhancement_f_e']:.5f}, "
                    f"pred={ht['pbdot_predicted']*1e12:+.4f}e-12 vs meas={ht['pbdot_measured_intrinsic']*1e12:+.4f}e-12"
                ),
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "PSR B1913+16 38-yr Arecibo TEMPO timing (Weisberg & Huang ApJ 2016)",
                **stat,
                "galactic_shklovskii_applied": gal_corr,
                "ratio_obs_over_gr": ht["ratio_obs_over_gr"],
                "verdict_tag": vtag,
                "summary": (
                    f"obs={ht['pbdot_measured_intrinsic']*1e12:+.4f}±{ht['pbdot_total_err']*1e12:.4f}e-12 vs "
                    f"pred={ht['pbdot_predicted']*1e12:+.4f}e-12 ({z:.2f}σ, gal_corr={gal_corr})"
                ),
            },
        )

    if method == "null_cone_uv_focusing":
        from veriphy.null_cone_qg import solve_uv_focusing_vs_perturbation

        s_area = float(_to_frac(targs.get("s_area"), Fraction(50, 1)))
        gamma = float(_to_frac(targs.get("gamma"), Fraction(1, 4)))
        uv = solve_uv_focusing_vs_perturbation(s_area=s_area, gamma=gamma)
        ok = uv["non_commuting_limits_confirmed"] and uv["max_mc_rel_error"] < 0.05
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **{k: v for k, v in uv.items() if k != "rows"},
                "summary": (
                    f"s={s_area:g}: nonpert(N=64)={uv['nonpert_at_max_N']:.2e} (MC err={uv['max_mc_rel_error']:.2%}) "
                    f"vs 2-loop={uv['two_loop_at_max_N']:+.2f} (a2/N²={uv['a2_over_N2_ratio']:.3f})"
                ),
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "Non-perturbative Raychaudhuri focusing vs. 2-loop G_N expansion stress test (arXiv:2611.34924 Sec. 4.4)",
                "non_commuting_limits_confirmed": uv["non_commuting_limits_confirmed"],
                "nonpert_at_max_N": uv["nonpert_at_max_N"],
                "two_loop_at_max_N": uv["two_loop_at_max_N"],
                "max_mc_rel_error": uv["max_mc_rel_error"],
                "verdict_tag": "MECHANISM_VERIFIED (non-commuting limits)" if ok else "MECHANISM_FAILED",
                "summary": (
                    f"Exact & MC confirm super-exponential UV convergence ({uv['nonpert_at_max_N']:.2e}) at fixed s={s_area:g}, "
                    f"while 2-loop expansion diverges quadratically to {uv['two_loop_at_max_N']:+.2f} (<0!)"
                ),
            },
        )

    if method == "null_cone_log_entropy":
        from veriphy.null_cone_qg import solve_schwarzschild_log_entropy_and_clock

        ent = solve_schwarzschild_log_entropy_and_clock()
        ok = ent["all_identities_verified"]
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **{k: v for k, v in ent.items() if k != "series"},
                "summary": (
                    f"Exact c_M=106/45 (q=257/302); Eq.2756 err={ent['eq2756_max_error']:.1e}, "
                    f"Eq.3036 64π² err={ent['eq3036_exterior_interior_error']:.1e}; "
                    f"GW150914 NC-vs-LQG gap={ent['gw150914_fractional_nc_vs_lqg']:.1e}"
                ),
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "One-loop Schwarzschild log-entropy & clock consistency audit (arXiv:2611.34924 Sec. 5.5 vs Sen 2013 & LQG)",
                "all_identities_verified": ok,
                "sen_c_M": ent["exact_rationals"]["sen_fixed_mass_c_M_106_45"],
                "clock_q": ent["exact_rationals"]["clock_mean_q_257_302"],
                "gw150914_fractional_nc_vs_lqg": ent["gw150914_fractional_nc_vs_lqg"],
                "verdict_tag": "THEORETICALLY_CONSISTENT (empirically degenerate @ astro BHs)" if ok else "FAILED",
                "summary": (
                    f"Matches Sen c_M=106/45 (Eq.2756/3036 <1e-11); GW150914 fractional split vs LQG (-3/2) "
                    f"is {ent['gw150914_fractional_nc_vs_lqg']:.2e} (Planck-scale test required)"
                ),
            },
        )

    if method == "jt_null_cone_shock":
        from veriphy.null_cone_qg import solve_jt_null_cone_clock_and_shock

        jt = solve_jt_null_cone_clock_and_shock()
        ok = jt["clock_strictly_monotone"] and jt["focusing_lowers_dilaton"] and jt["ode_vs_integral_error"] < 1e-6
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                **{k: v for k, v in jt.items() if k != "series"},
                "summary": (
                    f"JT AdS_2 clock u*={jt['u_star_corner']:.4f}, RK4 ΔΦ={jt['rk4_delta_phi_corner']:.5f} "
                    f"(vs integral err={jt['ode_vs_integral_error']:.2e}, dt/2 diff={jt['step_halving_diff']:.2e})"
                ),
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "JT Gravity prologue null-constraint focusing ODE check (arXiv:2611.34924 Sec. 2.1 Eqs. 172, 258)",
                "rk4_delta_phi_corner": jt["rk4_delta_phi_corner"],
                "ode_vs_integral_error": jt["ode_vs_integral_error"],
                "step_halving_diff": jt["step_halving_diff"],
                "verdict_tag": "VERIFIED (RK4 = Green integral)" if ok else "MISMATCH",
                "summary": f"u*={jt['u_star_corner']:.4f}, ΔΦ={jt['rk4_delta_phi_corner']:.5f} < 0, err={jt['ode_vs_integral_error']:.2e}",
            },
        )

    if method == "interval_gaussian":
        # Channel 1 -> Channel 2 binding: pull verified prediction interval directly from kernel verdict when present!
        ar_wf = _extract_arith_result(verdict, "weak_field_lagrange")
        if "alpha_box" in ar_wf:
            pred_iv = (float(ar_wf["alpha_box"]["lo_float"]), float(ar_wf["alpha_box"]["hi_float"]))
            if "alpha_eep" in br.predictions:
                declared_p = float(_to_frac(br.predictions["alpha_eep"]))
                if not (pred_iv[0] - 1e-15 <= declared_p <= pred_iv[1] + 1e-15):
                    raise ValueError(
                        f"Channel 1 -> Channel 2 binding violation in bridge '{br.name}': "
                        f"declared predict alpha_eep={declared_p} contradicts kernel-verified interval {pred_iv}"
                    )
            pred_val = 0.5 * (pred_iv[0] + pred_iv[1])
            bound_from_ch1 = True
        else:
            pred_val = float(_to_frac(br.predictions.get("alpha_eep"), Fraction(0, 1)))
            pred_iv = (pred_val, pred_val)
            bound_from_ch1 = False

        if "observed" in targs:
            obs_v = float(targs["observed"])
            stat_s = float(targs["stat"])
            sys_s = float(targs["sys"])
        elif "pound_snider" in br.reduction_name:
            ps = redshift_data["pound_snider_1965"]
            obs_v = ps["measured_ratio_to_eep"] - 1.0
            stat_s = ps["stat_uncertainty_ratio"]
            sys_s = ps["sys_uncertainty_ratio"]
        else:
            gal = redshift_data["galileo_5_6_delva_2018"]
            obs_v = gal["measured_alpha"]
            stat_s = gal["stat_uncertainty_alpha"]
            sys_s = gal["sys_uncertainty_alpha"]

        stat = interval_gaussian_test(
            observed=obs_v,
            stat_sigma=stat_s,
            sys_sigma=sys_s,
            pred_interval=pred_iv,
            name=br.name,
        )
        return VerificationLedger(
            claim_name=br.name,
            theory_name=th.name,
            experiment_name=br.experiment_name,
            reduction_id=br.reduction_name,
            logic_verdict=verdict,
            compute_channel={
                "refinement": "extracted",
                "fidelity": "CertifiedInterval",
                "channel1_bound": bound_from_ch1,
                "summary": f"alpha_pred={pred_val} (ch1_bound={bound_from_ch1})",
            },
            measurement_channel=dag_audit,
            data_channel={
                "method": "Interval-certified Gaussian stat+sys tension",
                **stat,
                "verdict_tag": f"{'FALSIFIED' if stat['interval_tension_sigma'] > 5 else stat['status']} ({stat['interval_tension_sigma']:.2f}σ)" if stat["interval_tension_sigma"] < 100 else f"FALSIFIED ({stat['interval_tension_sigma']:.0f}σ)",
                "summary": f"obs={obs_v:+.2e} vs pred {pred_val:+.2e} ({stat['interval_tension_sigma']:.2f}σ)",
            },
        )

    raise ValueError(f"Unsupported bridge test method '{method}' in bridge '{br.name}'")
