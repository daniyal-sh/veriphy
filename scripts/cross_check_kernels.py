"""Full Dual-Checker Parity & 1,000-Case Randomized Differential Fuzzer.

Verifies that Python `veriphy_kernel` AND Rust `veriphy-kernel-rs` agree 100% identically
across:
  1. 35 deterministic parity & security-boundary certificates (all 15 `cert-arith` verifiers,
     full `phys-lite` term-level replay, rule self-certification ban, structured Ω predicate
     binding, Combine equality binding, and Lean 4 attestation quarantine).
  2. 1,000 randomized property-based & adversarial mutated certificates streamed via `--batch`
     mode in ~1-2 seconds!
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

from veriphy.engine.calculus import build_particle_el_kernel_payload, euler_lagrange, euler_lagrange_field
from veriphy.engine.egraph import ProofProducingEGraph
from veriphy.engine.operators import build_nc_operator_kernel_payload
from veriphy.engine.sos_finder import find_univariate_sos_certificate
from veriphy.engine.tensors import build_tensor_poly_kernel_payload
from veriphy.expr_lang import parse_math_expr
from veriphy.search import (
    build_chsh_lhv_cert,
    build_eberhard_lhv_cert,
    build_lean4_fines_theorem_cert,
    build_qm_chsh_cert,
    build_redshift_eep_cert,
)
from veriphy_kernel.canonical import canonical_hash, canonical_json
from veriphy_kernel.ir import TY_REAL, app, const, fvar, ty_fn

ROOT = Path(__file__).resolve().parent.parent


def _run_batch(cmd: list[str], certs: list[dict[str, Any]], cwd: Path | None = None) -> list[tuple[bool, str]]:
    payload = "\n".join(canonical_json(c) for c in certs) + "\n"
    proc = subprocess.run(
        cmd,
        input=payload,
        capture_output=True,
        text=True,
        cwd=str(cwd) if cwd is not None else None,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Batch command {cmd} failed (rc={proc.returncode}): {proc.stderr}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if len(lines) != len(certs):
        raise RuntimeError(f"Batch output count mismatch: sent {len(certs)}, got {len(lines)}")
    out: list[tuple[bool, str]] = []
    for ln in lines:
        obj = json.loads(ln)
        out.append((bool(obj.get("verified", False)), str(obj.get("error", ""))))
    return out


def build_parity_cases() -> list[tuple[str, dict[str, Any], bool]]:
    cases: list[tuple[str, dict[str, Any], bool]] = []

    # 1. chsh_fin16
    cases.append(("01_chsh_fin16_valid", build_chsh_lhv_cert(), True))
    cases.append((
        "01b_chsh_fin16_false_bound",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "bad_chsh",
            "payload": {"arith_kind": "chsh_fin16", "tau": "0/1", "claimed_bound": "7/10"},
        },
        False,
    ))

    # 2. eberhard_fin81
    cases.append(("02_eberhard_fin81_valid", build_eberhard_lhv_cert("Eberhard"), True))
    cases.append(("02b_ch_fin81_valid", build_eberhard_lhv_cert("CH"), True))

    # 3. evariable_martingale
    cases.append((
        "03_evariable_valid",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "evar_ok",
            "payload": {"arith_kind": "evariable_martingale", "ksi": "3/4", "bet_fraction": "1/4"},
        },
        True,
    ))
    cases.append((
        "03b_evariable_negative_rej",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "evar_bad",
            "payload": {"arith_kind": "evariable_martingale", "ksi": "3/4", "bet_fraction": "2/1"},
        },
        False,
    ))

    # 4. qm_chsh_interval
    cases.append(("04_qm_chsh_interval_valid", build_qm_chsh_cert(Fraction(75, 100), Fraction(90, 100)), True))

    # 5. weak_field_lagrange
    cases.append(("05_weak_field_lagrange_valid", build_redshift_eep_cert(), True))
    cases.append((
        "05b_weak_field_fake_rem",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "bad_wf",
            "payload": {
                "arith_kind": "weak_field_lagrange",
                "delta_phi_over_c2_box": {"lo": "1/1000", "hi": "2/1000"},
                "claimed_remainder_bound": "1/1000000000000",
            },
        },
        False,
    ))

    # 6. omega_operating_box
    cases.append((
        "06_omega_box_valid",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "obox_ok",
            "payload": {
                "arith_kind": "omega_operating_box",
                "box": {"x": {"lo": "1/10", "hi": "1/2"}},
                "obligations": [{"id": "o1", "kind": "ne_zero", "var": "x"}, {"id": "o2", "kind": "abs_lt", "var": "x", "bound": "1/1"}],
            },
        },
        True,
    ))
    cases.append((
        "06b_omega_box_zero_rejected",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "obox_bad",
            "payload": {
                "arith_kind": "omega_operating_box",
                "box": {"x": {"lo": "-1/10", "hi": "1/10"}},
                "obligations": [{"id": "o1", "kind": "ne_zero", "var": "x"}],
            },
        },
        False,
    ))

    # 7. ppn_gr_perihelion_shapiro
    cases.append((
        "07_ppn_gr_valid",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "ppn_gr",
            "payload": {
                "arith_kind": "ppn_gr_perihelion_shapiro",
                "gm_sun_box": {"lo": "132712440040000000000/1", "hi": "132712440044000000000/1"},
                "c_box": {"lo": "299792458/1", "hi": "299792458/1"},
                "semi_major_a_box": {"lo": "57909049000/1", "hi": "57909051000/1"},
                "eccentricity_e_box": {"lo": "20563068/100000000", "hi": "20563070/100000000"},
                "orbits_per_century_box": {"lo": "41520186/100000", "hi": "41520188/100000"},
                "gamma_box": {"lo": "1/1", "hi": "1/1"},
                "beta_box": {"lo": "1/1", "hi": "1/1"},
            },
        },
        True,
    ))

    # 8. hydrogen_spectroscopy_levels
    cases.append((
        "08_hydrogen_qed_valid",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "h_qed",
            "payload": {
                "arith_kind": "hydrogen_spectroscopy_levels",
                "model": "qed",
                "alpha_box": {"lo": "10000000/1370359992", "hi": "10000000/1370359991"},
                "me_c2_over_h_mhz_box": {"lo": "123558996300000/1", "hi": "123558996500000/1"},
                "me_over_mp_box": {"lo": "544617021/1000000000000", "hi": "544617022/1000000000000"},
            },
        },
        True,
    ))

    # 9. sr_lorentz_and_morphism_limit
    cases.append((
        "09_sr_morphism_valid",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "sr_morph",
            "payload": {
                "arith_kind": "sr_lorentz_and_morphism_limit",
                "submode": "morphism_sr_to_galilean",
                "beta_max": "1/100",
                "claimed_time_rem_bound": "1/10000",
                "claimed_ke_rel_rem_bound": "1/10000",
            },
        },
        True,
    ))

    # 10. gw_dispersion_phase_bound
    cases.append((
        "10_gw_dispersion_valid",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "gw_disp",
            "payload": {
                "arith_kind": "gw_dispersion_phase_bound",
                "m_g_eV": "1/10000000000000000000000",
                "freq_hz_box": {"lo": "35/1", "hi": "250/1"},
                "distance_mpc_box": {"lo": "400/1", "hi": "420/1"},
                "redshift_z_box": {"lo": "8/100", "hi": "10/100"},
            },
        },
        True,
    ))

    # 11. nc_sos_qext
    cases.append((
        "11_auto_sos_quartic_valid",
        find_univariate_sos_certificate([2, -2, 3, -2, 2], var_name="x", claim_id="parity_auto_sos"),
        True,
    ))

    # 12. generic_interval_eval
    cases.append((
        "12_generic_interval_valid",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "gen_iv",
            "payload": {
                "arith_kind": "generic_interval_eval",
                "box": {"x": {"lo": "1/4", "hi": "1/2"}},
                "expr": {
                    "op": "add",
                    "a": {"op": "cos", "a": {"op": "var", "name": "x"}},
                    "b": {"op": "exp", "a": {"op": "sqrt", "a": {"op": "var", "name": "x"}}},
                },
            },
        },
        True,
    ))

    # 13. tensor_poly
    cases.append((
        "13_tensor_bianchi_valid",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "bianchi",
            "payload": build_tensor_poly_kernel_payload(
                parse_math_expr("R[a, b, c, d] + R[a, c, d, b] + R[a, d, b, c]"),
                parse_math_expr("0"),
                use_bianchi=True,
            ),
        },
        True,
    ))
    cases.append((
        "13b_tensor_bad_einstein",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "bad_tensor",
            "payload": build_tensor_poly_kernel_payload(
                parse_math_expr("g[mu, nu] * T[mu, rho]"),
                parse_math_expr("0"),
            ),
        },
        False,
    ))

    # 14. nc_operator
    cases.append((
        "14_nc_operator_ihbar_valid",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "nc_op_ok",
            "payload": build_nc_operator_kernel_payload(
                parse_math_expr("comm(x^2, p)"),
                parse_math_expr("2 * i * hbar * x"),
                comm_specs=[("x", "p", +1, parse_math_expr("i * hbar"))],
            ),
        },
        True,
    ))
    cases.append((
        "14b_nc_operator_false_comm",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "nc_op_bad",
            "payload": build_nc_operator_kernel_payload(
                parse_math_expr("comm(x, p)"),
                parse_math_expr("0"),
                comm_specs=[("x", "p", +1, parse_math_expr("i * hbar"))],
            ),
        },
        False,
    ))

    # 15. euler_lagrange_poly
    el_p = euler_lagrange(parse_math_expr("(1/2)*m*qdot^2 - (1/2)*k*q^2"))
    cases.append((
        "15_el_particle_valid",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "el_part",
            "payload": build_particle_el_kernel_payload(el_p),
        },
        True,
    ))
    fel = euler_lagrange_field(
        parse_math_expr("(1/2)*(d0_phi^2 - d1_phi^2 - m^2*phi^2)"),
        field_name="phi",
        deriv_slots=[
            {"d_var": "d0_phi", "chain_map": {"d0_phi": "dd00_phi"}},
            {"d_var": "d1_phi", "chain_map": {"d1_phi": "dd11_phi"}},
        ],
    )
    cases.append((
        "15b_el_field_kg_valid",
        {"schema_version": "veriphy.cert.v1", "backend": "cert-arith", "claim_id": "el_kg", "payload": fel.kernel_arith_payload},
        True,
    ))
    bad_el = dict(build_particle_el_kernel_payload(el_p))
    bad_el["claimed_eom"] = {"op": "num", "val": "0/1"}
    cases.append((
        "15c_el_forged_eom_rejected",
        {"schema_version": "veriphy.cert.v1", "backend": "cert-arith", "claim_id": "el_bad", "payload": bad_el},
        False,
    ))

    # 16. phys-lite + ALL NEW SECURITY-BOUNDARY ATTACKS!
    eg = ProofProducingEGraph([], include_ring_rules=True)
    lhs_e, rhs_e = parse_math_expr("a * (b + c)"), parse_math_expr("c * a + a * b")
    tr = eg.prove_equiv(lhs_e, rhs_e)
    assert tr is not None
    cases.append(("16_phys_lite_egraph_valid", eg.emit_kernel_certificate("eg_parity", lhs_e, rhs_e, tr), True))

    f_ty = ty_fn(TY_REAL, TY_REAL)
    x_v = fvar("x", TY_REAL)
    f_c = const("f", f_ty)
    g_c = const("g", f_ty)
    deriv_c = const("Deriv", ty_fn(f_ty, TY_REAL))
    cases.append((
        "16b_phys_lite_ae_deriv_rej",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "phys-lite",
            "claim_id": "bad_ae_under_deriv",
            "payload": {
                "consts": {"f": f_ty.to_dict(), "g": f_ty.to_dict(), "Deriv": ty_fn(f_ty, TY_REAL).to_dict()},
                "steps": [
                    {
                        "id": "c1",
                        "rule": "CongFilter",
                        "binder_head": "Deriv",
                        "var_name": "x",
                        "var_ty": TY_REAL.to_dict(),
                        "head_expr": deriv_c.to_dict(),
                        "body_steps": [
                            {
                                "id": "ae_eq",
                                "rule": "Assump",
                                "bucket": "Lambda",
                                "entry_id": "ae_id",
                                "status": "external-ref",
                                "statement": "f(x) = g(x) a.e.",
                                "filter_kind": "ae",
                                "lhs": app(f_c, x_v).to_dict(),
                                "rhs": app(g_c, x_v).to_dict(),
                            }
                        ],
                    }
                ],
                "conclusion_step": "c1",
            },
        },
        False,
    ))

    # Security Attack 1: Untrusted certificate tries to self-certify fake rule `0 = 1` as `imported-proven`!
    cases.append((
        "16c_attack_forged_imported_rule",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "phys-lite",
            "claim_id": "forged_imported_proven",
            "payload": {
                "consts": {"zero": TY_REAL.to_dict(), "one": TY_REAL.to_dict()},
                "rules": [
                    {
                        "id": "fake_0_eq_1",
                        "lhs": const("zero", TY_REAL).to_dict(),
                        "rhs": const("one", TY_REAL).to_dict(),
                        "provenance_status": "imported-proven",
                    }
                ],
                "steps": [{"id": "s1", "rule": "ApplyRule", "rule_id": "fake_0_eq_1", "subst": {}}],
                "conclusion_step": "s1",
            },
        },
        False,
    ))

    # Security Attack 2: Untrusted certificate tries to self-certify Assump(Lambda, imported-proven) without live Lean!
    cases.append((
        "16d_attack_forged_lambda_assump",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "phys-lite",
            "claim_id": "forged_lambda_assump",
            "payload": {
                "steps": [
                    {
                        "id": "s1",
                        "rule": "Assump",
                        "bucket": "Lambda",
                        "entry_id": "fake_thm",
                        "statement": "0 = 1",
                        "status": "imported-proven",
                    }
                ],
                "conclusion_step": "s1",
            },
        },
        False,
    ))

    # Security Attack 3: Ω ID spoofing — ApplyCond lifts `u < 1/4`, operating_box_check discharges same ID using `dummy > 0`!
    spoof_omega = build_redshift_eep_cert()
    spoof_omega["claim_id"] = "attack_omega_id_spoof"
    spoof_omega["payload"]["operating_box_check"] = {
        "box": {"dummy": {"lo": "1/1", "hi": "2/1"}},
        "obligations": [{"id": "omega_horizon_positivity", "kind": "gt", "var": "dummy", "bound": "0/1"}],
    }
    cases.append(("16e_attack_omega_id_spoof", spoof_omega, False))

    # Security Attack 4: Ω weaker bound — ApplyCond lifts `u < 1/4`, operating_box_check checks `u < 1/2`!
    weak_omega = build_redshift_eep_cert()
    weak_omega["claim_id"] = "attack_omega_weak_bound"
    weak_omega["payload"]["operating_box_check"]["obligations"][0]["bound"] = {"__rat__": "1/2"}
    cases.append(("16f_attack_omega_weak_bound", weak_omega, False))

    # Security Attack 5: Combine equality forgery!
    cases.append((
        "16g_attack_combine_eq_forge",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "phys-lite",
            "claim_id": "combine_forge",
            "payload": {
                "consts": {"a": TY_REAL.to_dict(), "b": TY_REAL.to_dict()},
                "steps": [
                    {"id": "r1", "rule": "Refl", "expr": const("a", TY_REAL).to_dict()},
                    {
                        "id": "c1",
                        "rule": "Combine",
                        "depends_on": ["r1"],
                        "lhs": const("a", TY_REAL).to_dict(),
                        "rhs": const("b", TY_REAL).to_dict(),
                        "statement": "forged a = b",
                    },
                ],
                "conclusion_step": "c1",
            },
        },
        False,
    ))

    # InductionNat mismatch & raw_sample ban
    cases.append((
        "16h_phys_lite_bad_ind_rej",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "phys-lite",
            "claim_id": "bad_induction",
            "payload": {
                "steps": [
                    {"id": "b0", "rule": "Assump", "bucket": "Lambda", "entry_id": "b", "status": "external-ref", "statement": "P(1)"},
                    {"id": "st", "rule": "Assump", "bucket": "Lambda", "entry_id": "s", "status": "external-ref", "statement": "P(k) -> P(k+1)"},
                    {
                        "id": "ind",
                        "rule": "InductionNat",
                        "base_step": "b0",
                        "inductive_step": "st",
                        "prop_template": "P({n})",
                        "var_name": "n",
                        "statement": "forall n, P(n)",
                    },
                ],
                "conclusion_step": "ind",
            },
        },
        False,
    ))
    cases.append((
        "16i_phys_lite_raw_sample",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "phys-lite",
            "claim_id": "raw_sample_ban",
            "payload": {
                "consts": {"raw_sample": TY_REAL.to_dict()},
                "steps": [{"id": "s1", "rule": "Refl", "expr": const("raw_sample", TY_REAL).to_dict()}],
                "conclusion_step": "s1",
            },
        },
        False,
    ))

    # 17. lean4: default unsigned attestation REJECTED, opted-in accepted (quarantined in C), sorryAx REJECTED!
    cases.append(("17_lean4_unsigned_default_rej", build_lean4_fines_theorem_cert(allow_unverified_attestation=False), False))
    cases.append(("17b_lean4_opted_in_quarantine", build_lean4_fines_theorem_cert(allow_unverified_attestation=True), True))
    bad_lean = build_lean4_fines_theorem_cert(allow_unverified_attestation=True)
    bad_lean["payload"]["axioms_used"].append("sorryAx")
    cases.append(("17c_lean4_sorry_rejected", bad_lean, False))

    return cases


def build_fuzz_cases(n: int = 1000, seed: int = 20261206) -> list[tuple[str, dict[str, Any]]]:
    """Generate `n` deterministic randomized valid & adversarially mutated certificates for differential fuzzing."""
    rng = random.Random(seed)
    out: list[tuple[str, dict[str, Any]]] = []

    for i in range(n):
        kind = i % 10

        if kind == 0:
            # Random chsh_fin16 (valid, tight-false, and out-of-range tau)
            tau_num = rng.randint(-5, 35)
            tau = Fraction(tau_num, 100)
            exact = Fraction(3, 1) * (Fraction(1, 2) + tau) ** 2
            delta = Fraction(rng.choice([-1, 0, 1]), 1000)
            claimed = exact + delta
            cert = {
                "schema_version": "veriphy.cert.v1",
                "backend": "cert-arith",
                "claim_id": f"fuzz_chsh_{i}",
                "payload": {
                    "arith_kind": "chsh_fin16",
                    "tau": f"{tau.numerator}/{tau.denominator}",
                    "claimed_bound": f"{claimed.numerator}/{claimed.denominator}",
                },
            }

        elif kind == 1:
            # Random evariable_martingale
            ksi = Fraction(rng.randint(1, 19), 20)
            bet = Fraction(rng.randint(-5, 30), 10)
            cert = {
                "schema_version": "veriphy.cert.v1",
                "backend": "cert-arith",
                "claim_id": f"fuzz_evar_{i}",
                "payload": {
                    "arith_kind": "evariable_martingale",
                    "ksi": f"{ksi.numerator}/{ksi.denominator}",
                    "bet_fraction": f"{bet.numerator}/{bet.denominator}",
                },
            }

        elif kind == 2:
            # Random omega_operating_box (boundary & straddling cases)
            lo = Fraction(rng.randint(-10, 10), 10)
            hi = lo + Fraction(rng.randint(0, 10), 10)
            ob_kind = rng.choice(["ne_zero", "gt", "lt", "abs_lt"])
            ob: dict[str, Any] = {"id": f"ob_{i}", "kind": ob_kind, "var": "x"}
            if ob_kind != "ne_zero":
                b = Fraction(rng.randint(-5, 15), 10)
                ob["bound"] = f"{b.numerator}/{b.denominator}"
            cert = {
                "schema_version": "veriphy.cert.v1",
                "backend": "cert-arith",
                "claim_id": f"fuzz_obox_{i}",
                "payload": {
                    "arith_kind": "omega_operating_box",
                    "box": {"x": {"lo": f"{lo.numerator}/{lo.denominator}", "hi": f"{hi.numerator}/{hi.denominator}"}},
                    "obligations": [ob],
                },
            }

        elif kind == 3:
            # Random generic_interval_eval (arithmetic + div-by-zero traps + sqrt-of-negative traps)
            lo = Fraction(rng.randint(-2, 4), 4)
            hi = lo + Fraction(rng.randint(0, 3), 4)
            op = rng.choice(["add", "sub", "mul", "div", "sqrt", "cos", "exp"])
            if op in ("sqrt", "cos", "exp"):
                expr: dict[str, Any] = {"op": op, "a": {"op": "var", "name": "x"}}
            else:
                c = rng.randint(-2, 3)
                expr = {"op": op, "a": {"op": "num", "val": f"{c}/1"}, "b": {"op": "var", "name": "x"}}
            cert = {
                "schema_version": "veriphy.cert.v1",
                "backend": "cert-arith",
                "claim_id": f"fuzz_iv_{i}",
                "payload": {
                    "arith_kind": "generic_interval_eval",
                    "box": {"x": {"lo": f"{lo.numerator}/{lo.denominator}", "hi": f"{hi.numerator}/{hi.denominator}"}},
                    "expr": expr,
                },
            }

        elif kind == 4:
            # Random tensor_poly (valid Bianchi multiples, symmetric*antisymmetric=0, or mutated bad Einstein/sign)
            sub = rng.randint(0, 3)
            k_c = rng.randint(1, 5)
            if sub == 0:
                lhs = [
                    {"coeff": k_c, "factors": [{"name": "R", "indices": [{"name": "a"}, {"name": "b"}, {"name": "c"}, {"name": "d"}]}]},
                    {"coeff": k_c, "factors": [{"name": "R", "indices": [{"name": "a"}, {"name": "c"}, {"name": "d"}, {"name": "b"}]}]},
                    {"coeff": k_c, "factors": [{"name": "R", "indices": [{"name": "a"}, {"name": "d"}, {"name": "b"}, {"name": "c"}]}]},
                ]
                rhs: list[dict[str, Any]] = []
            elif sub == 1:
                # Mutated wrong coefficient -> must reject!
                lhs = [
                    {"coeff": k_c, "factors": [{"name": "R", "indices": [{"name": "a"}, {"name": "b"}, {"name": "c"}, {"name": "d"}]}]},
                    {"coeff": -k_c, "factors": [{"name": "R", "indices": [{"name": "a"}, {"name": "c"}, {"name": "d"}, {"name": "b"}]}]},
                ]
                rhs = []
            elif sub == 2:
                # Valid g[mu,nu] * F[^mu,^nu] = 0
                lhs = [{"coeff": k_c, "factors": [
                    {"name": "g", "indices": [{"name": "mu", "upper": False}, {"name": "nu", "upper": False}]},
                    {"name": "F", "indices": [{"name": "mu", "upper": True}, {"name": "nu", "upper": True}]},
                ]}]
                rhs = []
            else:
                # Invalid same-variance Einstein contraction -> must reject!
                lhs = [{"coeff": 1, "factors": [
                    {"name": "g", "indices": [{"name": "mu", "upper": False}, {"name": "nu", "upper": False}]},
                    {"name": "T", "indices": [{"name": "mu", "upper": False}, {"name": "rho", "upper": False}]},
                ]}]
                rhs = []
            cert = {
                "schema_version": "veriphy.cert.v1",
                "backend": "cert-arith",
                "claim_id": f"fuzz_tensor_{i}",
                "payload": {"arith_kind": "tensor_poly", "use_bianchi": True, "lhs_terms": lhs, "rhs_terms": rhs},
            }

        elif kind == 5:
            # Random nc_operator over Q[i] + scalar ring
            c_re = rng.randint(1, 5)
            corrupt = rng.choice([0, 1])
            # [x, p] = i*hbar => c_re*(x*p - p*x) == c_re*i*hbar (+ optional corruption)
            cert = {
                "schema_version": "veriphy.cert.v1",
                "backend": "cert-arith",
                "claim_id": f"fuzz_ncop_{i}",
                "payload": {
                    "arith_kind": "nc_operator",
                    "relations": [
                        {"left": "x", "right": "p", "sign": 1, "rhs": [{"re": "0/1", "im": "1/1", "scalars": ["hbar"], "word": []}]}
                    ],
                    "lhs_terms": [
                        {"re": f"{c_re}/1", "im": "0/1", "scalars": [], "word": ["x", "p"]},
                        {"re": f"{-c_re}/1", "im": "0/1", "scalars": [], "word": ["p", "x"]},
                    ],
                    "rhs_terms": [
                        {"re": f"{corrupt}/1", "im": f"{c_re}/1", "scalars": ["hbar"], "word": []},
                    ],
                },
            }

        elif kind == 6:
            # Random euler_lagrange_poly: L = (a/2)*qdot^2 - (b/2)*q^2 - (c/4)*q^4
            a_c = rng.randint(1, 5)
            b_c = rng.randint(1, 5)
            c_c = rng.randint(0, 3)
            corrupt = rng.choice([0, 1])
            # EOM = a*qddot + b*q + c*q^3
            lag_ast = {
                "op": "sub",
                "a": {"op": "mul", "a": {"op": "num", "val": f"{a_c}/2"}, "b": {"op": "pow", "a": {"op": "var", "name": "qdot"}, "exp": 2}},
                "b": {
                    "op": "add",
                    "a": {"op": "mul", "a": {"op": "num", "val": f"{b_c}/2"}, "b": {"op": "pow", "a": {"op": "var", "name": "q"}, "exp": 2}},
                    "b": {"op": "mul", "a": {"op": "num", "val": f"{c_c}/4"}, "b": {"op": "pow", "a": {"op": "var", "name": "q"}, "exp": 4}},
                },
            }
            eom_ast = {
                "op": "add",
                "a": {"op": "mul", "a": {"op": "num", "val": f"{a_c}/1"}, "b": {"op": "var", "name": "qddot"}},
                "b": {
                    "op": "add",
                    "a": {"op": "mul", "a": {"op": "num", "val": f"{b_c + corrupt}/1"}, "b": {"op": "var", "name": "q"}},
                    "b": {"op": "mul", "a": {"op": "num", "val": f"{c_c}/1"}, "b": {"op": "pow", "a": {"op": "var", "name": "q"}, "exp": 3}},
                },
            }
            cert = {
                "schema_version": "veriphy.cert.v1",
                "backend": "cert-arith",
                "claim_id": f"fuzz_el_{i}",
                "payload": {
                    "arith_kind": "euler_lagrange_poly",
                    "mode": "particle",
                    "q": "q",
                    "qdot": "qdot",
                    "qddot": "qddot",
                    "lagrangian": lag_ast,
                    "claimed_eom": eom_ast,
                },
            }

        elif kind == 7:
            # Random nc_sos_qext (valid exact square expansion vs negative weight vs corrupted target)
            p0 = rng.randint(-4, 4)
            p1 = rng.randint(1, 4)
            w = rng.choice([-1, 0, 1, 2, 3])
            corrupt = rng.choice([0, 1])
            # w * (p0 + p1*x)^2 = w*p0^2 + 2*w*p0*p1*x + w*p1^2*x^2
            cert = {
                "schema_version": "veriphy.cert.v1",
                "backend": "cert-arith",
                "claim_id": f"fuzz_sos_{i}",
                "payload": {
                    "arith_kind": "nc_sos_qext",
                    "radicand_d": 1,
                    "involutory_ops": [],
                    "self_adjoint_ops": ["x"],
                    "commuting_pairs": [],
                    "target_terms": [
                        {"word": [], "coeff": f"{w * p0 * p0 + corrupt}/1"},
                        {"word": ["x"], "coeff": f"{2 * w * p0 * p1}/1"},
                        {"word": ["x", "x"], "coeff": f"{w * p1 * p1}/1"},
                    ],
                    "sos_squares": [
                        {
                            "weight": f"{w}/1",
                            "poly": [{"word": [], "coeff": f"{p0}/1"}, {"word": ["x"], "coeff": f"{p1}/1"}],
                        }
                    ],
                },
            }

        elif kind == 8:
            # Random phys-lite trust-boundary & structured Ω mutations
            mode = rng.randint(0, 4)
            f_ty = ty_fn(TY_REAL, TY_REAL)
            if mode == 0:
                # Valid Refl + Sym + Trans
                a_c = const(f"c{i}", TY_REAL)
                cert = {
                    "schema_version": "veriphy.cert.v1",
                    "backend": "phys-lite",
                    "claim_id": f"fuzz_pl_ok_{i}",
                    "payload": {
                        "consts": {f"c{i}": TY_REAL.to_dict()},
                        "steps": [
                            {"id": "s1", "rule": "Refl", "expr": a_c.to_dict()},
                            {"id": "s2", "rule": "Sym", "from": "s1"},
                            {"id": "s3", "rule": "Trans", "left": "s1", "right": "s2"},
                        ],
                        "conclusion_step": "s3",
                    },
                }
            elif mode == 1:
                # Self-certified imported-proven attack!
                cert = {
                    "schema_version": "veriphy.cert.v1",
                    "backend": "phys-lite",
                    "claim_id": f"fuzz_pl_forge_{i}",
                    "payload": {
                        "consts": {"p": TY_REAL.to_dict(), "q": TY_REAL.to_dict()},
                        "rules": [{"id": "r", "lhs": const("p", TY_REAL).to_dict(), "rhs": const("q", TY_REAL).to_dict(), "provenance_status": "imported-proven"}],
                        "steps": [{"id": "s1", "rule": "ApplyRule", "rule_id": "r", "subst": {}}],
                        "conclusion_step": "s1",
                    },
                }
            elif mode == 2:
                # Ω structured predicate binding (50% matching, 50% spoofed var/bound!)
                spoof = rng.choice([True, False])
                cert = {
                    "schema_version": "veriphy.cert.v1",
                    "backend": "phys-lite",
                    "claim_id": f"fuzz_pl_omega_{i}",
                    "payload": {
                        "consts": {"f": f_ty.to_dict(), "g": f_ty.to_dict()},
                        "free_vars": {"u": TY_REAL.to_dict(), "v": TY_REAL.to_dict()},
                        "rules": [{
                            "id": "r_cond",
                            "lhs": app(const("f", f_ty), fvar("z", TY_REAL)).to_dict(),
                            "rhs": app(const("g", f_ty), fvar("z", TY_REAL)).to_dict(),
                            "side_condition": "{z} < 1/4",
                            "side_condition_vars": ["z"],
                            "side_condition_pred": {"kind": "lt", "var": "z", "bound": "1/4"},
                            "provenance_status": "postulate",
                        }],
                        "steps": [{"id": "s1", "rule": "ApplyCond", "rule_id": "r_cond", "subst": {"z": fvar("u", TY_REAL).to_dict()}, "obligation_id": "ob1"}],
                        "conclusion_step": "s1",
                        "operating_box_check": {
                            "box": {"u": {"lo": "1/100", "hi": "1/10"}, "v": {"lo": "1/100", "hi": "1/10"}},
                            "obligations": [{"id": "ob1", "kind": "lt", "var": "v" if spoof else "u", "bound": "1/4"}],
                        },
                    },
                }
            elif mode == 3:
                # Combine equality forgery vs valid premise
                forge = rng.choice([True, False])
                c_a = const("a", TY_REAL)
                c_b = const("b", TY_REAL)
                cert = {
                    "schema_version": "veriphy.cert.v1",
                    "backend": "phys-lite",
                    "claim_id": f"fuzz_pl_comb_{i}",
                    "payload": {
                        "consts": {"a": TY_REAL.to_dict(), "b": TY_REAL.to_dict()},
                        "steps": [
                            {"id": "s1", "rule": "Refl", "expr": c_a.to_dict()},
                            {
                                "id": "s2",
                                "rule": "Combine",
                                "depends_on": ["s1"],
                                "lhs": c_a.to_dict(),
                                "rhs": (c_b if forge else c_a).to_dict(),
                                "statement": "comb",
                            },
                        ],
                        "conclusion_step": "s2",
                    },
                }
            else:
                # raw_sample injection
                cert = {
                    "schema_version": "veriphy.cert.v1",
                    "backend": "phys-lite",
                    "claim_id": f"fuzz_pl_raw_{i}",
                    "payload": {
                        "consts": {"raw_sample": TY_REAL.to_dict()},
                        "steps": [{"id": "s1", "rule": "Refl", "expr": const("raw_sample", TY_REAL).to_dict()}],
                        "conclusion_step": "s1",
                    },
                }

        else:
            # Random lean4 attestation boundary cases
            allow = rng.choice([True, False])
            tamper = rng.choice([True, False])
            bad_ax = rng.choice([True, False])
            stmt = f"theorem t_{i} : True"
            cert = {
                "schema_version": "veriphy.cert.v1",
                "backend": "lean4",
                "claim_id": f"fuzz_lean_{i}",
                "payload": {
                    "verification_mode": "attestation",
                    "allow_unverified_attestation": allow,
                    "lean_toolchain": "leanprover/lean4:v4.14.0",
                    "lake_manifest_sha256": canonical_hash({"m": i}),
                    "module": "Fuzz",
                    "declaration": f"t_{i}",
                    "statement_text": stmt + (" !" if tamper else ""),
                    "statement_sha256": canonical_hash(stmt),
                    "axioms_used": ["sorryAx"] if bad_ax else ["propext"],
                },
            }

        out.append((f"fuzz_{i:04d}_k{kind}", cert))
    return out


def main() -> int:
    rust_bin = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "veriphy-kernel-rs/target/release/veriphy-kernel-rs"
    n_fuzz = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

    t0 = time.perf_counter()
    det_cases = build_parity_cases()
    fuzz_cases = build_fuzz_cases(n=n_fuzz)

    all_certs = [c for _, c, _ in det_cases] + [c for _, c in fuzz_cases]
    py_res = _run_batch([sys.executable, "-m", "veriphy_kernel.check", "--batch"], all_certs, cwd=ROOT)
    rs_res = _run_batch([str(rust_bin), "--batch"], all_certs, cwd=ROOT)

    # 1. Check all deterministic cases against expected verdict AND Python==Rust parity
    for idx, (name, _, expected) in enumerate(det_cases):
        py_ok, py_err = py_res[idx]
        rs_ok, rs_err = rs_res[idx]
        if py_ok != expected or rs_ok != expected:
            print(
                f"PARITY FAILURE on '{name}': expected={expected}, "
                f"python={py_ok} ({py_err}), rust={rs_ok} ({rs_err})"
            )
            return 1
        print(f"  [PARITY OK] {name:<32} -> python={py_ok}, rust={rs_ok}")

    # 2. Check all 1,000 randomized differential fuzz cases for 100% Python==Rust agreement!
    offset = len(det_cases)
    n_true = 0
    n_false = 0
    for j, (fname, _) in enumerate(fuzz_cases):
        py_ok, py_err = py_res[offset + j]
        rs_ok, rs_err = rs_res[offset + j]
        if py_ok != rs_ok:
            print(
                f"FUZZ DIFFERENTIAL MISMATCH on '{fname}': "
                f"python={py_ok} ({py_err}) != rust={rs_ok} ({rs_err})"
            )
            return 1
        if py_ok:
            n_true += 1
        else:
            n_false += 1

    elapsed = time.perf_counter() - t0
    print(
        f"\nALL {len(det_cases)} deterministic + {len(fuzz_cases)} randomized differential fuzz certificates "
        f"(accepted={n_true}, rejected={n_false}) PASSED with 100% Python <-> Rust parity in {elapsed:.2f}s!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
