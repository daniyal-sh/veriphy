"""Full Dual-Checker Parity Suite: verifies Python `veriphy_kernel` AND Rust `veriphy-kernel-rs`
agree identically across ALL 15 `cert-arith` verifiers, full term-level `phys-lite` replay,
and `lean4` certificates (both valid proofs AND adversarial invalid certificates)!"""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from veriphy.backends import verify_certificate_subprocess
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
from veriphy_kernel.canonical import canonical_json
from veriphy_kernel.ir import TY_REAL, app, const, fvar, lam

ROOT = Path(__file__).resolve().parent.parent


def _run_rust(rust_bin: Path, cert: dict) -> tuple[bool, str]:
    proc = subprocess.run(
        [str(rust_bin), "-"],
        input=canonical_json(cert),
        capture_output=True,
        text=True,
        check=False,
    )
    out = json.loads(proc.stdout.strip())
    return (proc.returncode == 0 and bool(out.get("verified", False))), str(out.get("error", ""))


def build_parity_cases() -> list[tuple[str, dict, bool]]:
    cases: list[tuple[str, dict, bool]] = []

    # 1. chsh_fin16 (valid + invalid)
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

    # 2. eberhard_fin81 (valid Eberhard + valid CH)
    cases.append(("02_eberhard_fin81_valid", build_eberhard_lhv_cert("Eberhard"), True))
    cases.append(("02b_ch_fin81_valid", build_eberhard_lhv_cert("CH"), True))

    # 3. evariable_martingale (valid + invalid supermartingale)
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
        "03b_evariable_negative_rejected",
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "evar_bad",
            "payload": {"arith_kind": "evariable_martingale", "ksi": "3/4", "bet_fraction": "2/1"},
        },
        False,
    ))

    # 4. qm_chsh_interval (valid)
    cases.append(("04_qm_chsh_interval_valid", build_qm_chsh_cert(Fraction(75, 100), Fraction(90, 100)), True))

    # 5. weak_field_lagrange (valid + fake tight remainder rejected)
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

    # 6. omega_operating_box (valid + zero-crossing divisor rejected)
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

    # 11. nc_sos_qext (Tsirelson Q(sqrt(2)) + auto-discovered rational SOS)
    cases.append((
        "11_auto_sos_quartic_valid",
        find_univariate_sos_certificate([2, -2, 3, -2, 2], var_name="x", claim_id="parity_auto_sos"),
        True,
    ))

    # 12. generic_interval_eval (pi, cos, exp, sqrt)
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

    # 13. tensor_poly (First Algebraic Bianchi + invalid Einstein index rejected)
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

    # 14. nc_operator (Q[i] + hbar: [x^2, p] = 2*i*hbar*x + forged [x, p] = 0 rejected)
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

    # 15. euler_lagrange_poly (particle + relativistic Klein-Gordon field + forged EOM rejected)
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
        {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": "el_kg",
            "payload": fel.kernel_arith_payload,
        },
        True,
    ))
    bad_el = dict(build_particle_el_kernel_payload(el_p))
    bad_el["claimed_eom"] = {"op": "num", "val": "0/1"}
    cases.append((
        "15c_el_forged_eom_rejected",
        {"schema_version": "veriphy.cert.v1", "backend": "cert-arith", "claim_id": "el_bad", "payload": bad_el},
        False,
    ))

    # 16. phys-lite full term-level replay: E-graph, CongFilter ae->Deriv rejection, InductionNat structural check, raw_sample ban
    eg = ProofProducingEGraph([], include_ring_rules=True)
    lhs_e, rhs_e = parse_math_expr("a * (b + c)"), parse_math_expr("c * a + a * b")
    tr = eg.prove_equiv(lhs_e, rhs_e)
    assert tr is not None
    cases.append(("16_phys_lite_egraph_valid", eg.emit_kernel_certificate("eg_parity", lhs_e, rhs_e, tr), True))

    x_v = fvar("x", TY_REAL)
    f_c = const("f", TY_REAL)
    g_c = const("g", TY_REAL)
    deriv_c = const("Deriv", TY_REAL)
    bad_cong_filter = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "bad_ae_under_deriv",
        "payload": {
            "consts": {"f": TY_REAL.to_dict(), "g": TY_REAL.to_dict(), "Deriv": TY_REAL.to_dict()},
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
    }
    cases.append(("16b_phys_lite_ae_deriv_rej", bad_cong_filter, False))

    bad_ind = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "bad_induction",
        "payload": {
            "steps": [
                {"id": "b0", "rule": "Assump", "bucket": "Lambda", "entry_id": "b", "statement": "P(1)"},
                {"id": "st", "rule": "Assump", "bucket": "Lambda", "entry_id": "s", "statement": "P(k) -> P(k+1)"},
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
    }
    cases.append(("16c_phys_lite_bad_ind_rej", bad_ind, False))

    raw_sample_cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "raw_sample_ban",
        "payload": {
            "consts": {"raw_sample": TY_REAL.to_dict()},
            "steps": [{"id": "s1", "rule": "Refl", "expr": const("raw_sample", TY_REAL).to_dict()}],
            "conclusion_step": "s1",
        },
    }
    cases.append(("16d_phys_lite_raw_sample", raw_sample_cert, False))

    # 17. lean4 (valid + sorryAx rejected)
    cases.append(("17_lean4_valid", build_lean4_fines_theorem_cert(), True))
    bad_lean = build_lean4_fines_theorem_cert()
    bad_lean["payload"]["axioms_used"].append("sorryAx")
    cases.append(("17b_lean4_sorry_rejected", bad_lean, False))

    return cases


def main() -> int:
    rust_bin = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "veriphy-kernel-rs/target/release/veriphy-kernel-rs"
    cases = build_parity_cases()
    for name, cert, expected in cases:
        py_v = verify_certificate_subprocess(cert, cwd=ROOT)
        py_ok = py_v.verified
        rs_ok, rs_err = _run_rust(rust_bin, cert)
        if py_ok != expected or rs_ok != expected:
            print(
                f"PARITY FAILURE on '{name}': expected={expected}, "
                f"python={py_ok} ({py_v.error}), rust={rs_ok} ({rs_err})"
            )
            return 1
        print(f"  [PARITY OK] {name:<28} -> python={py_ok}, rust={rs_ok}")
    print(f"All {len(cases)} dual-checker Python <-> Rust parity checks PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
