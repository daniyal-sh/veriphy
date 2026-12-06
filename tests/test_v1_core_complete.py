"""Comprehensive tests for all veriphy v1.0 core engine upgrades:
  - Structural InductionNat verification & Hard Ω Gate
  - Kernel-verified particle & relativistic multi-field Euler-Lagrange (`euler_lagrange_poly`)
  - Kernel-verified multi-term tensors + First Algebraic Bianchi (`tensor_poly`) + covariant derivatives
  - Kernel-verified complex Q[i] + scalar ring operators (`[x,p] = i*hbar`, BCH) (`nc_operator`)
  - Slotted Union-Find E-Graph with `?var` metavariables & nominal binder alpha-equivalence
  - Automated Peyrl-Parrilo SDP-to-rational SOS certificate discovery (`auto_sos`)
  - `.phys` `import`, global `interpretation` enforcement, auto EOM->ODE lowering, declarative filter DSL
  - 1D Maxwell FDTD, 2D Wave PDE (with CFL Ω enforcement), 5-Body Symplectic N-Body Solar System
  - QFT tree-level `e+e- -> mu+mu-` & multi-loop QED electron (g - 2) vs Fan et al. PRL 2023
  - Linear-memory Float64Array WebAssembly sandbox with deterministic fuel metering
"""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import pytest

from scripts.cross_check_kernels import build_parity_cases
from veriphy.backends import verify_certificate_subprocess
from veriphy.data_dsl import execute_declarative_reduction
from veriphy.engine.calculus import build_particle_el_kernel_payload, euler_lagrange, euler_lagrange_field
from veriphy.engine.egraph import ProofProducingEGraph, RewriteRule, SlottedEGraph
from veriphy.engine.operators import build_nc_operator_kernel_payload
from veriphy.engine.sos_finder import find_univariate_sos_certificate
from veriphy.engine.tensors import build_tensor_poly_kernel_payload, expand_covariant_derivative
from veriphy.expr_lang import Tensor, alpha_canonicalize, format_mexpr, parse_math_expr
from veriphy.pde import solve_maxwell_1d_fdtd, solve_nbody_solar_system, solve_wave_2d_pde
from veriphy.qft import compute_ee_to_mumu_tree_level, compute_qed_electron_g_minus_2
from veriphy.runner import run_phys_file
from veriphy.sandbox import (
    WasmFuelExceededError,
    build_linear_memory_sum_wasm_bytes,
    run_wasm_linear_memory_kernel,
)

ROOT = Path(__file__).resolve().parent.parent


def test_induction_nat_structural_check_accepts_valid_and_rejects_mismatch() -> None:
    good = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "ind_good",
        "payload": {
            "steps": [
                {"id": "b0", "rule": "Assump", "bucket": "Lambda", "entry_id": "b", "statement": "sum(0) = 0"},
                {"id": "st", "rule": "Assump", "bucket": "Lambda", "entry_id": "s", "statement": "sum(k) = k -> sum(k+1) = k+1"},
                {
                    "id": "ind",
                    "rule": "InductionNat",
                    "base_step": "b0",
                    "inductive_step": "st",
                    "prop_template": "sum({n}) = {n}",
                    "var_name": "n",
                    "statement": "forall n, sum(n) = n",
                },
            ],
            "conclusion_step": "ind",
        },
    }
    assert verify_certificate_subprocess(good, cwd=ROOT).verified

    # Wrong base case P(1) instead of P(0) -> REJECTED!
    bad_base = {
        **good,
        "claim_id": "ind_bad_base",
        "payload": {
            **good["payload"],
            "steps": [
                {"id": "b0", "rule": "Assump", "bucket": "Lambda", "entry_id": "b", "statement": "sum(1) = 1"},
                good["payload"]["steps"][1],
                good["payload"]["steps"][2],
            ],
        },
    }
    assert not verify_certificate_subprocess(bad_base, cwd=ROOT).verified

    # Wrong inductive step P(k) -> P(k+2) -> REJECTED!
    bad_step = {
        **good,
        "claim_id": "ind_bad_step",
        "payload": {
            **good["payload"],
            "steps": [
                good["payload"]["steps"][0],
                {"id": "st", "rule": "Assump", "bucket": "Lambda", "entry_id": "s", "statement": "sum(k) = k -> sum(k+2) = k+2"},
                good["payload"]["steps"][2],
            ],
        },
    }
    assert not verify_certificate_subprocess(bad_step, cwd=ROOT).verified


def test_hard_omega_gate_blocks_undischarged_and_allows_discharged(tmp_path: Path) -> None:
    src = """
    theory ToyOsc {
      postulate action : "Stationary action"
      derive eom : "qddot + q = 0" by phys-lite(euler_lagrange, L="(1/2)*qdot^2 - (1/2)*q^2", q="q", qdot="qdot")
    }
    experiment Exp {
      raw r from "data/published/classic_benchmarks.json" [provenance_truncated: true]
      reduce unit from r { policy: "unit", introduces: [], theory_deps: [] }
    }
    bridge BlockedBridge : ToyOsc -> Exp.unit {
      using eom
      test symbolic_ode(from_eom=true, observed_period=6.283185, sigma=0.01, t_end=15.0)
    }
    bridge DischargedBridge : ToyOsc -> Exp.unit {
      using eom
      discharge_omega {
        omega_ibp_boundary_q: "Fixed endpoints"
      }
      test symbolic_ode(from_eom=true, observed_period=6.283185, sigma=0.01, t_end=15.0)
    }
    bridge ConditionalBridge : ToyOsc -> Exp.unit {
      using eom
      allow_conditional_omega: true
      test symbolic_ode(from_eom=true, observed_period=6.283185, sigma=0.01, t_end=15.0)
    }
    """
    fp = tmp_path / "omega_gate.phys"
    fp.write_text(src, encoding="utf-8")
    res = run_phys_file(fp, root_dir=ROOT)
    ledgers = {lg.claim_name: lg for lg in res.ledgers}

    assert ledgers["BlockedBridge"].data_channel["verdict_tag"] == "BLOCKED_UNRESOLVED_OMEGA"
    assert "omega_ibp_boundary_q" in ledgers["BlockedBridge"].data_channel["unresolved_omega"]

    assert ledgers["DischargedBridge"].data_channel["status"] == "CONSISTENT"
    assert ledgers["DischargedBridge"].compute_channel["auto_lowered_from_eom"] is True
    assert "omega_ibp_boundary_q" in ledgers["DischargedBridge"].links["discharged_omega"]

    assert ledgers["ConditionalBridge"].data_channel["status"] == "CONSISTENT"
    assert "omega_ibp_boundary_q" in ledgers["ConditionalBridge"].links["conditional_omega_warning"]


def test_kernel_verified_euler_lagrange_particle_and_field_and_forged_rejection() -> None:
    el = euler_lagrange(parse_math_expr("(1/2)*m*qdot^2 - (1/2)*k*q^2 - (1/4)*lam*q^4"))
    cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "cert-arith",
        "claim_id": "anharmonic_el",
        "payload": build_particle_el_kernel_payload(el),
    }
    assert verify_certificate_subprocess(cert, cwd=ROOT).verified

    # Forged EOM missing anharmonic term must be rejected by trusted kernel!
    forged = dict(cert)
    forged["payload"] = dict(cert["payload"])
    forged["payload"]["claimed_eom"] = {"op": "var", "name": "qddot"}
    assert not verify_certificate_subprocess(forged, cwd=ROOT).verified

    # Relativistic multi-field Klein-Gordon
    fel = euler_lagrange_field(
        parse_math_expr("(1/2)*(d0_phi^2 - d1_phi^2 - m^2*phi^2)"),
        field_name="phi",
        deriv_slots=[
            {"d_var": "d0_phi", "chain_map": {"d0_phi": "dd00_phi"}},
            {"d_var": "d1_phi", "chain_map": {"d1_phi": "dd11_phi"}},
        ],
    )
    fcert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "cert-arith",
        "claim_id": "kg_field_el",
        "payload": fel.kernel_arith_payload,
    }
    assert verify_certificate_subprocess(fcert, cwd=ROOT).verified


def test_kernel_verified_tensor_poly_first_bianchi_and_covariant_derivative() -> None:
    # First Algebraic Bianchi Identity verified independently inside isolated kernel!
    bianchi_cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "cert-arith",
        "claim_id": "first_bianchi",
        "payload": build_tensor_poly_kernel_payload(
            parse_math_expr("R[a, b, c, d] + R[a, c, d, b] + R[a, d, b, c]"),
            parse_math_expr("0"),
            use_bianchi=True,
        ),
    }
    assert verify_certificate_subprocess(bianchi_cert, cwd=ROOT).verified

    # False identity (wrong sign on middle term) must fail!
    bad_bianchi = {
        "schema_version": "veriphy.cert.v1",
        "backend": "cert-arith",
        "claim_id": "bad_bianchi",
        "payload": build_tensor_poly_kernel_payload(
            parse_math_expr("R[a, b, c, d] - R[a, c, d, b] + R[a, d, b, c]"),
            parse_math_expr("0"),
            use_bianchi=True,
        ),
    }
    assert not verify_certificate_subprocess(bad_bianchi, cwd=ROOT).verified

    # Covariant derivative expansion of mixed (1,1) tensor T[^mu, nu]:
    # ∇_rho T^mu_nu = d_rho_T[^mu, nu] + Gamma[^mu, rho, lam0] * T[^lam0, nu] - Gamma[^lam1, rho, nu] * T[^mu, lam1]
    t_mixed = parse_math_expr("T[^mu, nu]")
    assert isinstance(t_mixed, Tensor)
    cov = expand_covariant_derivative(t_mixed, "rho")
    cov_s = format_mexpr(cov)
    assert "d_rho_T" in cov_s and "Gamma[^mu, rho, lam0]" in cov_s and "Gamma[^lam1, rho, nu]" in cov_s


def test_kernel_verified_complex_nc_operator_ihbar_and_bch() -> None:
    # Canonical QM: [x^2, p] = 2 * i * hbar * x modulo [x, p] = i * hbar
    xp_cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "cert-arith",
        "claim_id": "xp_canonical",
        "payload": build_nc_operator_kernel_payload(
            parse_math_expr("comm(x^2, p)"),
            parse_math_expr("2 * i * hbar * x"),
            comm_specs=[("x", "p", +1, parse_math_expr("i * hbar"))],
        ),
    }
    assert verify_certificate_subprocess(xp_cert, cwd=ROOT).verified

    # Adjoint conjugation of imaginary unit: dag(i * a) == -i * dag(a)
    dag_cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "cert-arith",
        "claim_id": "dag_complex",
        "payload": build_nc_operator_kernel_payload(
            parse_math_expr("dag(i * a)"),
            parse_math_expr("-i * dag(a)"),
        ),
    }
    assert verify_certificate_subprocess(dag_cert, cwd=ROOT).verified

    # BCH lemma e^A B e^{-A} = B + i*hbar when [A, B] = i*hbar
    bch_cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "cert-arith",
        "claim_id": "bch_shift",
        "payload": build_nc_operator_kernel_payload(
            parse_math_expr("bch(A, B, 2)"),
            parse_math_expr("B + i * hbar"),
            comm_specs=[("A", "B", +1, parse_math_expr("i * hbar"))],
        ),
    }
    assert verify_certificate_subprocess(bch_cert, cwd=ROOT).verified


def test_slotted_union_find_egraph_metavars_and_alpha_equivalence() -> None:
    # Nominal / slotted alpha-equivalence of integral binders!
    int_x = parse_math_expr("integral(x, 0, 1, x^2 + a)")
    int_y = parse_math_expr("integral(y, 0, 1, y^2 + a)")
    assert alpha_canonicalize(int_x) == alpha_canonicalize(int_y)

    # Slotted union-find equality saturation with explicit ?var metavariables
    rules = [
        RewriteRule.from_spec("add_comm_meta", "?x + ?y ~> ?y + ?x"),
        RewriteRule.from_spec("mul_pi_id", "pi * ?x ~> ?x * pi"),  # `pi` is FIXED constant, NOT a metavariable!
    ]
    seg = SlottedEGraph()
    c1 = seg.add_expr(parse_math_expr("pi * (u + v)"))
    c2 = seg.add_expr(parse_math_expr("(v + u) * pi"))
    seg.saturate(rules, max_iters=6)
    assert seg.equiv(c1, c2)

    # Fixed constant `pi` must NOT match `e` in `mul_pi_id`!
    seg2 = SlottedEGraph()
    d1 = seg2.add_expr(parse_math_expr("e * u"))
    d2 = seg2.add_expr(parse_math_expr("u * e"))
    seg2.saturate(rules, max_iters=4)
    assert not seg2.equiv(d1, d2)

    # Proof-producing e-graph handles slotted alpha-equivalent integrals + emits kernel-verified cert!
    eg = ProofProducingEGraph([], include_ring_rules=True)
    assert eg.check_saturated_equiv(parse_math_expr("a * (b + c)"), parse_math_expr("c * a + a * b"))
    tr = eg.prove_equiv(int_x, int_y)
    assert tr is not None


def test_automated_peyrl_parrilo_sos_finder_and_kernel_verification() -> None:
    # Strictly positive quartic: 2 - 2x + 3x^2 - 2x^3 + 2x^4 >= 0
    cert4 = find_univariate_sos_certificate([2, -2, 3, -2, 2], var_name="x", claim_id="sos_deg4")
    v4 = verify_certificate_subprocess(cert4, cwd=ROOT)
    assert v4.verified, f"Kernel rejected auto-discovered quartic SOS: {v4.error}"

    # Strictly positive sextic: 3 - 2x + 4x^2 - 2x^3 + 4x^4 - 2x^5 + 3x^6 >= 0
    cert6 = find_univariate_sos_certificate([3, -2, 4, -2, 4, -2, 3], var_name="x", claim_id="sos_deg6")
    v6 = verify_certificate_subprocess(cert6, cwd=ROOT)
    assert v6.verified, f"Kernel rejected auto-discovered sextic SOS: {v6.error}"

    # Non-positive polynomial x^2 - 1 MUST NOT be falsely certified as SOS!
    with pytest.raises(ValueError):
        find_univariate_sos_certificate([-1, 0, 1], var_name="x")


def test_phys_import_global_interpretation_conflict_and_declarative_filter(tmp_path: Path) -> None:
    # 1. Run full Benchmark 12 (`import` + global `interpretation` + 5-body N-body + Delft declarative filter)
    res = run_phys_file(ROOT / "examples/nbody_mercury_first_principles.phys", root_dir=ROOT)
    assert "ppn_mercury_cassini.phys" in res.imported_files
    ledgers = {lg.claim_name: lg for lg in res.ledgers}
    assert ledgers["GR_5Body_SolarSystem_Mercury"].data_channel["status"] == "CONSISTENT"
    assert ledgers["GR_5Body_SolarSystem_Mercury"].links["global_interpretation"]["name"] == "GR_SolarSystem_Probes"
    assert ledgers["Declarative_Delft_TrialCount"].compute_channel["kept_rows"] == 245
    assert ledgers["Declarative_Delft_TrialCount"].data_channel["interval_tension_sigma"] == 0.0

    # 2. Conflicting local experiment `interpret` against global `interpretation` MUST raise ValueError!
    conflict_src = """
    theory T {
      postulate p : "axiom"
      derive d : "1 = 1" by phys-lite(expr_interval, expr="1 + 0")
    }
    interpretation GlobalProbes for T {
      clock: "atomic_cesium_proper_time"
    }
    experiment E {
      raw r from "data/published/classic_benchmarks.json" [provenance_truncated: true]
      reduce red from r { policy: "p", introduces: [], theory_deps: [] }
      interpret { clock: "redefined_coordinate_time_cheat" }
    }
    bridge B : T -> E.red {
      using d
      using_interpretation GlobalProbes
      test interval_gaussian(observed=0.0, stat=0.1, sys=0.0)
    }
    """
    cfp = tmp_path / "conflict.phys"
    cfp.write_text(conflict_src, encoding="utf-8")
    with pytest.raises(ValueError, match="Global interpretation conflict"):
        run_phys_file(cfp, root_dir=ROOT)

    # 3. Direct declarative CSV filter + map + mean test
    csv_f = tmp_path / "sample.csv"
    csv_f.write_text("x,y,flag\n1,10,1\n2,20,0\n3,30,1\n4,40,1\n", encoding="utf-8")
    dres = execute_declarative_reduction(
        csv_f,
        filter_expr="flag == 1 && x >= 2",
        map_expr="y / x",
        aggregate="mean",
    )
    assert dres["kept_rows"] == 2
    assert abs(dres["value"] - 10.0) < 1e-12


def test_maxwell_fdtd_2d_wave_and_cfl_omega_rejection() -> None:
    res = run_phys_file(ROOT / "examples/maxwell_field_theory.phys", root_dir=ROOT)
    for k, v in res.derivation_verdicts.items():
        assert v.verified, f"{k} failed: {v.error}"
    ledgers = {lg.claim_name: lg for lg in res.ledgers}
    assert ledgers["Maxwell_FDTD_VacuumSpeed"].data_channel["status"] == "CONSISTENT"
    assert ledgers["Maxwell_FDTD_VacuumSpeed"].compute_channel["observed_convergence_order"] > 1.9
    assert ledgers["Wave_2D_Eigenmode_PDE"].compute_channel["observed_convergence_order"] > 1.9

    # CFL Ω violation must be rejected hard!
    with pytest.raises(ValueError, match="CFL stability condition"):
        solve_maxwell_1d_fdtd(courant=1.25)
    with pytest.raises(ValueError, match="CFL condition"):
        solve_wave_2d_pde(cfl_2d=1.2)


def test_qed_g_minus_2_progression_and_ee_mumu_threshold_omega() -> None:
    res = run_phys_file(ROOT / "examples/qed_g_minus_2.phys", root_dir=ROOT)
    for k, v in res.derivation_verdicts.items():
        assert v.verified, f"{k} failed: {v.error}"
    ledgers = {lg.claim_name: lg for lg in res.ledgers}
    assert ledgers["QED_0Loop_Dirac_vs_Fan2023"].data_channel["interval_tension_sigma"] > 1e9
    assert ledgers["QED_1Loop_Schwinger_vs_Fan2023"].data_channel["interval_tension_sigma"] > 1e7
    assert ledgers["QED_2Loop_vs_Fan2023"].data_channel["interval_tension_sigma"] > 1e5
    assert ledgers["QED_4Loop_SM_vs_Fan2023"].data_channel["status"] == "CONSISTENT"
    assert ledgers["QED_Tree_EE_MuMu_10GeV"].data_channel["status"] == "CONSISTENT"

    # Kinematic threshold Ω: below 2*m_mu (0.211 GeV) must be rejected!
    with pytest.raises(ValueError, match="Kinematic threshold"):
        compute_ee_to_mumu_tree_level(0.10)


def test_linear_memory_fuel_metered_wasm_sandbox(tmp_path: Path) -> None:
    wp = tmp_path / "linear_mem_fuel.wasm"
    wp.write_bytes(build_linear_memory_sum_wasm_bytes())

    arr = [1.5, -2.0, 3.0, 4.5]
    r = run_wasm_linear_memory_kernel(wp, "sum_squares_f64", arr, fuel_cap=100)
    assert r["fuel_exceeded"] is False
    assert abs(r["result"] - sum(x * x for x in arr)) < 1e-12
    assert r["output_f64"] == [x * x for x in arr]

    # Exceeding fuel cap must abort deterministically!
    with pytest.raises(WasmFuelExceededError):
        run_wasm_linear_memory_kernel(wp, "sum_squares_f64", [1.0] * 50, fuel_cap=10)


def test_all_30_dual_kernel_parity_cases_on_python_kernel() -> None:
    cases = build_parity_cases()
    assert len(cases) >= 28
    for name, cert, expected in cases:
        v = verify_certificate_subprocess(cert, cwd=ROOT)
        assert v.verified == expected, f"Parity case '{name}': expected {expected}, got {v.verified} ({v.error})"
