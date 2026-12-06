"""Comprehensive tests for veriphy's general v1.0 symbolic engines, algebraic SOS,
generic lowering, real WebAssembly sandbox, Formal Knowledge Graph, LSP, and REPL."""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import pytest

from veriphy.backends import verify_certificate_subprocess
from veriphy.distinguish import distinguish_mexpr_theories
from veriphy.engine.calculus import euler_lagrange, integrate_by_parts, symbolic_diff, taylor_with_lagrange_remainder
from veriphy.engine.egraph import ProofProducingEGraph, RewriteRule
from veriphy.engine.operators import CommutationRelation, nc_exprs_equal
from veriphy.engine.tensors import TensorIndexError, canonicalize_tensor_monomial, tensor_monomials_equal
from veriphy.expr_lang import DimensionalError, format_mexpr, infer_dim, parse_dim_expr, parse_math_expr
from veriphy.kg import FormalKnowledgeGraph
from veriphy.lowering import solve_symbolic_ode_2nd_order, solve_symbolic_schrodinger_1d
from veriphy.lsp import PhysLSPServer
from veriphy.repl import VeriphyREPL
from veriphy.runner import run_phys_file
from veriphy.sandbox import build_discrete_metric_wasm_bytes, run_discrete_random_walk_sim, run_wasm_compute_kernel

ROOT = Path(__file__).resolve().parent.parent


def test_math_expr_parser_and_dimensional_analysis() -> None:
    dims = {
        "m": parse_dim_expr("kg"),
        "v": parse_dim_expr("m/s"),
        "g": parse_dim_expr("m/s^2"),
        "h": parse_dim_expr("m"),
        "t": parse_dim_expr("s"),
        "S_n": parse_dim_expr("Hz^(-1/2)"),
    }
    # Kinetic + potential energy: both J = M*L^2*T^-2
    e_energy = parse_math_expr("(1/2)*m*v^2 + m*g*h")
    assert infer_dim(e_energy, dims) == parse_dim_expr("J")
    # Fractional dimension check: S_n^2 * Hz = dimensionless!
    assert infer_dim(parse_math_expr("S_n^2 / t"), dims).is_dimensionless()
    # Hard dimensional errors:
    with pytest.raises(DimensionalError):
        infer_dim(parse_math_expr("h + t"), dims)
    with pytest.raises(DimensionalError):
        infer_dim(parse_math_expr("sin(t)"), dims)


def test_egraph_proof_search_verified_by_isolated_kernel() -> None:
    custom = [RewriteRule.from_spec("custom_scale", "f(a) + f(a) ~> 2 * f(a)")]
    eg = ProofProducingEGraph(custom, include_ring_rules=True)
    lhs = parse_math_expr("a * (b + c)")
    rhs = parse_math_expr("c * a + a * b")
    trace = eg.prove_equiv(lhs, rhs)
    assert trace is not None and len(trace) >= 2

    cert = eg.emit_kernel_certificate("egraph_distrib_comm", lhs, rhs, trace)
    verdict = verify_certificate_subprocess(cert, cwd=ROOT)
    assert verdict.verified, f"Isolated kernel rejected e-graph certificate: {verdict.error}"


def test_symbolic_calculus_euler_lagrange_ibp_and_taylor() -> None:
    # Harmonic oscillator Lagrangian L = (1/2)*m*qdot^2 - (1/2)*k*q^2
    el = euler_lagrange(parse_math_expr("(1/2)*m*qdot^2 - (1/2)*k*q^2"), q="q", qdot="qdot", qddot="qddot")
    assert "qddot" in format_mexpr(el.eom_lhs)
    assert "k" in format_mexpr(el.eom_lhs)
    assert len(el.obligations_omega) == 2

    ibp = integrate_by_parts(parse_math_expr("x^2"), parse_math_expr("sin(x)"), "x", parse_math_expr("0"), parse_math_expr("1"))
    assert "Boundary term vanishes" in ibp["obligation_omega"]["statement"]

    tay = taylor_with_lagrange_remainder(parse_math_expr("exp(x)"), "x", Fraction(0), order=2)
    assert tay["remainder_factorial"] == 6
    assert "exp(x)" in format_mexpr(tay["remainder_derivative"])


def test_butler_portugal_tensors_and_einstein_validation() -> None:
    # Symmetric g[mu,nu] * antisymmetric F[^mu,^nu] == 0 identically!
    c, _ = canonicalize_tensor_monomial(parse_math_expr("g[mu, nu] * F[^mu, ^nu]"))
    assert c == 0

    # Dummy index renaming equivalence: g[mu, nu] * T[^mu, ^nu] == T[^a, ^b] * g[b, a]
    assert tensor_monomials_equal(
        parse_math_expr("g[mu, nu] * T[^mu, ^nu]"),
        parse_math_expr("T[^a, ^b] * g[b, a]"),
    )

    # Full Riemann tensor symmetries: R[a,b,c,d] == R[c,d,a,b] == -R[b,a,c,d]
    assert tensor_monomials_equal(parse_math_expr("R[a, b, c, d]"), parse_math_expr("R[c, d, a, b]"))
    assert tensor_monomials_equal(parse_math_expr("R[a, b, c, d]"), parse_math_expr("-R[b, a, c, d]"))

    # Invalid same-position contraction MUST raise TensorIndexError!
    with pytest.raises(TensorIndexError):
        canonicalize_tensor_monomial(parse_math_expr("g[mu, nu] * T[mu, rho]"))


def test_noncommutative_operator_algebra() -> None:
    # Bosonic ladder operators: [a, a†] = 1 -> [N, a†] = a† and [N, a] = -a
    boson = [CommutationRelation("a", "a†", +1, ((Fraction(1), ()),))]
    assert nc_exprs_equal(parse_math_expr("comm(dag(a) * a, dag(a))"), parse_math_expr("dag(a)"), boson)
    assert nc_exprs_equal(parse_math_expr("comm(dag(a) * a, a)"), parse_math_expr("-a"), boson)
    # Non-commutativity check: a * a† != a† * a!
    assert not nc_exprs_equal(parse_math_expr("a * dag(a)"), parse_math_expr("dag(a) * a"), boson)

    # Fermionic anticommutation {c, c†} = 1, c^2 = 0 -> (c†*c)^2 = c†*c (projection operator!)
    fermion = [CommutationRelation("c", "c†", -1, ((Fraction(1), ()),))]
    assert nc_exprs_equal(
        parse_math_expr("(dag(c) * c)^2"),
        parse_math_expr("dag(c) * c"),
        fermion,
        nilpotent_ops={"c", "c†"},
    )


def test_tsirelson_nc_sos_valid_and_false_tighter_bound_rejected() -> None:
    res = run_phys_file(ROOT / "examples/tsirelson_nc_sos.phys", root_dir=ROOT)
    assert res.derivation_verdicts["AlgebraicQuantumMechanics.tsirelson_bound"].verified
    assert res.derivation_verdicts["AlgebraicQuantumMechanics.exact_win_upper"].verified

    # Adversarial check: try proving a FALSE tighter bound `2*I - B_CHSH >= 0` with the same squares -> REJECTED!
    bad = {
        "schema_version": "veriphy.cert.v1",
        "backend": "cert-arith",
        "claim_id": "false_tsirelson",
        "payload": {
            "arith_kind": "nc_sos_qext",
            "radicand_d": 2,
            "involutory_ops": ["A0", "A1", "B0", "B1"],
            "self_adjoint_ops": ["A0", "A1", "B0", "B1"],
            "commuting_pairs": [["A0", "B0"], ["A0", "B1"], ["A1", "B0"], ["A1", "B1"]],
            "target_terms": [
                {"word": [], "coeff": {"a": 2, "b": 0}},  # False! Should be 2*sqrt(2)
                {"word": ["A0", "B0"], "coeff": -1},
                {"word": ["A0", "B1"], "coeff": -1},
                {"word": ["A1", "B0"], "coeff": -1},
                {"word": ["A1", "B1"], "coeff": 1},
            ],
            "sos_squares": [
                {
                    "weight": {"a": 0, "b": 1},
                    "poly": [
                        {"word": ["A0"], "coeff": {"a": 0, "b": "1/2"}},
                        {"word": ["B0"], "coeff": "-1/2"},
                        {"word": ["B1"], "coeff": "-1/2"},
                    ],
                }
            ],
        },
    }
    assert not verify_certificate_subprocess(bad, cwd=ROOT).verified


def test_general_harmonic_phys_file_and_generic_lowering() -> None:
    res = run_phys_file(ROOT / "examples/harmonic_oscillator_general.phys", root_dir=ROOT)
    for k, v in res.derivation_verdicts.items():
        assert v.verified, f"{k} failed: {v.error}"
    ledgers = {lg.claim_name: lg for lg in res.ledgers}
    assert ledgers["Classical_Harmonic_ODE"].data_channel["interval_tension_sigma"] < 1.0
    assert ledgers["Quantum_Harmonic_1D"].data_channel["interval_tension_sigma"] < 1.0

    # Verify direct 1D Schrödinger excited states E_n = n + 1/2
    qm1d = solve_symbolic_schrodinger_1d("0.5*x^2")
    assert abs(qm1d["eigenvalues"][0] - 0.5) < 1e-3
    assert abs(qm1d["eigenvalues"][1] - 1.5) < 2e-3
    assert qm1d["ground_state_residual_norm"] < 1e-11

    ode = solve_symbolic_ode_2nd_order("-q", energy_expr="0.5*qdot^2 + 0.5*q^2", t_end=20.0)
    assert abs(ode["estimated_period"] - 2 * math.pi) < 1e-3
    assert ode["max_rel_energy_drift"] < 1e-6


def test_real_webassembly_sandbox_and_discrete_sim(tmp_path: Path) -> None:
    wasm_file = tmp_path / "causal_toy.wasm"
    wasm_file.write_bytes(build_discrete_metric_wasm_bytes())
    res = run_wasm_compute_kernel(wasm_file, "causal_shift", args_coarse=[1000], args_fine=[10000])
    assert abs(res["coarse_result"] - 1.001) < 1e-12
    assert abs(res["fine_result"] - 1.0001) < 1e-12
    assert res["resolution_convergence_diff"] < 1e-3

    sim = run_discrete_random_walk_sim(n_steps=150, n_walkers=2000, seed=7)
    assert sim["probability_conserved"] is True
    assert abs(sim["estimated_diffusion_D"] - 0.5) < 0.05


def test_generic_mexpr_distinguish() -> None:
    res = distinguish_mexpr_theories(
        theory_a="LinearModel",
        theory_b="QuadraticCorrection",
        expr_a="x * (1 + eps)",
        expr_b="x + 0.2 * x^2",
        control_var="x",
        control_range=(0.1, 2.0),
        apparatus_sigma_expr="0.02",
        nuisance_boxes_a={"eps": (-0.01, 0.01)},
        target_sigma=5.0,
    )
    assert res.found_regime and res.minimax_separation_sigma >= 5.0


def test_formal_knowledge_graph_lsp_and_repl() -> None:
    # 1. Knowledge Graph
    kg = FormalKnowledgeGraph(":memory:")
    r_bell = run_phys_file(ROOT / "examples/bell_delft2015.phys", root_dir=ROOT)
    kg.index_run_result(r_bell)
    st = kg.stats()
    assert st["nodes"] > 10 and st["edges"] > 10
    deps = kg.query_dependents("locality")
    assert any("LHV_LoopholeFree" in d for d in deps)
    mermaid = kg.export_mermaid()
    assert mermaid.startswith("flowchart LR")
    kg.close()

    # 2. LSP Server (diagnostics + dimensional error detection + symbols + hover)
    lsp = PhysLSPServer()
    init_resp = lsp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp[0]["result"]["serverInfo"]["name"] == "veriphy-lsp"

    bad_dim_src = """
    theory BadDim {
      const x : Real [dim: "m"]
      const t : Real [dim: "s"]
      calc impossible : "x + t = x" { mode: "egraph" }
    }
    """
    diags = lsp.handle_message({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {"textDocument": {"uri": "file:///bad.phys", "text": bad_dim_src}},
    })
    assert len(diags[0]["params"]["diagnostics"]) == 1
    assert "Dimensional error" in diags[0]["params"]["diagnostics"][0]["message"]

    good_text = (ROOT / "examples/harmonic_oscillator_general.phys").read_text(encoding="utf-8")
    lsp.handle_message({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {"textDocument": {"uri": "file:///good.phys", "text": good_text}},
    })
    syms = lsp.handle_message({"jsonrpc": "2.0", "id": 2, "method": "textDocument/documentSymbol", "params": {"textDocument": {"uri": "file:///good.phys"}}})
    assert len(syms[0]["result"]) >= 3

    # 3. REPL
    repl = VeriphyREPL(ROOT)
    assert "[L*T^-1]" in repl.eval_command(":setdim v m/s")
    assert "DIMENSIONAL ERROR" in repl.eval_command(":dim v + 1")
    assert "KERNEL VERIFIED" in repl.eval_command(":prove a * (b + c) = c * a + a * b")
    assert "identically zero" in repl.eval_command(":tensor g[mu, nu] * F[^mu, ^nu]")
