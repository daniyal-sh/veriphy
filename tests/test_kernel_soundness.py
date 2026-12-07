"""Adversarial soundness tests for the isolated `veriphy_kernel` trusted checker.

Every negative test here directly corresponds to a soundness failure mode identified
during blind peer review:
  1. Zero third-party imports & zero eval/exec/pickle in veriphy_kernel.
  2. Filter-based binder congruence: `ae` rewrite under `Integral` PASSES,
     exact same `ae` rewrite under `Deriv` (`nhds`) is REJECTED!
  3. Scoped obligation lifting closes over enclosing binder filters AND rejects
     illegal free-variable scope escapes.
  4. Operating-point Ω box discharge catches vacuous/contradictory obligations
     (e.g., x != 0 on [-1, 1]).
  5. Probability monad enforcement rejects raw `raw_sample`.
  6. Rational dimension unification (Hz^(-1/2) = T^(1/2)) and hard dimensional errors.
  7. Trait discipline: Field rule applied to non-commutative operator is REJECTED.
  8. Grounding linter (F3) & parametric invariance reject raw bypasses.
  9. Pluggable Lean 4 adapter bans `sorryAx` and detects statement tampering.
 10. Conservative definition check rejects recursive/cyclic definitions.
"""

from __future__ import annotations

import ast
import sys
from fractions import Fraction
from pathlib import Path

from veriphy.backends import verify_certificate_subprocess
from veriphy.search import build_lean4_fines_theorem_cert
from veriphy_kernel.ir import (
    TY_REAL,
    Dim,
    app,
    app_n,
    bvar,
    const,
    fvar,
    lam,
    ty_abstract,
    ty_fn,
    ty_qty,
)

ROOT = Path(__file__).resolve().parent.parent


def test_kernel_pure_stdlib_and_no_eval_or_pickle() -> None:
    """Audit AST of every module in `veriphy_kernel`: pure stdlib only, no eval/exec/pickle."""
    kernel_dir = ROOT / "veriphy_kernel"
    stdlib_names = set(sys.stdlib_module_names) | {"veriphy_kernel"}
    forbidden_calls = {"eval", "exec", "__import__"}
    forbidden_imports = {"pickle", "marshal", "shelve", "numpy", "scipy", "sympy"}

    py_files = sorted(kernel_dir.glob("*.py"))
    assert len(py_files) >= 5
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in stdlib_names, f"{pf.name} imports non-stdlib module: {top}"
                    assert top not in forbidden_imports, f"{pf.name} imports forbidden module: {top}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top in stdlib_names, f"{pf.name} imports non-stdlib module: {top}"
                assert top not in forbidden_imports, f"{pf.name} imports forbidden module: {top}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_calls, f"{pf.name} calls forbidden builtin {node.func.id}"


def _build_binder_congruence_cert(binder_head: str, rule_filter: str) -> dict:
    """Helper constructing a CongFilter certificate rewriting `div_self(x)` ~> `one` under `binder_head`."""
    f_ty = ty_fn(TY_REAL, TY_REAL)
    head_ty = ty_fn(f_ty, TY_REAL)
    x_var = fvar("x", TY_REAL)
    return {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": f"cong_{binder_head}_{rule_filter}",
        "payload": {
            "consts": {
                binder_head: head_ty.to_dict(),
                "div_self": f_ty.to_dict(),
                "one_fn": f_ty.to_dict(),
            },
            "rules": [
                {
                    "id": "div_self_cancel",
                    "lhs": app(const("div_self", f_ty), fvar("z", TY_REAL)).to_dict(),
                    "rhs": app(const("one_fn", f_ty), fvar("z", TY_REAL)).to_dict(),
                    "param_traits": {"z": ["Field"]},
                    "side_condition": "{z} != 0",
                    "side_condition_vars": ["z"],
                    "side_condition_pred": {"kind": "ne_zero", "var": "z"},
                    "filter_kind": rule_filter,
                    "provenance_status": "postulate",
                    "description": "z / z = 1 when z != 0",
                }
            ],
            "steps": [
                {
                    "id": "outer_cong",
                    "rule": "CongFilter",
                    "binder_head": binder_head,
                    "var_name": "x",
                    "var_ty": TY_REAL.to_dict(),
                    "domain_desc": "[-1, 1]",
                    "head_expr": const(binder_head, head_ty).to_dict(),
                    "body_steps": [
                        {
                            "id": "inner_div",
                            "rule": "ApplyCond",
                            "rule_id": "div_self_cancel",
                            "subst": {"z": x_var.to_dict()},
                            "obligation_id": "omega_x_ne_zero",
                        }
                    ],
                }
            ],
            "conclusion_step": "outer_cong",
        },
    }


def test_filter_congruence_accepts_ae_under_integral_and_lifts_quantified_omega() -> None:
    cert = _build_binder_congruence_cert("Integral", "ae")
    verdict = verify_certificate_subprocess(cert, cwd=ROOT)
    assert verdict.verified, f"Expected Integral(ae) to pass, got error: {verdict.error}"
    omegas = verdict.provenance["obligations_omega"]
    assert len(omegas) == 1
    assert "∀ᶠ x ∈ [-1, 1] (ae), x != 0" in omegas[0]["statement"]


def test_filter_congruence_rejects_ae_under_deriv() -> None:
    """CRITICAL SOUNDNESS TEST: `f = g` almost everywhere does NOT imply `f' = g'`!"""
    cert = _build_binder_congruence_cert("Deriv", "ae")
    verdict = verify_certificate_subprocess(cert, cwd=ROOT)
    assert not verdict.verified
    assert "Locality filter violation" in (verdict.error or "")


def test_operating_point_omega_box_catches_vacuous_zero() -> None:
    """If x != 0 is lifted, operating box [-1, 1] MUST fail; operating box [1, 2] MUST pass."""
    cert_bad = _build_binder_congruence_cert("Integral", "ae")
    cert_bad["payload"]["operating_box_check"] = {
        "box": {"x": {"lo": -1, "hi": 1}},
        "obligations": [{"id": "omega_x_ne_zero", "kind": "ne_zero", "var": "x"}],
    }
    v_bad = verify_certificate_subprocess(cert_bad, cwd=ROOT)
    assert not v_bad.verified
    assert "FAILS on box" in (v_bad.error or "")

    cert_good = _build_binder_congruence_cert("Integral", "ae")
    cert_good["payload"]["operating_box_check"] = {
        "box": {"x": {"lo": 1, "hi": 2}},
        "obligations": [{"id": "omega_x_ne_zero", "kind": "ne_zero", "var": "x"}],
    }
    v_good = verify_certificate_subprocess(cert_good, cwd=ROOT)
    assert v_good.verified
    assert v_good.unresolved_omega() == []


def test_scoped_obligation_rejects_scope_escape() -> None:
    """Referencing an undeclared free variable inside ApplyCond side-condition is rejected."""
    f_ty = ty_fn(TY_REAL, TY_REAL)
    cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "scope_escape_test",
        "payload": {
            "consts": {"div_self": f_ty.to_dict(), "one_fn": f_ty.to_dict()},
            "rules": [
                {
                    "id": "div_self_cancel",
                    "lhs": app(const("div_self", f_ty), fvar("z", TY_REAL)).to_dict(),
                    "rhs": app(const("one_fn", f_ty), fvar("z", TY_REAL)).to_dict(),
                    "side_condition": "{z} != 0",
                    "side_condition_vars": ["z"],
                    "side_condition_pred": {"kind": "ne_zero", "var": "z"},
                    "provenance_status": "postulate",
                }
            ],
            "steps": [
                {
                    "id": "s1",
                    "rule": "ApplyCond",
                    "rule_id": "div_self_cancel",
                    "subst": {"z": fvar("ghost_unbound_var", TY_REAL).to_dict()},
                }
            ],
            "conclusion_step": "s1",
        },
    }
    verdict = verify_certificate_subprocess(cert, cwd=ROOT)
    assert not verdict.verified
    assert "scope escape" in (verdict.error or "").lower()


def test_dist_monad_rejects_raw_sample() -> None:
    cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "monad_violation",
        "payload": {
            "steps": [
                {
                    "id": "s1",
                    "rule": "Refl",
                    "expr": const("raw_sample", TY_REAL).to_dict(),
                }
            ],
            "conclusion_step": "s1",
        },
    }
    verdict = verify_certificate_subprocess(cert, cwd=ROOT)
    assert not verdict.verified
    assert "Monad violation" in (verdict.error or "")


def test_trait_mismatch_is_hard_error_never_omega() -> None:
    """Applying a `Field` rule to a non-commutative `LinearOp` MUST be rejected as a hard trait error."""
    t_op = ty_abstract("QuantumOp", traits=("LinearOp",))
    f_ty = ty_fn(t_op, t_op)
    cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "trait_error_test",
        "payload": {
            "consts": {"id_op": f_ty.to_dict()},
            "free_vars": {"H": t_op.to_dict()},
            "rules": [
                {
                    "id": "field_cancel",
                    "lhs": app(const("id_op", f_ty), fvar("z", t_op)).to_dict(),
                    "rhs": fvar("z", t_op).to_dict(),
                    "param_traits": {"z": ["Field"]},
                    "provenance_status": "postulate",
                }
            ],
            "steps": [
                {
                    "id": "s1",
                    "rule": "ApplyRule",
                    "rule_id": "field_cancel",
                    "subst": {"z": fvar("H", t_op).to_dict()},
                }
            ],
            "conclusion_step": "s1",
        },
    }
    verdict = verify_certificate_subprocess(cert, cwd=ROOT)
    assert not verdict.verified
    assert "Trait mismatch" in (verdict.error or "")


def test_rational_dimensions_and_mismatch_rejection() -> None:
    """Verify fractional dimensions (Hz^(-1/2) = T^(1/2)) unify, while Length + Time fails."""
    dim_hz = Dim.from_dict({"T": -1})
    dim_noise_asd = dim_hz.pow(Fraction(-1, 2))
    assert dim_noise_asd == Dim.from_dict({"T": Fraction(1, 2)})

    t_len = ty_qty(Dim.from_dict({"L": 1}))
    t_time = ty_qty(Dim.from_dict({"T": 1}))
    add_ty = ty_fn(t_len, ty_fn(t_len, t_len))
    bad_expr = app_n(const("qty_add", add_ty), fvar("d", t_len), fvar("t", t_time))
    cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "dim_mismatch",
        "payload": {
            "free_vars": {"d": t_len.to_dict(), "t": t_time.to_dict()},
            "steps": [{"id": "s1", "rule": "Refl", "expr": bad_expr.to_dict()}],
            "conclusion_step": "s1",
        },
    }
    verdict = verify_certificate_subprocess(cert, cwd=ROOT)
    assert not verdict.verified
    assert "Dimensional mismatch" in (verdict.error or "")


def test_grounding_linter_rejects_raw_bypass_and_non_equivariant_ops() -> None:
    cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "bypass_grounding",
        "grounding": {
            "enforce": True,
            "require_postulate_ref": True,
            "postulate_consts": ["ProperTimeRatio"],
            "forbidden_raw_consts": ["raw_coordinate_t"],
            "invariance_mode": "parametric",
            "equivariant_ops": ["ProperTimeRatio"],
        },
        "payload": {
            "consts": {"raw_coordinate_t": TY_REAL.to_dict()},
            "steps": [
                {
                    "id": "p1",
                    "rule": "Assump",
                    "bucket": "Delta",
                    "entry_id": "eep",
                    "statement": "EEP",
                    "lhs": const("raw_coordinate_t", TY_REAL).to_dict(),
                }
            ],
            "conclusion_step": "p1",
        },
    }
    verdict = verify_certificate_subprocess(cert, cwd=ROOT)
    assert not verdict.verified
    assert "Grounding linter failure" in (verdict.error or "")


def test_conservative_definition_rejects_recursion() -> None:
    cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "cyclic_def",
        "payload": {
            "definitions": [
                {
                    "name": "bad_self",
                    "ty": TY_REAL.to_dict(),
                    "body": const("bad_self", TY_REAL).to_dict(),
                }
            ],
            "steps": [{"id": "s1", "rule": "Refl", "expr": const("bad_self", TY_REAL).to_dict()}],
            "conclusion_step": "s1",
        },
    }
    verdict = verify_certificate_subprocess(cert, cwd=ROOT)
    assert not verdict.verified
    assert "recursive definition" in (verdict.error or "").lower()


def test_lean4_adapter_accepts_valid_and_rejects_sorry_or_tamper() -> None:
    good = build_lean4_fines_theorem_cert()
    v_good = verify_certificate_subprocess(good, cwd=ROOT)
    assert v_good.verified

    sorry_cert = build_lean4_fines_theorem_cert()
    sorry_cert["payload"]["axioms_used"].append("sorryAx")
    v_sorry = verify_certificate_subprocess(sorry_cert, cwd=ROOT)
    assert not v_sorry.verified
    assert "sorryAx" in (v_sorry.error or "")

    tampered = build_lean4_fines_theorem_cert()
    tampered["payload"]["statement_text"] += " -- tampered"
    v_tamper = verify_certificate_subprocess(tampered, cwd=ROOT)
    assert not v_tamper.verified
    assert "SHA-256 mismatch" in (v_tamper.error or "")
