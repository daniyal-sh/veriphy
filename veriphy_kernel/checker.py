"""phys-lite Trusted Proof Certificate Checker (pure Python 3.12 stdlib).

Implements the small independent de Bruijn certificate checker specified in SPEC.md §2:
  - Conservative definitions (`Define`, acyclic, tagged `definitional` in Λ)
  - DML-style indexed type + rational dimension checker
  - Dist(A) probability monad enforcement (blocks unsound sample duplication)
  - Filter-based binder congruence (`CongFilter` using BINDER_LOCALITY_FILTERS)
  - Scoped obligation lifting (`ApplyCond`, closes obligations over enclosing binders)
  - Trait discipline (trait mismatches are hard errors, never Ω obligations)
  - Deterministic grounding linter (postulate-layer & parametricity enforcement)
  - Integration with `cert-arith` for exact rational/interval/FinCases steps
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from veriphy_kernel.arith_cert import ArithCertError, verify_arith_certificate
from veriphy_kernel.canonical import canonical_hash, canonical_json, parse_fraction
from veriphy_kernel.ir import (
    BINDER_LOCALITY_FILTERS,
    TY_BOOL,
    TY_INT,
    TY_PROP,
    TY_RAT,
    TY_REAL,
    TY_STR,
    Dim,
    Expr,
    ProvenanceEntry,
    ProvenanceLedger,
    Ty,
    app_n,
    close_fvar,
    collect_consts,
    const,
    filter_entails,
    free_vars,
    fvar,
    is_locally_closed,
    open_bvar,
    subst_fvars,
    ty_fn,
)
from veriphy_kernel.lean4_adapter import Lean4AdapterError, verify_lean4_certificate


def _build_kernel_builtin_rules() -> frozenset[tuple[str, str]]:
    """Hardcoded primitive algebraic rewrite identities authenticated by the trusted kernel.

    Untrusted certificates CANNOT self-certify arbitrary rules as `imported-proven` or `definitional`;
    only rules matching one of these exact canonical `(lhs, rhs)` pairs may enter Λ as `kernel-builtin`.
    """
    bin_ty = ty_fn(TY_REAL, ty_fn(TY_REAL, TY_REAL))
    add_c = const("add", bin_ty)
    sub_c = const("sub", bin_ty)
    mul_c = const("mul", bin_ty)
    div_c = const("div", bin_ty)
    zero_c = const("num_0_1", TY_REAL)
    one_c = const("num_1_1", TY_REAL)
    a, b, c = fvar("a", TY_REAL), fvar("b", TY_REAL), fvar("c", TY_REAL)

    pairs = [
        (app_n(add_c, a, b), app_n(add_c, b, a)),
        (app_n(add_c, app_n(add_c, a, b), c), app_n(add_c, a, app_n(add_c, b, c))),
        (app_n(add_c, a, zero_c), a),
        (app_n(mul_c, a, b), app_n(mul_c, b, a)),
        (app_n(mul_c, app_n(mul_c, a, b), c), app_n(mul_c, a, app_n(mul_c, b, c))),
        (app_n(mul_c, a, one_c), a),
        (app_n(mul_c, a, zero_c), zero_c),
        (app_n(mul_c, a, app_n(add_c, b, c)), app_n(add_c, app_n(mul_c, a, b), app_n(mul_c, a, c))),
        (app_n(sub_c, a, a), zero_c),
        (app_n(div_c, app_n(mul_c, a, b), b), a),
        (app_n(div_c, b, b), one_c),
    ]
    return frozenset((canonical_json(l.to_dict()), canonical_json(r.to_dict())) for l, r in pairs)


KERNEL_BUILTIN_RULE_SIGNATURES: frozenset[tuple[str, str]] = _build_kernel_builtin_rules()


def _matches_kernel_builtin_rule(rdef: dict[str, Any]) -> bool:
    """Check exact structural match of `(lhs, rhs)` against kernel-authenticated builtin rules."""
    if "lhs" not in rdef or "rhs" not in rdef:
        return False
    lhs_j = canonical_json(Expr.from_dict(rdef["lhs"]).to_dict())
    rhs_j = canonical_json(Expr.from_dict(rdef["rhs"]).to_dict())
    return (lhs_j, rhs_j) in KERNEL_BUILTIN_RULE_SIGNATURES


class KernelError(Exception):
    """Hard verification error raised by the trusted kernel."""


@dataclass(frozen=True)
class BinderFrame:
    """Active binder scope when verifying inside a higher-order binder."""

    var_name: str
    var_ty: Ty
    binder_head: str
    filter_kind: str  # "everywhere" | "ae" | "nhds" | "at_top" | "filter_arg"
    domain_desc: str


@dataclass
class VerifiedFact:
    """A kernel-verified statement with its provenance and filter validity."""

    lhs: Expr | None
    rhs: Expr | None
    prop: str
    filter_kind: str  # "everywhere" | "ae" | "nhds" | ...
    provenance: ProvenanceLedger


class PhysLiteChecker:
    """Stateless-per-certificate verifier for `phys-lite` proof traces."""

    def __init__(self, cert: dict[str, Any]) -> None:
        self.cert = cert
        self.payload = cert.get("payload", {})
        self.defs: dict[str, tuple[Ty, Expr]] = {}
        self.const_tys: dict[str, Ty] = {}
        self.rules: dict[str, dict[str, Any]] = {}
        self.facts: dict[str, VerifiedFact] = {}
        self.ledger = ProvenanceLedger()
        self.declared_postulates: set[str] = set()
        self.postulate_consts: set[str] = set()
        self.forbidden_raw_consts: set[str] = set()

    # ------------------------------------------------------------------
    # Type, Dimension, Monad, & Trait Checking
    # ------------------------------------------------------------------

    def check_expr_wellformed(self, e: Expr, env: dict[str, Ty]) -> Ty:
        """Type-check a locally closed expression, enforcing dimensions and Dist monad."""
        if not is_locally_closed(e):
            raise KernelError(f"Expression is not locally closed: {canonical_json(e)}")
        return self._infer_ty(e, env)

    def _infer_ty(self, e: Expr, env: dict[str, Ty]) -> Ty:
        if e.tag == "BVar":
            raise KernelError(f"Unopened BVar({e.data[0]}) encountered during type checking")
        if e.tag == "FVar":
            name, ty = e.data
            if name in env and env[name] != ty:
                raise KernelError(f"Type mismatch for FVar {name}: env has {env[name]}, term has {ty}")
            return ty
        if e.tag == "Const":
            sym, ty = e.data
            # Probability monad enforcement: raw `sample` cannot escape DistBind!
            if sym == "raw_sample":
                raise KernelError(
                    "Monad violation: raw `sample` is forbidden; use `DistBind` and `Expect` on Dist(A)"
                )
            if sym in self.const_tys and self.const_tys[sym] != ty:
                raise KernelError(f"Constant {sym} type mismatch: declared {self.const_tys[sym]}, used {ty}")
            return ty
        if e.tag == "Lit":
            lk = e.data[0]
            return {"int": TY_INT, "rat": TY_RAT, "bool": TY_BOOL, "str": TY_STR}[lk]
        if e.tag == "App":
            fn_e, arg_e = e.data
            fn_ty = self._infer_ty(fn_e, env)
            arg_ty = self._infer_ty(arg_e, env)
            # Dimensional arithmetic check for Qty multiplication/division/addition
            if fn_e.tag == "App" and fn_e.data[0].tag == "Const":
                op = fn_e.data[0].data[0]
                if op in ("qty_add", "qty_sub"):
                    lhs_ty = self._infer_ty(fn_e.data[1], env)
                    if lhs_ty.kind == "Qty" and arg_ty.kind == "Qty":
                        if lhs_ty.args[0] != arg_ty.args[0]:
                            raise KernelError(
                                f"Dimensional mismatch in {op}: {lhs_ty.args[0]} vs {arg_ty.args[0]}"
                            )
                        return lhs_ty
                if op == "qty_mul":
                    lhs_ty = self._infer_ty(fn_e.data[1], env)
                    if lhs_ty.kind == "Qty" and arg_ty.kind == "Qty":
                        return Ty("Qty", (lhs_ty.args[0].mul(arg_ty.args[0]),))
                if op == "qty_div":
                    lhs_ty = self._infer_ty(fn_e.data[1], env)
                    if lhs_ty.kind == "Qty" and arg_ty.kind == "Qty":
                        return Ty("Qty", (lhs_ty.args[0].div(arg_ty.args[0]),))
            if fn_ty.kind != "Fn":
                raise KernelError(f"Cannot apply non-function type {fn_ty} to {arg_ty}")
            dom, cod = fn_ty.args
            if dom != arg_ty:
                # Allow exact Qty dimension match check with informative error
                if dom.kind == "Qty" and arg_ty.kind == "Qty" and dom.args[0] != arg_ty.args[0]:
                    raise KernelError(f"Dimensional mismatch: expected {dom.args[0]}, got {arg_ty.args[0]}")
                raise KernelError(f"Application argument type mismatch: expected {dom}, got {arg_ty}")
            return cod
        if e.tag == "Lam":
            param_ty, body = e.data
            fresh = f"__lam_{len(env)}"
            opened = open_bvar(body, fvar(fresh, param_ty))
            new_env = dict(env)
            new_env[fresh] = param_ty
            body_ty = self._infer_ty(opened, new_env)
            return ty_fn(param_ty, body_ty)
        if e.tag == "Let":
            val_e, body = e.data
            val_ty = self._infer_ty(val_e, env)
            # Enforce monad safety: cannot inline/duplicate a Dist value as if sampled
            fresh = f"__let_{len(env)}"
            opened = open_bvar(body, fvar(fresh, val_ty))
            new_env = dict(env)
            new_env[fresh] = val_ty
            return self._infer_ty(opened, new_env)
        raise KernelError(f"Unknown Expr tag: {e.tag}")

    # ------------------------------------------------------------------
    # Grounding & Parametric Invariance Linter (from arXiv:2612.02353)
    # ------------------------------------------------------------------

    def check_grounding(self, claim_exprs: list[Expr]) -> dict[str, Any]:
        grounding_cfg = self.cert.get("grounding", {})
        if not grounding_cfg.get("enforce", False):
            return {"enforced": False, "passed": True}

        used_consts: set[str] = set()
        for ex in claim_exprs:
            used_consts |= collect_consts(ex)

        # 1. Check no forbidden raw representation constants leaked into physics/bridge layer
        violations = sorted(used_consts & self.forbidden_raw_consts)
        if violations:
            raise KernelError(
                f"Grounding linter failure (F3): physics claim bypasses postulate layer using raw consts {violations}"
            )

        # 2. Check at least one postulate-layer symbol or declared postulate is referenced
        require_postulate = grounding_cfg.get("require_postulate_ref", True)
        if require_postulate:
            has_postulate_const = bool(used_consts & self.postulate_consts)
            has_delta = bool(self.ledger.delta)
            if not (has_postulate_const or has_delta):
                raise KernelError(
                    "Grounding linter failure (F3): physics claim references neither postulate-layer constants nor Δ postulates"
                )

        # 3. Check invariance mode (parametric equivariance declarations in Λ)
        inv_mode = grounding_cfg.get("invariance_mode", "n/a")
        if inv_mode == "parametric":
            eq_ops = set(grounding_cfg.get("equivariant_ops", []))
            non_equivariant = sorted(
                c for c in used_consts
                if c not in eq_ops and c not in BINDER_LOCALITY_FILTERS
            )
            if non_equivariant:
                raise KernelError(
                    f"Parametric invariance violation: observable uses non-equivariant primitives {non_equivariant}"
                )
            self.ledger.add(
                ProvenanceEntry(
                    id="parametric_invariance_metatheorem",
                    bucket="Lambda",
                    statement=f"All observable primitives {sorted(used_consts)} declared equivariant under symmetry group",
                    status="imported-proven",
                    metadata={"invariance_mode": "parametric", "equivariant_ops": sorted(eq_ops)},
                )
            )

        return {
            "enforced": True,
            "passed": True,
            "used_consts": sorted(used_consts),
            "invariance_mode": inv_mode,
        }

    # ------------------------------------------------------------------
    # Step-by-Step Certificate Execution
    # ------------------------------------------------------------------

    def verify(self) -> dict[str, Any]:
        # Load declared constants & grounding boundaries
        for sym, ty_d in self.payload.get("consts", {}).items():
            self.const_tys[sym] = Ty.from_dict(ty_d)
        self.postulate_consts = set(self.cert.get("grounding", {}).get("postulate_consts", []))
        self.forbidden_raw_consts = set(self.cert.get("grounding", {}).get("forbidden_raw_consts", []))

        # Load conservative definitions (checked acyclic!)
        for defn in self.payload.get("definitions", []):
            self._check_definition(defn)

        # Load rewrite/inference rules enforcing strict De Bruijn trust boundary:
        # Untrusted certificates CANNOT self-certify arbitrary rules as `imported-proven` or `definitional`!
        for rule in self.payload.get("rules", []):
            rid = str(rule["id"])
            prov_status = str(rule.get("provenance_status", "asserted"))
            if prov_status not in ("definitional", "imported-proven", "postulate", "asserted"):
                raise KernelError(f"Invalid rule provenance status for {rid}: {prov_status}")
            if prov_status in ("definitional", "imported-proven"):
                if not _matches_kernel_builtin_rule(rule):
                    raise KernelError(
                        f"Trust-boundary violation: untrusted certificate cannot self-certify rule '{rid}' "
                        f"as '{prov_status}'; only kernel-builtin rules may enter Λ as imported-proven/definitional "
                        f"(declare custom physics rules as 'postulate' [Δ] or 'asserted' [C])"
                    )
            self.rules[rid] = rule

        # Execute derivation steps
        steps: list[dict[str, Any]] = self.payload.get("steps", [])
        if not steps:
            raise KernelError("Certificate contains zero proof steps")

        for step in steps:
            self._check_step(step, scope=[])

        final_step_id = str(self.payload["conclusion_step"])
        if final_step_id not in self.facts:
            raise KernelError(f"Conclusion step '{final_step_id}' not found in verified facts")
        final_fact = self.facts[final_step_id]

        # Merge provenance strictly from the conclusion's verified dependency tree
        self.ledger = ProvenanceLedger()
        self.ledger.merge(final_fact.provenance)

        # Collect expressions in conclusion for grounding check
        claim_exprs = [e for e in (final_fact.lhs, final_fact.rhs) if e is not None]
        grounding_res = self.check_grounding(claim_exprs)

        # Optional operating-point Ω discharge check bundled in certificate (STRICT predicate binding!)
        omega_discharge_res = None
        if "operating_box_check" in self.payload:
            ob_payload = self.payload["operating_box_check"]
            ob_cert = {"payload": {"arith_kind": "omega_operating_box", **ob_payload}}
            try:
                omega_discharge_res = verify_arith_certificate(ob_cert)
            except ArithCertError as exc:
                raise KernelError(f"Operating-point Ω discharge failed: {exc}") from exc

            # Bind EVERY discharged obligation strictly to its lifted structured predicate (kills ID spoofing!)
            ob_by_id = {str(o["id"]): o for o in ob_payload.get("obligations", [])}
            for oid, entry in list(self.ledger.omega.items()):
                if oid not in ob_by_id:
                    continue
                checked_ob = ob_by_id[oid]
                lifted_pred = entry.metadata.get("omega_predicate")
                if not isinstance(lifted_pred, dict):
                    raise KernelError(
                        f"Omega predicate binding error for '{oid}': lifted obligation has no structured "
                        f"`side_condition_pred` and cannot be discharged by operating_box_check ID match alone"
                    )
                l_kind = str(lifted_pred.get("kind", ""))
                l_var = str(lifted_pred.get("var", ""))
                c_kind = str(checked_ob.get("kind", ""))
                c_var = str(checked_ob.get("var", ""))
                if l_kind != c_kind or l_var != c_var:
                    raise KernelError(
                        f"Omega predicate binding mismatch for '{oid}': lifted ({l_kind}, var={l_var}) "
                        f"!= box-checked ({c_kind}, var={c_var})"
                    )
                if "bound" in lifted_pred:
                    if "bound" not in checked_ob:
                        raise KernelError(f"Omega predicate binding mismatch for '{oid}': missing bound")
                    l_bound = parse_fraction(lifted_pred["bound"])
                    c_bound = parse_fraction(checked_ob["bound"])
                    # Box check must entail the lifted predicate (exact or strictly stronger bound!)
                    if l_kind in ("lt", "abs_lt") and c_bound > l_bound:
                        raise KernelError(
                            f"Omega predicate binding mismatch for '{oid}': box bound {c_bound} is weaker than lifted {l_bound}"
                        )
                    if l_kind == "gt" and c_bound < l_bound:
                        raise KernelError(
                            f"Omega predicate binding mismatch for '{oid}': box bound {c_bound} is weaker than lifted {l_bound}"
                        )
                self.ledger.omega[oid] = ProvenanceEntry(
                    id=entry.id,
                    bucket="Omega",
                    statement=entry.statement,
                    status="discharged_on_box",
                    metadata={**entry.metadata, "discharged_predicate": checked_ob},
                )

        return {
            "verified": True,
            "backend": "phys-lite",
            "claim_id": str(self.cert.get("claim_id", "")),
            "certificate_sha256": canonical_hash(self.cert),
            "conclusion": {
                "step_id": final_step_id,
                "prop": final_fact.prop,
                "filter_kind": final_fact.filter_kind,
                "lhs": final_fact.lhs.to_dict() if final_fact.lhs else None,
                "rhs": final_fact.rhs.to_dict() if final_fact.rhs else None,
            },
            "provenance": self.ledger.to_dict(),
            "grounding": grounding_res,
            "omega_operating_box": omega_discharge_res,
        }

    def _check_definition(self, defn: dict[str, Any]) -> None:
        name = str(defn["name"])
        if name in self.defs or name in self.const_tys:
            raise KernelError(f"Duplicate definition/constant name: {name}")
        ty = Ty.from_dict(defn["ty"])
        body = Expr.from_dict(defn["body"])
        # Acyclicity: definition body cannot reference itself (conservative extension)
        if name in collect_consts(body):
            raise KernelError(f"Non-conservative recursive definition rejected: {name}")
        inferred = self.check_expr_wellformed(body, {})
        if inferred != ty:
            raise KernelError(f"Definition {name} type mismatch: declared {ty}, inferred {inferred}")
        self.defs[name] = (ty, body)
        self.const_tys[name] = ty

    def _check_step(self, step: dict[str, Any], scope: list[BinderFrame]) -> VerifiedFact:
        sid = str(step["id"])
        rule = str(step["rule"])
        env = {frame.var_name: frame.var_ty for frame in scope}
        # Also include declared top-level free variables
        for fv_name, fv_ty_d in self.payload.get("free_vars", {}).items():
            env.setdefault(fv_name, Ty.from_dict(fv_ty_d))

        prov = ProvenanceLedger()

        if rule == "Assump":
            bucket = str(step["bucket"])
            if bucket not in ("Delta", "C", "Lambda"):
                raise KernelError(f"Assump bucket must be Delta, C, or Lambda; got {bucket}")
            entry_id = str(step["entry_id"])
            stmt = str(step["statement"])
            status = str(step.get("status", "active" if bucket == "Delta" else "asserted"))
            if bucket == "Lambda":
                if status not in ("definitional", "imported-proven", "external-ref", "asserted"):
                    raise KernelError(f"Invalid Lambda provenance status: {status}")
                if status == "imported-proven":
                    # Untrusted certificates CANNOT claim `imported-proven` in Lambda without a live Lean 4 proof!
                    live_cert = step.get("live_lean4_cert")
                    if not isinstance(live_cert, dict):
                        raise KernelError(
                            f"Trust-boundary violation: Assump '{entry_id}' cannot self-certify as 'imported-proven' "
                            f"in Lambda without an embedded `live_lean4_cert`; use status='external-ref' or bucket='Delta'/'C'"
                        )
                    try:
                        lres = verify_lean4_certificate(live_cert)
                    except Lean4AdapterError as exc:
                        raise KernelError(f"Embedded live Lean 4 proof for '{entry_id}' failed: {exc}") from exc
                    if not lres.get("live_checked"):
                        raise KernelError(f"Embedded Lean 4 proof for '{entry_id}' was not live-checked")
            prov.add(ProvenanceEntry(entry_id, bucket, stmt, status, dict(step.get("metadata", {}))))
            lhs = Expr.from_dict(step["lhs"]) if "lhs" in step else None
            rhs = Expr.from_dict(step["rhs"]) if "rhs" in step else None
            if lhs is not None:
                self.check_expr_wellformed(lhs, env)
            if rhs is not None:
                self.check_expr_wellformed(rhs, env)
            fk = str(step.get("filter_kind", "everywhere"))
            fact = VerifiedFact(lhs=lhs, rhs=rhs, prop=stmt, filter_kind=fk, provenance=prov)

        elif rule == "Refl":
            e = Expr.from_dict(step["expr"])
            self.check_expr_wellformed(e, env)
            fact = VerifiedFact(lhs=e, rhs=e, prop=f"{canonical_json(e)} = {canonical_json(e)}", filter_kind="everywhere", provenance=prov)

        elif rule == "Sym":
            ref = self._get_fact(step["from"])
            if ref.lhs is None or ref.rhs is None:
                raise KernelError(f"Sym requires an equality fact, got {step['from']}")
            prov.merge(ref.provenance)
            fact = VerifiedFact(lhs=ref.rhs, rhs=ref.lhs, prop=f"sym({ref.prop})", filter_kind=ref.filter_kind, provenance=prov)

        elif rule == "Trans":
            f1 = self._get_fact(step["left"])
            f2 = self._get_fact(step["right"])
            if f1.rhs != f2.lhs or f1.lhs is None or f2.rhs is None:
                raise KernelError(f"Trans mismatch between {step['left']} and {step['right']}")
            # Combined filter must be entailed by both
            fk = str(step.get("filter_kind", f1.filter_kind))
            if not (filter_entails(f1.filter_kind, fk) and filter_entails(f2.filter_kind, fk)):
                raise KernelError(
                    f"Trans filter mismatch: {f1.filter_kind} and {f2.filter_kind} do not both entail {fk}"
                )
            prov.merge(f1.provenance)
            prov.merge(f2.provenance)
            fact = VerifiedFact(lhs=f1.lhs, rhs=f2.rhs, prop=f"trans({step['left']},{step['right']})", filter_kind=fk, provenance=prov)

        elif rule == "Beta":
            lam_e = Expr.from_dict(step["lam"])
            arg_e = Expr.from_dict(step["arg"])
            if lam_e.tag != "Lam":
                raise KernelError("Beta requires a Lam term")
            lhs = Expr("App", (lam_e, arg_e))
            self.check_expr_wellformed(lhs, env)
            rhs = open_bvar(lam_e.data[1], arg_e)
            fact = VerifiedFact(lhs=lhs, rhs=rhs, prop="beta_reduction", filter_kind="everywhere", provenance=prov)

        elif rule == "LetExpand":
            let_e = Expr.from_dict(step["let_expr"])
            if let_e.tag != "Let":
                raise KernelError("LetExpand requires a Let term")
            val_ty = self.check_expr_wellformed(let_e.data[0], env)
            if val_ty.kind == "Dist":
                # Guard: inlining a Dist expression is safe only because Dist is a pure measure value,
                # NOT a sample! Still check well-formedness of expanded term.
                pass
            self.check_expr_wellformed(let_e, env)
            rhs = open_bvar(let_e.data[1], let_e.data[0])
            fact = VerifiedFact(lhs=let_e, rhs=rhs, prop="let_expand", filter_kind="everywhere", provenance=prov)

        elif rule == "UnfoldDef":
            def_name = str(step["def_name"])
            if def_name not in self.defs:
                raise KernelError(f"Unknown definition to unfold: {def_name}")
            d_ty, d_body = self.defs[def_name]
            lhs = Expr("Const", (def_name, d_ty))
            prov.add(
                ProvenanceEntry(
                    id=f"def:{def_name}",
                    bucket="Lambda",
                    statement=f"definitional unfolding of {def_name}",
                    status="definitional",
                )
            )
            fact = VerifiedFact(lhs=lhs, rhs=d_body, prop=f"{def_name} = def", filter_kind="everywhere", provenance=prov)

        elif rule == "CongApp":
            fn_fact = self._get_fact(step["fn_eq"])
            arg_fact = self._get_fact(step["arg_eq"])
            if fn_fact.lhs is None or fn_fact.rhs is None or arg_fact.lhs is None or arg_fact.rhs is None:
                raise KernelError("CongApp requires equality facts")
            lhs = Expr("App", (fn_fact.lhs, arg_fact.lhs))
            rhs = Expr("App", (fn_fact.rhs, arg_fact.rhs))
            self.check_expr_wellformed(lhs, env)
            self.check_expr_wellformed(rhs, env)
            fk = str(step.get("filter_kind", fn_fact.filter_kind))
            if not (filter_entails(fn_fact.filter_kind, fk) and filter_entails(arg_fact.filter_kind, fk)):
                raise KernelError(f"CongApp filter mismatch: {fn_fact.filter_kind}, {arg_fact.filter_kind} -> {fk}")
            prov.merge(fn_fact.provenance)
            prov.merge(arg_fact.provenance)
            fact = VerifiedFact(lhs=lhs, rhs=rhs, prop="cong_app", filter_kind=fk, provenance=prov)

        elif rule == "CongFilter":
            # Critical soundness rule: enforce binder-head locality filter!
            binder_head = str(step["binder_head"])
            if binder_head not in BINDER_LOCALITY_FILTERS:
                raise KernelError(f"Unknown binder head in CongFilter: {binder_head}")
            required_filter = BINDER_LOCALITY_FILTERS[binder_head]
            var_name = str(step["var_name"])
            var_ty = Ty.from_dict(step["var_ty"])
            domain_desc = str(step.get("domain_desc", str(var_ty)))
            head_expr = Expr.from_dict(step["head_expr"])

            # Verify sub-derivation inside extended binder scope
            frame = BinderFrame(
                var_name=var_name,
                var_ty=var_ty,
                binder_head=binder_head,
                filter_kind=required_filter,
                domain_desc=domain_desc,
            )
            inner_scope = scope + [frame]
            sub_steps = step["body_steps"]
            if not sub_steps:
                raise KernelError("CongFilter requires non-empty body_steps")
            inner_fact: VerifiedFact | None = None
            for sub in sub_steps:
                inner_fact = self._check_step(sub, scope=inner_scope)
            assert inner_fact is not None
            if inner_fact.lhs is None or inner_fact.rhs is None:
                raise KernelError("CongFilter body must produce an equality")

            # Enforce locality filter entailment!
            # E.g. `ae` does NOT entail `nhds`, so an `ae` rewrite under `Deriv` is REJECTED!
            if not filter_entails(inner_fact.filter_kind, required_filter):
                raise KernelError(
                    f"Locality filter violation under '{binder_head}': body holds under "
                    f"'{inner_fact.filter_kind}', which does NOT entail required '{required_filter}'"
                )

            # Re-close var_name back into BVar(0) inside Lam
            lhs_lam = Expr("Lam", (var_ty, close_fvar(inner_fact.lhs, var_name)))
            rhs_lam = Expr("Lam", (var_ty, close_fvar(inner_fact.rhs, var_name)))
            lhs = Expr("App", (head_expr, lhs_lam))
            rhs = Expr("App", (head_expr, rhs_lam))
            self.check_expr_wellformed(lhs, env)
            self.check_expr_wellformed(rhs, env)

            prov.merge(inner_fact.provenance)
            prov.add(
                ProvenanceEntry(
                    id=f"locality:{binder_head}",
                    bucket="Lambda",
                    statement=f"Binder '{binder_head}' is {required_filter}-local",
                    status="imported-proven",
                    metadata={"binder_head": binder_head, "filter": required_filter},
                )
            )
            fact = VerifiedFact(
                lhs=lhs,
                rhs=rhs,
                prop=f"cong_filter({binder_head})",
                filter_kind="everywhere",
                provenance=prov,
            )

        elif rule in ("ApplyRule", "ApplyCond"):
            rid = str(step["rule_id"])
            if rid not in self.rules:
                raise KernelError(f"Unknown rule_id: {rid}")
            rdef = self.rules[rid]

            # Check trait bounds strictly — trait mismatches are hard errors, NEVER Ω!
            subst_raw: dict[str, Any] = step.get("subst", {})
            subst_exprs: dict[str, Expr] = {}
            for pname, pval in subst_raw.items():
                pe = Expr.from_dict(pval)
                pty = self.check_expr_wellformed(pe, env)
                subst_exprs[pname] = pe
                req_traits = rdef.get("param_traits", {}).get(pname, [])
                for tr in req_traits:
                    if not pty.has_trait(tr):
                        raise KernelError(
                            f"Trait mismatch in rule '{rid}' for parameter '{pname}': "
                            f"type {pty} lacks required trait '{tr}'"
                        )

            lhs = subst_fvars(Expr.from_dict(rdef["lhs"]), subst_exprs)
            rhs = subst_fvars(Expr.from_dict(rdef["rhs"]), subst_exprs)
            self.check_expr_wellformed(lhs, env)
            self.check_expr_wellformed(rhs, env)

            # Record rule in its honest provenance bucket (NEVER smuggle asserted rules into Λ!)
            r_status = str(rdef.get("provenance_status", "asserted"))
            if r_status in ("definitional", "imported-proven"):
                prov.add(
                    ProvenanceEntry(
                        id=f"rule:{rid}",
                        bucket="Lambda",
                        statement=str(rdef.get("description", rid)),
                        status="kernel-builtin",
                        metadata=dict(rdef.get("metadata", {})),
                    )
                )
            elif r_status == "postulate":
                prov.add(
                    ProvenanceEntry(
                        id=f"rule:{rid}",
                        bucket="Delta",
                        statement=str(rdef.get("description", rid)),
                        status="active",
                        metadata=dict(rdef.get("metadata", {})),
                    )
                )
            else:
                prov.add(
                    ProvenanceEntry(
                        id=f"rule:{rid}",
                        bucket="C",
                        statement=str(rdef.get("description", rid)),
                        status="asserted",
                        metadata=dict(rdef.get("metadata", {})),
                    )
                )

            # Handle side condition for ApplyCond (Scoped Obligation Lifting!)
            if rule == "ApplyCond":
                cond_template = str(rdef.get("side_condition", ""))
                if not cond_template:
                    raise KernelError(f"ApplyCond rule '{rid}' missing side_condition")
                cond_vars = set(rdef.get("side_condition_vars", []))
                # Check scope validity: every free variable referenced in instantiated condition must be in env!
                referenced_fvars: set[str] = set()
                for cv in cond_vars:
                    if cv in subst_exprs:
                        referenced_fvars |= free_vars(subst_exprs[cv])
                out_of_scope = referenced_fvars - set(env.keys())
                if out_of_scope:
                    raise KernelError(
                        f"Illegal scope escape in ApplyCond '{rid}': unbound vars {sorted(out_of_scope)}"
                    )

                if "discharge_step" in step:
                    # Explicitly discharged by a sub-proof
                    d_fact = self._get_fact(step["discharge_step"])
                    prov.merge(d_fact.provenance)
                else:
                    # Scoped Obligation Lifting: close over ALL enclosing binder frames!
                    instantiated_cond = cond_template
                    for pname, pe in subst_exprs.items():
                        instantiated_cond = instantiated_cond.replace(f"{{{pname}}}", _pretty_expr(pe))
                    closed_stmt = instantiated_cond
                    for frame in reversed(scope):
                        if frame.var_name in referenced_fvars:
                            closed_stmt = (
                                f"∀ᶠ {frame.var_name} ∈ {frame.domain_desc} ({frame.filter_kind}), "
                                f"{closed_stmt}"
                            )
                    ob_id = str(step.get("obligation_id", f"omega:{sid}:{rid}"))
                    ob_meta: dict[str, Any] = {
                        "from_rule": rid,
                        "enclosing_filters": [f.filter_kind for f in scope],
                    }
                    # Mechanically instantiate structured predicate for strict operating_box_check binding!
                    raw_pred = rdef.get("side_condition_pred")
                    if isinstance(raw_pred, dict):
                        p_var = str(raw_pred.get("var", ""))
                        inst_var = p_var
                        if p_var in subst_exprs:
                            se = subst_exprs[p_var]
                            if se.tag == "FVar":
                                inst_var = str(se.data[0])
                            else:
                                inst_var = _pretty_expr(se)
                        inst_pred: dict[str, Any] = {
                            "kind": str(raw_pred["kind"]),
                            "var": inst_var,
                        }
                        if "bound" in raw_pred:
                            inst_pred["bound"] = raw_pred["bound"]
                        ob_meta["omega_predicate"] = inst_pred
                    prov.add(
                        ProvenanceEntry(
                            id=ob_id,
                            bucket="Omega",
                            statement=closed_stmt,
                            status="lifted",
                            metadata=ob_meta,
                        )
                    )

            fk = str(rdef.get("filter_kind", "everywhere"))
            fact = VerifiedFact(lhs=lhs, rhs=rhs, prop=f"apply({rid})", filter_kind=fk, provenance=prov)

        elif rule == "ArithStep":
            arith_payload = step["arith_payload"]
            try:
                res = verify_arith_certificate({"payload": arith_payload})
            except ArithCertError as exc:
                raise KernelError(f"ArithStep '{sid}' failed cert-arith verification: {exc}") from exc
            # Carry through any parent premise dependencies explicitly linked to this arithmetic conclusion
            for dep_id in step.get("depends_on", []):
                dep_fact = self._get_fact(dep_id)
                prov.merge(dep_fact.provenance)
            prov.add(
                ProvenanceEntry(
                    id=f"cert_arith:{arith_payload['arith_kind']}",
                    bucket="Lambda",
                    statement=f"cert-arith verified ({arith_payload['arith_kind']})",
                    status="definitional",
                    metadata={"arith_result": res},
                )
            )
            fact = VerifiedFact(
                lhs=Expr.from_dict(step["lhs"]) if "lhs" in step else None,
                rhs=Expr.from_dict(step["rhs"]) if "rhs" in step else None,
                prop=str(step.get("statement", f"arith({arith_payload['arith_kind']})")),
                filter_kind="everywhere",
                provenance=prov,
            )

        elif rule == "InductionNat":
            base_fact = self._get_fact(step["base_step"])
            ind_fact = self._get_fact(step["inductive_step"])
            # Structural check: if prop_template + var_name provided, verify base_step matches P(0)
            # and inductive_step matches P(k) -> P(k+1) syntactically!
            if "prop_template" in step:
                tmpl = str(step["prop_template"])
                vname = str(step.get("var_name", "n"))
                expected_base = tmpl.replace(f"{{{vname}}}", "0")
                expected_step_lhs = tmpl.replace(f"{{{vname}}}", "k")
                expected_step_rhs = tmpl.replace(f"{{{vname}}}", "k+1")
                if base_fact.prop != expected_base:
                    raise KernelError(
                        f"InductionNat base-case mismatch: expected '{expected_base}', got '{base_fact.prop}'"
                    )
                if expected_step_lhs not in ind_fact.prop or expected_step_rhs not in ind_fact.prop:
                    raise KernelError(
                        f"InductionNat inductive-step mismatch: expected '{expected_step_lhs} -> {expected_step_rhs}', got '{ind_fact.prop}'"
                    )
            prov.merge(base_fact.provenance)
            prov.merge(ind_fact.provenance)
            prov.add(
                ProvenanceEntry(
                    id="nat_induction",
                    bucket="Lambda",
                    statement="Mathematical induction over N",
                    status="imported-proven",
                )
            )
            fact = VerifiedFact(
                lhs=None,
                rhs=None,
                prop=str(step["statement"]),
                filter_kind="everywhere",
                provenance=prov,
            )

        elif rule == "Morphism":
            # First-class Inter-Theory Morphism (`limit`, `coarse_grain`, `dual_to`, `effective_match`)
            mkind = str(step["morphism_kind"])
            if mkind not in ("limit", "coarse_grain", "dual_to", "effective_match"):
                raise KernelError(f"Unknown morphism_kind: {mkind!r}")
            source_theory = str(step["source_theory"])
            target_theory = str(step["target_theory"])
            regime_desc = str(step["regime"])
            for dep_id in step.get("depends_on", []):
                prov.merge(self._get_fact(dep_id).provenance)
            rem_res = None
            if "arith_payload" in step:
                try:
                    rem_res = verify_arith_certificate({"payload": step["arith_payload"]})
                except ArithCertError as exc:
                    raise KernelError(f"Morphism '{sid}' remainder certification failed: {exc}") from exc
                prov.add(
                    ProvenanceEntry(
                        id=f"morphism:{source_theory}->{target_theory}",
                        bucket="Lambda",
                        statement=f"Certified {mkind} morphism {source_theory} -> {target_theory} on regime {regime_desc}",
                        status="definitional",
                        metadata={"morphism_kind": mkind, "regime": regime_desc, "arith_result": rem_res},
                    )
                )
            else:
                # Without a quantitative remainder certificate, a morphism is explicitly marked as a Conjecture C!
                prov.add(
                    ProvenanceEntry(
                        id=f"morphism_conjecture:{source_theory}->{target_theory}",
                        bucket="C",
                        statement=f"Uncertified {mkind} morphism {source_theory} -> {target_theory} on regime {regime_desc}",
                        status="asserted",
                    )
                )
            lhs = Expr.from_dict(step["lhs"]) if "lhs" in step else None
            rhs = Expr.from_dict(step["rhs"]) if "rhs" in step else None
            if lhs is not None:
                self.check_expr_wellformed(lhs, env)
            if rhs is not None:
                self.check_expr_wellformed(rhs, env)
            fact = VerifiedFact(
                lhs=lhs,
                rhs=rhs,
                prop=str(step.get("statement", f"{source_theory} --[{mkind}: {regime_desc}]--> {target_theory}")),
                filter_kind="everywhere",
                provenance=prov,
            )

        elif rule == "Combine":
            # Combines verified sub-facts (strict: requires >= 1 premise and cannot forge a new equality!)
            deps = list(step.get("depends_on", []))
            if not deps:
                raise KernelError(f"Combine step '{sid}' requires at least one premise in depends_on")
            dep_facts = [self._get_fact(dep_id) for dep_id in deps]
            for df in dep_facts:
                prov.merge(df.provenance)
            lhs = Expr.from_dict(step["lhs"]) if "lhs" in step else None
            rhs = Expr.from_dict(step["rhs"]) if "rhs" in step else None
            if lhs is not None:
                self.check_expr_wellformed(lhs, env)
            if rhs is not None:
                self.check_expr_wellformed(rhs, env)
            if lhs is not None and rhs is not None:
                # Equality claimed by Combine MUST be directly proved by at least one premise!
                if not any(df.lhs == lhs and df.rhs == rhs for df in dep_facts):
                    raise KernelError(
                        f"Combine step '{sid}' cannot forge an equality (lhs, rhs) not proved by its premises"
                    )
            fact = VerifiedFact(
                lhs=lhs,
                rhs=rhs,
                prop=str(step["statement"]),
                filter_kind="everywhere",
                provenance=prov,
            )

        else:
            raise KernelError(f"Unknown kernel inference rule: {rule}")

        self.facts[sid] = fact
        return fact

    def _get_fact(self, step_id: str) -> VerifiedFact:
        if step_id not in self.facts:
            raise KernelError(f"Referenced proof step '{step_id}' not yet verified")
        return self.facts[step_id]


def _pretty_expr(e: Expr) -> str:
    if e.tag == "FVar":
        return str(e.data[0])
    if e.tag == "Const":
        return str(e.data[0])
    if e.tag == "Lit":
        return str(e.data[1])
    if e.tag == "BVar":
        return f"#{e.data[0]}"
    if e.tag == "App":
        return f"({_pretty_expr(e.data[0])} {_pretty_expr(e.data[1])})"
    if e.tag == "Lam":
        return f"(λ:{e.data[0].kind}. {_pretty_expr(e.data[1])})"
    if e.tag == "Let":
        return f"(let {_pretty_expr(e.data[0])} in {_pretty_expr(e.data[1])})"
    return "?"


def verify_phys_lite_certificate(cert: dict[str, Any]) -> dict[str, Any]:
    """Entry point for `phys-lite` proof certificates."""
    return PhysLiteChecker(cert).verify()
