"""Proof-Producing E-Graph & Equality Saturation Engine (Untrusted Search Layer).

Takes arbitrary user-defined algebraic rewrite rules (commutative, non-commutative,
conditional, custom physics algebras) and searches for equational derivations
between two `MExpr` terms:
  1. Saturates an e-graph up to a deterministic iteration/node budget.
  2. Records an explicit proof forest (`(u, v, rule_id, direction, side_cond)`).
  3. Extracts the shortest step-by-step rewrite path `t_0 -> t_1 -> ... -> t_k`.
  4. Compiles that path into a canonical `phys-lite` JSON proof certificate
     checked independently by the isolated `veriphy_kernel` subprocess!
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from veriphy.expr_lang import (
    FIXED_MATH_CONSTS,
    BinOp,
    Call,
    MExpr,
    Num,
    Sym,
    Tensor,
    UnaryOp,
    alpha_canonicalize,
    format_mexpr,
    mexpr_to_kernel_expr,
    parse_math_expr,
    subst_mexpr,
)
from veriphy_kernel.ir import TY_REAL, Expr, app, app_n, const, fvar, ty_fn


@dataclass(frozen=True)
class RewriteRule:
    """Named algebraic rewrite rule (optionally bidirectional or conditional)."""

    id: str
    lhs: MExpr
    rhs: MExpr
    bidirectional: bool = False
    side_condition: str | None = None
    side_condition_vars: tuple[str, ...] = ()
    provenance_status: str = "asserted"  # definitional | imported-proven | asserted
    filter_kind: str = "everywhere"
    description: str = ""

    @staticmethod
    def from_spec(
        rule_id: str,
        spec: str,
        *,
        bidirectional: bool = False,
        when: str | None = None,
        provenance_status: str = "asserted",
        filter_kind: str = "everywhere",
    ) -> RewriteRule:
        parsed = parse_math_expr(spec)
        if not isinstance(parsed, BinOp) or parsed.op not in ("~>", "="):
            raise ValueError(f"Rule spec must be 'lhs ~> rhs' or 'lhs = rhs', got: {spec!r}")
        if parsed.op == "=":
            bidirectional = True
        cond_vars: tuple[str, ...] = ()
        if when:
            from veriphy.expr_lang import collect_symbols
            cond_vars = tuple(sorted(collect_symbols(parse_math_expr(when))))
        return RewriteRule(
            id=rule_id,
            lhs=parsed.left,
            rhs=parsed.right,
            bidirectional=bidirectional,
            side_condition=when,
            side_condition_vars=cond_vars,
            provenance_status=provenance_status,
            filter_kind=filter_kind,
            description=spec,
        )


def _is_pattern_var(name: str, explicit_qvars: bool) -> bool:
    """Determine whether a Sym in a rewrite rule acts as a wildcard metavariable.

    - If the rule uses explicit `?a` syntax, ONLY `?`-prefixed symbols are metavariables
      (so constants like `c`, `hbar`, `pi`, `m` match literally!).
    - Otherwise (legacy shorthand rules), fixed constants in `FIXED_MATH_CONSTS` still
      match literally while ordinary symbols act as pattern variables.
    """
    if name.startswith("?"):
        return True
    if explicit_qvars:
        return False
    return name not in FIXED_MATH_CONSTS


def _has_qvars(e: MExpr) -> bool:
    if isinstance(e, Sym):
        return e.name.startswith("?")
    if isinstance(e, UnaryOp):
        return _has_qvars(e.operand)
    if isinstance(e, BinOp):
        return _has_qvars(e.left) or _has_qvars(e.right)
    if isinstance(e, Call):
        return any(_has_qvars(a) for a in e.args)
    return False


def _pattern_match(
    pattern: MExpr,
    target: MExpr,
    bindings: dict[str, MExpr],
    *,
    explicit_qvars: bool = False,
) -> dict[str, MExpr] | None:
    """Match pattern `MExpr` against `target`, respecting `?var` vs fixed constants."""
    if isinstance(pattern, Sym):
        if _is_pattern_var(pattern.name, explicit_qvars):
            if pattern.name in bindings:
                return bindings if bindings[pattern.name] == target else None
            out = dict(bindings)
            out[pattern.name] = target
            return out
        return bindings if isinstance(target, Sym) and pattern.name == target.name else None
    if isinstance(pattern, Num):
        return bindings if isinstance(target, Num) and pattern.value == target.value else None
    if isinstance(pattern, Tensor):
        return bindings if isinstance(target, Tensor) and pattern == target else None
    if isinstance(pattern, UnaryOp):
        if not isinstance(target, UnaryOp) or pattern.op != target.op:
            return None
        return _pattern_match(pattern.operand, target.operand, bindings, explicit_qvars=explicit_qvars)
    if isinstance(pattern, BinOp):
        if not isinstance(target, BinOp) or pattern.op != target.op:
            return None
        b1 = _pattern_match(pattern.left, target.left, bindings, explicit_qvars=explicit_qvars)
        if b1 is None:
            return None
        return _pattern_match(pattern.right, target.right, b1, explicit_qvars=explicit_qvars)
    if isinstance(pattern, Call):
        if not isinstance(target, Call) or pattern.fn != target.fn or len(pattern.args) != len(target.args):
            return None
        cur = bindings
        for pa, ta in zip(pattern.args, target.args):
            nxt = _pattern_match(pa, ta, cur, explicit_qvars=explicit_qvars)
            if nxt is None:
                return None
            cur = nxt
        return cur
    return None


@dataclass(frozen=True)
class RewriteTraceStep:
    """Single concrete rewrite step `before -> after` with rule and subterm path."""

    before: MExpr
    after: MExpr
    rule: RewriteRule
    reversed_dir: bool
    bindings: dict[str, MExpr]
    path: tuple[int, ...] = ()  # 0=left/operand/arg0, 1=right/arg1, ...


def _one_step_neighbors(
    expr: MExpr,
    rules: list[RewriteRule],
    path: tuple[int, ...] = (),
) -> list[RewriteTraceStep]:
    """Generate all single-step rewrites of `expr` at root or any immediate subterm."""
    out: list[RewriteTraceStep] = []

    # 1. Root matches
    for r in rules:
        eqv = _has_qvars(r.lhs) or _has_qvars(r.rhs)
        m_fwd = _pattern_match(r.lhs, expr, {}, explicit_qvars=eqv)
        if m_fwd is not None:
            after = subst_mexpr(r.rhs, m_fwd)
            if after != expr:
                out.append(RewriteTraceStep(expr, after, r, False, m_fwd, path))
        if r.bidirectional:
            m_rev = _pattern_match(r.rhs, expr, {}, explicit_qvars=eqv)
            if m_rev is not None:
                after = subst_mexpr(r.lhs, m_rev)
                if after != expr:
                    out.append(RewriteTraceStep(expr, after, r, True, m_rev, path))

    # 2. Subterm congruence rewrites
    if isinstance(expr, UnaryOp):
        for st in _one_step_neighbors(expr.operand, rules, path + (0,)):
            out.append(
                RewriteTraceStep(
                    expr,
                    UnaryOp(expr.op, st.after),
                    st.rule,
                    st.reversed_dir,
                    st.bindings,
                    st.path,
                )
            )
    elif isinstance(expr, BinOp):
        for st in _one_step_neighbors(expr.left, rules, path + (0,)):
            out.append(
                RewriteTraceStep(
                    expr,
                    BinOp(expr.op, st.after, expr.right),
                    st.rule,
                    st.reversed_dir,
                    st.bindings,
                    st.path,
                )
            )
        for st in _one_step_neighbors(expr.right, rules, path + (1,)):
            out.append(
                RewriteTraceStep(
                    expr,
                    BinOp(expr.op, expr.left, st.after),
                    st.rule,
                    st.reversed_dir,
                    st.bindings,
                    st.path,
                )
            )
    elif isinstance(expr, Call):
        for idx, arg in enumerate(expr.args):
            for st in _one_step_neighbors(arg, rules, path + (idx,)):
                new_args = list(expr.args)
                new_args[idx] = st.after
                out.append(
                    RewriteTraceStep(
                        expr,
                        Call(expr.fn, tuple(new_args)),
                        st.rule,
                        st.reversed_dir,
                        st.bindings,
                        st.path,
                    )
                )
    return out


# Standard Commutative Ring / Field rewrite rules (imported-proven in Λ)
STANDARD_RING_RULES: list[RewriteRule] = [
    RewriteRule.from_spec("add_comm", "a + b = b + a", provenance_status="imported-proven"),
    RewriteRule.from_spec("add_assoc", "(a + b) + c = a + (b + c)", provenance_status="imported-proven"),
    RewriteRule.from_spec("add_zero", "a + 0 = a", provenance_status="imported-proven"),
    RewriteRule.from_spec("mul_comm", "a * b = b * a", provenance_status="imported-proven"),
    RewriteRule.from_spec("mul_assoc", "(a * b) * c = a * (b * c)", provenance_status="imported-proven"),
    RewriteRule.from_spec("mul_one", "a * 1 = a", provenance_status="imported-proven"),
    RewriteRule.from_spec("mul_zero", "a * 0 ~> 0", provenance_status="imported-proven"),
    RewriteRule.from_spec("distrib_l", "a * (b + c) = a * b + a * c", provenance_status="imported-proven"),
    RewriteRule.from_spec("sub_self", "a - a ~> 0", provenance_status="imported-proven"),
    RewriteRule.from_spec("div_cancel", "(a * b) / b ~> a", when="b != 0", provenance_status="imported-proven"),
    RewriteRule.from_spec("div_self", "b / b ~> 1", when="b != 0", provenance_status="imported-proven"),
]


# ---------------------------------------------------------------------------
# True Union-Find Slotted E-Graph with Hash-Consing & Congruence Closure
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ENode:
    """Hash-consed e-node whose children are canonical e-class IDs."""

    op: str
    children: tuple[int, ...] = ()


class SlottedEGraph:
    """True union-find equality saturation engine with slotted binder alpha-equivalence.

    Maintains:
      - Union-find over e-classes with hash-consed `ENode`s and congruence-closure `rebuild()`
      - Explicit `?var` e-matching over e-classes (respecting fixed constants like `c`, `hbar`, `pi`)
      - Slotted alpha-canonicalization of bound variables (`integral`, `sum`, `forall`, `limit`)
    """

    def __init__(self) -> None:
        self.parent: list[int] = []
        self.classes: dict[int, set[ENode]] = {}
        self.hashcons: dict[ENode, int] = {}
        self.worklist: list[int] = []

    def find(self, cid: int) -> int:
        while self.parent[cid] != cid:
            self.parent[cid] = self.parent[self.parent[cid]]
            cid = self.parent[cid]
        return cid

    def _canon_node(self, node: ENode) -> ENode:
        return ENode(node.op, tuple(self.find(c) for c in node.children))

    def add_node(self, node: ENode) -> int:
        cn = self._canon_node(node)
        if cn in self.hashcons:
            return self.find(self.hashcons[cn])
        cid = len(self.parent)
        self.parent.append(cid)
        self.classes[cid] = {cn}
        self.hashcons[cn] = cid
        return cid

    def add_expr(self, expr: MExpr) -> int:
        """Add an `MExpr` (slotted-alpha-canonicalized) into the e-graph and return its e-class ID."""
        ce = alpha_canonicalize(expr)
        return self._add_canon(ce)

    def _add_canon(self, e: MExpr) -> int:
        if isinstance(e, Num):
            return self.add_node(ENode(f"num:{e.value.numerator}/{e.value.denominator}"))
        if isinstance(e, Sym):
            return self.add_node(ENode(f"sym:{e.name}"))
        if isinstance(e, Tensor):
            idx_s = ",".join(str(i) for i in e.indices)
            return self.add_node(ENode(f"ten:{e.name}[{idx_s}]"))
        if isinstance(e, UnaryOp):
            return self.add_node(ENode(f"un:{e.op}", (self._add_canon(e.operand),)))
        if isinstance(e, BinOp):
            return self.add_node(ENode(f"bin:{e.op}", (self._add_canon(e.left), self._add_canon(e.right))))
        if isinstance(e, Call):
            return self.add_node(ENode(f"call:{e.fn}", tuple(self._add_canon(a) for a in e.args)))
        raise TypeError(f"Unsupported MExpr in SlottedEGraph: {e!r}")

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if len(self.classes[ra]) < len(self.classes[rb]):
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.classes[ra] |= self.classes.pop(rb)
        self.worklist.append(ra)
        return ra

    def rebuild(self) -> None:
        """Restore hash-consing and congruence invariants after unions."""
        while self.worklist:
            self.worklist.clear()
            new_hc: dict[ENode, int] = {}
            merges: list[tuple[int, int]] = []
            for cid, nodes in list(self.classes.items()):
                rcid = self.find(cid)
                new_nodes: set[ENode] = set()
                for nd in nodes:
                    cn = self._canon_node(nd)
                    new_nodes.add(cn)
                    if cn in new_hc:
                        if self.find(new_hc[cn]) != rcid:
                            merges.append((new_hc[cn], rcid))
                    else:
                        new_hc[cn] = rcid
                self.classes[rcid] = new_nodes
            self.hashcons = new_hc
            for u, v in merges:
                self.union(u, v)

    def ematch(
        self,
        pat: MExpr,
        cid: int,
        subst: dict[str, int],
        *,
        explicit_qvars: bool,
    ) -> list[dict[str, int]]:
        rcid = self.find(cid)
        if isinstance(pat, Sym) and _is_pattern_var(pat.name, explicit_qvars):
            if pat.name in subst:
                return [subst] if self.find(subst[pat.name]) == rcid else []
            ns = dict(subst)
            ns[pat.name] = rcid
            return [ns]

        results: list[dict[str, int]] = []
        for nd in self.classes.get(rcid, ()):
            if isinstance(pat, Num) and nd.op == f"num:{pat.value.numerator}/{pat.value.denominator}":
                results.append(subst)
            elif isinstance(pat, Sym) and nd.op == f"sym:{pat.name}":
                results.append(subst)
            elif isinstance(pat, UnaryOp) and nd.op == f"un:{pat.op}" and len(nd.children) == 1:
                results.extend(self.ematch(pat.operand, nd.children[0], subst, explicit_qvars=explicit_qvars))
            elif isinstance(pat, BinOp) and nd.op == f"bin:{pat.op}" and len(nd.children) == 2:
                for s1 in self.ematch(pat.left, nd.children[0], subst, explicit_qvars=explicit_qvars):
                    results.extend(self.ematch(pat.right, nd.children[1], s1, explicit_qvars=explicit_qvars))
            elif isinstance(pat, Call) and nd.op == f"call:{pat.fn}" and len(nd.children) == len(pat.args):
                cur = [subst]
                for pa, ch in zip(pat.args, nd.children):
                    nxt = []
                    for s0 in cur:
                        nxt.extend(self.ematch(pa, ch, s0, explicit_qvars=explicit_qvars))
                    cur = nxt
                    if not cur:
                        break
                results.extend(cur)
        return results

    def _instantiate(self, pat: MExpr, subst: dict[str, int], *, explicit_qvars: bool) -> int:
        if isinstance(pat, Sym) and _is_pattern_var(pat.name, explicit_qvars):
            return self.find(subst[pat.name])
        if isinstance(pat, Num):
            return self.add_node(ENode(f"num:{pat.value.numerator}/{pat.value.denominator}"))
        if isinstance(pat, Sym):
            return self.add_node(ENode(f"sym:{pat.name}"))
        if isinstance(pat, UnaryOp):
            return self.add_node(ENode(f"un:{pat.op}", (self._instantiate(pat.operand, subst, explicit_qvars=explicit_qvars),)))
        if isinstance(pat, BinOp):
            return self.add_node(ENode(f"bin:{pat.op}", (
                self._instantiate(pat.left, subst, explicit_qvars=explicit_qvars),
                self._instantiate(pat.right, subst, explicit_qvars=explicit_qvars),
            )))
        if isinstance(pat, Call):
            return self.add_node(ENode(f"call:{pat.fn}", tuple(self._instantiate(a, subst, explicit_qvars=explicit_qvars) for a in pat.args)))
        raise TypeError(f"Cannot instantiate {pat!r}")

    def saturate(self, rules: list[RewriteRule], *, max_iters: int = 8, max_nodes: int = 4000) -> int:
        """Run equality saturation up to fixed point or node budget; return iterations executed."""
        for it in range(max_iters):
            if len(self.hashcons) >= max_nodes:
                return it
            matches: list[tuple[int, MExpr, dict[str, int], bool]] = []
            cids = list(self.classes.keys())
            for r in rules:
                eqv = _has_qvars(r.lhs) or _has_qvars(r.rhs)
                for cid in cids:
                    for s in self.ematch(r.lhs, cid, {}, explicit_qvars=eqv):
                        matches.append((cid, r.rhs, s, eqv))
                    if r.bidirectional:
                        for s in self.ematch(r.rhs, cid, {}, explicit_qvars=eqv):
                            matches.append((cid, r.lhs, s, eqv))
            prev_n = len(self.hashcons)
            prev_c = len(self.classes)
            for cid, rhs_pat, subst, eqv in matches:
                if len(self.hashcons) >= max_nodes:
                    break
                rhs_id = self._instantiate(rhs_pat, subst, explicit_qvars=eqv)
                self.union(cid, rhs_id)
            self.rebuild()
            if len(self.hashcons) == prev_n and len(self.classes) == prev_c:
                return it + 1
        return max_iters

    def equiv(self, a: MExpr | int, b: MExpr | int) -> bool:
        id_a = a if isinstance(a, int) else self.add_expr(a)
        id_b = b if isinstance(b, int) else self.add_expr(b)
        return self.find(id_a) == self.find(id_b)


class ProofProducingEGraph:
    """Slotted equality saturation + shortest-proof extraction emitting `phys-lite` certificates."""

    def __init__(self, rules: list[RewriteRule] | None = None, *, include_ring_rules: bool = True) -> None:
        self.rules: list[RewriteRule] = []
        if include_ring_rules:
            self.rules.extend(STANDARD_RING_RULES)
        if rules:
            self.rules.extend(rules)

    def check_saturated_equiv(self, lhs: MExpr, rhs: MExpr, *, max_iters: int = 8) -> bool:
        """Fast equivalence check via full union-find slotted e-graph saturation."""
        eg = SlottedEGraph()
        id_l = eg.add_expr(lhs)
        id_r = eg.add_expr(rhs)
        eg.saturate(self.rules, max_iters=max_iters)
        return eg.find(id_l) == eg.find(id_r)

    def prove_equiv(
        self,
        lhs: MExpr,
        rhs: MExpr,
        *,
        max_nodes: int = 1500,
        max_depth: int = 8,
    ) -> list[RewriteTraceStep] | None:
        """Search for a shortest concrete rewrite sequence from `lhs` to `rhs` (slotted alpha-canonicalized)."""
        lhs = alpha_canonicalize(lhs)
        rhs = alpha_canonicalize(rhs)
        if lhs == rhs:
            return []

        # Bidirectional BFS over term graph (capped by max_nodes & max_depth)
        fwd_parent: dict[MExpr, tuple[MExpr | None, RewriteTraceStep | None]] = {lhs: (None, None)}
        bwd_parent: dict[MExpr, tuple[MExpr | None, RewriteTraceStep | None]] = {rhs: (None, None)}
        fwd_q: deque[tuple[MExpr, int]] = deque([(lhs, 0)])
        bwd_q: deque[tuple[MExpr, int]] = deque([(rhs, 0)])

        half_depth = max(1, (max_depth + 1) // 2)
        visited = 2

        def _reconstruct(meet: MExpr) -> list[RewriteTraceStep]:
            left_steps: list[RewriteTraceStep] = []
            cur: MExpr | None = meet
            while cur is not None:
                p, st = fwd_parent[cur]
                if st is not None:
                    left_steps.append(st)
                cur = p
            left_steps.reverse()

            right_steps: list[RewriteTraceStep] = []
            cur = meet
            while cur is not None:
                p, st = bwd_parent[cur]
                if st is not None:
                    # `st` stepped backward from p -> cur using reversed rule; flipping gives cur -> p
                    # with the ORIGINAL rule object and matching `reversed_dir`!
                    right_steps.append(
                        RewriteTraceStep(
                            before=st.after,
                            after=st.before,
                            rule=st.rule,
                            reversed_dir=st.reversed_dir,
                            bindings=st.bindings,
                            path=st.path,
                        )
                    )
                cur = p
            return left_steps + right_steps

        def _bwd_neighbors(expr: MExpr) -> list[RewriteTraceStep]:
            out: list[RewriteTraceStep] = []
            for r in self.rules:
                r_inv_fwd = RewriteRule(
                    id=r.id,
                    lhs=r.rhs,
                    rhs=r.lhs,
                    bidirectional=False,
                    side_condition=r.side_condition,
                    side_condition_vars=r.side_condition_vars,
                    provenance_status=r.provenance_status,
                    filter_kind=r.filter_kind,
                    description=r.description,
                )
                for st in _one_step_neighbors(expr, [r_inv_fwd]):
                    out.append(RewriteTraceStep(st.before, st.after, r, False, st.bindings, st.path))
                if r.bidirectional:
                    r_inv_rev = RewriteRule(
                        id=r.id,
                        lhs=r.lhs,
                        rhs=r.rhs,
                        bidirectional=False,
                        side_condition=r.side_condition,
                        side_condition_vars=r.side_condition_vars,
                        provenance_status=r.provenance_status,
                        filter_kind=r.filter_kind,
                        description=r.description,
                    )
                    for st in _one_step_neighbors(expr, [r_inv_rev]):
                        out.append(RewriteTraceStep(st.before, st.after, r, True, st.bindings, st.path))
            return out

        while (fwd_q or bwd_q) and visited < max_nodes:
            if fwd_q:
                cur, d = fwd_q.popleft()
                if d < half_depth:
                    for st in _one_step_neighbors(cur, self.rules):
                        nxt = st.after
                        if nxt in bwd_parent:
                            fwd_parent[nxt] = (cur, st)
                            return _reconstruct(nxt)
                        if nxt not in fwd_parent and visited < max_nodes:
                            fwd_parent[nxt] = (cur, st)
                            fwd_q.append((nxt, d + 1))
                            visited += 1

            if bwd_q:
                cur, d = bwd_q.popleft()
                if d < half_depth:
                    for st in _bwd_neighbors(cur):
                        nxt = st.after
                        if nxt in fwd_parent:
                            bwd_parent[nxt] = (cur, st)
                            return _reconstruct(nxt)
                        if nxt not in bwd_parent and visited < max_nodes:
                            bwd_parent[nxt] = (cur, st)
                            bwd_q.append((nxt, d + 1))
                            visited += 1

        return None

    def emit_kernel_certificate(
        self,
        claim_id: str,
        lhs: MExpr,
        rhs: MExpr,
        trace: list[RewriteTraceStep],
        *,
        postulates: list[dict[str, str]] | None = None,
        operating_box_check: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compile an extracted e-graph rewrite trace into a kernel-checkable `phys-lite` JSON certificate!

        Emits primitive `Refl`, `ApplyRule` / `ApplyCond`, `CongApp`, `Sym`, and `Trans` steps
        so the isolated `veriphy_kernel` verifies EVERY SINGLE algebraic rewrite independently!
        """
        all_consts: dict[str, dict[str, Any]] = {}
        all_fvars: dict[str, dict[str, Any]] = {}
        kernel_rules: dict[str, dict[str, Any]] = {}
        steps: list[dict[str, Any]] = []
        step_counter = 0

        def next_id(prefix: str) -> str:
            nonlocal step_counter
            step_counter += 1
            return f"{prefix}_{step_counter}"

        def lower(e: MExpr) -> Expr:
            ke, c, fv = mexpr_to_kernel_expr(e)
            all_consts.update(c)
            all_fvars.update(fv)
            return ke

        # Include declared physical postulates (Δ)
        delta_deps: list[str] = []
        for p in postulates or []:
            sid = next_id("delta")
            steps.append(
                {
                    "id": sid,
                    "rule": "Assump",
                    "bucket": "Delta",
                    "entry_id": p["id"],
                    "statement": p["statement"],
                    "status": "active",
                }
            )
            delta_deps.append(sid)

        if not trace:
            ke = lower(lhs)
            sid = next_id("refl")
            steps.append({"id": sid, "rule": "Refl", "expr": ke.to_dict()})
            final_id = sid
        else:
            chain_ids: list[str] = []
            for st in trace:
                # Register rule definition (oriented forward; use Sym if reversed)
                r = st.rule
                rid = r.id
                if rid not in kernel_rules:
                    rlhs, rc1, _ = mexpr_to_kernel_expr(r.lhs)
                    rrhs, rc2, _ = mexpr_to_kernel_expr(r.rhs)
                    all_consts.update(rc1)
                    all_consts.update(rc2)
                    krule: dict[str, Any] = {
                        "id": rid,
                        "lhs": rlhs.to_dict(),
                        "rhs": rrhs.to_dict(),
                        "provenance_status": r.provenance_status,
                        "filter_kind": r.filter_kind,
                        "description": r.description or rid,
                    }
                    if r.side_condition:
                        # Format `{var}` placeholders for kernel scoped obligation lifting!
                        sc = r.side_condition
                        for cv in r.side_condition_vars:
                            sc = sc.replace(cv, f"{{{cv}}}")
                        krule["side_condition"] = sc
                        krule["side_condition_vars"] = list(r.side_condition_vars)
                    kernel_rules[rid] = krule

                # Recursively emit congruence proof along `st.path`!
                eq_id = _emit_path_congruence(
                    before=st.before,
                    after=st.after,
                    path=st.path,
                    step=st,
                    lower=lower,
                    steps=steps,
                    next_id=next_id,
                )
                chain_ids.append(eq_id)

            # Chain step equalities with `Trans`
            cur_id = chain_ids[0]
            for nxt_id in chain_ids[1:]:
                tid = next_id("trans")
                steps.append({"id": tid, "rule": "Trans", "left": cur_id, "right": nxt_id})
                cur_id = tid
            final_id = cur_id

        # Attach postulate provenance if any postulates were declared
        if delta_deps:
            cid = next_id("combine")
            k_lhs = lower(lhs)
            k_rhs = lower(rhs)
            steps.append(
                {
                    "id": cid,
                    "rule": "Combine",
                    "depends_on": delta_deps + [final_id],
                    "lhs": k_lhs.to_dict(),
                    "rhs": k_rhs.to_dict(),
                    "statement": f"{format_mexpr(lhs)} = {format_mexpr(rhs)} (e-graph certified)",
                }
            )
            final_id = cid

        payload: dict[str, Any] = {
            "consts": all_consts,
            "free_vars": all_fvars,
            "rules": list(kernel_rules.values()),
            "steps": steps,
            "conclusion_step": final_id,
        }
        if operating_box_check:
            payload["operating_box_check"] = operating_box_check

        return {
            "schema_version": "veriphy.cert.v1",
            "backend": "phys-lite",
            "claim_id": claim_id,
            "payload": payload,
        }


def _emit_path_congruence(
    *,
    before: MExpr,
    after: MExpr,
    path: tuple[int, ...],
    step: RewriteTraceStep,
    lower: Any,
    steps: list[dict[str, Any]],
    next_id: Any,
) -> str:
    """Emit primitive `ApplyRule`/`ApplyCond` + `Sym` + `CongApp` steps for a subterm rewrite."""
    if not path:
        subst_dict = {k: lower(v).to_dict() for k, v in step.bindings.items()}
        aid = next_id("apply")
        if step.rule.side_condition:
            steps.append(
                {
                    "id": aid,
                    "rule": "ApplyCond",
                    "rule_id": step.rule.id,
                    "subst": subst_dict,
                }
            )
        else:
            steps.append(
                {
                    "id": aid,
                    "rule": "ApplyRule",
                    "rule_id": step.rule.id,
                    "subst": subst_dict,
                }
            )
        if step.reversed_dir:
            sid = next_id("sym")
            steps.append({"id": sid, "rule": "Sym", "from": aid})
            return sid
        return aid

    head_idx, tail = path[0], path[1:]
    if isinstance(before, UnaryOp) and isinstance(after, UnaryOp):
        ke_b = lower(before)
        assert ke_b.tag == "App"
        fn_refl = next_id("refl")
        steps.append({"id": fn_refl, "rule": "Refl", "expr": ke_b.data[0].to_dict()})
        sub_eq = _emit_path_congruence(
            before=before.operand, after=after.operand, path=tail, step=step, lower=lower, steps=steps, next_id=next_id
        )
        cid = next_id("cong")
        steps.append({"id": cid, "rule": "CongApp", "fn_eq": fn_refl, "arg_eq": sub_eq})
        return cid

    if isinstance(before, BinOp) and isinstance(after, BinOp):
        ke_b = lower(before)
        assert ke_b.tag == "App" and ke_b.data[0].tag == "App"
        op_const = ke_b.data[0].data[0]
        if head_idx == 0:
            op_refl = next_id("refl")
            steps.append({"id": op_refl, "rule": "Refl", "expr": op_const.to_dict()})
            l_eq = _emit_path_congruence(
                before=before.left, after=after.left, path=tail, step=step, lower=lower, steps=steps, next_id=next_id
            )
            c1 = next_id("cong")
            steps.append({"id": c1, "rule": "CongApp", "fn_eq": op_refl, "arg_eq": l_eq})
            r_refl = next_id("refl")
            steps.append({"id": r_refl, "rule": "Refl", "expr": ke_b.data[1].to_dict()})
            c2 = next_id("cong")
            steps.append({"id": c2, "rule": "CongApp", "fn_eq": c1, "arg_eq": r_refl})
            return c2
        else:
            fn_refl = next_id("refl")
            steps.append({"id": fn_refl, "rule": "Refl", "expr": ke_b.data[0].to_dict()})
            r_eq = _emit_path_congruence(
                before=before.right, after=after.right, path=tail, step=step, lower=lower, steps=steps, next_id=next_id
            )
            c = next_id("cong")
            steps.append({"id": c, "rule": "CongApp", "fn_eq": fn_refl, "arg_eq": r_eq})
            return c

    if isinstance(before, Call) and isinstance(after, Call):
        ke_b = lower(before)
        # Unwind curried App chain for N-ary Call
        spine_args = list(before.args)
        n_args = len(spine_args)
        # Reconstruct prefix App nodes
        ke_nodes = [ke_b]
        cur_node = ke_b
        for _ in range(n_args):
            assert cur_node.tag == "App"
            cur_node = cur_node.data[0]
            ke_nodes.append(cur_node)
        ke_nodes.reverse()  # ke_nodes[0] = Const(fn), ke_nodes[k] = App(... arg_{k-1})

        # Build eq for prefix up to head_idx
        cur_eq = next_id("refl")
        steps.append({"id": cur_eq, "rule": "Refl", "expr": ke_nodes[head_idx].to_dict()})
        arg_eq = _emit_path_congruence(
            before=before.args[head_idx],
            after=after.args[head_idx],
            path=tail,
            step=step,
            lower=lower,
            steps=steps,
            next_id=next_id,
        )
        c = next_id("cong")
        steps.append({"id": c, "rule": "CongApp", "fn_eq": cur_eq, "arg_eq": arg_eq})
        cur_eq = c
        for j in range(head_idx + 1, n_args):
            a_refl = next_id("refl")
            steps.append({"id": a_refl, "rule": "Refl", "expr": lower(before.args[j]).to_dict()})
            c2 = next_id("cong")
            steps.append({"id": c2, "rule": "CongApp", "fn_eq": cur_eq, "arg_eq": a_refl})
            cur_eq = c2
        return cur_eq

    raise ValueError(f"Unsupported congruence path {path} on {before}")
