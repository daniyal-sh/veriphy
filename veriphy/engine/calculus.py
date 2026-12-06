"""Symbolic Calculus, Variational Mechanics (Euler-Lagrange), IBP, & Taylor Engine.

Automates the core analytic manipulations of theoretical physics while explicitly
emitting the exact scoped mathematical obligations (Ω) each move introduces:
  - `symbolic_diff(expr, var)`: exact differentiation + algebraic simplification.
  - `euler_lagrange(L, q, qdot)`: derives d/dt(∂L/∂qdot) - ∂L/∂q = 0 and explicitly
    emits `[Ω: q ∈ C², δq(t0) = δq(t1) = 0]`.
  - `integrate_by_parts(u, dv, var, lo, hi)`: emits `[Ω: u*v|_{lo}^{hi} = 0, u,v ∈ C¹]`.
  - `taylor_with_lagrange_remainder(expr, var, x0, order)`: returns exact Taylor
    polynomial + symbolic (n+1)-th derivative for certified Lagrange bounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from veriphy.expr_lang import (
    BinOp,
    Call,
    MExpr,
    Num,
    Sym,
    UnaryOp,
    format_mexpr,
    subst_mexpr,
)

ZERO = Num(Fraction(0))
ONE = Num(Fraction(1))
TWO = Num(Fraction(2))


def simplify_expr(e: MExpr) -> MExpr:
    """Deterministic algebraic simplification with exact rational constant folding."""
    if isinstance(e, (Num, Sym)):
        return e
    if isinstance(e, UnaryOp):
        op = simplify_expr(e.operand)
        if e.op == "-":
            if isinstance(op, Num):
                return Num(-op.value)
            if isinstance(op, UnaryOp) and op.op == "-":
                return op.operand
            if isinstance(op, BinOp) and op.op == "*" and isinstance(op.left, Num):
                return simplify_expr(BinOp("*", Num(-op.left.value), op.right))
        return UnaryOp(e.op, op)
    if isinstance(e, Call):
        return Call(e.fn, tuple(simplify_expr(a) for a in e.args))
    if isinstance(e, BinOp):
        l = simplify_expr(e.left)
        r = simplify_expr(e.right)
        op = e.op
        if op == "+":
            if l == ZERO:
                return r
            if r == ZERO:
                return l
            if isinstance(l, Num) and isinstance(r, Num):
                return Num(l.value + r.value)
            if isinstance(r, UnaryOp) and r.op == "-":
                return simplify_expr(BinOp("-", l, r.operand))
            return BinOp("+", l, r)
        if op == "-":
            if r == ZERO:
                return l
            if l == ZERO:
                return simplify_expr(UnaryOp("-", r))
            if l == r:
                return ZERO
            if isinstance(l, Num) and isinstance(r, Num):
                return Num(l.value - r.value)
            if isinstance(r, UnaryOp) and r.op == "-":
                return simplify_expr(BinOp("+", l, r.operand))
            return BinOp("-", l, r)
        if op == "*":
            if l == ZERO or r == ZERO:
                return ZERO
            if l == ONE:
                return r
            if r == ONE:
                return l
            if isinstance(l, Num) and isinstance(r, Num):
                return Num(l.value * r.value)
            if isinstance(r, Num) and not isinstance(l, Num):
                l, r = r, l
            if isinstance(l, Num) and isinstance(r, BinOp) and r.op == "*" and isinstance(r.left, Num):
                return simplify_expr(BinOp("*", Num(l.value * r.left.value), r.right))
            if isinstance(l, Num) and l.value == -1:
                return simplify_expr(UnaryOp("-", r))
            return BinOp("*", l, r)
        if op == "/":
            if l == ZERO:
                return ZERO
            if r == ONE:
                return l
            if isinstance(l, Num) and isinstance(r, Num) and r.value != 0:
                return Num(l.value / r.value)
            if isinstance(r, Num) and r.value != 0:
                return simplify_expr(BinOp("*", Num(Fraction(1, 1) / r.value), l))
            return BinOp("/", l, r)
        if op == "^":
            if r == ZERO:
                return ONE
            if r == ONE:
                return l
            if l == ZERO:
                return ZERO
            if isinstance(l, Num) and isinstance(r, Num) and r.value.denominator == 1:
                return Num(l.value ** r.value.numerator)
            return BinOp("^", l, r)
        return BinOp(op, l, r)
    return e


def symbolic_diff(e: MExpr, var: str) -> MExpr:
    """Compute exact symbolic partial derivative ∂e / ∂var."""
    return simplify_expr(_diff_raw(e, var))


def _diff_raw(e: MExpr, var: str) -> MExpr:
    if isinstance(e, Num):
        return ZERO
    if isinstance(e, Sym):
        return ONE if e.name == var else ZERO
    if isinstance(e, UnaryOp) and e.op == "-":
        return UnaryOp("-", _diff_raw(e.operand, var))
    if isinstance(e, BinOp):
        u, v = e.left, e.right
        du, dv = _diff_raw(u, var), _diff_raw(v, var)
        if e.op == "+":
            return BinOp("+", du, dv)
        if e.op == "-":
            return BinOp("-", du, dv)
        if e.op == "*":
            return BinOp("+", BinOp("*", du, v), BinOp("*", u, dv))
        if e.op == "/":
            return BinOp("/", BinOp("-", BinOp("*", du, v), BinOp("*", u, dv)), BinOp("^", v, TWO))
        if e.op == "^":
            if isinstance(v, Num):
                return BinOp("*", BinOp("*", v, BinOp("^", u, Num(v.value - 1))), du)
            # General u^v: u^v * (dv * ln(u) + v * du / u)
            return BinOp(
                "*",
                e,
                BinOp("+", BinOp("*", dv, Call("ln", (u,))), BinOp("/", BinOp("*", v, du), u)),
            )
    if isinstance(e, Call) and len(e.args) == 1:
        u = e.args[0]
        du = _diff_raw(u, var)
        if e.fn == "sin":
            return BinOp("*", Call("cos", (u,)), du)
        if e.fn == "cos":
            return BinOp("*", UnaryOp("-", Call("sin", (u,))), du)
        if e.fn == "exp":
            return BinOp("*", Call("exp", (u,)), du)
        if e.fn == "ln":
            return BinOp("/", du, u)
        if e.fn == "sqrt":
            return BinOp("/", du, BinOp("*", TWO, Call("sqrt", (u,))))
    return Call("diff", (e, Sym(var)))


@dataclass(frozen=True)
class EulerLagrangeResult:
    """Result of symbolic Euler-Lagrange variation with explicit tracked Ω obligations."""

    lagrangian: MExpr
    q: str
    qdot: str
    qddot: str
    dL_dq: MExpr
    canonical_momentum: MExpr
    dt_momentum: MExpr
    eom_lhs: MExpr  # d/dt(∂L/∂qdot) - ∂L/∂q (= 0)
    obligations_omega: list[dict[str, str]]


def euler_lagrange(
    lagrangian: MExpr,
    q: str = "q",
    qdot: str = "qdot",
    qddot: str = "qddot",
    t: str = "t",
) -> EulerLagrangeResult:
    """Derive Euler-Lagrange equation `d/dt(∂L/∂qdot) - ∂L/∂q = 0` from an arbitrary Lagrangian `L`.

    Computes total time derivative via chain rule:
      d/dt f(q, qdot, t) = (∂f/∂q)*qdot + (∂f/∂qdot)*qddot + ∂f/∂t
    and emits exact scoped Ω obligations for C² regularity and vanishing boundary variations.
    """
    dL_dq = symbolic_diff(lagrangian, q)
    p = symbolic_diff(lagrangian, qdot)
    dp_dq = symbolic_diff(p, q)
    dp_dqdot = symbolic_diff(p, qdot)
    dp_dt = symbolic_diff(p, t)
    dt_p = simplify_expr(
        BinOp("+", BinOp("+", BinOp("*", dp_dq, Sym(qdot)), BinOp("*", dp_dqdot, Sym(qddot))), dp_dt)
    )
    eom_lhs = simplify_expr(BinOp("-", dt_p, dL_dq))
    obligations = [
        {
            "id": f"omega_ibp_boundary_{q}",
            "statement": f"Vanishing endpoint variations: δ{q}(t0) = 0 ∧ δ{q}(t1) = 0 (integration by parts boundary term = 0)",
        },
        {
            "id": f"omega_smooth_{q}",
            "statement": f"Regularity: {q}(t) ∈ C²([t0, t1]) and L ∈ C²",
        },
    ]
    return EulerLagrangeResult(
        lagrangian=lagrangian,
        q=q,
        qdot=qdot,
        qddot=qddot,
        dL_dq=dL_dq,
        canonical_momentum=p,
        dt_momentum=dt_p,
        eom_lhs=eom_lhs,
        obligations_omega=obligations,
    )


def integrate_by_parts(
    u: MExpr,
    v: MExpr,
    var: str,
    lo: MExpr,
    hi: MExpr,
) -> dict[str, object]:
    """Symbolically perform `∫ u * v' dx ~> -∫ u' * v dx` with explicit scoped Ω obligation."""
    du = symbolic_diff(u, var)
    transformed = UnaryOp("-", Call("integral", (Sym(var), lo, hi, simplify_expr(BinOp("*", du, v)))))
    boundary_expr = simplify_expr(BinOp("*", u, v))
    return {
        "transformed": transformed,
        "obligation_omega": {
            "id": f"omega_ibp_{var}",
            "statement": (
                f"Boundary term vanishes: [{format_mexpr(boundary_expr)}]_{{{var}={format_mexpr(lo)}}}"
                f"^{{{var}={format_mexpr(hi)}}} = 0 ∧ u,v ∈ C¹"
            ),
        },
    }


def taylor_with_lagrange_remainder(
    expr: MExpr,
    var: str,
    x0: Fraction = Fraction(0),
    order: int = 2,
) -> dict[str, object]:
    """Compute exact symbolic Taylor polynomial of degree `order` around `x0`
    PLUS the exact `(order + 1)`-th derivative for certified Lagrange remainder bounds."""
    x0_expr = Num(x0)
    dx = simplify_expr(BinOp("-", Sym(var), x0_expr))
    cur = expr
    terms: list[MExpr] = []
    for k in range(order + 1):
        val_at_x0 = simplify_expr(subst_mexpr(cur, {var: x0_expr}))
        coeff = simplify_expr(BinOp("/", val_at_x0, Num(Fraction(math.factorial(k), 1))))
        term = coeff if k == 0 else simplify_expr(BinOp("*", coeff, BinOp("^", dx, Num(Fraction(k)))))
        if term != ZERO:
            terms.append(term)
        cur = symbolic_diff(cur, var)

    poly = ZERO
    for t in terms:
        poly = simplify_expr(BinOp("+", poly, t))

    return {
        "taylor_poly": poly,
        "remainder_order": order + 1,
        "remainder_derivative": cur,  # exact (order+1)-th symbolic derivative f^(n+1)(xi)
        "remainder_factorial": math.factorial(order + 1),
    }


def solve_linear_eom_for_accel(eom_lhs: MExpr, qddot: str = "qddot") -> MExpr:
    """Automatically solve an Euler-Lagrange equation `A * qddot + B = 0` for `qddot = -B / A`!

    Enables direct, zero-duplication lowering from a `.phys` Lagrangian `L(q, qdot)`
    to an executable 2nd-order RK4 ODE solver!
    """
    a_coeff = symbolic_diff(eom_lhs, qddot)
    # Check linearity in qddot: ∂^2(eom)/∂(qddot)^2 == 0
    if symbolic_diff(a_coeff, qddot) != ZERO:
        raise ValueError(f"EOM is nonlinear in '{qddot}': cannot auto-solve linearly ({format_mexpr(eom_lhs)})")
    if a_coeff == ZERO:
        raise ValueError(f"EOM does not depend on '{qddot}': {format_mexpr(eom_lhs)}")
    b_rest = simplify_expr(subst_mexpr(eom_lhs, {qddot: ZERO}))
    return simplify_expr(BinOp("/", UnaryOp("-", b_rest), a_coeff))


@dataclass(frozen=True)
class FieldEulerLagrangeResult:
    """Result of multi-field relativistic Euler-Lagrange variation + kernel certificate payload."""

    field_name: str
    lagrangian: MExpr
    eom_lhs: MExpr
    deriv_slots: list[dict[str, object]]
    obligations_omega: list[dict[str, str]]
    kernel_arith_payload: dict[str, object]


def euler_lagrange_field(
    lagrangian: MExpr,
    field_name: str,
    deriv_slots: list[dict[str, object]],
) -> FieldEulerLagrangeResult:
    """Derive relativistic field equations `sum_mu ∂_mu(∂L/∂(d_mu_phi)) - ∂L/∂phi = 0`
    and build an independent `euler_lagrange_poly` certificate verified inside `veriphy_kernel`!

    Each entry in `deriv_slots` has:
      {"d_var": "d0_phi", "chain_map": {"d0_phi": "dd00_phi", ...}}
    Covers Klein-Gordon (`L = (1/2)*(d0_phi^2 - d1_phi^2 - m^2*phi^2)`) and
    Maxwell's equations (`L = -(1/4)*F_{mu nu} F^{mu nu} - J^mu A_mu`)!
    """
    from veriphy.lowering import mexpr_to_interval_ast

    dL_dphi = symbolic_diff(lagrangian, field_name)
    div_pi: MExpr = ZERO
    for slot in deriv_slots:
        dvar = str(slot["d_var"])
        pi_k = symbolic_diff(lagrangian, dvar)
        cmap: dict[str, str] = slot["chain_map"]  # type: ignore[assignment]
        for src_v, dst_dv in cmap.items():
            term = simplify_expr(BinOp("*", symbolic_diff(pi_k, src_v), Sym(dst_dv)))
            if term != ZERO:
                div_pi = simplify_expr(BinOp("+", div_pi, term))

    eom_lhs = simplify_expr(BinOp("-", div_pi, dL_dphi))
    obligations = [
        {
            "id": f"omega_field_boundary_{field_name}",
            "statement": f"Field variation δ{field_name} vanishes on spacetime boundary ∂M (4D divergence theorem boundary term = 0)",
        },
        {
            "id": f"omega_field_smooth_{field_name}",
            "statement": f"Regularity: {field_name} ∈ C²(M) and Lagrangian density L ∈ C²",
        },
    ]
    kernel_payload: dict[str, object] = {
        "arith_kind": "euler_lagrange_poly",
        "mode": "field",
        "field": field_name,
        "lagrangian": mexpr_to_interval_ast(lagrangian),
        "claimed_eom": mexpr_to_interval_ast(eom_lhs),
        "deriv_slots": deriv_slots,
    }
    return FieldEulerLagrangeResult(
        field_name=field_name,
        lagrangian=lagrangian,
        eom_lhs=eom_lhs,
        deriv_slots=deriv_slots,
        obligations_omega=obligations,
        kernel_arith_payload=kernel_payload,
    )


def build_particle_el_kernel_payload(el: EulerLagrangeResult) -> dict[str, object]:
    """Build an independent `euler_lagrange_poly` kernel payload for a particle EulerLagrangeResult."""
    from veriphy.lowering import mexpr_to_interval_ast

    return {
        "arith_kind": "euler_lagrange_poly",
        "mode": "particle",
        "q": el.q,
        "qdot": el.qdot,
        "qddot": el.qddot,
        "lagrangian": mexpr_to_interval_ast(el.lagrangian),
        "claimed_eom": mexpr_to_interval_ast(el.eom_lhs),
    }
