"""Non-Commutative Operator Algebra Engine (Commutators, Anticommutators, Adjoints).

Handles associative non-commutative operator expressions without falsely assuming
`A * B = B * A`:
  - Exact expansion of `comm(A, B) = A*B - B*A` and `anticomm(A, B) = A*B + B*A`
  - Adjoint involution: `dag(A * B) = dag(B) * dag(A)`, `dag(dag(A)) = A`
  - Normal ordering modulo user-declared commutation/anticommutation relations:
      * Harmonic oscillator ladder operators: `[a, a†] = 1` -> `a * a† ~> a† * a + 1`
      * Canonical QM: `[x, p] = i * hbar`
      * Pauli / Clifford / Fermionic algebras: `{c, c†} = 1`, `X*X = 1`, `{X, Y} = 0`
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from veriphy.expr_lang import BinOp, Call, MExpr, Num, Sym, UnaryOp


@dataclass(frozen=True)
class CommutationRelation:
    """Declares normal-ordering rewrite `left * right = sign * right * left + rhs`.

    - Commutator `[A, B] = C` -> `A * B = B * A + C` (`sign = +1`)
    - Anticommutator `{A, B} = C` -> `A * B = -B * A + C` (`sign = -1`)
    """

    left: str
    right: str
    sign: int  # +1 for commutator, -1 for anticommutator
    rhs: tuple[tuple[Fraction, tuple[str, ...]], ...]  # sum of (coeff, word)


# Linear combination of non-commutative operator words: dict[word_tuple, Fraction]
NCLinear = dict[tuple[str, ...], Fraction]


def _nc_add(a: NCLinear, b: NCLinear, scale: Fraction = Fraction(1)) -> NCLinear:
    out: dict[tuple[str, ...], Fraction] = defaultdict(Fraction, a)
    for w, c in b.items():
        out[w] += c * scale
    return {w: c for w, c in out.items() if c != 0}


def _nc_mul(a: NCLinear, b: NCLinear) -> NCLinear:
    out: dict[tuple[str, ...], Fraction] = defaultdict(Fraction)
    for wa, ca in a.items():
        for wb, cb in b.items():
            out[wa + wb] += ca * cb
    return {w: c for w, c in out.items() if c != 0}


def _dag_sym(name: str) -> str:
    if name.endswith("†"):
        return name[:-1]
    return name + "†"


def _nc_dag(a: NCLinear, self_adjoint: set[str]) -> NCLinear:
    out: dict[tuple[str, ...], Fraction] = defaultdict(Fraction)
    for w, c in a.items():
        rev_w = tuple(s if s in self_adjoint else _dag_sym(s) for s in reversed(w))
        out[rev_w] += c
    return {w: c for w, c in out.items() if c != 0}


def expand_nc_expr(
    e: MExpr,
    *,
    scalars: set[str] | None = None,
    self_adjoint: set[str] | None = None,
) -> NCLinear:
    """Expand an `MExpr` into an associative non-commutative linear combination of words."""
    sa = self_adjoint or set()
    if isinstance(e, Num):
        return {(): e.value} if e.value != 0 else {}
    if isinstance(e, Sym):
        return {(e.name,): Fraction(1)}
    if isinstance(e, UnaryOp):
        inner = expand_nc_expr(e.operand, scalars=scalars, self_adjoint=sa)
        if e.op == "-":
            return {w: -c for w, c in inner.items()}
        if e.op == "dag":
            return _nc_dag(inner, sa)
    if isinstance(e, BinOp):
        l = expand_nc_expr(e.left, scalars=scalars, self_adjoint=sa)
        r = expand_nc_expr(e.right, scalars=scalars, self_adjoint=sa)
        if e.op == "+":
            return _nc_add(l, r, Fraction(1))
        if e.op == "-":
            return _nc_add(l, r, Fraction(-1))
        if e.op == "*":
            return _nc_mul(l, r)
        if e.op == "^" and isinstance(e.right, Num) and e.right.value.denominator == 1 and e.right.value.numerator >= 0:
            res: NCLinear = {(): Fraction(1)}
            for _ in range(e.right.value.numerator):
                res = _nc_mul(res, l)
            return res
    if isinstance(e, Call):
        if e.fn == "dag" and len(e.args) == 1:
            return _nc_dag(expand_nc_expr(e.args[0], scalars=scalars, self_adjoint=sa), sa)
        if e.fn == "comm" and len(e.args) == 2:
            a = expand_nc_expr(e.args[0], scalars=scalars, self_adjoint=sa)
            b = expand_nc_expr(e.args[1], scalars=scalars, self_adjoint=sa)
            return _nc_add(_nc_mul(a, b), _nc_mul(b, a), Fraction(-1))
        if e.fn == "anticomm" and len(e.args) == 2:
            a = expand_nc_expr(e.args[0], scalars=scalars, self_adjoint=sa)
            b = expand_nc_expr(e.args[1], scalars=scalars, self_adjoint=sa)
            return _nc_add(_nc_mul(a, b), _nc_mul(b, a), Fraction(1))
    raise ValueError(f"Unsupported non-commutative operator expression: {e!r}")


def normal_order(
    expr: NCLinear,
    relations: list[CommutationRelation],
    *,
    idempotent_ops: set[str] | None = None,  # e.g. Pauli X^2 = 1
    nilpotent_ops: set[str] | None = None,   # e.g. Fermionic c^2 = 0
    max_steps: int = 2000,
) -> NCLinear:
    """Rewrite a non-commutative polynomial into canonical normal order modulo `relations`."""
    rel_map = {(r.left, r.right): r for r in relations}
    idemp = idempotent_ops or set()
    nilp = nilpotent_ops or set()

    cur = dict(expr)
    for _ in range(max_steps):
        changed = False
        nxt: dict[tuple[str, ...], Fraction] = defaultdict(Fraction)
        for word, coeff in cur.items():
            if coeff == 0:
                continue
            rewritten = False
            for i in range(len(word) - 1):
                a, b = word[i], word[i + 1]
                if a == b and a in idemp:
                    new_w = word[:i] + word[i + 2 :]
                    nxt[new_w] += coeff
                    rewritten = True
                    changed = True
                    break
                if a == b and a in nilp:
                    rewritten = True
                    changed = True
                    break
                if (a, b) in rel_map:
                    rel = rel_map[(a, b)]
                    prefix = word[:i]
                    suffix = word[i + 2 :]
                    # Swap term: sign * prefix + (b, a) + suffix
                    nxt[prefix + (b, a) + suffix] += coeff * rel.sign
                    # Commutator/anticommutator RHS terms
                    for rc, rw in rel.rhs:
                        nxt[prefix + rw + suffix] += coeff * rc
                    rewritten = True
                    changed = True
                    break
            if not rewritten:
                nxt[word] += coeff
        cur = {w: c for w, c in nxt.items() if c != 0}
        if not changed:
            break
    return cur


def nc_exprs_equal(
    lhs: MExpr,
    rhs: MExpr,
    relations: list[CommutationRelation],
    *,
    self_adjoint: set[str] | None = None,
    idempotent_ops: set[str] | None = None,
    nilpotent_ops: set[str] | None = None,
) -> bool:
    """Decide exact equality of two non-commutative operator expressions modulo `relations`."""
    nl = normal_order(
        expand_nc_expr(lhs, self_adjoint=self_adjoint),
        relations,
        idempotent_ops=idempotent_ops,
        nilpotent_ops=nilpotent_ops,
    )
    nr = normal_order(
        expand_nc_expr(rhs, self_adjoint=self_adjoint),
        relations,
        idempotent_ops=idempotent_ops,
        nilpotent_ops=nilpotent_ops,
    )
    return nl == nr


def format_nc_linear(expr: NCLinear) -> str:
    if not expr:
        return "0"
    parts = []
    for w, c in sorted(expr.items(), key=lambda kv: (len(kv[0]), kv[0])):
        w_str = "*".join(w) if w else "1"
        if c == 1 and w:
            parts.append(w_str)
        elif c == -1 and w:
            parts.append(f"-{w_str}")
        elif not w:
            parts.append(str(c))
        else:
            parts.append(f"{c}*{w_str}")
    return " + ".join(parts).replace("+ -", "- ")
