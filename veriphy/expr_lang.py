"""Full Mathematical Expression Parser, Tensor Index Syntax, & Dimensional Typechecker.

Provides a general, theory-agnostic mathematical expression language for `.phys`:
  - Pratt precedence parser supporting arithmetic, powers, relations (=, <=, >=, !=, ~>),
    functions (`sin`, `cos`, `sqrt`, `exp`, `ln`, `diff`, `vary`, `comm`, `anticomm`, `dag`,
    `integral`, `sum`, `forall`, `limit`), and covariant/contravariant tensor slots
    (`g[mu, nu] * T[^mu, ^nu]`).
  - Full rational dimensional analysis (Q^k abelian group, including fractional powers
    like `Hz^(-1/2)` and SI unit shortcuts `m`, `s`, `kg`, `Hz`, `J`, `N`, `C`, `K`).
  - Lowering from `MExpr` into locally nameless `veriphy_kernel.ir.Expr` for kernel checking.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from veriphy_kernel.ir import (
    TY_REAL,
    Dim,
    Expr,
    app,
    app_n,
    const,
    fvar,
    lit,
    ty_fn,
    ty_qty,
)


class ExprParseError(Exception):
    """Raised on syntax errors in mathematical expressions."""


class DimensionalError(Exception):
    """Raised when an expression violates physical dimensional homogeneity."""


# ---------------------------------------------------------------------------
# SI Unit & Dimension Parsing (Rational Q^k Exponents)
# ---------------------------------------------------------------------------

SI_UNIT_DIMS: dict[str, dict[str, int]] = {
    "1": {},
    "dimless": {},
    "L": {"L": 1},
    "T": {"T": 1},
    "M": {"M": 1},
    "I": {"I": 1},
    "Theta": {"Theta": 1},
    "m": {"L": 1},
    "s": {"T": 1},
    "kg": {"M": 1},
    "A": {"I": 1},
    "K": {"Theta": 1},
    "Hz": {"T": -1},
    "N": {"M": 1, "L": 1, "T": -2},
    "J": {"M": 1, "L": 2, "T": -2},
    "W": {"M": 1, "L": 2, "T": -3},
    "Pa": {"M": 1, "L": -1, "T": -2},
    "C": {"I": 1, "T": 1},
    "V": {"M": 1, "L": 2, "T": -3, "I": -1},
    "eV": {"M": 1, "L": 2, "T": -2},
    "rad": {},
    "sr": {},
}


def parse_dim_expr(spec: str) -> Dim:
    """Parse dimension/unit strings like `'L*T^-1'`, `'m/s^2'`, `'Hz^(-1/2)'`, `'J*s'`."""
    s = spec.strip()
    if not s or s in ("1", "dimensionless", "dimless"):
        return Dim.dimensionless()
    expr = parse_math_expr(s)
    return _eval_dim_ast(expr)


def _eval_dim_ast(e: MExpr) -> Dim:
    if isinstance(e, Num):
        if e.value == 1:
            return Dim.dimensionless()
        raise DimensionalError(f"Numeric literal {e.value} cannot be used as a dimension (only 1)")
    if isinstance(e, Sym):
        if e.name not in SI_UNIT_DIMS:
            raise DimensionalError(f"Unknown base dimension or SI unit: {e.name!r}")
        return Dim.from_dict(SI_UNIT_DIMS[e.name])
    if isinstance(e, BinOp):
        if e.op == "*":
            return _eval_dim_ast(e.left).mul(_eval_dim_ast(e.right))
        if e.op == "/":
            return _eval_dim_ast(e.left).div(_eval_dim_ast(e.right))
        if e.op == "^":
            exp_val = _extract_const_fraction(e.right)
            return _eval_dim_ast(e.left).pow(exp_val)
    raise DimensionalError(f"Invalid dimension expression: {format_mexpr(e)}")


def _extract_const_fraction(e: MExpr) -> Fraction:
    if isinstance(e, Num):
        return e.value
    if isinstance(e, UnaryOp) and e.op == "-":
        return -_extract_const_fraction(e.operand)
    if isinstance(e, BinOp) and e.op == "/":
        return _extract_const_fraction(e.left) / _extract_const_fraction(e.right)
    if isinstance(e, BinOp) and e.op == "+":
        return _extract_const_fraction(e.left) + _extract_const_fraction(e.right)
    if isinstance(e, BinOp) and e.op == "-":
        return _extract_const_fraction(e.left) - _extract_const_fraction(e.right)
    raise DimensionalError(f"Expected constant rational exponent, got: {format_mexpr(e)}")


# ---------------------------------------------------------------------------
# Mathematical Expression AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexSlot:
    """Single tensor index slot (contravariant `^mu` or covariant `mu`)."""

    name: str
    upper: bool = False

    def __str__(self) -> str:
        return f"^{self.name}" if self.upper else self.name


class MExpr:
    """Base class for mathematical expressions."""


@dataclass(frozen=True)
class Num(MExpr):
    value: Fraction


@dataclass(frozen=True)
class Sym(MExpr):
    name: str


@dataclass(frozen=True)
class Tensor(MExpr):
    name: str
    indices: tuple[IndexSlot, ...]


@dataclass(frozen=True)
class UnaryOp(MExpr):
    op: str  # "-" | "dag"
    operand: MExpr


@dataclass(frozen=True)
class BinOp(MExpr):
    op: str  # "+" | "-" | "*" | "/" | "^" | "=" | "<=" | ">=" | "<" | ">" | "!=" | "~>"
    left: MExpr
    right: MExpr


@dataclass(frozen=True)
class Call(MExpr):
    fn: str
    args: tuple[MExpr, ...]


# ---------------------------------------------------------------------------
# Pretty Printer & Free-Symbol Utilities
# ---------------------------------------------------------------------------


def format_mexpr(e: MExpr) -> str:
    if isinstance(e, Num):
        return str(e.value.numerator) if e.value.denominator == 1 else f"({e.value.numerator}/{e.value.denominator})"
    if isinstance(e, Sym):
        return e.name
    if isinstance(e, Tensor):
        idx_s = ", ".join(str(i) for i in e.indices)
        return f"{e.name}[{idx_s}]"
    if isinstance(e, UnaryOp):
        if e.op == "-":
            inner = format_mexpr(e.operand)
            return f"-({inner})" if isinstance(e.operand, BinOp) else f"-{inner}"
        return f"{e.op}({format_mexpr(e.operand)})"
    if isinstance(e, BinOp):
        l = format_mexpr(e.left)
        r = format_mexpr(e.right)
        if e.op in ("=", "<=", ">=", "<", ">", "!=", "~>"):
            return f"{l} {e.op} {r}"
        if e.op == "^":
            ls = f"({l})" if isinstance(e.left, (BinOp, UnaryOp)) else l
            rs = f"({r})" if isinstance(e.right, BinOp) else r
            return f"{ls}^{rs}"
        if e.op in ("*", "/"):
            ls = f"({l})" if isinstance(e.left, BinOp) and e.left.op in ("+", "-") else l
            rs = f"({r})" if isinstance(e.right, BinOp) and e.right.op in ("+", "-", "/") else r
            return f"{ls} {e.op} {rs}"
        return f"{l} {e.op} {r}"
    if isinstance(e, Call):
        return f"{e.fn}({', '.join(format_mexpr(a) for a in e.args)})"
    raise TypeError(f"Unknown MExpr: {type(e)}")


def collect_symbols(e: MExpr) -> set[str]:
    if isinstance(e, Num):
        return set()
    if isinstance(e, Sym):
        return {e.name}
    if isinstance(e, Tensor):
        return {e.name}
    if isinstance(e, UnaryOp):
        return collect_symbols(e.operand)
    if isinstance(e, BinOp):
        return collect_symbols(e.left) | collect_symbols(e.right)
    if isinstance(e, Call):
        out: set[str] = set()
        for a in e.args:
            out |= collect_symbols(a)
        return out
    return set()


def subst_mexpr(e: MExpr, mapping: dict[str, MExpr]) -> MExpr:
    if isinstance(e, Num):
        return e
    if isinstance(e, Sym):
        return mapping.get(e.name, e)
    if isinstance(e, Tensor):
        return e
    if isinstance(e, UnaryOp):
        return UnaryOp(e.op, subst_mexpr(e.operand, mapping))
    if isinstance(e, BinOp):
        return BinOp(e.op, subst_mexpr(e.left, mapping), subst_mexpr(e.right, mapping))
    if isinstance(e, Call):
        return Call(e.fn, tuple(subst_mexpr(a, mapping) for a in e.args))
    return e


# ---------------------------------------------------------------------------
# Pratt Expression Lexer & Parser
# ---------------------------------------------------------------------------

_MTOK_RE = re.compile(
    r"""
    (?P<WS>[ \t\r\n]+)
  | (?P<OP>~>|<=|>=|!=|==|[+\-*/^=<>,()\[\]†])
  | (?P<NUM>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
  | (?P<ID>\??[A-Za-z_α-ωΑ-Ω][A-Za-z0-9_α-ωΑ-Ω]*)
    """,
    re.VERBOSE,
)

# Physical/mathematical constants that are NEVER wildcards unless prefixed with `?`
FIXED_MATH_CONSTS = frozenset({"pi", "hbar", "c", "G", "e", "i", "k_B", "eps0", "mu0"})


def alpha_canonicalize(expr: MExpr, depth: int = 0) -> MExpr:
    """Slotted/nominal alpha-canonicalization of bound variables in `integral`, `sum`, `forall`, `limit`.

    Guarantees `integral(x, 0, 1, x^2)` and `integral(y, 0, 1, y^2)` share the exact same
    canonical representation (`integral(_s0, 0, 1, _s0^2)`).
    """
    if isinstance(expr, (Num, Sym, Tensor)):
        return expr
    if isinstance(expr, UnaryOp):
        return UnaryOp(expr.op, alpha_canonicalize(expr.operand, depth))
    if isinstance(expr, BinOp):
        return BinOp(expr.op, alpha_canonicalize(expr.left, depth), alpha_canonicalize(expr.right, depth))
    if isinstance(expr, Call):
        if expr.fn in ("integral", "sum") and len(expr.args) == 4 and isinstance(expr.args[0], Sym):
            vname = expr.args[0].name
            slot = Sym(f"_s{depth}")
            lo = alpha_canonicalize(expr.args[1], depth)
            hi = alpha_canonicalize(expr.args[2], depth)
            body = alpha_canonicalize(subst_mexpr(expr.args[3], {vname: slot}), depth + 1)
            return Call(expr.fn, (slot, lo, hi, body))
        if expr.fn == "forall" and len(expr.args) == 2 and isinstance(expr.args[0], Sym):
            vname = expr.args[0].name
            slot = Sym(f"_s{depth}")
            body = alpha_canonicalize(subst_mexpr(expr.args[1], {vname: slot}), depth + 1)
            return Call(expr.fn, (slot, body))
        if expr.fn == "limit" and len(expr.args) == 3 and isinstance(expr.args[0], Sym):
            vname = expr.args[0].name
            slot = Sym(f"_s{depth}")
            tgt = alpha_canonicalize(expr.args[1], depth)
            body = alpha_canonicalize(subst_mexpr(expr.args[2], {vname: slot}), depth + 1)
            return Call(expr.fn, (slot, tgt, body))
        return Call(expr.fn, tuple(alpha_canonicalize(a, depth) for a in expr.args))
    return expr


def _lex_math(src: str) -> list[tuple[str, str]]:
    toks: list[tuple[str, str]] = []
    pos = 0
    n = len(src)
    while pos < n:
        m = _MTOK_RE.match(src, pos)
        if not m:
            raise ExprParseError(f"Unexpected character in math expr at pos {pos}: {src[pos:pos+15]!r}")
        kind = m.lastgroup
        val = m.group()
        if kind != "WS":
            assert kind is not None
            if val == "==":
                val = "="
            toks.append((kind, val))
        pos = m.end()
    toks.append(("EOF", ""))
    return toks


_BP: dict[str, tuple[int, int]] = {
    "~>": (5, 4),
    "=": (10, 10),
    "<=": (10, 10),
    ">=": (10, 10),
    "<": (10, 10),
    ">": (10, 10),
    "!=": (10, 10),
    "+": (20, 21),
    "-": (20, 21),
    "*": (30, 31),
    "/": (30, 31),
    "^": (45, 44),  # right-associative!
}


class _MathParser:
    def __init__(self, toks: list[tuple[str, str]]) -> None:
        self.toks = toks
        self.pos = 0

    def peek(self) -> tuple[str, str]:
        return self.toks[self.pos]

    def advance(self) -> tuple[str, str]:
        t = self.toks[self.pos]
        if self.pos < len(self.toks) - 1:
            self.pos += 1
        return t

    def expect_op(self, sym: str) -> None:
        k, v = self.peek()
        if k != "OP" or v != sym:
            raise ExprParseError(f"Expected {sym!r}, got {v!r}")
        self.advance()

    def parse(self, min_bp: int = 0) -> MExpr:
        lhs = self._nud()
        while True:
            k, v = self.peek()
            # Postfix adjoint dagger †
            if k == "OP" and v == "†":
                if 50 < min_bp:
                    break
                self.advance()
                lhs = UnaryOp("dag", lhs)
                continue
            if k != "OP" or v not in _BP:
                break
            lbp, rbp = _BP[v]
            if lbp < min_bp:
                break
            self.advance()
            rhs = self.parse(rbp)
            lhs = BinOp(v, lhs, rhs)
        return lhs

    def _nud(self) -> MExpr:
        k, v = self.peek()
        if k == "NUM":
            self.advance()
            return Num(Fraction(v))
        if k == "OP" and v == "-":
            self.advance()
            return UnaryOp("-", self.parse(40))
        if k == "OP" and v == "+":
            self.advance()
            return self.parse(40)
        if k == "OP" and v == "(":
            self.advance()
            inner = self.parse(0)
            self.expect_op(")")
            return inner
        if k == "ID":
            self.advance()
            # Function call: f(a, b, ...)
            if self.peek() == ("OP", "("):
                self.advance()
                args: list[MExpr] = []
                if self.peek() != ("OP", ")"):
                    args.append(self.parse(0))
                    while self.peek() == ("OP", ","):
                        self.advance()
                        args.append(self.parse(0))
                self.expect_op(")")
                return Call(v, tuple(args))
            # Tensor index slots: T[^mu, nu]
            if self.peek() == ("OP", "["):
                self.advance()
                slots: list[IndexSlot] = []
                if self.peek() != ("OP", "]"):
                    slots.append(self._parse_index_slot())
                    while self.peek() == ("OP", ","):
                        self.advance()
                        slots.append(self._parse_index_slot())
                self.expect_op("]")
                return Tensor(v, tuple(slots))
            return Sym(v)
        raise ExprParseError(f"Unexpected token in math expression: {k}({v!r})")

    def _parse_index_slot(self) -> IndexSlot:
        upper = False
        if self.peek() == ("OP", "^"):
            upper = True
            self.advance()
        k, name = self.peek()
        if k != "ID":
            raise ExprParseError(f"Expected tensor index identifier, got {k}({name!r})")
        self.advance()
        return IndexSlot(name=name, upper=upper)


def parse_math_expr(src: str) -> MExpr:
    """Parse a mathematical expression string into an `MExpr` AST."""
    toks = _lex_math(src)
    p = _MathParser(toks)
    res = p.parse(0)
    if p.peek()[0] != "EOF":
        raise ExprParseError(f"Trailing tokens in math expression: {p.peek()}")
    return res


# ---------------------------------------------------------------------------
# Dimensional Typechecker over Arbitrary MExpr
# ---------------------------------------------------------------------------


def infer_dim(expr: MExpr, dim_env: dict[str, Dim]) -> Dim:
    """Statically verify physical dimensional homogeneity across an arbitrary `MExpr`."""
    if isinstance(expr, Num):
        return Dim.dimensionless()
    if isinstance(expr, Sym):
        return dim_env.get(expr.name, Dim.dimensionless())
    if isinstance(expr, Tensor):
        return dim_env.get(expr.name, Dim.dimensionless())
    if isinstance(expr, UnaryOp):
        return infer_dim(expr.operand, dim_env)
    if isinstance(expr, BinOp):
        dl = infer_dim(expr.left, dim_env)
        dr = infer_dim(expr.right, dim_env)
        if expr.op in ("+", "-", "=", "<=", ">=", "<", ">", "!=", "~>"):
            if dl != dr:
                raise DimensionalError(
                    f"Dimensional mismatch in '{expr.op}': LHS has dim [{dl}] ({format_mexpr(expr.left)}), "
                    f"RHS has dim [{dr}] ({format_mexpr(expr.right)})"
                )
            return dl
        if expr.op == "*":
            return dl.mul(dr)
        if expr.op == "/":
            return dl.div(dr)
        if expr.op == "^":
            if not dr.is_dimensionless():
                raise DimensionalError(f"Exponent must be dimensionless, got [{dr}] in {format_mexpr(expr)}")
            exp_val = _extract_const_fraction(expr.right)
            return dl.pow(exp_val)
    if isinstance(expr, Call):
        fn = expr.fn
        if fn in ("sin", "cos", "tan", "exp", "ln", "log"):
            if len(expr.args) != 1:
                raise DimensionalError(f"{fn} expects 1 argument")
            da = infer_dim(expr.args[0], dim_env)
            if not da.is_dimensionless():
                raise DimensionalError(f"Transcendental '{fn}' requires dimensionless argument, got [{da}]")
            return Dim.dimensionless()
        if fn == "sqrt":
            if len(expr.args) != 1:
                raise DimensionalError("sqrt expects 1 argument")
            return infer_dim(expr.args[0], dim_env).pow(Fraction(1, 2))
        if fn == "abs":
            return infer_dim(expr.args[0], dim_env)
        if fn == "diff" and len(expr.args) == 2:
            return infer_dim(expr.args[0], dim_env).div(infer_dim(expr.args[1], dim_env))
        if fn == "vary" and len(expr.args) == 3:
            # vary(L, q, qdot) = d/dt(∂L/∂qdot) - ∂L/∂q -> dim [L]/[q]
            d_l = infer_dim(expr.args[0], dim_env)
            d_q = infer_dim(expr.args[1], dim_env)
            d_qdot = infer_dim(expr.args[2], dim_env)
            expected_qdot = d_q.div(Dim.from_dict({"T": 1}))
            if not d_q.is_dimensionless() and d_qdot != expected_qdot:
                raise DimensionalError(f"vary(): qdot dim [{d_qdot}] != d(q)/dt dim [{expected_qdot}]")
            return d_l.div(d_q)
        if fn == "integral" and len(expr.args) == 4:
            var, lo, hi, body = expr.args
            dv = infer_dim(var, dim_env)
            dlo = infer_dim(lo, dim_env)
            dhi = infer_dim(hi, dim_env)
            if dlo != dv or dhi != dv:
                raise DimensionalError(f"Integral bounds [{dlo}], [{dhi}] must match integration var [{dv}]")
            return infer_dim(body, dim_env).mul(dv)
        if fn in ("comm", "anticomm") and len(expr.args) == 2:
            return infer_dim(expr.args[0], dim_env).mul(infer_dim(expr.args[1], dim_env))
        if fn == "dag" and len(expr.args) == 1:
            return infer_dim(expr.args[0], dim_env)
        # Generic user-defined function: dimensionless unless explicitly declared in dim_env
        return dim_env.get(fn, Dim.dimensionless())
    raise DimensionalError(f"Cannot infer dimension of {expr!r}")


# ---------------------------------------------------------------------------
# Lowering MExpr -> veriphy_kernel Locally Nameless Expr
# ---------------------------------------------------------------------------


def mexpr_to_kernel_expr(expr: MExpr, dim_env: dict[str, Dim] | None = None) -> tuple[Expr, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Lower an `MExpr` to a well-typed `veriphy_kernel.ir.Expr`, returning `(expr, consts, free_vars)`."""
    denv = dim_env or {}
    consts: dict[str, dict[str, Any]] = {}
    fvars: dict[str, dict[str, Any]] = {}

    bin_ty = ty_fn(TY_REAL, ty_fn(TY_REAL, TY_REAL))
    un_ty = ty_fn(TY_REAL, TY_REAL)

    def _conv(e: MExpr) -> Expr:
        if isinstance(e, Num):
            # Wrap rational literals via `rat_to_real` constant so all numeric terms have uniform TY_REAL
            consts["rat_val"] = ty_fn(TY_REAL, TY_REAL).to_dict()
            c_name = f"num_{e.value.numerator}_{e.value.denominator}".replace("-", "neg")
            consts[c_name] = TY_REAL.to_dict()
            return const(c_name, TY_REAL)
        if isinstance(e, Sym):
            fvars[e.name] = TY_REAL.to_dict()
            return fvar(e.name, TY_REAL)
        if isinstance(e, Tensor):
            tname = f"{e.name}_" + "_".join(("u" if s.upper else "d") + s.name for s in e.indices)
            fvars[tname] = TY_REAL.to_dict()
            return fvar(tname, TY_REAL)
        if isinstance(e, UnaryOp):
            op_sym = f"un_{e.op}"
            consts[op_sym] = un_ty.to_dict()
            return app(const(op_sym, un_ty), _conv(e.operand))
        if isinstance(e, BinOp):
            op_map = {
                "+": "add",
                "-": "sub",
                "*": "mul",
                "/": "div",
                "^": "pow",
                "=": "eq",
                "<=": "le",
                ">=": "ge",
                "<": "lt",
                ">": "gt",
                "!=": "ne",
            }
            op_sym = op_map.get(e.op, f"bin_{e.op}")
            consts[op_sym] = bin_ty.to_dict()
            return app_n(const(op_sym, bin_ty), _conv(e.left), _conv(e.right))
        if isinstance(e, Call):
            # Curry N-ary function type Real -> ... -> Real
            cur_ty = TY_REAL
            for _ in e.args:
                cur_ty = ty_fn(TY_REAL, cur_ty)
            consts[e.fn] = cur_ty.to_dict()
            return app_n(const(e.fn, cur_ty), *(_conv(a) for a in e.args))
        raise TypeError(f"Cannot lower {e!r} to kernel Expr")

    # Verify dimensional consistency first if dimensions were provided!
    if denv:
        infer_dim(expr, denv)

    return _conv(expr), consts, fvars
