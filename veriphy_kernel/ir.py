"""Core Intermediate Representation for veriphy Trusted Kernel.

Design choices enforced structurally:
- Locally nameless expressions (BVar for bound indices, FVar for free variables):
  α-equivalence is syntactic identity; every term has a canonical JSON hash.
- DML-style decidable indexed types: rational dimensions Q^k (abelian group)
  and Presburger finite sizes Fin(n). No arbitrary terms inside types.
- Explicit Dist(A) probability monad: prevents unsound let-duplication of samples.
- Binder-head locality filter table: congruence under `∂` requires `nhds`,
  under `∫`/`𝔼` requires `ae`, under `∀`/`∑` requires `everywhere`.
- Four-bucket logic provenance: Δ (postulates), C (conjectures),
  Ω (scoped obligations), Λ (library axioms with provenance tags).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from veriphy_kernel.canonical import parse_fraction

# ---------------------------------------------------------------------------
# Rational Physical Dimensions (Abelian Group over Q^k)
# ---------------------------------------------------------------------------

BASE_DIMS = ("L", "T", "M", "I", "Theta", "N", "J")


@dataclass(frozen=True)
class Dim:
    """Rational dimension vector (e.g., L^1 T^-1 for speed, T^(-1/2) for Hz^(1/2))."""

    exponents: tuple[tuple[str, Fraction], ...] = ()

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Dim:
        items = []
        for k, v in sorted(d.items()):
            f = parse_fraction(v)
            if f != 0:
                items.append((str(k), f))
        return Dim(tuple(items))

    @staticmethod
    def dimensionless() -> Dim:
        return Dim(())

    def as_dict(self) -> dict[str, Fraction]:
        return dict(self.exponents)

    def is_dimensionless(self) -> bool:
        return len(self.exponents) == 0

    def mul(self, other: Dim) -> Dim:
        acc = self.as_dict()
        for k, v in other.exponents:
            acc[k] = acc.get(k, Fraction(0)) + v
        return Dim.from_dict(acc)

    def div(self, other: Dim) -> Dim:
        acc = self.as_dict()
        for k, v in other.exponents:
            acc[k] = acc.get(k, Fraction(0)) - v
        return Dim.from_dict(acc)

    def pow(self, exponent: Fraction) -> Dim:
        return Dim.from_dict({k: v * exponent for k, v in self.exponents})

    def to_dict(self) -> dict[str, Any]:
        return {k: f"{v.numerator}/{v.denominator}" for k, v in self.exponents}

    def __str__(self) -> str:
        if not self.exponents:
            return "1"
        parts = []
        for k, v in self.exponents:
            if v == 1:
                parts.append(k)
            elif v.denominator == 1:
                parts.append(f"{k}^{v.numerator}")
            else:
                parts.append(f"{k}^({v.numerator}/{v.denominator})")
        return "*".join(parts)


# ---------------------------------------------------------------------------
# DML-Style Decidable Indexed Types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ty:
    """Indexed type in the veriphy core type system."""

    kind: str  # Bool|Int|Rat|Real|Complex|Unit|Prop|Str|Fin|Qty|Dist|Set|Fn|Tuple|Abstract
    args: tuple[Any, ...] = ()
    traits: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind}
        if self.args:
            d["args"] = [a.to_dict() if hasattr(a, "to_dict") else a for a in self.args]
        if self.traits:
            d["traits"] = list(self.traits)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Ty:
        kind = str(d["kind"])
        raw_args = d.get("args", [])
        args: list[Any] = []
        if kind == "Qty":
            args = [Dim.from_dict(raw_args[0])] if raw_args else [Dim.dimensionless()]
        elif kind == "Fin":
            n = int(raw_args[0])
            if n <= 0:
                raise ValueError(f"Fin(n) requires positive integer n, got {n}")
            args = [n]
        elif kind in ("Dist", "Set"):
            args = [Ty.from_dict(raw_args[0])]
        elif kind == "Fn":
            args = [Ty.from_dict(raw_args[0]), Ty.from_dict(raw_args[1])]
        elif kind == "Tuple":
            args = [Ty.from_dict(a) for a in raw_args]
        elif kind == "Abstract":
            args = [str(raw_args[0])]
        traits = tuple(sorted(str(t) for t in d.get("traits", ())))
        return Ty(kind=kind, args=tuple(args), traits=traits)

    def has_trait(self, trait: str) -> bool:
        builtin_traits: dict[str, set[str]] = {
            "Rat": {"Eq", "Ord", "CommRing", "Field"},
            "Real": {"Eq", "Ord", "CommRing", "Field", "MetricSpace"},
            "Complex": {"Eq", "CommRing", "Field", "StarAlgebra"},
            "Qty": {"Eq", "Ord", "Additive", "Scalable"},
            "Int": {"Eq", "Ord", "CommRing"},
            "Bool": {"Eq", "Finite"},
            "Fin": {"Eq", "Ord", "Finite"},
        }
        if trait in self.traits:
            return True
        if self.kind in builtin_traits and trait in builtin_traits[self.kind]:
            return True
        if self.kind == "Qty" and self.args and isinstance(self.args[0], Dim) and self.args[0].is_dimensionless():
            return trait in {"CommRing", "Field"}
        return False


# Convenient type constructors
TY_BOOL = Ty("Bool")
TY_INT = Ty("Int")
TY_RAT = Ty("Rat")
TY_REAL = Ty("Real")
TY_COMPLEX = Ty("Complex")
TY_PROP = Ty("Prop")
TY_STR = Ty("Str")


def ty_fin(n: int) -> Ty:
    if n <= 0:
        raise ValueError(f"Fin(n) requires n > 0, got {n}")
    return Ty("Fin", (n,))


def ty_qty(dim: Dim) -> Ty:
    return Ty("Qty", (dim,))


def ty_dist(inner: Ty) -> Ty:
    return Ty("Dist", (inner,))


def ty_set(inner: Ty) -> Ty:
    return Ty("Set", (inner,))


def ty_fn(dom: Ty, cod: Ty) -> Ty:
    return Ty("Fn", (dom, cod))


def ty_abstract(name: str, traits: tuple[str, ...] = ()) -> Ty:
    return Ty("Abstract", (name,), tuple(sorted(traits)))


# ---------------------------------------------------------------------------
# Locally Nameless Expressions (6 Core Constructors)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Expr:
    """Locally nameless core expression.

    Constructors:
      - BVar(idx)            bound de Bruijn index (0 = innermost binder)
      - FVar(name, ty)       free variable
      - Const(sym, ty)       declared constant / operator / binder head
      - Lit(lit_kind, val)   canonical literal (int, rat, bool, str)
      - App(fn, arg)         application
      - Lam(param_ty, body)  lambda abstraction
      - Let(val, body)       explicit sharing (body binds index 0 to val)
    """

    tag: str
    data: tuple[Any, ...]

    def to_dict(self) -> dict[str, Any]:
        if self.tag == "BVar":
            return {"tag": "BVar", "idx": self.data[0]}
        if self.tag == "FVar":
            return {"tag": "FVar", "name": self.data[0], "ty": self.data[1].to_dict()}
        if self.tag == "Const":
            return {"tag": "Const", "sym": self.data[0], "ty": self.data[1].to_dict()}
        if self.tag == "Lit":
            return {"tag": "Lit", "lit_kind": self.data[0], "value": self.data[1]}
        if self.tag == "App":
            return {"tag": "App", "fn": self.data[0].to_dict(), "arg": self.data[1].to_dict()}
        if self.tag == "Lam":
            return {"tag": "Lam", "param_ty": self.data[0].to_dict(), "body": self.data[1].to_dict()}
        if self.tag == "Let":
            return {"tag": "Let", "val": self.data[0].to_dict(), "body": self.data[1].to_dict()}
        raise ValueError(f"Unknown Expr tag: {self.tag}")

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Expr:
        tag = str(d["tag"])
        if tag == "BVar":
            idx = int(d["idx"])
            if idx < 0:
                raise ValueError(f"Negative de Bruijn index: {idx}")
            return bvar(idx)
        if tag == "FVar":
            return fvar(str(d["name"]), Ty.from_dict(d["ty"]))
        if tag == "Const":
            return const(str(d["sym"]), Ty.from_dict(d["ty"]))
        if tag == "Lit":
            lk = str(d["lit_kind"])
            val = d["value"]
            if lk == "rat":
                val = parse_fraction(val)
            elif lk == "int":
                if isinstance(val, bool) or not isinstance(val, int):
                    raise TypeError(f"Expected int literal, got {val!r}")
            elif lk == "bool":
                if not isinstance(val, bool):
                    raise TypeError(f"Expected bool literal, got {val!r}")
            elif lk == "str":
                if not isinstance(val, str):
                    raise TypeError(f"Expected str literal, got {val!r}")
            else:
                raise ValueError(f"Unknown literal kind: {lk}")
            return lit(lk, val)
        if tag == "App":
            return app(Expr.from_dict(d["fn"]), Expr.from_dict(d["arg"]))
        if tag == "Lam":
            return lam(Ty.from_dict(d["param_ty"]), Expr.from_dict(d["body"]))
        if tag == "Let":
            return let(Expr.from_dict(d["val"]), Expr.from_dict(d["body"]))
        raise ValueError(f"Unknown Expr tag: {tag}")


def bvar(idx: int) -> Expr:
    return Expr("BVar", (idx,))


def fvar(name: str, ty: Ty) -> Expr:
    return Expr("FVar", (name, ty))


def const(sym: str, ty: Ty) -> Expr:
    return Expr("Const", (sym, ty))


def lit(lit_kind: str, value: Any) -> Expr:
    return Expr("Lit", (lit_kind, value))


def app(fn: Expr, arg: Expr) -> Expr:
    return Expr("App", (fn, arg))


def app_n(fn: Expr, *args: Expr) -> Expr:
    res = fn
    for a in args:
        res = app(res, a)
    return res


def lam(param_ty: Ty, body: Expr) -> Expr:
    return Expr("Lam", (param_ty, body))


def let(val: Expr, body: Expr) -> Expr:
    return Expr("Let", (val, body))


# ---------------------------------------------------------------------------
# Locally Nameless Operations (Capture-Avoiding Opening, Closing, Substitution)
# ---------------------------------------------------------------------------


def free_vars(e: Expr) -> set[str]:
    """Return names of all free variables occurring in e."""
    if e.tag == "BVar" or e.tag == "Const" or e.tag == "Lit":
        return set()
    if e.tag == "FVar":
        return {e.data[0]}
    if e.tag == "App":
        return free_vars(e.data[0]) | free_vars(e.data[1])
    if e.tag == "Lam":
        return free_vars(e.data[1])
    if e.tag == "Let":
        return free_vars(e.data[0]) | free_vars(e.data[1])
    raise ValueError(f"Unknown Expr tag: {e.tag}")


def is_locally_closed(e: Expr, depth: int = 0) -> bool:
    """Verify no dangling BVar(idx >= depth) exists."""
    if e.tag == "BVar":
        return e.data[0] < depth
    if e.tag in ("FVar", "Const", "Lit"):
        return True
    if e.tag == "App":
        return is_locally_closed(e.data[0], depth) and is_locally_closed(e.data[1], depth)
    if e.tag == "Lam":
        return is_locally_closed(e.data[1], depth + 1)
    if e.tag == "Let":
        return is_locally_closed(e.data[0], depth) and is_locally_closed(e.data[1], depth + 1)
    return False


def open_bvar(e: Expr, replacement: Expr, k: int = 0) -> Expr:
    """Substitute `replacement` (must be locally closed) for BVar(k) in `e`."""
    if e.tag == "BVar":
        return replacement if e.data[0] == k else e
    if e.tag in ("FVar", "Const", "Lit"):
        return e
    if e.tag == "App":
        return app(open_bvar(e.data[0], replacement, k), open_bvar(e.data[1], replacement, k))
    if e.tag == "Lam":
        return lam(e.data[0], open_bvar(e.data[1], replacement, k + 1))
    if e.tag == "Let":
        return let(open_bvar(e.data[0], replacement, k), open_bvar(e.data[1], replacement, k + 1))
    raise ValueError(f"Unknown Expr tag: {e.tag}")


def close_fvar(e: Expr, var_name: str, k: int = 0) -> Expr:
    """Abstract free variable `var_name` into BVar(k)."""
    if e.tag == "FVar":
        return bvar(k) if e.data[0] == var_name else e
    if e.tag in ("BVar", "Const", "Lit"):
        return e
    if e.tag == "App":
        return app(close_fvar(e.data[0], var_name, k), close_fvar(e.data[1], var_name, k))
    if e.tag == "Lam":
        return lam(e.data[0], close_fvar(e.data[1], var_name, k + 1))
    if e.tag == "Let":
        return let(close_fvar(e.data[0], var_name, k), close_fvar(e.data[1], var_name, k + 1))
    raise ValueError(f"Unknown Expr tag: {e.tag}")


def subst_fvar(e: Expr, var_name: str, replacement: Expr) -> Expr:
    """Capture-avoiding substitution of a locally closed term for FVar(var_name)."""
    return subst_fvars(e, {var_name: replacement})


def subst_fvars(e: Expr, mapping: dict[str, Expr]) -> Expr:
    """Simultaneous capture-avoiding substitution of locally closed terms for FVars.

    Simultaneous substitution is critical for variable-swapping rules such as
    `add_comm` (`a + b = b + a` with `{a: b, b: a}`).
    """
    for rep in mapping.values():
        if not is_locally_closed(rep):
            raise ValueError("Substitution replacement must be locally closed")
    if e.tag == "FVar":
        return mapping.get(e.data[0], e)
    if e.tag in ("BVar", "Const", "Lit"):
        return e
    if e.tag == "App":
        return app(subst_fvars(e.data[0], mapping), subst_fvars(e.data[1], mapping))
    if e.tag == "Lam":
        return lam(e.data[0], subst_fvars(e.data[1], mapping))
    if e.tag == "Let":
        return let(subst_fvars(e.data[0], mapping), subst_fvars(e.data[1], mapping))
    raise ValueError(f"Unknown Expr tag: {e.tag}")


def collect_consts(e: Expr) -> set[str]:
    """Return all constant symbols occurring in e (used by Grounding Linter)."""
    if e.tag == "Const":
        return {e.data[0]}
    if e.tag in ("BVar", "FVar", "Lit"):
        return set()
    if e.tag == "App":
        return collect_consts(e.data[0]) | collect_consts(e.data[1])
    if e.tag == "Lam":
        return collect_consts(e.data[1])
    if e.tag == "Let":
        return collect_consts(e.data[0]) | collect_consts(e.data[1])
    raise ValueError(f"Unknown Expr tag: {e.tag}")


# ---------------------------------------------------------------------------
# Locality Filter Table (Sound Binder Congruence)
# ---------------------------------------------------------------------------

# Maps binder-head constant symbol -> required locality filter kind.
# Every entry here is an audited kernel-level locality axiom recorded in Λ.
BINDER_LOCALITY_FILTERS: dict[str, str] = {
    "Forall": "everywhere",
    "Exists": "everywhere",
    "FinSum": "everywhere",
    "Integral": "ae",
    "Expect": "ae",
    "DistBind": "ae",
    "Deriv": "nhds",
    "Limit": "filter_arg",
}

# Filter entailment partial order: F1 >= F2 means holding on F1 implies holding on F2.
# Crucially: `everywhere` implies `nhds` and `ae`,
#            `nhds` does NOT imply `ae` (globally),
#            `ae` does NOT imply `nhds` (the classic ∂ counterexample!).
FILTER_IMPLIES: dict[tuple[str, str], bool] = {
    ("everywhere", "everywhere"): True,
    ("everywhere", "nhds"): True,
    ("everywhere", "ae"): True,
    ("everywhere", "at_top"): True,
    ("everywhere", "filter_arg"): True,
    ("nhds", "nhds"): True,
    ("ae", "ae"): True,
    ("at_top", "at_top"): True,
    ("filter_arg", "filter_arg"): True,
}


def filter_entails(provided: str, required: str) -> bool:
    """Return True iff a rewrite valid under `provided` filter is sound under `required`."""
    return FILTER_IMPLIES.get((provided, required), False)


# ---------------------------------------------------------------------------
# Four-Bucket Logic Provenance Ledger (Δ / C / Ω / Λ)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProvenanceEntry:
    """Single audited dependency entry inside Δ, C, Ω, or Λ."""

    id: str
    bucket: str  # "Delta" | "C" | "Omega" | "Lambda"
    statement: str
    status: str = "active"  # e.g. "definitional" | "imported-proven" | "asserted" | "lifted" | "discharged"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "bucket": self.bucket,
            "statement": self.statement,
            "status": self.status,
            "metadata": self.metadata,
        }


@dataclass
class ProvenanceLedger:
    """Tracks Δ (postulates), C (conjectures), Ω (scoped obligations), Λ (library axioms)."""

    delta: dict[str, ProvenanceEntry] = field(default_factory=dict)
    conjectures: dict[str, ProvenanceEntry] = field(default_factory=dict)
    omega: dict[str, ProvenanceEntry] = field(default_factory=dict)
    lambda_axioms: dict[str, ProvenanceEntry] = field(default_factory=dict)

    def add(self, entry: ProvenanceEntry) -> None:
        if entry.bucket == "Delta":
            self.delta[entry.id] = entry
        elif entry.bucket == "C":
            self.conjectures[entry.id] = entry
        elif entry.bucket == "Omega":
            self.omega[entry.id] = entry
        elif entry.bucket == "Lambda":
            self.lambda_axioms[entry.id] = entry
        else:
            raise ValueError(f"Unknown provenance bucket: {entry.bucket}")

    def merge(self, other: ProvenanceLedger) -> None:
        for bucket_map, other_map in (
            (self.delta, other.delta),
            (self.conjectures, other.conjectures),
            (self.omega, other.omega),
            (self.lambda_axioms, other.lambda_axioms),
        ):
            for k, v in other_map.items():
                bucket_map[k] = v

    def to_dict(self) -> dict[str, Any]:
        return {
            "postulates_delta": [self.delta[k].to_dict() for k in sorted(self.delta)],
            "conjectures_c": [self.conjectures[k].to_dict() for k in sorted(self.conjectures)],
            "obligations_omega": [self.omega[k].to_dict() for k in sorted(self.omega)],
            "library_axioms_lambda": [self.lambda_axioms[k].to_dict() for k in sorted(self.lambda_axioms)],
        }
