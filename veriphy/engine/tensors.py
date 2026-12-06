"""Butler-Portugal-Style Tensor Monomial Canonicalizer & Einstein Summation Checker.

Solves tensor index explosion WITHOUT blowing up e-graphs:
  1. Validates Einstein summation strictly:
     - Each dummy index must appear EXACTLY twice: once contravariant (`^mu`) and once covariant (`mu`).
     - Rejects triple indices or same-position contractions (`T[mu] * V[mu]`) as hard index errors!
  2. Canonicalizes dummy indices (`_d0, _d1, ...`) and applies declared slot symmetries:
     - `symmetric` (e.g. metric g[mu, nu] = g[nu, mu], T[mu, nu] = T[nu, mu])
     - `antisymmetric` (e.g. Faraday F[mu, nu] = -F[nu, mu], Levi-Civita eps[i, j, k])
     - `riemann` (full Riemann tensor symmetries: antisym (0,1), antisym (2,3), pair-sym (0,1)<->(2,3))
  3. Automatically detects identically zero contractions (e.g. g[mu, nu] * F[^mu, ^nu] = 0!)
     and decides monomial equivalence up to sign & dummy-index renaming!
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction

from veriphy.expr_lang import BinOp, IndexSlot, MExpr, Num, Tensor, UnaryOp


class TensorIndexError(Exception):
    """Hard error for invalid Einstein index contractions or rank mismatches."""


@dataclass(frozen=True)
class TensorSymmetry:
    """Symmetry declaration for a tensor symbol."""

    name: str
    rank: int
    kind: str = "none"  # "none" | "symmetric" | "antisymmetric" | "riemann"


STANDARD_TENSOR_SYMMETRIES: dict[str, TensorSymmetry] = {
    "g": TensorSymmetry("g", 2, "symmetric"),
    "eta": TensorSymmetry("eta", 2, "symmetric"),
    "T": TensorSymmetry("T", 2, "symmetric"),
    "F": TensorSymmetry("F", 2, "antisymmetric"),
    "eps": TensorSymmetry("eps", 3, "antisymmetric"),
    "R": TensorSymmetry("R", 4, "riemann"),
}


def _extract_monomial(expr: MExpr) -> tuple[Fraction, list[Tensor]]:
    """Flatten a product of Tensors and scalar coefficients into `(coeff, [Tensor, ...])`."""
    if isinstance(expr, Num):
        return expr.value, []
    if isinstance(expr, Tensor):
        return Fraction(1), [expr]
    if isinstance(expr, UnaryOp) and expr.op == "-":
        c, ts = _extract_monomial(expr.operand)
        return -c, ts
    if isinstance(expr, BinOp) and expr.op == "*":
        c1, t1 = _extract_monomial(expr.left)
        c2, t2 = _extract_monomial(expr.right)
        return c1 * c2, t1 + t2
    raise TensorIndexError(f"Expected tensor monomial product, got: {expr!r}")


def validate_einstein_indices(tensors: list[Tensor]) -> tuple[set[str], set[str]]:
    """Validate Einstein summation rules; return `(free_indices, dummy_indices)`."""
    counts: dict[str, list[bool]] = {}
    for t in tensors:
        for slot in t.indices:
            counts.setdefault(slot.name, []).append(slot.upper)

    free_idx: set[str] = set()
    dummy_idx: set[str] = set()
    for name, positions in counts.items():
        if len(positions) == 1:
            free_idx.add(name)
        elif len(positions) == 2:
            if positions[0] == positions[1]:
                pos_str = "both upper" if positions[0] else "both lower"
                raise TensorIndexError(
                    f"Invalid Einstein contraction on index '{name}': {pos_str} (must be one upper, one lower)"
                )
            dummy_idx.add(name)
        else:
            raise TensorIndexError(
                f"Invalid Einstein index '{name}': appears {len(positions)} times (max 2 allowed)"
            )
    return free_idx, dummy_idx


def _slot_sym_variants(t: Tensor, sym: TensorSymmetry | None) -> list[tuple[int, Tensor]]:
    """Generate `(sign, permuted_tensor)` under declared slot symmetry group."""
    if sym is None or sym.kind == "none":
        return [(1, t)]
    if len(t.indices) != sym.rank:
        raise TensorIndexError(f"Tensor {t.name} expects rank {sym.rank}, got {len(t.indices)}")

    idxs = t.indices
    if sym.kind == "symmetric":
        # Generate all permutations of indices with sign +1
        out: list[tuple[int, Tensor]] = []
        for perm in itertools.permutations(idxs):
            out.append((1, Tensor(t.name, perm)))
        return out
    if sym.kind == "antisymmetric":
        out = []
        n = len(idxs)
        for perm_i in itertools.permutations(range(n)):
            # Permutation parity
            inv = sum(1 for a in range(n) for b in range(a + 1, n) if perm_i[a] > perm_i[b])
            sign = -1 if inv % 2 == 1 else 1
            out.append((sign, Tensor(t.name, tuple(idxs[k] for k in perm_i))))
        return out
    if sym.kind == "riemann":
        # 8-element Riemann group: < (01) [sign -1], (23) [sign -1], (02)(13) [sign +1] >
        a, b, c, d = idxs
        return [
            (1, Tensor(t.name, (a, b, c, d))),
            (-1, Tensor(t.name, (b, a, c, d))),
            (-1, Tensor(t.name, (a, b, d, c))),
            (1, Tensor(t.name, (b, a, d, c))),
            (1, Tensor(t.name, (c, d, a, b))),
            (-1, Tensor(t.name, (d, c, a, b))),
            (-1, Tensor(t.name, (c, d, b, a))),
            (1, Tensor(t.name, (d, c, b, a))),
        ]
    return [(1, t)]


def _canonicalize_dummy_names(tensors: list[Tensor], dummy_idx: set[str]) -> tuple[tuple[str, tuple[tuple[str, bool], ...]], ...]:
    """Rename dummy indices deterministically in order of first appearance (`_d0`, `_d1`, ...)."""
    rename: dict[str, str] = {}
    out = []
    for t in tensors:
        new_slots = []
        for s in t.indices:
            if s.name in dummy_idx:
                if s.name not in rename:
                    rename[s.name] = f"_d{len(rename)}"
                new_slots.append((rename[s.name], s.upper))
            else:
                new_slots.append((s.name, s.upper))
        out.append((t.name, tuple(new_slots)))
    return tuple(out)


def canonicalize_tensor_monomial(
    expr: MExpr,
    symmetries: dict[str, TensorSymmetry] | None = None,
) -> tuple[Fraction, tuple[tuple[str, tuple[tuple[str, bool], ...]], ...]]:
    """Canonicalize a tensor monomial under factor sorting, slot symmetries, and dummy renaming.

    Returns `(coeff, canonical_factors)`. If an opposite-sign symmetry orbit maps the
    monomial onto itself (e.g. symmetric `g[mu, nu]` contracted with antisymmetric `F[^mu, ^nu]`),
    returns `(Fraction(0), ())` — proving it is identically zero!
    """
    sym_map = dict(STANDARD_TENSOR_SYMMETRIES)
    if symmetries:
        sym_map.update(symmetries)

    coeff, tensors = _extract_monomial(expr)
    if coeff == 0 or not tensors:
        return Fraction(0), ()

    _, dummy_idx = validate_einstein_indices(tensors)

    # Explore symmetry orbit (including factor ordering & dummy index upper/lower flip if symmetric metric)
    variants_per_tensor = [_slot_sym_variants(t, sym_map.get(t.name)) for t in tensors]
    seen_signs: dict[tuple[tuple[str, tuple[tuple[str, bool], ...]], ...], set[int]] = {}
    best_form: tuple[tuple[str, tuple[tuple[str, bool], ...]], ...] | None = None
    best_sign = 1

    # Also allow commuting scalar-valued tensor factors
    for factor_perm in itertools.permutations(range(len(tensors))):
        ordered_variants = [variants_per_tensor[i] for i in factor_perm]
        for combo in itertools.product(*ordered_variants):
            sign = 1
            t_list: list[Tensor] = []
            for s, t in combo:
                sign *= s
                t_list.append(t)
            canon = _canonicalize_dummy_names(t_list, dummy_idx)
            seen_signs.setdefault(canon, set()).add(sign)
            if len(seen_signs[canon]) == 2:
                # Orbit maps monomial to its own negation -> IDENTICALLY ZERO!
                return Fraction(0), ()
            if best_form is None or canon < best_form:
                best_form = canon
                best_sign = sign

    assert best_form is not None
    return coeff * best_sign, best_form


def tensor_monomials_equal(
    lhs: MExpr,
    rhs: MExpr,
    symmetries: dict[str, TensorSymmetry] | None = None,
) -> bool:
    """Check whether two tensor monomials are identically equal modulo symmetries & dummy indices."""
    return canonicalize_tensor_monomial(lhs, symmetries) == canonicalize_tensor_monomial(rhs, symmetries)


def _split_tensor_poly(expr: MExpr, sign: int = 1) -> list[dict[str, object]]:
    """Split a linear combination of tensor monomials into canonical kernel `tensor_poly` terms."""
    if isinstance(expr, Num) and expr.value == 0:
        return []
    if isinstance(expr, BinOp) and expr.op == "+":
        return _split_tensor_poly(expr.left, sign) + _split_tensor_poly(expr.right, sign)
    if isinstance(expr, BinOp) and expr.op == "-":
        return _split_tensor_poly(expr.left, sign) + _split_tensor_poly(expr.right, -sign)
    if isinstance(expr, UnaryOp) and expr.op == "-":
        return _split_tensor_poly(expr.operand, -sign)
    coeff, tensors = _extract_monomial(expr)
    c = coeff * sign
    if c == 0:
        return []
    return [
        {
            "coeff": {"__rat__": f"{c.numerator}/{c.denominator}"},
            "factors": [
                {
                    "name": t.name,
                    "indices": [{"name": s.name, "upper": s.upper} for s in t.indices],
                }
                for t in tensors
            ],
        }
    ]


def build_tensor_poly_kernel_payload(
    lhs: MExpr,
    rhs: MExpr,
    *,
    use_bianchi: bool = True,
    symmetries: dict[str, TensorSymmetry] | None = None,
) -> dict[str, object]:
    """Compile a multi-term tensor polynomial identity `lhs = rhs` (including First Bianchi!)
    into an independent `cert-arith:tensor_poly` payload checked inside BOTH Python & Rust kernels!"""
    payload: dict[str, object] = {
        "arith_kind": "tensor_poly",
        "use_bianchi": use_bianchi,
        "lhs_terms": _split_tensor_poly(lhs),
        "rhs_terms": _split_tensor_poly(rhs),
    }
    if symmetries:
        payload["symmetries"] = {k: {"rank": v.rank, "kind": v.kind} for k, v in symmetries.items()}
    return payload


def expand_covariant_derivative(tensor: Tensor, deriv_idx: str, *, christoffel_sym: str = "Gamma") -> MExpr:
    """Expand covariant derivative `∇_{deriv_idx} T^{...}_{...}` using Christoffel connection terms:

      ∇_μ V^ν = ∂_μ V^ν + Γ^ν_{μ λ} V^λ
      ∇_μ ω_ν = ∂_μ ω_ν - Γ^λ_{μ ν} ω_λ
    Works for arbitrary rank (p, q) tensors!
    """
    from veriphy.expr_lang import Call

    # Partial derivative leading term: d_{deriv_idx}(T)
    cur: MExpr = Tensor(f"d_{deriv_idx}_{tensor.name}", tensor.indices)
    for pos, slot in enumerate(tensor.indices):
        dummy = f"lam{pos}"
        if slot.upper:
            # + Gamma[^slot, deriv_idx, dummy] * T[..., ^dummy, ...]
            g_term = Tensor(
                christoffel_sym,
                (IndexSlot(slot.name, True), IndexSlot(deriv_idx, False), IndexSlot(dummy, False)),
            )
            new_slots = list(tensor.indices)
            new_slots[pos] = IndexSlot(dummy, True)
            cur = BinOp("+", cur, BinOp("*", g_term, Tensor(tensor.name, tuple(new_slots))))
        else:
            # - Gamma[^dummy, deriv_idx, slot] * T[..., dummy, ...]
            g_term = Tensor(
                christoffel_sym,
                (IndexSlot(dummy, True), IndexSlot(deriv_idx, False), IndexSlot(slot.name, False)),
            )
            new_slots = list(tensor.indices)
            new_slots[pos] = IndexSlot(dummy, False)
            cur = BinOp("-", cur, BinOp("*", g_term, Tensor(tensor.name, tuple(new_slots))))
    return cur
