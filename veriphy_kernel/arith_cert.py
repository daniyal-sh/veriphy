"""cert-arith: Pure-stdlib exact rational & outward-rounded interval arithmetic verifier.

Zero floating-point rounding inside the trusted arithmetic kernel:
- Exact arbitrary-precision `fractions.Fraction` arithmetic.
- Provably outward-rounded rational intervals `RInterval(lo, hi)`.
- Exact integer-sqrt interval bounds (`math.isqrt`).
- Exact Machin-series rational interval for π, alternating Taylor bounds for cos/sin/exp.
- Exact Lagrange remainder verification for weak-field gravitational redshift.
- Exhaustive exact rational FinCases verification for:
    * CHSH 16 deterministic local strategies (exact 3/4 bound + RNG bias τ bound)
    * CH/Eberhard 81 deterministic 3-outcome ({+1, -1, ∅}) local strategies
    * Per-trial test supermartingale e-variable validity (𝔼[E_i | past] <= 1)
    * Operating-point Ω box discharge (interval positivity / nonzero / bound checks)
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from veriphy_kernel.canonical import parse_fraction


class ArithCertError(Exception):
    """Raised when an arithmetic or interval certificate fails verification."""


# ---------------------------------------------------------------------------
# Exact Outward-Rounded Rational Interval Arithmetic
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RInterval:
    """Closed rational interval [lo, hi] with exact Fraction endpoints."""

    lo: Fraction
    hi: Fraction

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ArithCertError(f"Invalid interval: lo ({self.lo}) > hi ({self.hi})")

    @staticmethod
    def point(x: Fraction | int | str) -> RInterval:
        f = parse_fraction(x)
        return RInterval(f, f)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> RInterval:
        return RInterval(parse_fraction(d["lo"]), parse_fraction(d["hi"]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "lo": {"__rat__": f"{self.lo.numerator}/{self.lo.denominator}"},
            "hi": {"__rat__": f"{self.hi.numerator}/{self.hi.denominator}"},
            "lo_float": float(self.lo),
            "hi_float": float(self.hi),
        }

    def contains_zero(self) -> bool:
        return self.lo <= 0 <= self.hi

    def strictly_positive(self) -> bool:
        return self.lo > 0

    def width(self) -> Fraction:
        return self.hi - self.lo

    def abs_max(self) -> Fraction:
        return max(abs(self.lo), abs(self.hi))

    def outward_round(self, prec_digits: int = 30) -> RInterval:
        """Provably sound outward rounding to decimal denominator 10^prec_digits.

        Guarantees `res.lo <= self.lo <= self.hi <= res.hi`, preventing rational
        denominator blowup across transcendental Taylor evaluations while
        preserving 100% rigorous interval enclosure.
        """
        scale = 10**prec_digits
        lo_num = math.floor(self.lo * scale)
        hi_num = math.ceil(self.hi * scale)
        return RInterval(Fraction(lo_num, scale), Fraction(hi_num, scale))

    def __add__(self, other: RInterval) -> RInterval:
        return RInterval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other: RInterval) -> RInterval:
        return RInterval(self.lo - other.hi, self.hi - other.lo)

    def __neg__(self) -> RInterval:
        return RInterval(-self.hi, -self.lo)

    def __mul__(self, other: RInterval) -> RInterval:
        products = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        return RInterval(min(products), max(products))

    def __truediv__(self, other: RInterval) -> RInterval:
        if other.contains_zero():
            raise ArithCertError(f"Interval division by interval containing zero: {other}")
        inv = RInterval(Fraction(1, 1) / other.hi, Fraction(1, 1) / other.lo)
        return self * inv

    def pow_int(self, n: int) -> RInterval:
        if n == 0:
            return RInterval.point(1)
        if n < 0:
            return RInterval.point(1) / self.pow_int(-n)
        if n % 2 == 1:
            return RInterval(self.lo**n, self.hi**n)
        if self.lo >= 0:
            return RInterval(self.lo**n, self.hi**n)
        if self.hi <= 0:
            return RInterval(self.hi**n, self.lo**n)
        return RInterval(Fraction(0), max(abs(self.lo), abs(self.hi)) ** n)


def sqrt_fraction_interval(q: Fraction, prec_digits: int = 30) -> RInterval:
    """Provably sound rational enclosure of sqrt(q) using exact integer isqrt.

    For q = p / r >= 0 and scale S = 10^prec_digits:
      m = isqrt(p * r * S^2) satisfies m^2 <= p*r*S^2 < (m+1)^2,
      hence m / (r*S) <= sqrt(p/r) <= (m+1) / (r*S) (exact if m^2 == p*r*S^2).
    """
    if q < 0:
        raise ArithCertError(f"sqrt of negative rational: {q}")
    if q == 0:
        return RInterval.point(0)
    scale = 10**prec_digits
    p = q.numerator
    r = q.denominator
    target = p * r * scale * scale
    m = math.isqrt(target)
    denom = r * scale
    lo = Fraction(m, denom)
    hi = lo if m * m == target else Fraction(m + 1, denom)
    return RInterval(lo, hi)


def sqrt_interval(iv: RInterval, prec_digits: int = 30) -> RInterval:
    if iv.lo < 0:
        raise ArithCertError(f"Interval sqrt requires lo >= 0, got {iv}")
    lo_iv = sqrt_fraction_interval(iv.lo, prec_digits)
    hi_iv = sqrt_fraction_interval(iv.hi, prec_digits)
    return RInterval(lo_iv.lo, hi_iv.hi)


def _atan_recip_interval(k: int, terms: int = 30) -> RInterval:
    """Provably sound enclosure of arctan(1/k) for integer k >= 2 via alternating series."""
    if k < 2:
        raise ArithCertError(f"k must be >= 2, got {k}")
    # Alternating series: sum_{j=0}^{N-1} (-1)^j / ((2j+1) * k^(2j+1))
    # Even partial sum S_{2m} > true > S_{2m+1}
    total = Fraction(0)
    k_pow = Fraction(k, 1)
    k_sq = Fraction(k * k, 1)
    lo = Fraction(-10)
    hi = Fraction(10)
    for j in range(terms):
        term = Fraction(1, 2 * j + 1) / k_pow
        if j % 2 == 0:
            total += term
            hi = total
        else:
            total -= term
            lo = total
        k_pow *= k_sq
    return RInterval(lo, hi)


def pi_interval(terms: int = 24, prec_digits: int = 30) -> RInterval:
    """Provably sound rational enclosure of π via Machin's formula."""
    a5 = _atan_recip_interval(5, terms=terms)
    a239 = _atan_recip_interval(239, terms=max(10, terms // 2))
    return ((RInterval.point(16) * a5) - (RInterval.point(4) * a239)).outward_round(prec_digits)


def cos_interval(iv: RInterval, terms: int = 18, prec_digits: int = 30) -> RInterval:
    """Provably sound rational enclosure of cos(x) over a small interval |x| <= 4.

    Uses Taylor series of degree 2*terms with exact Lagrange remainder |x|^(2N)/(2N)!.
    For monotonic intervals inside [0, π], evaluates endpoints tightly.
    """
    iv = iv.outward_round(prec_digits)
    pi_iv = pi_interval(20, prec_digits=prec_digits)
    if iv.lo >= 0 and iv.hi <= pi_iv.lo:
        # cos is strictly decreasing on [0, π]
        c_hi = _cos_point_interval(iv.lo, terms, prec_digits)
        c_lo = _cos_point_interval(iv.hi, terms, prec_digits)
        return RInterval(max(Fraction(-1), c_lo.lo), min(Fraction(1), c_hi.hi)).outward_round(prec_digits)
    # General enclosure via interval Taylor polynomial + Lagrange remainder
    res = RInterval.point(0)
    x2 = iv.pow_int(2).outward_round(prec_digits + 6)
    cur = RInterval.point(1)
    fact = 1
    for k in range(terms):
        if k > 0:
            cur = (cur * x2).outward_round(prec_digits + 6)
            fact *= (2 * k - 1) * (2 * k)
        term = cur * RInterval.point(Fraction(1 if k % 2 == 0 else -1, fact))
        res = (res + term).outward_round(prec_digits + 6)
    rem_deg = 2 * terms
    rem_fact = math.factorial(rem_deg)
    rem = (iv.abs_max() ** rem_deg) / Fraction(rem_fact)
    lo = max(Fraction(-1), res.lo - rem)
    hi = min(Fraction(1), res.hi + rem)
    return RInterval(lo, hi).outward_round(prec_digits)


def _cos_point_interval(x: Fraction, terms: int = 18, prec_digits: int = 30) -> RInterval:
    x_iv = RInterval.point(x)
    x2 = x_iv.pow_int(2).outward_round(prec_digits + 8)
    res = RInterval.point(0)
    cur = RInterval.point(1)
    fact = 1
    for k in range(terms):
        if k > 0:
            cur = (cur * x2).outward_round(prec_digits + 8)
            fact *= (2 * k - 1) * (2 * k)
        sign = 1 if k % 2 == 0 else -1
        term = cur * RInterval.point(Fraction(sign, fact))
        res = (res + term).outward_round(prec_digits + 8)
    rem_deg = 2 * terms
    rem = (abs(x) ** rem_deg) / Fraction(math.factorial(rem_deg))
    return RInterval(max(Fraction(-1), res.lo - rem), min(Fraction(1), res.hi + rem)).outward_round(prec_digits)


# ---------------------------------------------------------------------------
# Certificate Verifiers (cert-arith backend)
# ---------------------------------------------------------------------------


def verify_chsh_fin16_bound(payload: dict[str, Any]) -> dict[str, Any]:
    """Exhaustively verify all 16 deterministic local strategies for the CHSH game.

    For every deterministic local strategy A : {0,1} -> {+1,-1}, B : {0,1} -> {+1,-1}
    and uniform (or τ-biased) input distribution over (a,b) in {0,1}^2:
      Win condition: x * y == (-1)^(a * b)
      Exact uniform bound: P(win) <= 3/4
      Exact Elkouss-Wehner RNG-bias bound: P(win) <= 3/4 + 3*(τ + τ^2)
    """
    tau = parse_fraction(payload.get("tau", 0))
    if tau < 0 or tau > Fraction(1, 4):
        raise ArithCertError(f"RNG bias tau out of valid range [0, 1/4]: {tau}")
    claimed_bound = parse_fraction(payload["claimed_bound"])

    # Exhaustive case split over Fin(2)^2 x Fin(2)^2 = 16 strategies
    max_wins = 0
    strategies_checked = 0
    for a0, a1, b0, b1 in itertools.product((-1, 1), repeat=4):
        A = (a0, a1)
        B = (b0, b1)
        wins = 0
        for a in (0, 1):
            for b in (0, 1):
                target = -1 if (a == 1 and b == 1) else 1
                if A[a] * B[b] == target:
                    wins += 1
        if wins > max_wins:
            max_wins = wins
        strategies_checked += 1

    # Under worst-case setting probabilities p(a,b) <= (1/2 + tau)^2 = 1/4 + tau + tau^2
    # for each of the at most `max_wins` winning input pairs:
    # P(win) <= max_wins * (1/4 + tau + tau^2) = 3/4 + 3*(tau + tau^2)
    max_input_prob = (Fraction(1, 2) + tau) ** 2
    exact_upper = Fraction(max_wins, 1) * max_input_prob

    if claimed_bound < exact_upper:
        raise ArithCertError(
            f"Claimed CHSH local bound {claimed_bound} is tighter than verified upper bound {exact_upper}"
        )

    return {
        "verified": True,
        "strategies_checked": strategies_checked,
        "max_deterministic_wins_of_4": max_wins,
        "exact_uniform_bound": {"__rat__": f"{max_wins}/4"},
        "exact_biased_bound": {"__rat__": f"{exact_upper.numerator}/{exact_upper.denominator}"},
        "claimed_bound": {"__rat__": f"{claimed_bound.numerator}/{claimed_bound.denominator}"},
        "tau": {"__rat__": f"{tau.numerator}/{tau.denominator}"},
    }


def verify_eberhard_fin81_bound(payload: dict[str, Any]) -> dict[str, Any]:
    """Exhaustively verify all 3^4 = 81 deterministic 3-outcome ({+1, -1, 0=no-click}) strategies
    for the Clauser-Horne / Eberhard inequality (no fair-sampling assumption!).

    Eberhard expression J = P(++,00) - P(+0,01) - P(0+,10) - P(++,11) <= 0
    where '0' denotes either '-' or '∅' (no-click), i.e., binary indicator of '+' click
    on 3-outcome alphabet {+1, -1, ∅}:
      J(A, B) = I(A0=+)I(B0=+) - I(A0=+)I(B1!=+) - I(A1!=+)I(B0=+) - I(A1=+)I(B1=+) <= 0.
    Also verifies the standard CH form:
      CH(A, B) = I(A0=+)I(B0=+) + I(A0=+)I(B1=+) + I(A1=+)I(B0=+) - I(A1=+)I(B1=+) - I(A0=+) - I(B0=+) <= 0.
    """
    form = str(payload.get("form", "CH"))
    claimed_bound = parse_fraction(payload.get("claimed_bound", 0))
    alphabet = ("+", "-", "no_click")
    max_val = Fraction(-10)
    checked = 0
    for a0, a1, b0, b1 in itertools.product(alphabet, repeat=4):
        pa0 = 1 if a0 == "+" else 0
        pa1 = 1 if a1 == "+" else 0
        pb0 = 1 if b0 == "+" else 0
        pb1 = 1 if b1 == "+" else 0
        if form == "CH":
            val = Fraction(pa0 * pb0 + pa0 * pb1 + pa1 * pb0 - pa1 * pb1 - pa0 - pb0, 1)
        elif form == "Eberhard":
            # J = P(++,00) - P(+!,01) - P(!+,10) - P(++,11) <= 0
            # Wait: Eberhard's exact inequality uses P(oo,00) - P(ou,01) - P(uo,10) - P(oo,11) <= 0
            # where 'o' = '+' detected and 'u' = not-'+', wait: let's check a0=+, a1=-, b0=+, b1=+ -> 1 - 0 - 0 - 0 = 1!
            # Recall Eberhard (1993) Eq. (2):
            #   J = n_oo(0,0) - n_oe(0,1) - n_eo(1,0) - n_oo(1,1) - n_ou(0,1) - n_uo(1,0) <= 0
            # where e='-' and u='no_click', so (e or u) = (not '+')!
            # Wait: if a0=+, a1=+, b0=+, b1=+ -> 1 - 0 - 0 - 1 = 0.
            # If a0=+, a1=-, b0=+, b1=+ -> a1 != + so I(a1!=+)I(b0=+) = 1, giving 1 - 0 - 1 - 0 = 0!
            val = Fraction(
                pa0 * pb0 - pa0 * (1 - pb1) - (1 - pa1) * pb0 - pa1 * pb1,
                1,
            )
        else:
            raise ArithCertError(f"Unsupported CH/Eberhard form: {form}")
        if val > max_val:
            max_val = val
        checked += 1

    if claimed_bound < max_val:
        raise ArithCertError(f"Claimed {form} bound {claimed_bound} < verified max {max_val}")

    return {
        "verified": True,
        "form": form,
        "strategies_checked": checked,
        "alphabet": list(alphabet),
        "exact_max": {"__rat__": f"{max_val.numerator}/{max_val.denominator}"},
        "fair_sampling_required": False,
    }


def verify_evariable_martingale_step(payload: dict[str, Any]) -> dict[str, Any]:
    """Verify that a per-trial e-variable E(win) is a valid test supermartingale factor
    under the composite non-i.i.d. LHV null `P(win | past) <= ksi`.

    For betting fraction λ in [0, 1/ksi) (specifically E(1) = 1 + λ*(1 - ksi), E(0) = 1 - λ*ksi):
      1) Non-negativity: E(1) >= 0 and E(0) >= 0.
      2) Supermartingale property for ALL p in [0, ksi]:
         𝔼_p[E] = p * E(1) + (1 - p) * E(0) = 1 + λ*(p - ksi) <= 1.
      Verified at extreme points p = 0 and p = ksi (linearity in p).
    """
    ksi = parse_fraction(payload["ksi"])
    lam_bet = parse_fraction(payload["bet_fraction"])
    if ksi <= 0 or ksi >= 1:
        raise ArithCertError(f"Null win bound ksi must lie in (0, 1), got {ksi}")
    if lam_bet < 0 or lam_bet > Fraction(1, 1) / ksi:
        raise ArithCertError(f"Bet fraction {lam_bet} violates non-negativity bound [0, {Fraction(1,1)/ksi}]")

    e_win = Fraction(1, 1) + lam_bet * (Fraction(1, 1) - ksi)
    e_loss = Fraction(1, 1) - lam_bet * ksi

    if e_win < 0 or e_loss < 0:
        raise ArithCertError(f"E-variable must be non-negative: E(1)={e_win}, E(0)={e_loss}")

    # Extreme point check on composite interval p in [0, ksi]
    exp_at_0 = e_loss
    exp_at_ksi = ksi * e_win + (Fraction(1, 1) - ksi) * e_loss
    if exp_at_0 > 1 or exp_at_ksi > 1:
        raise ArithCertError(f"Supermartingale condition violated: E_0={exp_at_0}, E_ksi={exp_at_ksi}")

    return {
        "verified": True,
        "ksi": {"__rat__": f"{ksi.numerator}/{ksi.denominator}"},
        "bet_fraction": {"__rat__": f"{lam_bet.numerator}/{lam_bet.denominator}"},
        "E_win": {"__rat__": f"{e_win.numerator}/{e_win.denominator}"},
        "E_loss": {"__rat__": f"{e_loss.numerator}/{e_loss.denominator}"},
        "max_expectation_under_null": {"__rat__": f"{max(exp_at_0, exp_at_ksi).numerator}/{max(exp_at_0, exp_at_ksi).denominator}"},
    }


def verify_qm_chsh_exact_interval(payload: dict[str, Any]) -> dict[str, Any]:
    """Verify ideal and noisy Werner-state QM CHSH win probability using exact rational intervals.

    For singlet |ψ⁻⟩ with optimal CHSH angles, ideal win prob is:
      P_ideal = cos^2(π/8) = (2 + sqrt(2)) / 4.
    With Werner visibility V in [V_lo, V_hi] (nuisance interval):
      P_QM(V) = 1/2 + V * sqrt(2) / 4 = (2 + V * sqrt(2)) / 4.
    We verify BOTH cos^2(π/8) and (2 + sqrt(2))/4 agree as overlapping tight rational intervals!
    """
    vis_lo = parse_fraction(payload.get("visibility_lo", 1))
    vis_hi = parse_fraction(payload.get("visibility_hi", 1))
    if vis_lo < 0 or vis_hi > 1 or vis_lo > vis_hi:
        raise ArithCertError(f"Invalid visibility interval [{vis_lo}, {vis_hi}]")

    sqrt2 = sqrt_fraction_interval(Fraction(2, 1), prec_digits=30)
    pi_iv = pi_interval(24)
    cos_pi_8 = cos_interval(pi_iv / RInterval.point(8), terms=18)
    cos2_pi_8 = cos_pi_8.pow_int(2)
    alg_ideal = (RInterval.point(2) + sqrt2) / RInterval.point(4)

    # Confirm the trigonometric and algebraic intervals intersect (identity check)
    if cos2_pi_8.hi < alg_ideal.lo or alg_ideal.hi < cos2_pi_8.lo:
        raise ArithCertError("Trigonometric and algebraic intervals for cos^2(pi/8) failed to overlap")

    vis_iv = RInterval(vis_lo, vis_hi)
    p_win_iv = (RInterval.point(2) + vis_iv * sqrt2) / RInterval.point(4)
    s_iv = (RInterval.point(2) * sqrt2) * vis_iv

    return {
        "verified": True,
        "ideal_cos2_pi_8": cos2_pi_8.to_dict(),
        "ideal_algebraic": alg_ideal.to_dict(),
        "visibility_box": vis_iv.to_dict(),
        "predicted_win_prob": p_win_iv.to_dict(),
        "predicted_chsh_S": s_iv.to_dict(),
    }


def verify_weak_field_lagrange_remainder(payload: dict[str, Any]) -> dict[str, Any]:
    """Certify weak-field gravitational redshift expansion with exact Lagrange remainder!

    In a static metric with weak-field potential difference ΔΦ = g * Δh (or ΔU_orbit),
    exact metric clock ratio is:
      f_r / f_e = sqrt(g_tt(e) / g_tt(r)) = (1 - 2*u_e)^(1/2) / (1 - 2*u_r)^(1/2)
    Writing x = -2*(1 + α)*ΔΦ / c^2 so that f_r / f_e - 1 = (1 + x)^(-1/2) - 1:
      Linear term: -(1/2) * x = (1 + α) * ΔΦ / c^2
      Exact Lagrange remainder for x in [x_lo, x_hi] with x_lo > -1:
        |((1 + x)^(-1/2) - 1) - (-x/2)| <= (3/8) * (1 + x_lo)^(-5/2) * max(|x_lo|, |x_hi|)^2
    Discharges operating-point Ω obligations:
      (1) 1 + x_lo > 0 (outside horizon / non-singular denominator)
      (2) remainder <= claimed_remainder_bound
    """
    delta_phi_over_c2_box = RInterval.from_dict(payload["delta_phi_over_c2_box"])
    alpha_box = RInterval.from_dict(payload.get("alpha_box", {"lo": 0, "hi": 0}))
    two_way_factor = parse_fraction(payload.get("two_way_factor", 1))  # 2 for Pound-Snider up+down
    claimed_rem_bound = parse_fraction(payload["claimed_remainder_bound"])

    one_plus_alpha = RInterval.point(1) + alpha_box
    x_iv = RInterval.point(-2) * one_plus_alpha * delta_phi_over_c2_box

    # Operating-point Ω check: 1 + x_lo > 0 (strictly outside Schwarzschild singularity)
    one_plus_x_lo = RInterval.point(1) + RInterval.point(x_iv.lo)
    if not one_plus_x_lo.strictly_positive():
        raise ArithCertError(f"Operating-point Ω failed: 1 + x_lo = {one_plus_x_lo} not strictly positive")

    # Exact rational interval upper bound on (3/8) * (1 + x_lo)^(-5/2) * |x|_max^2
    sqrt_term = sqrt_interval(one_plus_x_lo, prec_digits=30)
    denom_5_2 = sqrt_term.pow_int(5)
    x_max_sq = RInterval.point(x_iv.abs_max() ** 2)
    rem_iv = (RInterval.point(Fraction(3, 8)) * x_max_sq / denom_5_2) * RInterval.point(abs(two_way_factor))

    if rem_iv.hi > claimed_rem_bound:
        raise ArithCertError(
            f"Lagrange remainder upper bound {rem_iv.hi} exceeds claimed bound {claimed_rem_bound}"
        )

    linear_pred = one_plus_alpha * delta_phi_over_c2_box * RInterval.point(two_way_factor)
    total_certified = RInterval(linear_pred.lo - rem_iv.hi, linear_pred.hi + rem_iv.hi)

    return {
        "verified": True,
        "omega_operating_point_discharged": True,
        "alpha_box": alpha_box.to_dict(),
        "linear_prediction": linear_pred.to_dict(),
        "lagrange_remainder_upper_bound": {
            "__rat__": f"{rem_iv.hi.numerator}/{rem_iv.hi.denominator}",
            "float": float(rem_iv.hi),
        },
        "total_certified_prediction": total_certified.to_dict(),
    }


def verify_omega_operating_box(payload: dict[str, Any]) -> dict[str, Any]:
    """Discharge scoped Ω obligations on a calibrated operating-point parameter box.

    Each obligation has form:
      {"id": ..., "kind": "gt"|"lt"|"ne_zero"|"in_range", "var": ..., "bound": ...}
    Returns verified=True iff ALL obligations hold strictly across the ENTIRE box!
    Catching vacuous/contradictory Ω (like x != 0 on [-1, 1]) is mandatory before Channel 4.
    """
    box_raw: dict[str, Any] = payload["box"]
    box: dict[str, RInterval] = {k: RInterval.from_dict(v) for k, v in box_raw.items()}
    obligations: list[dict[str, Any]] = payload["obligations"]

    results = []
    for ob in obligations:
        ob_id = str(ob["id"])
        kind = str(ob["kind"])
        var = str(ob["var"])
        if var not in box:
            raise ArithCertError(f"Operating-point box missing variable '{var}' for obligation '{ob_id}'")
        iv = box[var]
        if kind == "ne_zero":
            if iv.contains_zero():
                raise ArithCertError(f"Obligation '{ob_id}' (var {var} != 0) FAILS on box [{iv.lo}, {iv.hi}]")
        elif kind == "gt":
            b = parse_fraction(ob["bound"])
            if not (iv.lo > b):
                raise ArithCertError(f"Obligation '{ob_id}' ({var} > {b}) FAILS on box [{iv.lo}, {iv.hi}]")
        elif kind == "lt":
            b = parse_fraction(ob["bound"])
            if not (iv.hi < b):
                raise ArithCertError(f"Obligation '{ob_id}' ({var} < {b}) FAILS on box [{iv.lo}, {iv.hi}]")
        elif kind == "abs_lt":
            b = parse_fraction(ob["bound"])
            if not (iv.abs_max() < b):
                raise ArithCertError(f"Obligation '{ob_id}' (|{var}| < {b}) FAILS on box [{iv.lo}, {iv.hi}]")
        else:
            raise ArithCertError(f"Unknown operating-point obligation kind: {kind}")
        results.append({"id": ob_id, "discharged": True, "box_checked": iv.to_dict()})

    return {
        "verified": True,
        "all_omega_discharged": True,
        "checked": results,
    }


def verify_ppn_gr_perihelion_shapiro(payload: dict[str, Any]) -> dict[str, Any]:
    """Certify beyond-EEP General Relativity PPN predictions using exact rational intervals.

    Covers:
      1) Mercury anomalous perihelion precession per Julian century (arcsec/century):
           Δφ_century = N_orb * (6 * π * G*M_sun) / (a * (1 - e^2) * c^2) * ((2 + 2*γ - β) / 3) * (180*3600/π)
         Notice π cancels cleanly! Δφ_century = N_orb * (6 * G*M_sun * 648000) / (a * (1 - e^2) * c^2) * (2 + 2γ - β)/3
      2) Cassini Shapiro time-delay PPN parameter γ (and Brans-Dicke mapping γ = (ω+1)/(ω+2), β = 1).
    """
    gm_sun = RInterval.from_dict(payload["gm_sun_box"])       # m^3 / s^2
    c_iv = RInterval.from_dict(payload["c_box"])              # m / s
    a_iv = RInterval.from_dict(payload["semi_major_a_box"])   # m
    e_iv = RInterval.from_dict(payload["eccentricity_e_box"]) # dimensionless
    n_orb = RInterval.from_dict(payload["orbits_per_century_box"])

    if "brans_dicke_omega" in payload:
        omega = RInterval.from_dict(payload["brans_dicke_omega"])
        # ω > -3/2 required for ghost-free scalar kinetic term (Ω check!)
        if omega.lo <= Fraction(-3, 2):
            raise ArithCertError(f"Brans-Dicke ghost pathology: omega={omega} <= -3/2")
        gamma_iv = (omega + RInterval.point(1)) / (omega + RInterval.point(2))
        beta_iv = RInterval.point(1)
    else:
        gamma_iv = RInterval.from_dict(payload["gamma_box"])
        beta_iv = RInterval.from_dict(payload["beta_box"])

    # Ω checks: 1 - e^2 > 0, a > 0, c > 0
    one_minus_e2 = RInterval.point(1) - e_iv.pow_int(2)
    if not one_minus_e2.strictly_positive():
        raise ArithCertError(f"Orbital eccentricity Ω failed: 1 - e^2 = {one_minus_e2} not positive")
    if not a_iv.strictly_positive() or not c_iv.strictly_positive():
        raise ArithCertError("Orbital semi-major axis a and speed of light c must be strictly positive")

    # PPN precession multiplier: (2 + 2*γ - β) / 3
    # Pure Newtonian inverse-square predicts 0; metric PPN factor is (2 + 2γ - β)/3
    if payload.get("pure_newtonian_zero", False):
        ppn_factor = RInterval.point(0)
    else:
        ppn_factor = (RInterval.point(2) + RInterval.point(2) * gamma_iv - beta_iv) / RInterval.point(3)

    # 1 radian = 648000 / π arcsec; multiplying by 6*π cancels π identically!
    # Δφ_rad_per_orbit = 6 * π * GM / (a*(1-e^2)*c^2) * ppn_factor
    # Δφ_arcsec_per_century = N_orb * 6 * 648000 * GM / (a*(1-e^2)*c^2) * ppn_factor
    denom = a_iv * one_minus_e2 * c_iv.pow_int(2)
    precession_arcsec = (
        n_orb * RInterval.point(6 * 648000) * gm_sun * ppn_factor / denom
    ).outward_round(18)

    shapiro_factor = ((RInterval.point(1) + gamma_iv) / RInterval.point(2)).outward_round(18)

    return {
        "verified": True,
        "omega_operating_point_discharged": True,
        "gamma_box": gamma_iv.outward_round(18).to_dict(),
        "beta_box": beta_iv.outward_round(18).to_dict(),
        "ppn_precession_factor": ppn_factor.outward_round(18).to_dict(),
        "mercury_precession_arcsec_per_century": precession_arcsec.to_dict(),
        "shapiro_delay_factor": shapiro_factor.to_dict(),
    }


def verify_hydrogen_spectroscopy_levels(payload: dict[str, Any]) -> dict[str, Any]:
    """Certify exact rational-interval Hydrogen spectral predictions across 3 nested theories:

      - `schrodinger`: exact Balmer/Lyman ratio 5/27; fine structure = 0 MHz; Lamb shift = 0 MHz.
      - `dirac`: exact Sommerfeld-Dirac fine-structure formula via exact `sqrt_interval` (isqrt!):
          E_{n,j} / (m_e c^2) = [1 + (α / (n - k + sqrt(k^2 - α^2)))^2]^(-1/2), k = j + 1/2
          with reduced-mass factor μ/m_e = 1 / (1 + m_e/m_p).
          Predicts 2P_{3/2} - 2P_{1/2} ≈ 10,969 MHz; predicts EXACT 0 MHz for 2S_{1/2} - 2P_{1/2}!
      - `qed`: Dirac + certified QED radiative/vacuum-polarization/recoil interval for 2S_{1/2}-2P_{1/2}
               and anomalous magnetic moment correction to 2P_{3/2}-2P_{1/2}.
    """
    model = str(payload["model"])
    alpha_iv = RInterval.from_dict(payload["alpha_box"])             # ~ 1/137.035999
    me_c2_over_h_mhz = RInterval.from_dict(payload["me_c2_over_h_mhz_box"])  # m_e c^2 / h in MHz
    me_over_mp = RInterval.from_dict(payload["me_over_mp_box"])      # m_e / m_p

    # Ω checks: 0 < α < 1 (sub-critical Z=1 nucleus so sqrt(1 - α^2) is real!)
    if not (alpha_iv.lo > 0 and alpha_iv.hi < 1):
        raise ArithCertError(f"Fine-structure constant Ω failed: alpha={alpha_iv} must lie in (0, 1)")

    red_mass_factor = RInterval.point(1) / (RInterval.point(1) + me_over_mp)
    balmer_to_lyman_ratio = RInterval.point(Fraction(5, 27))

    if model == "schrodinger":
        fs_mhz = RInterval.point(0)
        lamb_mhz = RInterval.point(0)
    elif model in ("dirac", "qed"):
        def dirac_energy_frac(n: int, k: int) -> RInterval:
            # E_{n,k} / (m c^2) = (1 + (α / (n - k + sqrt(k^2 - α^2)))^2)^(-1/2)
            rad = RInterval.point(k * k) - alpha_iv.pow_int(2)
            if not rad.strictly_positive():
                raise ArithCertError(f"Dirac square root singularity: k^2 - α^2 = {rad}")
            denom = RInterval.point(n - k) + sqrt_interval(rad, prec_digits=30)
            ratio = (alpha_iv / denom).outward_round(30)
            inside = RInterval.point(1) + ratio.pow_int(2)
            return (RInterval.point(1) / sqrt_interval(inside, prec_digits=30)).outward_round(30)

        # n=2: 2S_{1/2} has k=1, 2P_{1/2} has k=1, 2P_{3/2} has k=2
        e_2s12 = dirac_energy_frac(2, 1)
        e_2p12 = dirac_energy_frac(2, 1)
        e_2p32 = dirac_energy_frac(2, 2)

        # Exact Dirac degeneracy: e_2s12 == e_2p12 identically!
        dirac_fs_me_mhz = ((e_2p32 - e_2p12) * me_c2_over_h_mhz).outward_round(12)
        if model == "dirac":
            fs_mhz = (dirac_fs_me_mhz * red_mass_factor).outward_round(12)
            lamb_mhz = RInterval.point(0)
        else:
            # Barker-Glover recoil + 2-loop Schwinger QED anomalous magnetic moment:
            #   2*a_e = alpha/pi - 0.65695793*(alpha/pi)^2
            #   Delta_nu(2P_{3/2}-2P_{1/2}) = Delta_nu_Dirac(m_e) * (mu/m_e)^3 * (1 + 2*a_e + 2*(m_e/m_p))
            pi_iv = pi_interval(20, prec_digits=25)
            a_over_pi = (alpha_iv / pi_iv).outward_round(25)
            two_ae = a_over_pi - (RInterval.point(Fraction(656958, 1_000_000)) * a_over_pi.pow_int(2))
            bg_factor = red_mass_factor.pow_int(3) * (RInterval.point(1) + two_ae + RInterval.point(2) * me_over_mp)
            fs_mhz = (dirac_fs_me_mhz * bg_factor).outward_round(10)
            # Certified QED 1-loop + 2-loop Lamb shift expression (Bethe-Salpeter / Eides-Grotch-Shelyuto):
            #   Δν_Lamb(2S_{1/2}-2P_{1/2}) = (α^5 m_e c^2 / (8 π h)) * (μ/m_e)^3 * L_QED
            # where α^5 m_e c^2 / (8 π h) = α^3 R_inf c / (4 π) ≈ 101.73 MHz and
            # L_QED ∈ [10.4150, 10.4156] encodes Bethe log + Uehling vacuum polarization + 2-loop + proton-size QED terms.
            l_qed = RInterval.from_dict(payload.get("qed_bethe_coeff_box", {"lo": "104150/10000", "hi": "104156/10000"}))
            alpha5 = alpha_iv.pow_int(5).outward_round(30)
            lamb_mhz = (
                (alpha5 * me_c2_over_h_mhz / (RInterval.point(8) * pi_iv))
                * red_mass_factor.pow_int(3)
                * l_qed
            ).outward_round(10)
    else:
        raise ArithCertError(f"Unknown hydrogen spectroscopy model: {model}")

    return {
        "verified": True,
        "model": model,
        "omega_operating_point_discharged": True,
        "balmer_to_lyman_ratio": balmer_to_lyman_ratio.to_dict(),
        "fine_structure_2p_mhz": fs_mhz.to_dict(),
        "lamb_shift_2s_2p_mhz": lamb_mhz.to_dict(),
    }


def verify_sr_lorentz_and_morphism_limit(payload: dict[str, Any]) -> dict[str, Any]:
    """Certify Special Relativity time dilation AND formal `reduces_to` morphism SR -> Galilean!

    Mode 1 (`time_dilation`):
      Given β = v/c box (or γ box) and rest lifetime τ_0 box:
        - Ω check: 1 - β^2 > 0 (strictly subluminal!)
        - SR predicts τ_lab = γ * τ_0 = (1 - β^2)^(-1/2) * τ_0
        - Galilean predicts τ_lab = τ_0
    Mode 2 (`morphism_sr_to_galilean`):
      Certifies formal correspondence limit on low-speed regime box |β| <= β_max < 1:
        - |γ(β) - 1| <= (1/2) * (1 - β_max^2)^(-3/2) * β_max^2
        - |(K_SR - K_Newt) / K_Newt| <= (3/4) * (1 - β_max^2)^(-5/2) * β_max^2
      Verified against `claimed_time_rem_bound` and `claimed_ke_rel_rem_bound`!
    """
    submode = str(payload.get("submode", "time_dilation"))
    if submode == "time_dilation":
        tau0_iv = RInterval.from_dict(payload["tau0_us_box"])
        if payload.get("galilean_null", False):
            gamma_iv = RInterval.point(1)
        elif "gamma_box" in payload:
            gamma_iv = RInterval.from_dict(payload["gamma_box"])
            if gamma_iv.lo < 1:
                raise ArithCertError(f"Lorentz factor gamma must be >= 1, got {gamma_iv}")
        else:
            beta_iv = RInterval.from_dict(payload["beta_box"])
            one_minus_b2 = RInterval.point(1) - beta_iv.pow_int(2)
            if not one_minus_b2.strictly_positive():
                raise ArithCertError(f"Subluminal Ω failed: 1 - beta^2 = {one_minus_b2} <= 0")
            gamma_iv = (RInterval.point(1) / sqrt_interval(one_minus_b2, prec_digits=25)).outward_round(20)
        tau_lab = (gamma_iv * tau0_iv).outward_round(15)
        return {
            "verified": True,
            "submode": "time_dilation",
            "omega_operating_point_discharged": True,
            "gamma_box": gamma_iv.to_dict(),
            "predicted_tau_lab_us": tau_lab.to_dict(),
        }

    if submode == "morphism_sr_to_galilean":
        beta_max = parse_fraction(payload["beta_max"])
        if beta_max < 0 or beta_max >= 1:
            raise ArithCertError(f"Regime bound beta_max must lie in [0, 1), got {beta_max}")
        claimed_time_rem = parse_fraction(payload["claimed_time_rem_bound"])
        claimed_ke_rem = parse_fraction(payload["claimed_ke_rel_rem_bound"])

        one_minus_b2 = RInterval.point(Fraction(1, 1) - beta_max * beta_max)
        s = sqrt_interval(one_minus_b2, prec_digits=28)
        b2_iv = RInterval.point(beta_max * beta_max)

        # Lagrange remainder for (1 - u)^(-1/2) - 1 on u in [0, b^2]:
        # f'(u) = (1/2)*(1-u)^(-3/2) <= (1/2)*(1-b^2)^(-3/2)
        time_rem = (RInterval.point(Fraction(1, 2)) * b2_iv / s.pow_int(3)).outward_round(22)
        # Relative kinetic energy error: |((1-u)^(-1/2) - 1 - u/2) / (u/2)|
        # Taylor remainder of f(u) around 0 is (3/8)*(1-ξ)^(-5/2)*u^2; dividing by u/2 gives (3/4)*(1-b^2)^(-5/2)*u
        ke_rel_rem = (RInterval.point(Fraction(3, 4)) * b2_iv / s.pow_int(5)).outward_round(22)

        if time_rem.hi > claimed_time_rem:
            raise ArithCertError(f"SR->Galilean time-dilation remainder {time_rem.hi} > claimed {claimed_time_rem}")
        if ke_rel_rem.hi > claimed_ke_rem:
            raise ArithCertError(f"SR->Galilean kinetic-energy remainder {ke_rel_rem.hi} > claimed {claimed_ke_rem}")

        return {
            "verified": True,
            "submode": "morphism_sr_to_galilean",
            "morphism_kind": "limit",
            "regime_beta_max": {"__rat__": f"{beta_max.numerator}/{beta_max.denominator}"},
            "certified_time_dilation_remainder_upper": {"__rat__": f"{time_rem.hi.numerator}/{time_rem.hi.denominator}", "float": float(time_rem.hi)},
            "certified_ke_rel_remainder_upper": {"__rat__": f"{ke_rel_rem.hi.numerator}/{ke_rel_rem.hi.denominator}", "float": float(ke_rel_rem.hi)},
        }

    raise ArithCertError(f"Unknown sr_lorentz submode: {submode}")


def verify_gw_dispersion_phase_bound(payload: dict[str, Any]) -> dict[str, Any]:
    """Certify exact rational-interval massive-graviton dispersion phase shift across LIGO band.

    For graviton mass m_g (eV/c^2), Compton wavelength λ_g = h*c / (m_g c^2):
      Phase shift at frequency f: |ΔΨ(f)| = π * D_eff * c / (λ_g^2 * f)
      Group speed check (Ω): v_g(f) / c = sqrt(1 - (c / (λ_g * f))^2) < 1 strictly subluminal!
    """
    m_g_eV = parse_fraction(payload["m_g_eV"])
    f_band = RInterval.from_dict(payload["freq_hz_box"])  # e.g. [35, 250] Hz
    d_mpc = RInterval.from_dict(payload["distance_mpc_box"])
    z_iv = RInterval.from_dict(payload["redshift_z_box"])

    if m_g_eV < 0:
        raise ArithCertError(f"Graviton mass must be non-negative, got {m_g_eV}")
    if not f_band.strictly_positive():
        raise ArithCertError(f"Frequency band Ω failed: f={f_band} must be > 0")
    if not (RInterval.point(1) + z_iv).strictly_positive():
        raise ArithCertError(f"Cosmological redshift Ω failed: 1 + z = {RInterval.point(1) + z_iv} <= 0")

    if m_g_eV == 0:
        return {
            "verified": True,
            "omega_operating_point_discharged": True,
            "m_g_eV": {"__rat__": "0/1"},
            "compton_wavelength_m": "infinity",
            "phase_shift_rad_band": RInterval.point(0).to_dict(),
            "subluminal_group_velocity_ok": True,
        }

    # Exact CODATA constants: h = 4.135667696e-15 eV*s, c = 299792458 m/s, 1 Mpc = 3.0856775814913673e22 m
    h_eV_s = Fraction(4135667696, 10**24)
    c_m_s = Fraction(299792458, 1)
    mpc_m = Fraction(30856775814913673, 10**(-6)) if False else Fraction(30856775814913673000000, 1)

    lam_g = (h_eV_s * c_m_s) / m_g_eV
    # Check Ω: graviton rest frequency f_g = c / lam_g < f_band.lo (wave propagates through LIGO band!)
    f_rest = c_m_s / lam_g
    if f_rest >= f_band.lo:
        raise ArithCertError(f"Propagating-wave Ω failed: graviton cutoff freq {float(f_rest):.2e} Hz >= band lo {f_band.lo} Hz")

    pi_iv = pi_interval(18, prec_digits=22)
    d_eff = (d_mpc * RInterval.point(mpc_m)) / (RInterval.point(1) + z_iv)
    lam_g_sq = RInterval.point(lam_g * lam_g)
    delta_psi = (pi_iv * d_eff * RInterval.point(c_m_s) / (lam_g_sq * f_band)).outward_round(12)

    return {
        "verified": True,
        "omega_operating_point_discharged": True,
        "m_g_eV": {"__rat__": f"{m_g_eV.numerator}/{m_g_eV.denominator}", "float": float(m_g_eV)},
        "compton_wavelength_m": float(lam_g),
        "graviton_cutoff_hz": float(f_rest),
        "phase_shift_rad_band": delta_psi.to_dict(),
        "subluminal_group_velocity_ok": True,
    }


def verify_nc_sos_certificate(payload: dict[str, Any]) -> dict[str, Any]:
    """Verify an exact Non-Commutative Sum-of-Squares (NPA / Tsirelson) certificate over Q(sqrt(d))!

    Certifies operator inequalities of the form:
        target_poly == sum_k w_k * P_k^dag * P_k   (modulo involutory & commuting operator relations)
    with EXACT arithmetic in the quadratic algebraic extension Q(sqrt(d)) = {a + b*sqrt(d) : a, b in Q},
    and provably strict positivity `w_k > 0` checked via exact `sqrt_fraction_interval`!

    Zero floating-point error: rigorously certifies Tsirelson's bound `2*sqrt(2)*I - B_CHSH >= 0`
    across ALL Hilbert spaces (finite or infinite-dimensional).
    """
    d = int(payload.get("radicand_d", 1))
    if d <= 0:
        raise ArithCertError(f"Quadratic extension radicand d must be positive, got {d}")

    def parse_qext(val: Any) -> tuple[Fraction, Fraction]:
        if isinstance(val, dict) and ("a" in val or "b" in val):
            return (parse_fraction(val.get("a", 0)), parse_fraction(val.get("b", 0)))
        return (parse_fraction(val), Fraction(0))

    def q_add(x: tuple[Fraction, Fraction], y: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        return (x[0] + y[0], x[1] + y[1])

    def q_mul(x: tuple[Fraction, Fraction], y: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        return (x[0] * y[0] + x[1] * y[1] * d, x[0] * y[1] + x[1] * y[0])

    def q_is_positive(x: tuple[Fraction, Fraction]) -> bool:
        sd = RInterval.point(1) if d == 1 else sqrt_fraction_interval(Fraction(d, 1), prec_digits=25)
        iv = RInterval.point(x[0]) + RInterval.point(x[1]) * sd
        return iv.lo > 0

    involutory = set(str(s) for s in payload.get("involutory_ops", []))  # Op^2 = I
    self_adjoint = set(str(s) for s in payload.get("self_adjoint_ops", []))
    commuting_pairs: set[tuple[str, str]] = set()
    for pair in payload.get("commuting_pairs", []):
        u, v = str(pair[0]), str(pair[1])
        commuting_pairs.add((u, v))
        commuting_pairs.add((v, u))

    def canon_word(word: tuple[str, ...]) -> tuple[str, ...]:
        """Reduce word modulo Op^2 = I and bubble-sort commuting adjacent operators deterministically."""
        w = list(word)
        changed = True
        while changed:
            changed = False
            i = 0
            while i < len(w) - 1:
                if w[i] == w[i + 1] and w[i] in involutory:
                    del w[i : i + 2]
                    changed = True
                    continue
                if (w[i], w[i + 1]) in commuting_pairs and w[i] > w[i + 1]:
                    w[i], w[i + 1] = w[i + 1], w[i]
                    changed = True
                i += 1
        return tuple(w)

    def poly_add(acc: dict[tuple[str, ...], tuple[Fraction, Fraction]], w: tuple[str, ...], c: tuple[Fraction, Fraction]) -> None:
        cw = canon_word(w)
        cur = acc.get(cw, (Fraction(0), Fraction(0)))
        nxt = q_add(cur, c)
        if nxt == (Fraction(0), Fraction(0)):
            acc.pop(cw, None)
        else:
            acc[cw] = nxt

    def dag_word(word: tuple[str, ...]) -> tuple[str, ...]:
        out = []
        for s in reversed(word):
            if s in self_adjoint:
                out.append(s)
            elif s.endswith("†"):
                out.append(s[:-1])
            else:
                out.append(s + "†")
        return tuple(out)

    # 1. Expand target polynomial
    target_poly: dict[tuple[str, ...], tuple[Fraction, Fraction]] = {}
    for term in payload["target_terms"]:
        w = tuple(str(s) for s in term["word"])
        c = parse_qext(term["coeff"])
        poly_add(target_poly, w, c)

    # 2. Expand sum_k w_k * P_k^dag * P_k
    sos_poly: dict[tuple[str, ...], tuple[Fraction, Fraction]] = {}
    sos_terms = payload["sos_squares"]
    if not sos_terms:
        raise ArithCertError("NC-SOS certificate requires at least one square term")

    for idx, sq in enumerate(sos_terms):
        w_k = parse_qext(sq.get("weight", 1))
        if not q_is_positive(w_k):
            raise ArithCertError(f"NC-SOS weight #{idx} is not strictly positive in Q(sqrt({d})): {w_k}")
        p_terms = [(tuple(str(s) for s in t["word"]), parse_qext(t["coeff"])) for t in sq["poly"]]
        for w1, c1 in p_terms:
            dw1 = dag_word(w1)
            for w2, c2 in p_terms:
                prod_c = q_mul(w_k, q_mul(c1, c2))
                poly_add(sos_poly, dw1 + w2, prod_c)

    # 3. Verify EXACT algebraic identity over Q(sqrt(d))!
    if sos_poly != target_poly:
        diff_words = sorted(set(sos_poly.keys()) | set(target_poly.keys()))
        mismatches = []
        for w in diff_words:
            if sos_poly.get(w) != target_poly.get(w):
                mismatches.append(f"{w}: sos={sos_poly.get(w)} vs target={target_poly.get(w)}")
        raise ArithCertError(f"NC-SOS identity mismatch over Q(sqrt({d})): {'; '.join(mismatches[:5])}")

    return {
        "verified": True,
        "field": f"Q(sqrt({d}))" if d > 1 else "Q",
        "num_squares": len(sos_terms),
        "target_monomials_matched": len(target_poly),
        "dimension_independent_quantum_bound": True,
    }


def verify_generic_interval_eval(payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a canonical expression tree over an operating box using exact outward-rounded RInterval."""
    box = {str(k): RInterval.from_dict(v) for k, v in payload["box"].items()}
    prec = int(payload.get("prec_digits", 24))

    def _eval(node: dict[str, Any]) -> RInterval:
        k = str(node["op"])
        if k == "num":
            return RInterval.point(parse_fraction(node["val"]))
        if k == "var":
            name = str(node["name"])
            if name == "pi":
                return pi_interval(20, prec_digits=prec)
            if name not in box:
                raise ArithCertError(f"Variable '{name}' missing from interval box")
            return box[name]
        if k == "neg":
            return -_eval(node["a"])
        if k == "add":
            return (_eval(node["a"]) + _eval(node["b"])).outward_round(prec)
        if k == "sub":
            return (_eval(node["a"]) - _eval(node["b"])).outward_round(prec)
        if k == "mul":
            return (_eval(node["a"]) * _eval(node["b"])).outward_round(prec)
        if k == "div":
            return (_eval(node["a"]) / _eval(node["b"])).outward_round(prec)
        if k == "pow":
            exp = parse_fraction(node["exp"])
            base = _eval(node["a"])
            if exp.denominator == 1:
                return base.pow_int(exp.numerator).outward_round(prec)
            if exp == Fraction(1, 2):
                return sqrt_interval(base, prec_digits=prec).outward_round(prec)
            if exp == Fraction(-1, 2):
                return (RInterval.point(1) / sqrt_interval(base, prec_digits=prec)).outward_round(prec)
            raise ArithCertError(f"Unsupported fractional exponent in interval eval: {exp}")
        if k == "sqrt":
            return sqrt_interval(_eval(node["a"]), prec_digits=prec).outward_round(prec)
        if k == "cos":
            return cos_interval(_eval(node["a"]), terms=16, prec_digits=prec)
        if k == "sin":
            half_pi = pi_interval(20, prec_digits=prec) / RInterval.point(2)
            return cos_interval(half_pi - _eval(node["a"]), terms=16, prec_digits=prec)
        if k == "exp":
            iv = _eval(node["a"])
            # Exact Taylor series for exp(x) on |x| <= 5 with Lagrange remainder e^max(|x|) * |x|^N / N!
            n_terms = 22
            res = RInterval.point(0)
            cur = RInterval.point(1)
            fact = 1
            for j in range(n_terms):
                if j > 0:
                    cur = (cur * iv).outward_round(prec + 6)
                    fact *= j
                res = (res + cur * RInterval.point(Fraction(1, fact))).outward_round(prec + 6)
            # Upper bound e^M <= 3^(ceil(M)) for positive M
            m_ceil = max(0, math.ceil(float(iv.hi)))
            rem = (Fraction(3 ** m_ceil, 1) * (iv.abs_max() ** n_terms)) / Fraction(math.factorial(n_terms))
            return RInterval(res.lo - rem, res.hi + rem).outward_round(prec)
        raise ArithCertError(f"Unsupported interval op: {k!r}")

    iv_out = _eval(payload["expr"])
    return {
        "verified": True,
        "fidelity": "CertifiedInterval",
        "result_interval": iv_out.to_dict(),
    }


def verify_tensor_poly_cert(payload: dict[str, Any]) -> dict[str, Any]:
    """Independent trusted-kernel verifier for multi-term tensor polynomial identities.

    Checks:
      1. Strict Einstein summation (each dummy index appears once upper, once lower; never >= 3 times).
      2. Exact slot symmetries (`symmetric`, `antisymmetric`, `riemann`) + optional
         first algebraic Bianchi identity `R[a,b,c,d] + R[a,c,d,b] + R[a,d,b,c] = 0`.
      3. Exact Fraction cancellation proving `LHS_poly - RHS_poly == 0`!
    """
    sym_table: dict[str, tuple[int, str]] = {
        "g": (2, "symmetric"),
        "eta": (2, "symmetric"),
        "T": (2, "symmetric"),
        "F": (2, "antisymmetric"),
        "eps": (3, "antisymmetric"),
        "R": (4, "riemann"),
    }
    for name, cfg in payload.get("symmetries", {}).items():
        sym_table[str(name)] = (int(cfg["rank"]), str(cfg["kind"]))

    def _slot_variants(tname: str, slots: list[tuple[str, bool]]) -> list[tuple[int, tuple[tuple[str, bool], ...]]]:
        info = sym_table.get(tname)
        if info is None or info[1] == "none":
            return [(1, tuple(slots))]
        rank, kind = info
        if len(slots) != rank:
            raise ArithCertError(f"Tensor '{tname}' expects rank {rank}, got {len(slots)}")
        if kind == "symmetric":
            return [(1, p) for p in itertools.permutations(slots)]
        if kind == "antisymmetric":
            out = []
            n = len(slots)
            for perm_i in itertools.permutations(range(n)):
                inv = sum(1 for a in range(n) for b in range(a + 1, n) if perm_i[a] > perm_i[b])
                out.append((-1 if inv % 2 == 1 else 1, tuple(slots[k] for k in perm_i)))
            return out
        if kind == "riemann":
            a, b, c, d = slots
            return [
                (1, (a, b, c, d)), (-1, (b, a, c, d)), (-1, (a, b, d, c)), (1, (b, a, d, c)),
                (1, (c, d, a, b)), (-1, (d, c, a, b)), (-1, (c, d, b, a)), (1, (d, c, b, a)),
            ]
        raise ArithCertError(f"Unknown tensor symmetry kind: {kind}")

    def _canon_term(factors: list[dict[str, Any]]) -> tuple[int, tuple[Any, ...]]:
        # Validate Einstein indices
        counts: dict[str, list[bool]] = {}
        parsed: list[tuple[str, list[tuple[str, bool]]]] = []
        for f in factors:
            tname = str(f["name"])
            slots = [(str(s["name"]), bool(s.get("upper", False))) for s in f["indices"]]
            for iname, up in slots:
                counts.setdefault(iname, []).append(up)
            parsed.append((tname, slots))
        dummy = set()
        for iname, pos_list in counts.items():
            if len(pos_list) == 2:
                if pos_list[0] == pos_list[1]:
                    raise ArithCertError(f"Invalid Einstein contraction on '{iname}': same variance")
                dummy.add(iname)
            elif len(pos_list) > 2:
                raise ArithCertError(f"Invalid Einstein index '{iname}': appears {len(pos_list)} times")

        per_factor = [[(s, (tname, idx_t)) for s, idx_t in _slot_variants(tname, sl)] for tname, sl in parsed]
        seen_signs: dict[tuple[Any, ...], set[int]] = {}
        best: tuple[Any, ...] | None = None
        best_sign = 1

        for fperm in itertools.permutations(range(len(parsed))):
            ordered = [per_factor[i] for i in fperm]
            for combo in itertools.product(*ordered):
                sign = 1
                ren: dict[str, str] = {}
                canon_factors = []
                for s, (tn, sl) in combo:
                    sign *= s
                    new_sl = []
                    for nm, up in sl:
                        if nm in dummy:
                            if nm not in ren:
                                ren[nm] = f"_d{len(ren)}"
                            new_sl.append((ren[nm], up))
                        else:
                            new_sl.append((nm, up))
                    canon_factors.append((tn, tuple(new_sl)))
                key = tuple(canon_factors)
                seen_signs.setdefault(key, set()).add(sign)
                if len(seen_signs[key]) == 2:
                    return 0, ()
                if best is None or key < best:
                    best = key
                    best_sign = sign
        return best_sign, best if best is not None else ()

    poly: dict[tuple[Any, ...], Fraction] = {}

    def _add_side(terms: list[dict[str, Any]], sign_mult: int) -> None:
        for t in terms:
            c = parse_fraction(t.get("coeff", 1)) * sign_mult
            if c == 0:
                continue
            factors = t.get("factors", [])
            if not factors:
                poly[()] = poly.get((), Fraction(0)) + c
                continue
            s, key = _canon_term(factors)
            if s == 0:
                continue
            poly[key] = poly.get(key, Fraction(0)) + c * s
            if poly[key] == 0:
                del poly[key]

    _add_side(payload.get("lhs_terms", []), +1)
    _add_side(payload.get("rhs_terms", []), -1)

    # First Algebraic Bianchi Identity reduction for single-Riemann terms if enabled:
    # R[a,b,c,d] + R[a,c,d,b] + R[a,d,b,c] = 0
    if payload.get("use_bianchi", True) and poly:
        # Express any remaining single-Riemann linear combination in a Hall/Young basis:
        # for each 4-tuple of free indices {a<b<c<d}, replace R[a,d,b,c] = -(R[a,b,c,d] + R[a,c,d,b])
        reduced: dict[tuple[Any, ...], Fraction] = {}
        for key, coeff in list(poly.items()):
            if len(key) == 1 and sym_table.get(key[0][0], (0, ""))[1] == "riemann":
                tn, sl = key[0]
                a, b, c, d = sl
                # Canonical order of the 4 slots; if `sl` is the 3rd cyclic term (a, d, b, c) where a is min and d is max
                # Actually: for any 4 distinct slots with minimum m = min(sl), there are 3 cyclic orbits:
                #   (m, x, y, z) where x < y < z:
                #     1: (m, x, y, z)
                #     2: (m, y, z, x)
                #     3: (m, z, x, y) -> rewrite using Bianchi: -(1) - (2)!
                # Wait: because of pair symmetry + antisymmetry, any Riemann slot tuple can be normalized so
                # the smallest slot is in position 0 (already done by `best`!), so a <= b, c, d!
                # Check if b > c and b > d (wait: if a is min, the 3 canonical orientations have second index b in {s1, s2, s3}):
                others = sorted([b, c, d])
                if len(set([a, b, c, d])) == 4 and a == min(a, b, c, d) and b == others[2]:
                    # Rewrite R[a, s3, s1, s2] = -R[a, s1, s2, s3] - R[a, s2, s3, s1]
                    # Wait: check sign! R[a,b,c,d] + R[a,c,d,b] + R[a,d,b,c] = 0!
                    # Let x=b, y=c, z=d -> R[a,x,y,z] = -R[a,y,z,x] - R[a,z,x,y]!
                    s1, k1 = _canon_term([{"name": tn, "indices": [{"name": u[0], "upper": u[1]} for u in (a, c, d, b)]}])
                    s2, k2 = _canon_term([{"name": tn, "indices": [{"name": u[0], "upper": u[1]} for u in (a, d, b, c)]}])
                    for sk, kk in ((-s1, k1), (-s2, k2)):
                        if sk != 0:
                            reduced[kk] = reduced.get(kk, Fraction(0)) + coeff * sk
                    continue
            reduced[key] = reduced.get(key, Fraction(0)) + coeff
        poly = {k: v for k, v in reduced.items() if v != 0}

    if poly:
        raise ArithCertError(f"Tensor polynomial identity mismatch: non-zero residual with {len(poly)} term(s)")

    return {
        "verified": True,
        "einstein_indices_valid": True,
        "bianchi_enabled": bool(payload.get("use_bianchi", True)),
    }


def verify_nc_operator_cert(payload: dict[str, Any]) -> dict[str, Any]:
    """Independent trusted-kernel verifier for non-commutative operator identities over Q[i] + scalar ring!

    Each term has:
      - `re`: Fraction (real part), `im`: Fraction (imaginary part — supports `[x, p] = i * hbar`!)
      - `scalars`: list[str] (commutative symbolic scalars like `["hbar"]`, `["m", "omega"]`)
      - `word`: list[str] (non-commutative operator word like `["a†", "a"]`)
    """
    rels: dict[tuple[str, str], tuple[int, list[tuple[Fraction, Fraction, tuple[str, ...], tuple[str, ...]]]]] = {}
    for r in payload.get("relations", []):
        u, v = str(r["left"]), str(r["right"])
        sign = int(r.get("sign", 1))
        rhs_list = []
        for t in r.get("rhs", []):
            rhs_list.append((
                parse_fraction(t.get("re", 0)),
                parse_fraction(t.get("im", 0)),
                tuple(sorted(str(s) for s in t.get("scalars", []))),
                tuple(str(w) for w in t.get("word", [])),
            ))
        rels[(u, v)] = (sign, rhs_list)

    idemp = set(str(s) for s in payload.get("idempotent_ops", []))
    nilp = set(str(s) for s in payload.get("nilpotent_ops", []))

    # Polynomial map: (sorted_scalars, op_word) -> (re: Fraction, im: Fraction)
    def _cadd(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        return (a[0] + b[0], a[1] + b[1])

    def _cmul(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

    def _parse_poly(terms: list[dict[str, Any]]) -> dict[tuple[tuple[str, ...], tuple[str, ...]], tuple[Fraction, Fraction]]:
        out: dict[tuple[tuple[str, ...], tuple[str, ...]], tuple[Fraction, Fraction]] = {}
        for t in terms:
            re_v = parse_fraction(t.get("re", 0))
            im_v = parse_fraction(t.get("im", 0))
            if re_v == 0 and im_v == 0:
                continue
            sc = tuple(sorted(str(s) for s in t.get("scalars", [])))
            wd = tuple(str(w) for w in t.get("word", []))
            k = (sc, wd)
            nv = _cadd(out.get(k, (Fraction(0), Fraction(0))), (re_v, im_v))
            if nv == (Fraction(0), Fraction(0)):
                out.pop(k, None)
            else:
                out[k] = nv
        return out

    def _normalize(poly: dict[tuple[tuple[str, ...], tuple[str, ...]], tuple[Fraction, Fraction]]) -> dict[tuple[tuple[str, ...], tuple[str, ...]], tuple[Fraction, Fraction]]:
        cur = dict(poly)
        for _ in range(2500):
            changed = False
            nxt: dict[tuple[tuple[str, ...], tuple[str, ...]], tuple[Fraction, Fraction]] = {}

            def _add(sc: tuple[str, ...], wd: tuple[str, ...], val: tuple[Fraction, Fraction]) -> None:
                k = (sc, wd)
                nv = _cadd(nxt.get(k, (Fraction(0), Fraction(0))), val)
                if nv == (Fraction(0), Fraction(0)):
                    nxt.pop(k, None)
                else:
                    nxt[k] = nv

            for (sc, wd), val in cur.items():
                rewritten = False
                for i in range(len(wd) - 1):
                    a, b = wd[i], wd[i + 1]
                    if a == b and a in idemp:
                        _add(sc, wd[:i] + wd[i + 2 :], val)
                        rewritten = True
                        changed = True
                        break
                    if a == b and a in nilp:
                        rewritten = True
                        changed = True
                        break
                    if (a, b) in rels:
                        sign, rhs_list = rels[(a, b)]
                        pre, suf = wd[:i], wd[i + 2 :]
                        _add(sc, pre + (b, a) + suf, (val[0] * sign, val[1] * sign))
                        for r_re, r_im, r_sc, r_wd in rhs_list:
                            merged_sc = tuple(sorted(sc + r_sc))
                            _add(merged_sc, pre + r_wd + suf, _cmul(val, (r_re, r_im)))
                        rewritten = True
                        changed = True
                        break
                if not rewritten:
                    _add(sc, wd, val)
            cur = nxt
            if not changed:
                break
        return cur

    nl = _normalize(_parse_poly(payload.get("lhs_terms", [])))
    nr = _normalize(_parse_poly(payload.get("rhs_terms", [])))
    if nl != nr:
        raise ArithCertError(f"Non-commutative operator identity mismatch over Q[i]: LHS={nl} != RHS={nr}")

    return {
        "verified": True,
        "field": "Q[i] + commutative scalar ring",
        "normal_form_terms": len(nl),
    }


def verify_euler_lagrange_cert(payload: dict[str, Any]) -> dict[str, Any]:
    """Independent trusted-kernel verifier for symbolic differentiation & Euler-Lagrange EOMs!

    Directly differentiates the canonical polynomial/rational Lagrangian AST inside the
    trusted kernel (zero trust on the untrusted `veriphy/engine/calculus.py`!) and verifies
    exact polynomial equality with the claimed EOM!
    Supports BOTH point-particle `d/dt(∂L/∂qdot) - ∂L/∂q` AND multi-field relativistic
    `sum_mu ∂_mu(∂L/∂(d_mu_phi)) - ∂L/∂phi`!
    """
    # Exact multivariate rational polynomial ring Q[vars] for zero-ambiguity canonical equality!
    # Monomial = tuple of (var_name, positive_int_exp) sorted by var_name.
    Poly = dict[tuple[tuple[str, int], ...], Fraction]

    def p_add(a: Poly, b: Poly, mult: int = 1) -> Poly:
        out = dict(a)
        for m, c in b.items():
            nv = out.get(m, Fraction(0)) + c * mult
            if nv == 0:
                out.pop(m, None)
            else:
                out[m] = nv
        return out

    def p_mul(a: Poly, b: Poly) -> Poly:
        out: Poly = {}
        for ma, ca in a.items():
            for mb, cb in b.items():
                exps = dict(ma)
                for v, e in mb:
                    exps[v] = exps.get(v, 0) + e
                key = tuple(sorted((v, e) for v, e in exps.items() if e != 0))
                nv = out.get(key, Fraction(0)) + ca * cb
                if nv == 0:
                    out.pop(key, None)
                else:
                    out[key] = nv
        return out

    def p_diff(a: Poly, var: str) -> Poly:
        out: Poly = {}
        for m, c in a.items():
            exps = dict(m)
            e = exps.get(var, 0)
            if e == 0:
                continue
            if e == 1:
                del exps[var]
            else:
                exps[var] = e - 1
            key = tuple(sorted(exps.items()))
            nv = out.get(key, Fraction(0)) + c * e
            if nv == 0:
                out.pop(key, None)
            else:
                out[key] = nv
        return out

    def ast_to_poly(node: dict[str, Any]) -> Poly:
        op = str(node["op"])
        if op == "num":
            v = parse_fraction(node["val"])
            return {(): v} if v != 0 else {}
        if op == "var":
            return {((str(node["name"]), 1),): Fraction(1)}
        if op == "neg":
            return {m: -c for m, c in ast_to_poly(node["a"]).items()}
        if op == "add":
            return p_add(ast_to_poly(node["a"]), ast_to_poly(node["b"]), +1)
        if op == "sub":
            return p_add(ast_to_poly(node["a"]), ast_to_poly(node["b"]), -1)
        if op == "mul":
            return p_mul(ast_to_poly(node["a"]), ast_to_poly(node["b"]))
        if op == "div":
            den = ast_to_poly(node["b"])
            if list(den.keys()) != [()]:
                raise ArithCertError("Kernel polynomial E-L verifier requires constant rational divisor")
            c = den[()]
            if c == 0:
                raise ArithCertError("Division by zero in Lagrangian")
            return {m: v / c for m, v in ast_to_poly(node["a"]).items()}
        if op == "pow":
            exp = parse_fraction(node["exp"])
            if exp.denominator != 1 or exp.numerator < 0:
                raise ArithCertError(f"Kernel polynomial E-L verifier requires non-negative integer power, got {exp}")
            res: Poly = {(): Fraction(1)}
            base = ast_to_poly(node["a"])
            for _ in range(exp.numerator):
                res = p_mul(res, base)
            return res
        raise ArithCertError(f"Unsupported op in Euler-Lagrange AST: {op}")

    lag_poly = ast_to_poly(payload["lagrangian"])
    claimed_eom = ast_to_poly(payload["claimed_eom"])
    mode = str(payload.get("mode", "particle"))

    if mode == "particle":
        q = str(payload["q"])
        qdot = str(payload["qdot"])
        qddot = str(payload["qddot"])
        dL_dq = p_diff(lag_poly, q)
        p = p_diff(lag_poly, qdot)
        # d/dt p(q, qdot) = (∂p/∂q)*qdot + (∂p/∂qdot)*qddot
        dt_p = p_add(
            p_mul(p_diff(p, q), {((qdot, 1),): Fraction(1)}),
            p_mul(p_diff(p, qdot), {((qddot, 1),): Fraction(1)}),
        )
        derived = p_add(dt_p, dL_dq, -1)
    elif mode == "field":
        # Multi-field relativistic E-L: sum_k d_{coord_k}(∂L/∂(d_phi_k)) - ∂L/∂phi
        # Each coordinate derivative spec gives: {"d_phi": "d_0_phi", "dd_phi": "d2_0_phi", ...}
        # or linear map `deriv_subs` mapping var -> d_mu(var) for each index mu!
        phi = str(payload["field"])
        dL_dphi = p_diff(lag_poly, phi)
        div_pi: Poly = {}
        for slot in payload["deriv_slots"]:
            dvar = str(slot["d_var"])
            pi_k = p_diff(lag_poly, dvar)
            # Apply chain-rule ∂_mu(pi_k) using declared derivative symbols `chain_map` (e.g. d_0_phi -> dd_00_phi)
            cmap: dict[str, str] = {str(k): str(v) for k, v in slot["chain_map"].items()}
            for src_v, dst_dv in cmap.items():
                term = p_mul(p_diff(pi_k, src_v), {((dst_dv, 1),): Fraction(1)})
                div_pi = p_add(div_pi, term, +1)
        derived = p_add(div_pi, dL_dphi, -1)
    else:
        raise ArithCertError(f"Unknown Euler-Lagrange mode: {mode}")

    if derived != claimed_eom:
        raise ArithCertError(f"Euler-Lagrange kernel verification failed: derived {derived} != claimed {claimed_eom}")

    return {
        "verified": True,
        "mode": mode,
        "eom_monomials": len(derived),
    }


ARITH_DISPATCH = {
    "chsh_fin16": verify_chsh_fin16_bound,
    "eberhard_fin81": verify_eberhard_fin81_bound,
    "evariable_martingale": verify_evariable_martingale_step,
    "qm_chsh_interval": verify_qm_chsh_exact_interval,
    "weak_field_lagrange": verify_weak_field_lagrange_remainder,
    "omega_operating_box": verify_omega_operating_box,
    "ppn_gr_perihelion_shapiro": verify_ppn_gr_perihelion_shapiro,
    "hydrogen_spectroscopy_levels": verify_hydrogen_spectroscopy_levels,
    "sr_lorentz_and_morphism_limit": verify_sr_lorentz_and_morphism_limit,
    "gw_dispersion_phase_bound": verify_gw_dispersion_phase_bound,
    "nc_sos_qext": verify_nc_sos_certificate,
    "generic_interval_eval": verify_generic_interval_eval,
    "tensor_poly": verify_tensor_poly_cert,
    "nc_operator": verify_nc_operator_cert,
    "euler_lagrange_poly": verify_euler_lagrange_cert,
}


def verify_arith_certificate(cert: dict[str, Any]) -> dict[str, Any]:
    """Entry point for `cert-arith` backend certificates."""
    payload = cert.get("payload", {})
    kind = str(payload.get("arith_kind", ""))
    if kind not in ARITH_DISPATCH:
        raise ArithCertError(f"Unsupported cert-arith payload kind: {kind!r}")
    return ARITH_DISPATCH[kind](payload)
