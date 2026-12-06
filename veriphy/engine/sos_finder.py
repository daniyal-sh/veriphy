"""Automated Sum-of-Squares (SOS) Certificate Finder with Peyrl-Parrilo Rational Rounding.

Untrusted search engine that AUTOMATICALLY DISCOVERS exact rational Sum-of-Squares
proofs for nonnegative univariate polynomials p(x) = sum_{k=0}^{2d} c_k x^k >= 0:
  1. Solves the Gram-matrix PSD feasibility problem (`Q >= 0`, `sum_{i+j=k} Q_{ij} = c_k`)
     via interior-point log-det barrier optimization (`scipy.optimize.minimize`).
  2. Projects and rounds `Q` onto the EXACT rational affine subspace `sum_{i+j=k} Q_{ij} = c_k`
     (Peyrl & Parrilo, TCS 2008).
  3. Computes an exact `Fraction` LDL^T factorization `Q_rat = L * diag(D) * L^T` verifying
     all pivots `D_k > 0`.
  4. Emits a canonical `veriphy.cert.v1` `nc_sos_qext` certificate checked independently by
     BOTH Python `veriphy_kernel` AND Rust `veriphy-kernel-rs`!
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
from scipy.optimize import minimize


def _exact_rational_ldlt(mat: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[Fraction]] | None:
    """Exact Fraction LDL^T decomposition of a symmetric matrix; returns None if not strictly PD."""
    n = len(mat)
    L = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    D = [Fraction(0) for _ in range(n)]

    for j in range(n):
        s = sum(L[j][k] * L[j][k] * D[k] for k in range(j))
        dj = mat[j][j] - s
        if dj <= 0:
            return None
        D[j] = dj
        for i in range(j + 1, n):
            s2 = sum(L[i][k] * L[j][k] * D[k] for k in range(j))
            L[i][j] = (mat[i][j] - s2) / dj
    return L, D


def find_univariate_sos_certificate(
    coeffs: list[Fraction | int | str],
    *,
    var_name: str = "x",
    claim_id: str = "auto_sos_cert",
    round_denom: int = 10_000,
) -> dict[str, Any]:
    """Discover an exact rational SOS proof `p(x) = sum_k w_k * P_k(x)^2 >= 0` and emit a kernel cert!

    `coeffs` are in ascending degree order: `[c_0, c_1, ..., c_{2d}]` representing
    `p(x) = c_0 + c_1*x + ... + c_{2d}*x^(2d)`.
    """
    c_rat = [Fraction(c) if not isinstance(c, Fraction) else c for c in coeffs]
    deg = len(c_rat) - 1
    if deg < 0 or deg % 2 != 0:
        raise ValueError(f"SOS polynomial must have even degree >= 0, got degree {deg}")
    d = deg // 2
    m = d + 1  # Gram matrix size (m x m)

    # Free affine parameters: for each antidiagonal s = i + j in 0..2d,
    # pairs (i, j) with i < j are free, and one representative determines the rest so sum_{i+j=s} Q_{ij} = c_s!
    # Specifically, parameterize off-diagonal entries (i, j) with i < j and i + j = s:
    #   - If s is even (s = 2k): diagonal Q_{k,k} = c_{2k} - 2 * sum_{i < k} Q_{i, 2k-i}
    #   - If s is odd (s = 2k+1): Q_{k, k+1} = c_{2k+1}/2 - sum_{i < k} Q_{i, 2k+1-i}
    free_pairs: list[tuple[int, int]] = []
    for i in range(m):
        for j in range(i + 1, m):
            s = i + j
            if s % 2 == 1 and j == i + 1:
                continue  # determined by odd-sum affine constraint!
            free_pairs.append((i, j))

    c_float = [float(x) for x in c_rat]

    def build_gram_float(params: np.ndarray) -> np.ndarray:
        Q = np.zeros((m, m), dtype=np.float64)
        for idx, (i, j) in enumerate(free_pairs):
            Q[i, j] = Q[j, i] = params[idx]
        for s in range(2 * d + 1):
            if s % 2 == 0:
                k = s // 2
                off_sum = sum(2.0 * Q[i, s - i] for i in range(max(0, s - d), k))
                Q[k, k] = c_float[s] - off_sum
            else:
                k = s // 2
                off_sum = sum(2.0 * Q[i, s - i] for i in range(max(0, s - d), k))
                Q[k, k + 1] = Q[k + 1, k] = 0.5 * (c_float[s] - off_sum)
        return Q

    # Maximize minimum eigenvalue / interior PSD barrier (strictly PD Gram matrix!)
    def objective(params: np.ndarray) -> float:
        Q = build_gram_float(params)
        evals = np.linalg.eigvalsh(Q)
        min_ev = float(evals[0])
        if min_ev <= 1e-8:
            # Smooth quadratic penalty pushing all negative eigenvalues positive
            neg = np.minimum(evals - 1e-3, 0.0)
            return 1e6 * float(np.sum(neg * neg)) - 1e3 * min_ev + 1e-3 * float(np.sum(Q * Q))
        # Inside PD cone: maximize log-det (analytic center!) for maximum rounding margin
        return -float(np.sum(np.log(evals))) + 1e-4 * float(np.sum(Q * Q))

    x0 = np.zeros(len(free_pairs), dtype=np.float64)
    if len(free_pairs) > 0:
        res = minimize(objective, x0, method="BFGS", options={"maxiter": 400})
        best_params = res.x
    else:
        best_params = x0

    # Peyrl-Parrilo exact rational projection onto affine constraint subspace!
    Q_rat = [[Fraction(0) for _ in range(m)] for _ in range(m)]
    for idx, (i, j) in enumerate(free_pairs):
        r_val = Fraction(best_params[idx]).limit_denominator(round_denom)
        Q_rat[i][j] = Q_rat[j][i] = r_val

    for s in range(2 * d + 1):
        if s % 2 == 0:
            k = s // 2
            off_sum = sum(2 * Q_rat[i][s - i] for i in range(max(0, s - d), k))
            Q_rat[k][k] = c_rat[s] - off_sum
        else:
            k = s // 2
            off_sum = sum(2 * Q_rat[i][s - i] for i in range(max(0, s - d), k))
            Q_rat[k][k + 1] = Q_rat[k + 1][k] = (c_rat[s] - off_sum) / 2

    fact = _exact_rational_ldlt(Q_rat)
    if fact is None:
        raise ValueError("Polynomial could not be certified as strictly positive-definite SOS")
    L, D = fact

    # Q = L * diag(D) * L^T => m(x)^T Q m(x) = sum_{k=0}^{d} D_k * (sum_{i=k}^{d} L_{i,k} x^i)^2
    sos_squares = []
    for k in range(m):
        poly_terms = []
        for i in range(k, m):
            if L[i][k] != 0:
                poly_terms.append({
                    "word": [var_name] * i,
                    "coeff": {"__rat__": f"{L[i][k].numerator}/{L[i][k].denominator}"},
                })
        sos_squares.append({
            "weight": {"__rat__": f"{D[k].numerator}/{D[k].denominator}"},
            "poly": poly_terms,
        })

    target_terms = [
        {"word": [var_name] * deg_i, "coeff": {"__rat__": f"{c.numerator}/{c.denominator}"}}
        for deg_i, c in enumerate(c_rat)
        if c != 0
    ]

    return {
        "schema_version": "veriphy.cert.v1",
        "backend": "cert-arith",
        "claim_id": claim_id,
        "payload": {
            "arith_kind": "nc_sos_qext",
            "radicand_d": 1,
            "involutory_ops": [],
            "self_adjoint_ops": [var_name],
            "commuting_pairs": [],
            "target_terms": target_terms,
            "sos_squares": sos_squares,
        },
    }
