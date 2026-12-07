"""Channel 4: Statistical Inference, Test Supermartingales, & Multiplicity Ledger.

Implements:
  1. Exact Elkouss-Wehner non-i.i.d. martingale bound for Bell trials (Delft 2015).
  2. Anytime-valid sequential test supermartingales / e-values via Ville's inequality
     (formal-to-statistical bridge directly consuming kernel-verified e-variables).
  3. Composite-null & nuisance-parameter interval tests (noisy Werner QM, EEP redshift).
  4. Forking-Paths Multiplicity Ledger (logs every analysis variant / cut mutation
     and computes Bonferroni + e-value averaged multiplicity corrections).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binom, norm

from veriphy_kernel.canonical import canonical_hash, canonical_json


def elkouss_wehner_pvalue(n_trials: int, k_wins: int, ksi: float) -> float:
    """Exact non-i.i.d. martingale binomial tail bound (Elkouss & Wehner, npj QI 2016; Hensen 2015 SI §N)."""
    if n_trials <= 0:
        return 1.0
    return float(1.0 - binom.cdf(k_wins - 1, n_trials, ksi))


def sequential_supermartingale_eval(
    win_flags: np.ndarray,
    ksi: float,
    bet_fraction: float,
) -> dict[str, Any]:
    """Compute exact test supermartingale M_n = prod_i (1 + λ * (W_i - ξ)) and Ville p-value.

    Valid under ANY non-i.i.d., memory-loophole process where P(W_i = 1 | F_{i-1}) <= ξ.
    """
    n = int(len(win_flags))
    if n == 0:
        return {
            "n_trials": 0,
            "final_e_value": 1.0,
            "max_e_value": 1.0,
            "ville_p_value": 1.0,
            "anytime_ville_p_value": 1.0,
            "bet_fraction": bet_fraction,
            "ksi": ksi,
        }
    factors = 1.0 + bet_fraction * (win_flags.astype(np.float64) - ksi)
    if np.any(factors < 0.0):
        raise ValueError("Negative e-variable factor encountered; invalid supermartingale")
    log_m = np.cumsum(np.log(np.maximum(factors, 1e-300)))
    final_e = float(np.exp(log_m[-1]))
    max_e = float(np.exp(np.max(log_m)))
    return {
        "n_trials": n,
        "final_e_value": final_e,
        "max_e_value": max_e,
        "ville_p_value": min(1.0, 1.0 / max(final_e, 1e-300)),
        "anytime_ville_p_value": min(1.0, 1.0 / max(max_e, 1e-300)),
        "bet_fraction": bet_fraction,
        "ksi": ksi,
    }


def composite_qm_werner_test(
    n_trials: int,
    k_wins: int,
    visibility_box: tuple[float, float],
) -> dict[str, Any]:
    """Profile/composite likelihood test of noisy Werner-state QM against Bell trials.

    For Werner visibility V in [V_lo, V_hi]:
      P_QM(V) = (2 + V * sqrt(2)) / 4
    Evaluates the closest admissible prediction inside the nuisance box (composite hypothesis!)
    rather than unfairly testing only ideal V = 1.
    """
    if n_trials <= 0:
        return {"consistent": True, "z_score": 0.0, "two_sided_p": 1.0}
    p_obs = k_wins / n_trials
    v_lo, v_hi = visibility_box
    p_lo = (2.0 + v_lo * math.sqrt(2.0)) / 4.0
    p_hi = (2.0 + v_hi * math.sqrt(2.0)) / 4.0

    # Profile MLE inside the admissible composite box [p_lo, p_hi]
    p_best = min(max(p_obs, p_lo), p_hi)
    v_best = (4.0 * p_best - 2.0) / math.sqrt(2.0)
    se = math.sqrt(max(p_best * (1.0 - p_best) / n_trials, 1e-12))
    z_profile = abs(p_obs - p_best) / se
    p_two_sided = float(2.0 * (1.0 - norm.cdf(z_profile)))

    # Also evaluate ideal V=1 tension for transparency
    p_ideal = (2.0 + math.sqrt(2.0)) / 4.0
    se_ideal = math.sqrt(p_ideal * (1.0 - p_ideal) / n_trials)
    z_ideal = abs(p_obs - p_ideal) / se_ideal

    return {
        "hypothesis_kind": "composite_nuisance_family",
        "observed_win_rate": p_obs,
        "predicted_win_prob_box": [p_lo, p_hi],
        "visibility_nuisance_box": [v_lo, v_hi],
        "profile_best_visibility": v_best,
        "profile_best_win_prob": p_best,
        "profile_z_score": z_profile,
        "profile_two_sided_p": p_two_sided,
        "ideal_v1_z_score": z_ideal,
        "consistent_at_2sigma": z_profile <= 2.0,
    }


def interval_gaussian_test(
    observed: float,
    stat_sigma: float,
    sys_sigma: float,
    pred_interval: tuple[float, float],
    *,
    name: str = "",
) -> dict[str, Any]:
    """Composite-interval statistical tension accounting for BOTH prediction interval
    (including certified Lagrange remainder!) AND combined stat + sys uncertainty.

    Distance to interval [lo, hi] is 0 if observed in [lo, hi], else min(|obs - lo|, |obs - hi|).
    """
    lo, hi = pred_interval
    total_sigma = math.sqrt(stat_sigma**2 + sys_sigma**2)
    if total_sigma <= 0.0:
        raise ValueError("Total uncertainty must be strictly positive")

    if lo <= observed <= hi:
        dist = 0.0
    elif observed < lo:
        dist = lo - observed
    else:
        dist = observed - hi

    z_score = dist / total_sigma
    p_val = float(2.0 * (1.0 - norm.cdf(z_score)))
    return {
        "name": name,
        "observed": observed,
        "stat_sigma": stat_sigma,
        "sys_sigma": sys_sigma,
        "total_sigma": total_sigma,
        "predicted_interval": [lo, hi],
        "signed_midpoint_residual": observed - 0.5 * (lo + hi),
        "interval_tension_sigma": z_score,
        "two_sided_p_value": p_val,
        "status": "CONSISTENT" if z_score <= 2.0 else ("TENSION" if z_score <= 5.0 else "FALSIFIED (>5σ)"),
    }


def constrain_linear_parameter(
    measurements: list[dict[str, float]],
    *,
    sigma_level: float = 2.0,
) -> dict[str, Any]:
    """Compute inverse-variance weighted constraint interval on a shared parameter (e.g. α_EEP)."""
    weights = []
    values = []
    for m in measurements:
        sig = math.sqrt(m["stat_sigma"] ** 2 + m["sys_sigma"] ** 2)
        w = 1.0 / (sig**2)
        weights.append(w)
        values.append(m["measured"])
    w_sum = sum(weights)
    mean = sum(w * v for w, v in zip(weights, values)) / w_sum
    se = math.sqrt(1.0 / w_sum)
    chi2 = sum(w * (v - mean) ** 2 for w, v in zip(weights, values))
    return {
        "n_experiments": len(measurements),
        "combined_estimate": mean,
        "combined_1sigma": se,
        "allowed_interval": [mean - sigma_level * se, mean + sigma_level * se],
        "sigma_level": sigma_level,
        "consistency_chi2": chi2,
    }


class MultiplicityTamperError(ValueError):
    """Raised when an append-only hash-chained MultiplicityLog fails integrity verification."""


@dataclass
class MultiplicityEntry:
    """Single logged analysis variant in the Garden of Forking Paths."""

    variant_id: str
    experiment: str
    reduction_id: str
    selection_params: dict[str, Any]
    raw_p_value: float
    e_value: float | None = None
    pre_registered: bool = False
    dataset_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "experiment": self.experiment,
            "reduction_id": self.reduction_id,
            "selection_params": self.selection_params,
            "raw_p_value": self.raw_p_value,
            "e_value": self.e_value,
            "pre_registered": self.pre_registered,
            "dataset_sha256": self.dataset_sha256,
        }


def verify_multiplicity_chain(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify hash-chain integrity of a sequence of logged multiplicity records from GENESIS."""
    expected_prev = "GENESIS"
    for idx, rec in enumerate(records):
        if int(rec.get("seq", -1)) != idx:
            raise MultiplicityTamperError(f"Sequence gap/reordering at record {idx}: got seq={rec.get('seq')}")
        if str(rec.get("prev_entry_sha256", "")) != expected_prev:
            raise MultiplicityTamperError(
                f"Broken hash chain at seq={idx}: expected prev={expected_prev}, got {rec.get('prev_entry_sha256')}"
            )
        body = {
            "seq": rec["seq"],
            "timestamp_utc": rec["timestamp_utc"],
            "prev_entry_sha256": rec["prev_entry_sha256"],
            "entry": rec["entry"],
        }
        recomputed = canonical_hash(body)
        if str(rec.get("entry_sha256", "")) != recomputed:
            raise MultiplicityTamperError(
                f"Tampered entry digest at seq={idx}: stored={rec.get('entry_sha256')}, recomputed={recomputed}"
            )
        expected_prev = recomputed
    return {
        "valid": True,
        "entries_verified": len(records),
        "head_sha256": expected_prev,
    }


def verify_multiplicity_log_file(log_path: Path | str) -> dict[str, Any]:
    """Load and cryptographically verify an append-only JSONL multiplicity ledger on disk."""
    p = Path(log_path)
    if not p.exists():
        raise FileNotFoundError(f"Multiplicity ledger file not found: {p}")
    records = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return verify_multiplicity_chain(records)


@dataclass
class MultiplicityLog:
    """Append-only hash-chained ledger tracking analysis variants & adaptive e-value mixtures.

    Supports optional disk persistence (`log_path`) as newline-delimited canonical JSON where
    every record commits to `prev_entry_sha256` from `GENESIS`. Computes BOTH:
      - `average_e_value` (uniform mixture valid under arbitrary dependence for fixed m)
      - `adaptive_e_mixture` (geometric weights w_j = 2^{-(j+1)}, sum w_j <= 1, strictly
        valid under unbounded adaptive selection and optional continuation!)
    """

    entries: list[MultiplicityEntry] = field(default_factory=list)
    log_path: Path | None = None
    chain_records: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.log_path is not None:
            self.log_path = Path(self.log_path)
            if self.log_path.exists():
                lines = [ln for ln in self.log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.chain_records = [json.loads(ln) for ln in lines]
                verify_multiplicity_chain(self.chain_records)
                self.entries = [MultiplicityEntry(**r["entry"]) for r in self.chain_records]

    def record(self, entry: MultiplicityEntry) -> dict[str, Any]:
        prev_hash = self.chain_records[-1]["entry_sha256"] if self.chain_records else "GENESIS"
        seq = len(self.chain_records)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        body = {
            "seq": seq,
            "timestamp_utc": ts,
            "prev_entry_sha256": prev_hash,
            "entry": entry.to_dict(),
        }
        rec = {**body, "entry_sha256": canonical_hash(body)}
        self.entries.append(entry)
        self.chain_records.append(rec)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(canonical_json(rec) + "\n")
        return rec

    def verify_integrity(self) -> dict[str, Any]:
        if self.log_path is not None and self.log_path.exists():
            return verify_multiplicity_log_file(self.log_path)
        return verify_multiplicity_chain(self.chain_records)

    def summary(self) -> dict[str, Any]:
        m = len(self.entries)
        if m == 0:
            return {
                "variants_logged": 0,
                "entries": [],
                "head_sha256": "GENESIS",
                "log_sha256": canonical_hash([]),
                "chain_verified": True,
            }
        chain_check = self.verify_integrity()
        bonf = [min(1.0, e.raw_p_value * m) for e in self.entries]
        e_vals = [e.e_value for e in self.entries if e.e_value is not None]
        avg_e = float(sum(e_vals) / len(e_vals)) if e_vals else None
        # Adaptive anytime-valid mixture using w_j = 2^{-(j+1)} (sum_{j=0}^\infty w_j = 1 -> valid under adaptive continuation!)
        adaptive_e = (
            float(sum((0.5 ** (idx + 1)) * ev for idx, ev in enumerate(e_vals)))
            if e_vals
            else None
        )
        payload = {
            "variants_logged": m,
            "min_raw_p_value": min(e.raw_p_value for e in self.entries),
            "bonferroni_adjusted_min_p": min(bonf),
            "average_e_value": avg_e,
            "average_e_ville_p": (min(1.0, 1.0 / max(avg_e, 1e-300)) if avg_e is not None else None),
            "adaptive_e_mixture": adaptive_e,
            "adaptive_e_ville_p": (min(1.0, 1.0 / max(adaptive_e, 1e-300)) if adaptive_e is not None else None),
            "chain_verified": chain_check["valid"],
            "head_sha256": chain_check["head_sha256"],
            "persisted_path": str(self.log_path) if self.log_path is not None else None,
            "threat_model_note": (
                "Append-only hash chain detects post-hoc modification, deletion, or reordering within the log; "
                "guarding against full local file replacement requires anchoring head_sha256 to an external witness "
                "(e.g., signed git commit, transparency log, or OSF pre-registration)."
            ),
            "entries": [e.to_dict() for e in self.entries],
        }
        payload["log_sha256"] = chain_check["head_sha256"]
        return payload
