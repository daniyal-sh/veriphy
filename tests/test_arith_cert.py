"""Tests for `cert-arith` exact rational & outward-rounded rational interval engine."""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import pytest

from veriphy.backends import verify_certificate_subprocess
from veriphy_kernel.arith_cert import (
    ArithCertError,
    RInterval,
    cos_interval,
    pi_interval,
    sqrt_fraction_interval,
)

ROOT = Path(__file__).resolve().parent.parent


def test_exact_rational_intervals_enclose_true_values() -> None:
    s2 = sqrt_fraction_interval(Fraction(2, 1), prec_digits=25)
    assert s2.lo * s2.lo <= 2 <= s2.hi * s2.hi
    assert float(s2.width()) < 1e-24

    pi_iv = pi_interval(20, prec_digits=28)
    pi_true_lo = Fraction("3141592653589793238462643383") / (10**27)
    pi_true_hi = Fraction("3141592653589793238462643384") / (10**27)
    assert pi_iv.lo <= pi_true_hi and pi_true_lo <= pi_iv.hi
    assert float(pi_iv.width()) < 1e-24

    c_pi_8 = cos_interval(pi_iv / RInterval.point(8), terms=16, prec_digits=25)
    c2 = c_pi_8.pow_int(2).outward_round(25)
    true_val = math.cos(math.pi / 8) ** 2
    assert float(c2.lo) <= true_val + 1e-15 and true_val - 1e-15 <= float(c2.hi)
    assert float(c2.width()) < 1e-18


def test_interval_division_by_zero_rejected() -> None:
    with pytest.raises(ArithCertError):
        _ = RInterval.point(1) / RInterval(Fraction(-1), Fraction(1))


def test_chsh_fin16_rejects_false_tighter_bound() -> None:
    cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "cert-arith",
        "claim_id": "false_chsh",
        "payload": {
            "arith_kind": "chsh_fin16",
            "tau": {"__rat__": "0/1"},
            "claimed_bound": {"__rat__": "7/10"},  # False! True max is 3/4 = 0.75
        },
    }
    v = verify_certificate_subprocess(cert, cwd=ROOT)
    assert not v.verified
    assert "tighter than verified upper bound" in (v.error or "")


def test_eberhard_and_ch_fin81_3outcome_verified() -> None:
    for form in ("CH", "Eberhard"):
        cert = {
            "schema_version": "veriphy.cert.v1",
            "backend": "cert-arith",
            "claim_id": f"{form}_81",
            "payload": {
                "arith_kind": "eberhard_fin81",
                "form": form,
                "claimed_bound": {"__rat__": "0/1"},
            },
        }
        v = verify_certificate_subprocess(cert, cwd=ROOT)
        assert v.verified, f"{form} failed: {v.error}"
        assert v.raw_report["result"]["strategies_checked"] == 81
        assert v.raw_report["result"]["fair_sampling_required"] is False


def test_evariable_rejects_invalid_bet_fraction() -> None:
    cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "cert-arith",
        "claim_id": "bad_evariable",
        "payload": {
            "arith_kind": "evariable_martingale",
            "ksi": {"__rat__": "3/4"},
            "bet_fraction": {"__rat__": "2/1"},  # > 4/3 -> E(0) < 0!
        },
    }
    v = verify_certificate_subprocess(cert, cwd=ROOT)
    assert not v.verified
    assert "non-negativity" in (v.error or "")


def test_weak_field_lagrange_rejects_horizon_crossing() -> None:
    cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "cert-arith",
        "claim_id": "horizon_crash",
        "payload": {
            "arith_kind": "weak_field_lagrange",
            "delta_phi_over_c2_box": {"lo": {"__rat__": "1/2"}, "hi": {"__rat__": "6/10"}},
            "alpha_box": {"lo": 0, "hi": 0},
            "two_way_factor": 1,
            "claimed_remainder_bound": {"__rat__": "1/1"},
        },
    }
    v = verify_certificate_subprocess(cert, cwd=ROOT)
    assert not v.verified
    assert "Operating-point Ω failed" in (v.error or "")
