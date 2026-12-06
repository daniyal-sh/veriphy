"""Dual-Checker Parity Script: verifies Python `veriphy_kernel` AND Rust `veriphy-kernel-rs`
agree identically on both valid AND adversarial invalid `veriphy.cert.v1` certificates!"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from veriphy.backends import verify_certificate_subprocess
from veriphy.search import build_chsh_lhv_cert, build_eberhard_lhv_cert, build_lean4_fines_theorem_cert
from veriphy_kernel.canonical import canonical_json

ROOT = Path(__file__).resolve().parent.parent


def _run_rust(rust_bin: Path, cert: dict) -> bool:
    proc = subprocess.run(
        [str(rust_bin), "-"],
        input=canonical_json(cert),
        capture_output=True,
        text=True,
        check=False,
    )
    out = json.loads(proc.stdout.strip())
    return proc.returncode == 0 and bool(out.get("verified", False))


def main() -> int:
    rust_bin = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "veriphy-kernel-rs/target/release/veriphy-kernel-rs"
    cases: list[tuple[str, dict, bool]] = [
        ("chsh_valid", build_chsh_lhv_cert(), True),
        ("eberhard_valid", build_eberhard_lhv_cert("Eberhard"), True),
        ("lean4_valid", build_lean4_fines_theorem_cert(), True),
        (
            "chsh_false_tight_bound",
            {
                "schema_version": "veriphy.cert.v1",
                "backend": "cert-arith",
                "claim_id": "bad_chsh",
                "payload": {"arith_kind": "chsh_fin16", "tau": "0/1", "claimed_bound": "7/10"},
            },
            False,
        ),
        (
            "tsirelson_qsqrt2_valid",
            {
                "schema_version": "veriphy.cert.v1",
                "backend": "cert-arith",
                "claim_id": "tsirelson",
                "payload": {
                    "arith_kind": "nc_sos_qext",
                    "radicand_d": 2,
                    "involutory_ops": ["A0", "A1", "B0", "B1"],
                    "self_adjoint_ops": ["A0", "A1", "B0", "B1"],
                    "commuting_pairs": [["A0", "B0"], ["A0", "B1"], ["A1", "B0"], ["A1", "B1"]],
                    "target_terms": [
                        {"word": [], "coeff": {"a": 0, "b": 2}},
                        {"word": ["A0", "B0"], "coeff": {"a": -1, "b": 0}},
                        {"word": ["A0", "B1"], "coeff": {"a": -1, "b": 0}},
                        {"word": ["A1", "B0"], "coeff": {"a": -1, "b": 0}},
                        {"word": ["A1", "B1"], "coeff": {"a": 1, "b": 0}},
                    ],
                    "sos_squares": [
                        {
                            "weight": {"a": 0, "b": 1},
                            "poly": [
                                {"word": ["A0"], "coeff": {"a": 0, "b": "1/2"}},
                                {"word": ["B0"], "coeff": {"a": "-1/2", "b": 0}},
                                {"word": ["B1"], "coeff": {"a": "-1/2", "b": 0}},
                            ],
                        },
                        {
                            "weight": {"a": 0, "b": 1},
                            "poly": [
                                {"word": ["A1"], "coeff": {"a": 0, "b": "1/2"}},
                                {"word": ["B0"], "coeff": {"a": "-1/2", "b": 0}},
                                {"word": ["B1"], "coeff": {"a": "1/2", "b": 0}},
                            ],
                        },
                    ],
                },
            },
            True,
        ),
    ]

    bad_lean = build_lean4_fines_theorem_cert()
    bad_lean["payload"]["axioms_used"].append("sorryAx")
    cases.append(("lean4_sorry_rejected", bad_lean, False))

    for name, cert, expected in cases:
        py_ok = verify_certificate_subprocess(cert, cwd=ROOT).verified
        rs_ok = _run_rust(rust_bin, cert)
        if py_ok != expected or rs_ok != expected:
            print(f"PARITY FAILURE on '{name}': expected={expected}, python={py_ok}, rust={rs_ok}")
            return 1
        print(f"  [PARITY OK] {name:<26} -> python={py_ok}, rust={rs_ok}")
    print("All dual-checker Python <-> Rust parity checks PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
