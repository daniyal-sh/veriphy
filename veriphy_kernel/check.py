"""Separate-process certificate verification CLI entrypoint.

Usage:
    python -m veriphy_kernel.check <path-to-cert.json>
    python -m veriphy_kernel.check -   (reads JSON from stdin)

Exit codes:
    0 -> certificate VERIFIED (canonical JSON report on stdout)
    1 -> certificate REJECTED (canonical JSON error report on stdout)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from veriphy_kernel.arith_cert import ArithCertError, verify_arith_certificate
from veriphy_kernel.canonical import canonical_hash, canonical_json
from veriphy_kernel.checker import KernelError, verify_phys_lite_certificate
from veriphy_kernel.lean4_adapter import Lean4AdapterError, verify_lean4_certificate

SUPPORTED_SCHEMA_VERSION = "veriphy.cert.v1"


def dispatch_certificate(cert: dict[str, Any]) -> dict[str, Any]:
    """Verify a certificate envelope via its declared pluggable backend."""
    if not isinstance(cert, dict):
        raise KernelError("Certificate root must be a JSON object")
    schema = str(cert.get("schema_version", ""))
    if schema != SUPPORTED_SCHEMA_VERSION:
        raise KernelError(f"Unsupported schema_version: {schema!r} (expected {SUPPORTED_SCHEMA_VERSION!r})")

    backend = str(cert.get("backend", ""))
    if backend == "phys-lite":
        return verify_phys_lite_certificate(cert)
    if backend == "cert-arith":
        res = verify_arith_certificate(cert)
        return {
            "verified": True,
            "backend": "cert-arith",
            "claim_id": str(cert.get("claim_id", "")),
            "certificate_sha256": canonical_hash(cert),
            "result": res,
            "provenance": cert.get("provenance", {
                "postulates_delta": [],
                "conjectures_c": [],
                "obligations_omega": [],
                "library_axioms_lambda": [],
            }),
        }
    if backend == "lean4":
        return verify_lean4_certificate(cert)
    raise KernelError(f"Unknown proof backend: {backend!r}")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        sys.stderr.write("Usage: python -m veriphy_kernel.check <cert.json | - | --batch>\n")
        return 2

    src = args[0]
    if src == "--batch":
        for line in sys.stdin:
            s = line.strip()
            if not s:
                continue
            try:
                cert = json.loads(s)
                verdict = dispatch_certificate(cert)
                sys.stdout.write(canonical_json(verdict) + "\n")
            except (KernelError, ArithCertError, Lean4AdapterError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                err_report = {
                    "verified": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                sys.stdout.write(canonical_json(err_report) + "\n")
        sys.stdout.flush()
        return 0

    try:
        raw = sys.stdin.read() if src == "-" else Path(src).read_text(encoding="utf-8")
        cert = json.loads(raw)
        verdict = dispatch_certificate(cert)
        sys.stdout.write(canonical_json(verdict) + "\n")
        return 0
    except (KernelError, ArithCertError, Lean4AdapterError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        err_report = {
            "verified": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        sys.stdout.write(canonical_json(err_report) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
