"""Pluggable proof backend runner invoking `veriphy_kernel` in an isolated subprocess.

Security invariant (De Bruijn Criterion):
Untrusted search, DSL compilation, and statistical orchestration NEVER trust
in-process verification objects. Every proof certificate is serialized to
canonical JSON and checked in a separate OS process (`python -m veriphy_kernel.check -`).
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from veriphy_kernel.canonical import canonical_hash, canonical_json


@dataclass(frozen=True)
class BackendVerdict:
    """Verified (or rejected) result returned by the isolated kernel subprocess."""

    verified: bool
    backend: str
    claim_id: str
    certificate_sha256: str
    provenance: dict[str, Any]
    raw_report: dict[str, Any]
    error: str | None = None

    def has_conjectures(self) -> bool:
        return len(self.provenance.get("conjectures_c", [])) > 0

    def unresolved_omega(self) -> list[dict[str, Any]]:
        return [
            o for o in self.provenance.get("obligations_omega", [])
            if o.get("status") != "discharged_on_box"
        ]

    def postulate_ids(self) -> list[str]:
        return [d["id"] for d in self.provenance.get("postulates_delta", [])]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "backend": self.backend,
            "claim_id": self.claim_id,
            "certificate_sha256": self.certificate_sha256,
            "provenance": self.provenance,
            "has_conjectures": self.has_conjectures(),
            "unresolved_omega_count": len(self.unresolved_omega()),
            "error": self.error,
        }


def verify_certificate_subprocess(
    cert: dict[str, Any],
    *,
    timeout_s: float = 30.0,
    cwd: Path | str | None = None,
) -> BackendVerdict:
    """Serialize `cert` to canonical JSON and verify it in an isolated kernel process."""
    payload_str = canonical_json(cert)
    cert_hash = canonical_hash(cert)
    proc = subprocess.run(
        [sys.executable, "-m", "veriphy_kernel.check", "-"],
        input=payload_str,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        cwd=str(cwd) if cwd is not None else None,
        check=False,
    )
    stdout = proc.stdout.strip()
    if not stdout:
        return BackendVerdict(
            verified=False,
            backend=str(cert.get("backend", "unknown")),
            claim_id=str(cert.get("claim_id", "")),
            certificate_sha256=cert_hash,
            provenance={},
            raw_report={},
            error=f"Kernel subprocess returned no output (rc={proc.returncode}): {proc.stderr.strip()}",
        )

    report = json.loads(stdout)
    verified = proc.returncode == 0 and bool(report.get("verified", False))
    return BackendVerdict(
        verified=verified,
        backend=str(report.get("backend", cert.get("backend", "unknown"))),
        claim_id=str(report.get("claim_id", cert.get("claim_id", ""))),
        certificate_sha256=str(report.get("certificate_sha256", cert_hash)),
        provenance=dict(report.get("provenance", {})),
        raw_report=report,
        error=None if verified else str(report.get("error", "Verification failed")),
    )
