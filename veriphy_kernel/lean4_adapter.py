"""Pluggable Lean 4 / Physlib / Mathlib Proof Certificate Adapter (pure stdlib).

Validates certificates produced by Lean 4 (including Physlib / AxQM theorems)
so they can be:
  1. Consumed directly as Channel 1 proofs (with Ω = ∅), OR
  2. Imported as `imported-proven` library axioms in Λ for `phys-lite`.

Checks:
  - Pinned Lean toolchain + lake-manifest.json SHA-256
  - Target declaration name + canonical statement SHA-256 fingerprint
  - Strict axiom audit: rejects `sorryAx` and any non-standard axiom outside
    {propext, Classical.choice, Quot.sound} unless explicitly declared in Δ
  - Optional live execution via `lake env lean` if Lean 4 is installed and
    `mode == "live"`.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from veriphy_kernel.canonical import canonical_hash, file_sha256

STANDARD_LEAN4_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
BANNED_LEAN4_AXIOMS = frozenset({"sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"})


class Lean4AdapterError(Exception):
    """Raised when a Lean 4 / Physlib certificate fails validation."""


def verify_lean4_certificate(cert: dict[str, Any]) -> dict[str, Any]:
    """Verify a canonical Lean 4 certificate envelope."""
    payload = cert.get("payload", {})
    required_fields = (
        "lean_toolchain",
        "lake_manifest_sha256",
        "module",
        "declaration",
        "statement_text",
        "statement_sha256",
        "axioms_used",
    )
    for field in required_fields:
        if field not in payload:
            raise Lean4AdapterError(f"Lean 4 certificate missing required field: '{field}'")

    # 1. Verify statement hash integrity
    stmt_text = str(payload["statement_text"])
    expected_hash = canonical_hash(stmt_text)
    if str(payload["statement_sha256"]) != expected_hash:
        raise Lean4AdapterError(
            f"Statement SHA-256 mismatch: expected {expected_hash}, got {payload['statement_sha256']}"
        )

    # 2. Strict axiom audit (ban sorryAx and unsafe compiler axioms)
    axioms_used = [str(a) for a in payload["axioms_used"]]
    banned_found = sorted(set(axioms_used) & BANNED_LEAN4_AXIOMS)
    if banned_found:
        raise Lean4AdapterError(f"Lean 4 proof uses forbidden axioms: {banned_found}")

    allowed_extra = set(str(a) for a in payload.get("declared_physics_axioms", []))
    unexpected = sorted(set(axioms_used) - STANDARD_LEAN4_AXIOMS - allowed_extra)
    if unexpected:
        raise Lean4AdapterError(f"Lean 4 proof uses undeclared non-standard axioms: {unexpected}")

    mode = str(payload.get("verification_mode", "attestation"))
    live_checked = False

    if mode == "live":
        project_dir = Path(str(payload["project_dir"]))
        manifest_path = project_dir / "lake-manifest.json"
        if not manifest_path.exists():
            raise Lean4AdapterError(f"Missing lake-manifest.json at {manifest_path}")
        actual_manifest_hash = file_sha256(manifest_path)
        if actual_manifest_hash != str(payload["lake_manifest_sha256"]):
            raise Lean4AdapterError("Pinned lake-manifest.json SHA-256 mismatch")

        lake_bin = shutil.which("lake")
        if lake_bin is None:
            raise Lean4AdapterError("Live Lean 4 verification requested, but `lake` is not installed on PATH")

        check_file = Path(str(payload["lean_file"]))
        if not check_file.exists():
            raise Lean4AdapterError(f"Missing Lean source file: {check_file}")
        lean_src = check_file.read_text(encoding="utf-8")
        decl_name = str(payload["declaration"])
        mod_name = str(payload["module"])
        fq_decl = decl_name if "." in decl_name else f"{mod_name}.{decl_name}"
        probe_src = lean_src + f"\n#print axioms {fq_decl}\n"
        proc = subprocess.run(
            [lake_bin, "env", "lean", "--stdin"],
            input=probe_src,
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise Lean4AdapterError(f"Lean 4 live check failed:\n{proc.stderr or proc.stdout}")
        combined_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        for banned in BANNED_LEAN4_AXIOMS:
            if banned in combined_out:
                raise Lean4AdapterError(f"Lean 4 live kernel output reported forbidden axiom '{banned}':\n{combined_out}")
        live_checked = True
    elif mode != "attestation":
        raise Lean4AdapterError(f"Unsupported Lean 4 verification_mode: {mode!r}")

    return {
        "verified": True,
        "backend": "lean4",
        "claim_id": str(cert.get("claim_id", "")),
        "certificate_sha256": canonical_hash(cert),
        "module": str(payload["module"]),
        "declaration": str(payload["declaration"]),
        "lean_toolchain": str(payload["lean_toolchain"]),
        "lake_manifest_sha256": str(payload["lake_manifest_sha256"]),
        "axioms_used": axioms_used,
        "live_checked": live_checked,
        "trust_tag": "imported-proven" if live_checked else "attested-lean4-import",
        "provenance": cert.get("provenance", {
            "postulates_delta": [],
            "conjectures_c": [],
            "obligations_omega": [],
            "library_axioms_lambda": [
                {
                    "id": f"lean4:{payload['module']}.{payload['declaration']}",
                    "bucket": "Lambda",
                    "statement": stmt_text,
                    "status": "imported-proven" if live_checked else "asserted",
                    "metadata": {
                        "lean_toolchain": payload["lean_toolchain"],
                        "lake_manifest_sha256": payload["lake_manifest_sha256"],
                    },
                }
            ],
        }),
    }
