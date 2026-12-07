"""Pluggable Lean 4 / Physlib / Mathlib Proof Certificate Adapter (pure stdlib).

Security Model (Strict De Bruijn Trust Boundary):
  1. `verification_mode == "live"` (TRUSTED):
     - Verifies pinned `lake-manifest.json` SHA-256 on disk.
     - Invokes the real Lean 4 kernel (`lake env lean --stdin`) to type-check BOTH:
         (a) Type ascription binding the exact claimed proposition to the proved declaration:
               `example : (<claimed_lean_type>) := @<Module>.<Decl>`
         (b) Transitive axiom audit printed by Lean itself:
               `#print axioms <Module>.<Decl>`
     - Parses Lean 4's actual stdout to extract the REAL transitive axiom set, rejecting
       `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, and ANY non-standard axiom
       not explicitly declared in `declared_physics_axioms`.
     - Only live-checked proofs receive `trust_tag = "live-lean4-verified"` and enter `Λ`
       as `imported-proven`.
  2. `verification_mode == "attestation"` (UNTRUSTED BY DEFAULT):
     - Unsigned attestations are REJECTED by default so no forged JSON can masquerade as
       a verified Lean proof.
     - Only when the caller explicitly passes `allow_unverified_attestation: true` (for
       offline workflows without a local Lean toolchain) does the adapter validate structural
       hashes & axiom lists, and even then it QUARANTINES the entry into bucket `C`
       (`conjectures_c`) with `trust_tag = "UNVERIFIED_ATTESTATION"` (never `Λ`!).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from veriphy_kernel.canonical import canonical_hash, file_sha256

STANDARD_LEAN4_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
BANNED_LEAN4_AXIOMS = frozenset({"sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"})

_RE_NO_AXIOMS = re.compile(r"'([^']+)'\s+does not depend on any axioms")
_RE_DEPENDS_AXIOMS = re.compile(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]")


class Lean4AdapterError(Exception):
    """Raised when a Lean 4 / Physlib certificate fails validation."""


def _extract_claimed_lean_type(payload: dict[str, Any], stmt_text: str) -> str:
    """Extract the Lean type expression to ascribe to `@Module.Decl`."""
    if "claimed_lean_type" in payload and str(payload["claimed_lean_type"]).strip():
        return str(payload["claimed_lean_type"]).strip()
    # Parse `theorem <name> : <type>` or `lemma <name> : <type>`
    m = re.match(r"^\s*(?:theorem|lemma|def)\s+[A-Za-z0-9_.']+\s*:\s*(.+)$", stmt_text, re.DOTALL)
    if m:
        return m.group(1).strip()
    raise Lean4AdapterError(
        "Live Lean 4 verification requires `claimed_lean_type` (or `theorem <name> : <type>` in `statement_text`) "
        "to bind the exact proved Lean type to the certificate"
    )


def _parse_printed_axioms(output: str, fq_decl: str) -> list[str]:
    """Strictly parse Lean 4 `#print axioms` output for `fq_decl`."""
    for m in _RE_NO_AXIOMS.finditer(output):
        if m.group(1) == fq_decl or m.group(1).endswith(f".{fq_decl}"):
            return []
    for m in _RE_DEPENDS_AXIOMS.finditer(output):
        if m.group(1) == fq_decl or m.group(1).endswith(f".{fq_decl}"):
            raw = m.group(2).strip()
            if not raw:
                return []
            return [a.strip() for a in raw.split(",") if a.strip()]
    raise Lean4AdapterError(
        f"Lean 4 live output did not contain `#print axioms` confirmation for '{fq_decl}':\n{output}"
    )


def verify_lean4_certificate(cert: dict[str, Any]) -> dict[str, Any]:
    """Verify a canonical Lean 4 certificate envelope under strict trust-boundary rules."""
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

    # 2. Strict axiom audit on declared list
    declared_axioms = [str(a) for a in payload["axioms_used"]]
    banned_found = sorted(set(declared_axioms) & BANNED_LEAN4_AXIOMS)
    if banned_found:
        raise Lean4AdapterError(f"Lean 4 proof uses forbidden axioms: {banned_found}")

    allowed_extra = set(str(a) for a in payload.get("declared_physics_axioms", []))
    unexpected = sorted(set(declared_axioms) - STANDARD_LEAN4_AXIOMS - allowed_extra)
    if unexpected:
        raise Lean4AdapterError(f"Lean 4 proof uses undeclared non-standard axioms: {unexpected}")

    mode = str(payload.get("verification_mode", "attestation"))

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
        claimed_type = _extract_claimed_lean_type(payload, stmt_text)

        # Bind BOTH the exact claimed Lean type via type ascription AND the exact transitive axiom set!
        open_prefix = f"open {mod_name} in\n" if f"namespace {mod_name}" in lean_src else ""
        probe_src = (
            lean_src
            + "\n-- veriphy strict type-ascription & transitive axiom audit\n"
            + open_prefix
            + f"private theorem __veriphy_type_check : ({claimed_type}) := @{fq_decl}\n"
            + f"#print axioms {fq_decl}\n"
        )
        proc = subprocess.run(
            [lake_bin, "env", "lean", "--stdin"],
            input=probe_src,
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        combined_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0:
            raise Lean4AdapterError(
                f"Lean 4 live type-ascription / kernel check failed for '{fq_decl}':\n{combined_out}"
            )

        actual_axioms = _parse_printed_axioms(combined_out, fq_decl)
        actual_banned = sorted(set(actual_axioms) & BANNED_LEAN4_AXIOMS)
        if actual_banned:
            raise Lean4AdapterError(
                f"Lean 4 live `#print axioms` reported forbidden axiom(s) {actual_banned} for '{fq_decl}'"
            )
        actual_unexpected = sorted(set(actual_axioms) - STANDARD_LEAN4_AXIOMS - allowed_extra)
        if actual_unexpected:
            raise Lean4AdapterError(
                f"Lean 4 live `#print axioms` reported undeclared non-standard axiom(s) {actual_unexpected} for '{fq_decl}'"
            )

        return {
            "verified": True,
            "backend": "lean4",
            "claim_id": str(cert.get("claim_id", "")),
            "certificate_sha256": canonical_hash(cert),
            "module": mod_name,
            "declaration": decl_name,
            "lean_toolchain": str(payload["lean_toolchain"]),
            "lake_manifest_sha256": str(payload["lake_manifest_sha256"]),
            "axioms_used": actual_axioms,
            "actual_lean_axioms": actual_axioms,
            "type_ascription_checked": True,
            "live_checked": True,
            "attestation_only": False,
            "trust_tag": "live-lean4-verified",
            "provenance": {
                "postulates_delta": [],
                "conjectures_c": [],
                "obligations_omega": [],
                "library_axioms_lambda": [
                    {
                        "id": f"lean4:{fq_decl}",
                        "bucket": "Lambda",
                        "statement": stmt_text,
                        "status": "imported-proven",
                        "metadata": {
                            "lean_toolchain": payload["lean_toolchain"],
                            "lake_manifest_sha256": payload["lake_manifest_sha256"],
                            "actual_lean_axioms": actual_axioms,
                            "type_ascription_checked": True,
                        },
                    }
                ],
            },
        }

    if mode == "attestation":
        if not bool(payload.get("allow_unverified_attestation", False)):
            raise Lean4AdapterError(
                "Unsigned Lean 4 attestation REJECTED by default trust boundary: "
                "use `verification_mode='live'` for real Lean 4 type+axiom verification, "
                "or explicitly pass `allow_unverified_attestation=true` to quarantine in bucket C"
            )
        # Quarantine unsigned attestation into bucket C (conjectures_c), NEVER Lambda!
        return {
            "verified": True,
            "backend": "lean4",
            "claim_id": str(cert.get("claim_id", "")),
            "certificate_sha256": canonical_hash(cert),
            "module": str(payload["module"]),
            "declaration": str(payload["declaration"]),
            "lean_toolchain": str(payload["lean_toolchain"]),
            "lake_manifest_sha256": str(payload["lake_manifest_sha256"]),
            "axioms_used": declared_axioms,
            "type_ascription_checked": False,
            "live_checked": False,
            "attestation_only": True,
            "trust_tag": "UNVERIFIED_ATTESTATION",
            "provenance": {
                "postulates_delta": [],
                "conjectures_c": [
                    {
                        "id": f"unverified_lean4_attestation:{payload['module']}.{payload['declaration']}",
                        "bucket": "C",
                        "statement": f"[UNVERIFIED ATTESTATION - NOT LIVE-CHECKED BY LEAN] {stmt_text}",
                        "status": "unverified_attestation",
                        "metadata": {
                            "lean_toolchain": payload["lean_toolchain"],
                            "lake_manifest_sha256": payload["lake_manifest_sha256"],
                        },
                    }
                ],
                "obligations_omega": [],
                "library_axioms_lambda": [],
            },
        }

    raise Lean4AdapterError(f"Unsupported Lean 4 verification_mode: {mode!r}")
