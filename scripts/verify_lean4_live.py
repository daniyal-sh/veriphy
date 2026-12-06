"""Live Lean 4 verification runner exercising `veriphy_kernel/lean4_adapter.py` in `mode="live"`."""

from __future__ import annotations

import sys
from pathlib import Path

from veriphy.backends import verify_certificate_subprocess
from veriphy_kernel.canonical import canonical_hash, file_sha256

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    proj_dir = ROOT / "lean4_baseline"
    manifest = proj_dir / "lake-manifest.json"
    lean_file = proj_dir / "VeriphyBaseline.lean"
    toolchain = (proj_dir / "lean-toolchain").read_text(encoding="utf-8").strip()

    stmt = "theorem chsh_det_strategy_le_three : ∀ a0 a1 b0 b1 : Bool, chshWins a0 a1 b0 b1 ≤ 3"
    cert = {
        "schema_version": "veriphy.cert.v1",
        "backend": "lean4",
        "claim_id": "live_lean4_chsh_and_eberhard",
        "payload": {
            "verification_mode": "live",
            "project_dir": str(proj_dir),
            "lean_file": str(lean_file),
            "lean_toolchain": toolchain,
            "lake_manifest_sha256": file_sha256(manifest),
            "module": "VeriphyBaseline",
            "declaration": "chsh_det_strategy_le_three",
            "statement_text": stmt,
            "statement_sha256": canonical_hash(stmt),
            "axioms_used": ["propext", "Classical.choice", "Quot.sound"],
        },
    }
    verdict = verify_certificate_subprocess(cert, cwd=ROOT, timeout_s=180.0)
    if not verdict.verified:
        print(f"LIVE LEAN 4 VERIFICATION FAILED: {verdict.error}", file=sys.stderr)
        return 1
    assert verdict.raw_report.get("live_checked") is True
    assert verdict.raw_report.get("trust_tag") == "imported-proven"
    print(f"[LIVE LEAN 4 OK] {verdict.claim_id} -> trust={verdict.raw_report['trust_tag']} (sha256={verdict.certificate_sha256[:16]}...)")

    # Verify Eberhard 3-outcome theorem live too!
    stmt_eb = "theorem eberhard_3outcome_le_zero : ∀ a0 a1 b0 b1 : Fin 3, eberhardJ a0 a1 b0 b1 ≤ 0"
    cert_eb = dict(cert)
    cert_eb["claim_id"] = "live_lean4_eberhard_fin81"
    cert_eb["payload"] = {
        **cert["payload"],
        "declaration": "eberhard_3outcome_le_zero",
        "statement_text": stmt_eb,
        "statement_sha256": canonical_hash(stmt_eb),
    }
    verdict_eb = verify_certificate_subprocess(cert_eb, cwd=ROOT, timeout_s=180.0)
    if not verdict_eb.verified:
        print(f"LIVE LEAN 4 EBERHARD FAILED: {verdict_eb.error}", file=sys.stderr)
        return 1
    print(f"[LIVE LEAN 4 OK] {verdict_eb.claim_id} -> trust={verdict_eb.raw_report['trust_tag']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
