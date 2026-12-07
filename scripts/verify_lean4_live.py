"""Live Lean 4 verification & adversarial rejection runner for `veriphy_kernel/lean4_adapter.py`.

Exercises REAL Lean 4 v4.14.0 type ascription (`example : <type> := @Decl`) and exact
`#print axioms` auditing on BOTH valid theorems AND adversarial attacks:
  1. Valid `chsh_det_strategy_le_three` -> ACCEPTED (`live-lean4-verified`, 0 axioms)
  2. Valid `eberhard_3outcome_le_zero` -> ACCEPTED (`live-lean4-verified`, 0 axioms)
  3. Adversarial forged theorem type (`<= 2` claimed for `chsh_det_strategy_le_three`) -> REJECTED!
  4. Adversarial `sorry`-tainted theorem claiming `axioms_used: []` -> REJECTED!
  5. Adversarial custom `axiom fake_ax : False` claiming `axioms_used: []` -> REJECTED!
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from veriphy.backends import verify_certificate_subprocess
from veriphy_kernel.canonical import canonical_hash, file_sha256

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    proj_dir = ROOT / "lean4_baseline"
    manifest = proj_dir / "lake-manifest.json"
    lean_file = proj_dir / "VeriphyBaseline.lean"
    toolchain = (proj_dir / "lean-toolchain").read_text(encoding="utf-8").strip()
    manifest_sha = file_sha256(manifest)

    def make_live_cert(claim_id: str, decl: str, stmt: str, lfile: Path = lean_file, mod: str = "VeriphyBaseline") -> dict:
        return {
            "schema_version": "veriphy.cert.v1",
            "backend": "lean4",
            "claim_id": claim_id,
            "payload": {
                "verification_mode": "live",
                "project_dir": str(proj_dir),
                "lean_file": str(lfile),
                "lean_toolchain": toolchain,
                "lake_manifest_sha256": manifest_sha,
                "module": mod,
                "declaration": decl,
                "statement_text": stmt,
                "statement_sha256": canonical_hash(stmt),
                "axioms_used": [],
            },
        }

    # 1. Valid CHSH theorem with strict type ascription + exact axiom parse
    v1 = verify_certificate_subprocess(
        make_live_cert(
            "live_lean4_chsh",
            "chsh_det_strategy_le_three",
            "theorem chsh_det_strategy_le_three : ∀ a0 a1 b0 b1 : Bool, chshWins a0 a1 b0 b1 ≤ 3",
        ),
        cwd=ROOT,
        timeout_s=180.0,
    )
    if not v1.verified or v1.raw_report.get("trust_tag") != "live-lean4-verified":
        print(f"FAIL [1] valid CHSH rejected: {v1.error}", file=sys.stderr)
        return 1
    assert v1.raw_report.get("type_ascription_checked") is True
    assert v1.raw_report.get("actual_lean_axioms") == []
    print(f"[LIVE LEAN 4 OK] chsh_det_strategy_le_three -> trust={v1.raw_report['trust_tag']}, axioms={v1.raw_report['actual_lean_axioms']}")

    # 2. Valid Eberhard 3-outcome theorem
    v2 = verify_certificate_subprocess(
        make_live_cert(
            "live_lean4_eberhard",
            "eberhard_3outcome_le_zero",
            "theorem eberhard_3outcome_le_zero : ∀ a0 a1 b0 b1 : Fin 3, eberhardJ a0 a1 b0 b1 ≤ 0",
        ),
        cwd=ROOT,
        timeout_s=180.0,
    )
    if not v2.verified or v2.raw_report.get("trust_tag") != "live-lean4-verified":
        print(f"FAIL [2] valid Eberhard rejected: {v2.error}", file=sys.stderr)
        return 1
    print(f"[LIVE LEAN 4 OK] eberhard_3outcome_le_zero   -> trust={v2.raw_report['trust_tag']}, axioms={v2.raw_report['actual_lean_axioms']}")

    # 3. Adversarial: forged stronger statement (<= 2 instead of <= 3) pointing at valid declaration MUST FAIL!
    v3 = verify_certificate_subprocess(
        make_live_cert(
            "adversarial_forged_type",
            "chsh_det_strategy_le_three",
            "theorem chsh_det_strategy_le_three : ∀ a0 a1 b0 b1 : Bool, chshWins a0 a1 b0 b1 ≤ 2",
        ),
        cwd=ROOT,
        timeout_s=180.0,
    )
    if v3.verified:
        print("FAIL [3] adversarial forged theorem type was ACCEPTED!", file=sys.stderr)
        return 1
    print("[LIVE LEAN 4 ADVERSARIAL OK] forged theorem type (<= 2) REJECTED by Lean type ascription!")

    # 4 & 5. Adversarial: `sorry`-tainted theorem AND custom `axiom cheat : False` MUST FAIL!
    with tempfile.TemporaryDirectory() as td:
        sorry_file = Path(td) / "SorryCheat.lean"
        sorry_file.write_text("namespace Cheat\ntheorem fake_bound : 1 = 2 := by sorry\nend Cheat\n", encoding="utf-8")
        v4 = verify_certificate_subprocess(
            make_live_cert("adversarial_sorry", "fake_bound", "theorem fake_bound : 1 = 2", lfile=sorry_file, mod="Cheat"),
            cwd=ROOT,
            timeout_s=180.0,
        )
        if v4.verified:
            print("FAIL [4] sorry-tainted Lean theorem was ACCEPTED!", file=sys.stderr)
            return 1
        print("[LIVE LEAN 4 ADVERSARIAL OK] sorry-tainted theorem REJECTED by #print axioms audit!")

        ax_file = Path(td) / "AxiomCheat.lean"
        ax_file.write_text("namespace Cheat\naxiom secret_false : False\ntheorem fake2 : 1 = 2 := False.elim secret_false\nend Cheat\n", encoding="utf-8")
        v5 = verify_certificate_subprocess(
            make_live_cert("adversarial_custom_axiom", "fake2", "theorem fake2 : 1 = 2", lfile=ax_file, mod="Cheat"),
            cwd=ROOT,
            timeout_s=180.0,
        )
        if v5.verified:
            print("FAIL [5] undeclared custom axiom Lean theorem was ACCEPTED!", file=sys.stderr)
            return 1
        print("[LIVE LEAN 4 ADVERSARIAL OK] undeclared custom axiom (`secret_false`) REJECTED by #print axioms audit!")

    print("All 5 live Lean 4 positive & adversarial verification checks PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
