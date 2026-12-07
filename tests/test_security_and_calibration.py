"""Adversarial Security, Trust-Boundary, Semantic Circularity, & Calibration Test Suite.

Directly tests every P0/P1 vulnerability & calibration gap identified during external code audit:
  A. Lean 4 verification trust:
     - Unsigned attestations REJECTED by default; opt-in quarantined strictly in bucket C (`UNVERIFIED_ATTESTATION`)
     - Exact `#print axioms` parser rejects `sorryAx`, custom axioms, and missing confirmation lines
  B. `phys-lite` De Bruijn trust boundary & Channel 1 -> Channel 2 binding:
     - Untrusted certificate CANNOT self-certify arbitrary rule (`0 = 1`) as `imported-proven` / `definitional`
     - Untrusted certificate CANNOT self-certify `Assump(Lambda, imported-proven)` without live Lean 4
     - `asserted` custom rules are routed into bucket `C`, NEVER silently hidden in `Λ`
     - Structured `Ω` predicate binding kills string-ID spoofing (`var`, `kind`, and weaker-bound attacks!)
     - `Combine` cannot forge an equality `(lhs, rhs)` absent from its premises or run with empty `depends_on`
     - Channel 1 -> Channel 2 rejects bridge `predict alpha_eep` contradicting verified Channel 1 `alpha_box`
     - Human prose `discharge_omega` promotes boundary assumptions into explicit `Δ` (`promoted_boundary_postulates_delta`)
  C. LIGO GW150914 statistical calibration:
     - Explicit `UNCALIBRATED_1_5PN_LIKELIHOOD_RATIO` status + model caveats
     - Real 40 off-source H1-L1 time slides confirm 0/40 background exceed on-source SNR (`19.54`)
     - Synthetic GR 1.5PN injection-recovery accurately recovers injected `M_c` & SNR
  D. Semantic entailment circularity & anchored auxiliaries:
     - `EinsteinFieldEquations` -> `GeneralRelativity` and `EinsteinFieldEquations` -> `EEP_gravitational_redshift`
       are caught as HARD CIRCULAR even with zero overlapping string tags!
     - `SR_second_order_doppler` (independently anchored by Ives-Stilwell & CERN muons) is allowed as
       `ANCHORED_AUXILIARY` rather than false-positive circularity!
     - Custom `.phys` `entails: [...]` triggers transitive circularity!
  E. Append-only hash-chained disk MultiplicityLog & adaptive e-value mixtures:
     - Disk JSONL hash chain verifies cleanly from GENESIS and catches ANY single-byte tamper or deletion
     - Geometric adaptive e-value mixture (`w_j = 2^{-(j+1)}`) stays bounded & valid under adaptive continuation
  F. 1,000-case randomized batch differential fuzzer runs cleanly on Python kernel `--batch`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scripts.cross_check_kernels import _run_batch, build_fuzz_cases, build_parity_cases
from veriphy.backends import verify_certificate_subprocess
from veriphy.dag import (
    DEFAULT_ENTAILMENT_GRAPH,
    ExperimentDAG,
    RawRecordNode,
    ReductionNode,
)
from veriphy.runner import run_phys_file
from veriphy.search import build_lean4_fines_theorem_cert, build_redshift_eep_cert
from veriphy.solvers import run_gw150914_injection_recovery, solve_gw150914_matched_filter
from veriphy.stats import (
    MultiplicityEntry,
    MultiplicityLog,
    MultiplicityTamperError,
    verify_multiplicity_log_file,
)
from veriphy_kernel.ir import TY_REAL, app, const, fvar, ty_fn
from veriphy_kernel.lean4_adapter import Lean4AdapterError, _parse_printed_axioms

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# A. Lean 4 Trust Boundary & Strict Axiom Parser
# ---------------------------------------------------------------------------


def test_lean4_unsigned_attestation_rejected_by_default_and_quarantined_when_opted_in() -> None:
    # Default unsigned attestation MUST be REJECTED!
    default_unsigned = build_lean4_fines_theorem_cert(allow_unverified_attestation=False)
    v_rej = verify_certificate_subprocess(default_unsigned, cwd=ROOT)
    assert not v_rej.verified
    assert "Unsigned Lean 4 attestation REJECTED" in (v_rej.error or "")

    # Explicitly opted-in attestation MUST be quarantined in bucket C (NEVER Lambda!)
    opted_in = build_lean4_fines_theorem_cert(allow_unverified_attestation=True)
    v_opt = verify_certificate_subprocess(opted_in, cwd=ROOT)
    assert v_opt.verified
    assert v_opt.raw_report["trust_tag"] == "UNVERIFIED_ATTESTATION"
    assert v_opt.raw_report["live_checked"] is False
    assert v_opt.has_conjectures() is True
    assert len(v_opt.provenance["library_axioms_lambda"]) == 0


def test_lean4_strict_print_axioms_parser() -> None:
    assert _parse_printed_axioms("'VeriphyBaseline.chsh' does not depend on any axioms\n", "VeriphyBaseline.chsh") == []
    assert _parse_printed_axioms(
        "'Foo.bar' depends on axioms: [propext, Classical.choice, Quot.sound]\n", "Foo.bar"
    ) == ["propext", "Classical.choice", "Quot.sound"]
    assert _parse_printed_axioms("'Cheat.t' depends on axioms: [sorryAx]\n", "Cheat.t") == ["sorryAx"]
    with pytest.raises(Lean4AdapterError):
        _parse_printed_axioms("no axiom output here", "VeriphyBaseline.chsh")


# ---------------------------------------------------------------------------
# B. phys-lite Kernel Trust Boundary, Structured Ω Binding, & Ch1->Ch2 Binding
# ---------------------------------------------------------------------------


def test_phys_lite_blocks_self_certified_imported_proven_rules_and_assumps() -> None:
    # 1. Forged rule `zero = one` tagged `imported-proven` -> REJECTED!
    forged_rule = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "forged_rule",
        "payload": {
            "consts": {"zero": TY_REAL.to_dict(), "one": TY_REAL.to_dict()},
            "rules": [
                {
                    "id": "evil",
                    "lhs": const("zero", TY_REAL).to_dict(),
                    "rhs": const("one", TY_REAL).to_dict(),
                    "provenance_status": "imported-proven",
                }
            ],
            "steps": [{"id": "s1", "rule": "ApplyRule", "rule_id": "evil", "subst": {}}],
            "conclusion_step": "s1",
        },
    }
    v1 = verify_certificate_subprocess(forged_rule, cwd=ROOT)
    assert not v1.verified
    assert "Trust-boundary violation" in (v1.error or "")

    # 2. Same rule declared honestly as `asserted` MUST land in bucket C (`conjectures_c`), NOT Lambda!
    forged_rule["payload"]["rules"][0]["provenance_status"] = "asserted"
    v2 = verify_certificate_subprocess(forged_rule, cwd=ROOT)
    assert v2.verified
    assert v2.has_conjectures() is True
    assert len(v2.provenance["library_axioms_lambda"]) == 0

    # 3. Forged Assump(Lambda, imported-proven) without live Lean proof -> REJECTED!
    forged_assump = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "forged_assump",
        "payload": {
            "steps": [
                {
                    "id": "s1",
                    "rule": "Assump",
                    "bucket": "Lambda",
                    "entry_id": "fake_thm",
                    "statement": "0 = 1",
                    "status": "imported-proven",
                }
            ],
            "conclusion_step": "s1",
        },
    }
    v3 = verify_certificate_subprocess(forged_assump, cwd=ROOT)
    assert not v3.verified
    assert "Trust-boundary violation" in (v3.error or "")


def test_omega_structured_predicate_binding_blocks_id_spoofing_and_weaker_bounds() -> None:
    # Attack 1: Reuse `omega_horizon_positivity` ID but check unrelated `dummy > 0` -> REJECTED!
    spoof = build_redshift_eep_cert()
    spoof["payload"]["operating_box_check"] = {
        "box": {"dummy": {"lo": "1/1", "hi": "2/1"}},
        "obligations": [{"id": "omega_horizon_positivity", "kind": "gt", "var": "dummy", "bound": "0/1"}],
    }
    v_spoof = verify_certificate_subprocess(spoof, cwd=ROOT)
    assert not v_spoof.verified
    assert "Omega predicate binding mismatch" in (v_spoof.error or "")

    # Attack 2: Same var `u` and kind `lt`, but weaker bound `1/2` instead of `1/4` -> REJECTED!
    weak = build_redshift_eep_cert()
    weak["payload"]["operating_box_check"]["obligations"][0]["bound"] = {"__rat__": "1/2"}
    v_weak = verify_certificate_subprocess(weak, cwd=ROOT)
    assert not v_weak.verified
    assert "weaker than lifted" in (v_weak.error or "")

    # Attack 3: Unstructured prose Ω (missing `side_condition_pred`) CANNOT be discharged by operating_box_check!
    unstructured = build_redshift_eep_cert()
    del unstructured["payload"]["rules"][0]["side_condition_pred"]
    v_unstr = verify_certificate_subprocess(unstructured, cwd=ROOT)
    assert not v_unstr.verified
    assert "no structured" in (v_unstr.error or "")


def test_combine_cannot_forge_equality_and_ch1_ch2_binding_rejects_mismatch(tmp_path: Path) -> None:
    # Combine with 0 premises -> REJECTED!
    empty_comb = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "empty_comb",
        "payload": {
            "steps": [{"id": "c1", "rule": "Combine", "depends_on": [], "statement": "free lunch"}],
            "conclusion_step": "c1",
        },
    }
    assert not verify_certificate_subprocess(empty_comb, cwd=ROOT).verified

    # Combine forging `a = b` from `Refl(a)` -> REJECTED!
    forge_comb = {
        "schema_version": "veriphy.cert.v1",
        "backend": "phys-lite",
        "claim_id": "forge_comb",
        "payload": {
            "consts": {"a": TY_REAL.to_dict(), "b": TY_REAL.to_dict()},
            "steps": [
                {"id": "r1", "rule": "Refl", "expr": const("a", TY_REAL).to_dict()},
                {
                    "id": "c1",
                    "rule": "Combine",
                    "depends_on": ["r1"],
                    "lhs": const("a", TY_REAL).to_dict(),
                    "rhs": const("b", TY_REAL).to_dict(),
                    "statement": "forged a = b",
                },
            ],
            "conclusion_step": "c1",
        },
    }
    assert not verify_certificate_subprocess(forge_comb, cwd=ROOT).verified

    # Channel 1 -> Channel 2 mismatch: Ch1 verifies alpha=0.05, bridge falsely predicts alpha_eep=0!
    bad_bridge_phys = tmp_path / "mismatch_ch1_ch2.phys"
    bad_bridge_phys.write_text(
        """
        theory DishonestTheory {
          postulate p : "alpha = 0.05"
          derive d : "alpha=0.05 weak field" by phys-lite(weak_field_lagrange, alpha=1/20, u_lo=401/1000000000000, u_hi=403/1000000000000, claimed_rem_bound=1/100000000000000000)
        }
        experiment E {
          raw r from "data/published/redshift_benchmarks.json" [provenance_truncated: true]
          reduce red from r { policy: "p", introduces: [], theory_deps: [] }
        }
        bridge CheatBridge : DishonestTheory -> E.red {
          using d
          predict alpha_eep = 0
          test interval_gaussian(observed=0.0, stat=0.001, sys=0.0)
        }
        """,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Channel 1 -> Channel 2 binding violation"):
        run_phys_file(bad_bridge_phys, root_dir=ROOT)

    # Human `discharge_omega` promotes boundary assumptions explicitly into Δ!
    h_res = run_phys_file(ROOT / "examples/harmonic_oscillator_general.phys", root_dir=ROOT)
    ode_lg = [lg for lg in h_res.ledgers if lg.claim_name == "Classical_Harmonic_ODE"][0]
    assert len(ode_lg.links["promoted_boundary_postulates_delta"]) == 1
    assert ode_lg.links["promoted_boundary_postulates_delta"][0]["mechanically_proved"] is False


# ---------------------------------------------------------------------------
# C. LIGO GW150914 Off-Source Time Slides & Synthetic Injection-Recovery
# ---------------------------------------------------------------------------


def test_ligo_gw150914_honest_calibration_time_slides_and_injection_recovery() -> None:
    gw = solve_gw150914_matched_filter(ROOT, m_g_eV=0.0)
    assert gw["calibration_status"] == "UNCALIBRATED_1_5PN_LIKELIHOOD_RATIO"
    assert "NOT a calibrated Gaussian significance" in gw["model_caveats"]
    ts = gw["off_source_time_slides"]
    assert ts["n_slides"] == 40
    assert ts["n_bg_exceed_onsource"] == 0
    assert ts["bg_max_peak_snr"] < 10.0 < gw["profiled_net_snr"]

    inj = run_gw150914_injection_recovery(ROOT, injected_mc_msun=30.0, injected_snr=20.0, test_m_g_eV=3e-22, seed=42)
    assert inj["mc_recovery_abs_error_msun"] <= 1.0
    assert inj["recovered_gr_net_snr"] > 15.0
    assert inj["injected_sqrt_dchi2"] > 10.0


# ---------------------------------------------------------------------------
# D. Semantic Entailment Circularity & Anchored Auxiliaries
# ---------------------------------------------------------------------------


def test_semantic_entailment_circularity_and_anchored_auxiliaries(tmp_path: Path) -> None:
    dag = ExperimentDAG(name="SemanticCircTest")
    dag.add_raw(RawRecordNode(id="raw0", source_path="data/published/redshift_benchmarks.json", provenance_truncated=True))
    dag.add_reduction(
        ReductionNode(
            id="uses_efe_only",
            parents=("raw0",),
            policy="assumes_einstein_field_equations",
            selection_rules={},
            theory_dependencies=("EinsteinFieldEquations",),  # ZERO shared string tag with GeneralRelativity or EEP!
        )
    )
    dag.add_reduction(
        ReductionNode(
            id="uses_sr_doppler",
            parents=("raw0",),
            policy="sr_doppler_anchored",
            selection_rules={},
            theory_dependencies=("SR_second_order_doppler",),
        )
    )

    # 1. Testing `GeneralRelativity` on reduction assuming `EinsteinFieldEquations` -> HARD CIRCULAR (forward entailment)!
    c_gr = dag.check_circularity("uses_efe_only", {"GeneralRelativity"}, entailment_graph=DEFAULT_ENTAILMENT_GRAPH)
    assert c_gr["circular"] is True
    assert c_gr["collisions"][0]["kind"] == "SEMANTIC_UNANCHORED_ENTAILED_DEPENDENCY"
    assert c_gr["collisions"][0]["entailment_path"] == ["GeneralRelativity", "EinsteinFieldEquations"]

    # 2. Testing `EEP_gravitational_redshift` on reduction assuming `EinsteinFieldEquations` -> HARD CIRCULAR (reverse entailment)!
    c_eep = dag.check_circularity("uses_efe_only", {"EEP_gravitational_redshift"}, entailment_graph=DEFAULT_ENTAILMENT_GRAPH)
    assert c_eep["circular"] is True
    assert c_eep["collisions"][0]["kind"] == "SEMANTIC_ENTAILS_TESTED_THEORY"
    assert c_eep["collisions"][0]["entailment_path"] == ["EinsteinFieldEquations", "EEP_gravitational_redshift"]

    # 3. Testing `GeneralRelativity` on reduction using `SR_second_order_doppler` -> ALLOWED as ANCHORED_WEAKER_SUBTHEORY!
    c_aux = dag.check_circularity("uses_sr_doppler", {"GeneralRelativity"}, entailment_graph=DEFAULT_ENTAILMENT_GRAPH)
    assert c_aux["circular"] is False
    assert len(c_aux["anchored_auxiliaries"]) == 1
    assert c_aux["anchored_auxiliaries"][0]["kind"] == "ANCHORED_WEAKER_SUBTHEORY"
    assert len(c_aux["anchored_auxiliaries"][0]["independent_anchors"]) >= 1

    # 4. Custom `.phys` `entails: [...]` triggers semantic circularity blocking end-to-end!
    sem_phys = tmp_path / "semantic_circ.phys"
    sem_phys.write_text(
        """
        theory CustomMetricTheory [tags: [MyTheory], entails: [EinsteinFieldEquations]] {
          postulate p : "Metric field theory"
          derive d : "weak field" by phys-lite(weak_field_lagrange, alpha=0, u_lo=401/1000000000000, u_hi=403/1000000000000, claimed_rem_bound=1/100000000000000000)
        }
        experiment E {
          raw r from "data/published/redshift_benchmarks.json" [provenance_truncated: true]
          reduce efe_baked_in from r {
            policy: "assumes_efe",
            introduces: [],
            theory_deps: ["EinsteinFieldEquations"]
          }
        }
        bridge SemBlocked : CustomMetricTheory -> E.efe_baked_in {
          using d
          test interval_gaussian(observed=0.0, stat=0.001, sys=0.0)
        }
        """,
        encoding="utf-8",
    )
    sres = run_phys_file(sem_phys, root_dir=ROOT)
    assert sres.ledgers[0].data_channel["verdict_tag"] == "CIRCULAR_REDUCTION"


# ---------------------------------------------------------------------------
# E. Append-Only Hash-Chained Disk Multiplicity Ledger & Adaptive E-Mixtures
# ---------------------------------------------------------------------------


def test_append_only_hash_chained_multiplicity_ledger_and_tamper_detection(tmp_path: Path) -> None:
    log_file = tmp_path / "multiplicity.jsonl"
    log = MultiplicityLog(log_path=log_file)
    log.record(MultiplicityEntry("v0", "Delft2015", "heralded", {"offset_ps": 0}, raw_p_value=0.039, e_value=12.0, pre_registered=True))
    log.record(MultiplicityEntry("v1", "Delft2015", "shifted", {"offset_ps": 2000}, raw_p_value=0.055, e_value=8.0))
    log.record(MultiplicityEntry("v2", "Delft2015", "postsel", {"drop_zero": True}, raw_p_value=0.001, e_value=20.0))

    summ = log.summary()
    assert summ["chain_verified"] is True
    assert summ["variants_logged"] == 3
    # Adaptive geometric mixture: 0.5*12 + 0.25*8 + 0.125*20 = 6 + 2 + 2.5 = 10.5
    assert abs(summ["adaptive_e_mixture"] - 10.5) < 1e-12
    assert abs(summ["adaptive_e_ville_p"] - (1.0 / 10.5)) < 1e-12

    # Reload from disk and verify chain!
    assert verify_multiplicity_log_file(log_file)["entries_verified"] == 3

    # Tamper attack 1: silently alter raw_p_value in line 1 -> MultiplicityTamperError!
    lines = log_file.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[1])
    tampered["entry"]["raw_p_value"] = 0.0001
    lines[1] = json.dumps(tampered)
    log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(MultiplicityTamperError):
        verify_multiplicity_log_file(log_file)

    # Tamper attack 2: silently delete entry 1 (unsuccessful run) from log -> MultiplicityTamperError!
    log2_file = tmp_path / "multiplicity_del.jsonl"
    log2 = MultiplicityLog(log_path=log2_file)
    log2.record(MultiplicityEntry("a", "E", "r", {}, 0.2, 1.5))
    log2.record(MultiplicityEntry("b", "E", "r", {}, 0.8, 0.4))
    log2.record(MultiplicityEntry("c", "E", "r", {}, 0.01, 30.0))
    orig_lines = log2_file.read_text(encoding="utf-8").splitlines()
    log2_file.write_text("\n".join([orig_lines[0], orig_lines[2]]) + "\n", encoding="utf-8")
    with pytest.raises(MultiplicityTamperError):
        verify_multiplicity_log_file(log2_file)


# ---------------------------------------------------------------------------
# F. 1,000-Case Randomized Batch Fuzzer on Python Kernel
# ---------------------------------------------------------------------------


def test_batch_1000_case_randomized_fuzz_on_python_kernel() -> None:
    det = build_parity_cases()
    fuzz = build_fuzz_cases(n=1000, seed=20261206)
    certs = [c for _, c, _ in det] + [c for _, c in fuzz]
    verdicts = _run_batch([sys.executable, "-m", "veriphy_kernel.check", "--batch"], certs, cwd=ROOT)
    assert len(verdicts) == len(certs)
    for idx, (name, _, exp) in enumerate(det):
        ok, err = verdicts[idx]
        assert ok == exp, f"{name}: expected {exp}, got {ok} ({err})"
    fuzz_ok = sum(1 for ok, _ in verdicts[len(det) :] if ok)
    fuzz_rej = sum(1 for ok, _ in verdicts[len(det) :] if not ok)
    assert fuzz_ok > 300 and fuzz_rej > 300
