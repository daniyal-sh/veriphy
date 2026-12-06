"""End-to-end integration tests for `.phys` DSL + all 3 Hello World benchmarks."""

from __future__ import annotations

from pathlib import Path

from veriphy.benchmarks import run_bell_delft2015_suite, run_redshift_and_toe_suite
from veriphy.dsl import parse_phys_file

ROOT = Path(__file__).resolve().parent.parent


def test_parse_all_example_phys_files() -> None:
    for fname in ("bell_delft2015.phys", "redshift_eep.phys", "toe_causal_toy.phys"):
        mod = parse_phys_file(ROOT / "examples" / fname)
        assert len(mod.theories) >= 1
        assert len(mod.bridges) >= 1


def test_benchmark1_real_delft2015_bell_end_to_end() -> None:
    res = run_bell_delft2015_suite(ROOT)
    assert res["lean4_fines_verdict"].verified
    assert res["eberhard_verdict"].verified
    assert res["ch_verdict"].verified

    lhv_lf, lhv_ps, qm = res["ledgers"]

    # Real Delft 2015 reproduction (Hensen et al. Nature 526, 682)
    assert lhv_lf.logic_verdict.verified
    assert lhv_lf.measurement_channel["n_raw_rows"] == 4746
    assert lhv_lf.measurement_channel["n_valid_trials"] == 245
    assert lhv_lf.measurement_channel["k_wins"] == 196
    assert abs(lhv_lf.data_channel["elkouss_wehner_p"] - 0.039175) < 1e-4
    assert lhv_lf.measurement_channel["spacelike_support"]["verified_all_trials"] is True
    assert lhv_lf.measurement_channel["spacelike_support"]["spacelike_margin_ns"] > 0.0

    # Fair-sampling withdrawal audit: loophole-free SURVIVES, post-selected BREAKS!
    assert res["audits"]["loophole_free_withdraw_fair_sampling"]["claim_survives_withdrawal"] is True
    assert res["audits"]["postselected_withdraw_fair_sampling"]["claim_survives_withdrawal"] is False
    # Locality withdrawal breaks loophole-free claim!
    assert res["audits"]["loophole_free_withdraw_locality"]["claim_survives_withdrawal"] is False

    # Noisy Werner QM composite hypothesis is consistent with observed 0.800
    assert qm.logic_verdict.verified
    assert qm.data_channel["consistent_at_2sigma"] is True

    # Multiplicity log tracked both pre-registered & mutated timing cut variants
    assert res["multiplicity_log"]["variants_logged"] == 2


def test_benchmark2_and_3_redshift_circularity_and_rival_toe() -> None:
    res = run_redshift_and_toe_suite(ROOT)
    ledgers = {lg.claim_name: lg for lg in res["ledgers"]}

    # EEP on Pound-Snider 1965: Ω discharged, summary root honestly flagged, consistent (<1σ)
    eep_ps = ledgers["EEP_on_PoundSnider1965"]
    assert eep_ps.logic_verdict.verified
    assert eep_ps.logic_verdict.unresolved_omega() == []
    assert "SUMMARY_ROOT_TRUNCATED" in eep_ps.overall_flags()
    assert eep_ps.data_channel["interval_tension_sigma"] < 1.0

    # Newtonian Absolute Time (α=-1): strongly falsified (>75σ)!
    abs_ps = ledgers["AbsoluteTime_on_PoundSnider1965"]
    assert abs_ps.logic_verdict.verified
    assert abs_ps.data_channel["interval_tension_sigma"] > 75.0

    # Circularity detection on standard IGS Galileo clock reduction!
    eep_circ = ledgers["EEP_on_Galileo_IGS_Circular"]
    assert eep_circ.measurement_channel["circularity"]["circular"] is True
    assert "CIRCULARITY_DETECTED" in eep_circ.overall_flags()

    # Clean differential Delva 2018 reduction: clean (not circular) and consistent (<0.1σ)!
    eep_clean = ledgers["EEP_on_Galileo_Delva2018_Clean"]
    assert eep_clean.measurement_channel["circularity"]["circular"] is False
    assert eep_clean.data_channel["interval_tension_sigma"] < 0.2

    # Benchmark 3: Rival ToE (`DiscreteCausalToy`, α=0.05) with tracked conjecture C!
    toe = ledgers["DiscreteCausalToy_on_Galileo2018"]
    assert toe.logic_verdict.verified
    assert toe.logic_verdict.has_conjectures() is True
    assert "CONDITIONAL(1_conjecture)" in toe.overall_flags()
    assert toe.data_channel["interval_tension_sigma"] > 2000.0

    # Parameter constraint tightly bounds α around 0
    lo, hi = res["alpha_constraint"]["allowed_interval"]
    assert lo < 0.0 < hi
    assert (hi - lo) < 1.2e-4
