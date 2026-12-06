"""Tests for all 4 new physics verifications, dynamic `veriphy run`, numerical solvers,
formal inter-theory morphisms, and the `veriphy distinguish` discovery engine."""

from __future__ import annotations

from pathlib import Path

from veriphy.backends import verify_certificate_subprocess
from veriphy.distinguish import (
    distinguish_dirac_vs_qed,
    distinguish_gr_vs_brans_dicke,
    distinguish_gr_vs_massive_graviton,
    distinguish_sr_vs_galilean,
)
from veriphy.runner import run_phys_file
from veriphy.solvers import solve_mercury_1pn_orbit

ROOT = Path(__file__).resolve().parent.parent


def test_dynamic_run_all_seven_phys_files() -> None:
    """Every `.phys` file in examples/ must dynamically compile, kernel-verify, and run cleanly!"""
    for fname in (
        "bell_delft2015.phys",
        "redshift_eep.phys",
        "toe_causal_toy.phys",
        "ppn_mercury_cassini.phys",
        "hydrogen_spectroscopy.phys",
        "sr_muon_morphism.phys",
        "gw150914_graviton.phys",
    ):
        res = run_phys_file(ROOT / "examples" / fname, root_dir=ROOT)
        assert len(res.derivation_verdicts) >= 1, f"{fname} had no derivations"
        for k, v in res.derivation_verdicts.items():
            assert v.verified, f"Derivation {k} in {fname} failed: {v.error}"
        for k, v in res.morphism_verdicts.items():
            assert v.verified, f"Morphism {k} in {fname} failed: {v.error}"
        assert len(res.ledgers) >= 1, f"{fname} had no bridges"


def test_benchmark4_beyond_eep_gr_mercury_cassini_and_symplectic_ode() -> None:
    # Direct Yoshida 4th-order symplectic ODE check: conservation + convergence + matches 42.98''/cy
    gr_ode = solve_mercury_1pn_orbit(ppn_factor=1.0)
    assert gr_ode["energy_conserved_to_1e10"] is True
    assert gr_ode["step_halving_diff_arcsec"] < 0.01
    assert abs(gr_ode["numeric_arcsec_per_century"] - 42.98) < 0.05

    newt_ode = solve_mercury_1pn_orbit(ppn_factor=0.0)
    assert abs(newt_ode["numeric_arcsec_per_century"]) < 1e-3

    # Full dynamic `.phys` execution
    res = run_phys_file(ROOT / "examples/ppn_mercury_cassini.phys", root_dir=ROOT)
    ledgers = {lg.claim_name: lg for lg in res.ledgers}

    assert ledgers["Newton_Mercury"].data_channel["interval_tension_sigma"] > 1000.0
    assert ledgers["GR_Mercury"].data_channel["interval_tension_sigma"] < 0.5
    assert ledgers["GR_Cassini"].data_channel["interval_tension_sigma"] < 1.5
    assert ledgers["BD500_Cassini"].data_channel["interval_tension_sigma"] > 80.0
    assert ledgers["BD50000_Cassini"].data_channel["interval_tension_sigma"] < 2.0

    # Joint 2D PPN constraint & Brans-Dicke lower bound omega_BD > 40,000!
    c = res.extra_constraints["ppn_2d_and_brans_dicke"]
    assert c["brans_dicke_omega_2sigma_lower_bound"] > 39_000.0


def test_benchmark5_hydrogen_spectroscopy_nested_theory_ladder() -> None:
    res = run_phys_file(ROOT / "examples/hydrogen_spectroscopy.phys", root_dir=ROOT)
    ledgers = {lg.claim_name: lg for lg in res.ledgers}

    # Schrodinger passes Balmer/Lyman ratio 5/27, fails fine structure dramatically!
    assert ledgers["Schrod_Balmer"].data_channel["interval_tension_sigma"] < 1.0
    assert ledgers["Schrod_FineStruct"].data_channel["interval_tension_sigma"] > 1e5

    # Dirac fails Lamb shift dramatically (exact 2S_{1/2}-2P_{1/2} degeneracy)!
    assert ledgers["Dirac_LambShift"].data_channel["interval_tension_sigma"] > 1e4

    # QED passes BOTH fine structure AND Lamb shift!
    assert ledgers["QED_FineStruct"].data_channel["interval_tension_sigma"] < 5.0
    assert ledgers["QED_LambShift"].data_channel["interval_tension_sigma"] < 2.0


def test_benchmark6_sr_muon_and_formal_reduces_to_morphism() -> None:
    res = run_phys_file(ROOT / "examples/sr_muon_morphism.phys", root_dir=ROOT)
    ledgers = {lg.claim_name: lg for lg in res.ledgers}

    assert res.morphism_verdicts["SR_reduces_to_Galilean"].verified is True
    assert ledgers["Galilean_Muons"].data_channel["interval_tension_sigma"] > 1500.0
    assert ledgers["SR_Muons"].data_channel["interval_tension_sigma"] < 2.0

    # Negative soundness test: morphism with too-tight false remainder bound MUST fail kernel!
    bad_morph = {
        "schema_version": "veriphy.cert.v1",
        "backend": "cert-arith",
        "claim_id": "bad_sr_morphism",
        "payload": {
            "arith_kind": "sr_lorentz_and_morphism_limit",
            "submode": "morphism_sr_to_galilean",
            "beta_max": {"__rat__": "1/10"},  # beta^2/2 = 0.005 > 1e-6!
            "claimed_time_rem_bound": {"__rat__": "1/1000000"},
            "claimed_ke_rel_rem_bound": {"__rat__": "1/1000000"},
        },
    }
    v_bad = verify_certificate_subprocess(bad_morph, cwd=ROOT)
    assert not v_bad.verified


def test_benchmark7_real_ligo_gw150914_graviton_mass() -> None:
    res = run_phys_file(ROOT / "examples/gw150914_graviton.phys", root_dir=ROOT)
    ledgers = {lg.claim_name: lg for lg in res.ledgers}

    gr = ledgers["GR_on_GW150914"]
    mg3 = ledgers["MG3e22_on_GW150914"]
    mg1 = ledgers["MG1e21_on_GW150914"]

    # Both real H1 and L1 SHA-256-pinned GWOSC files were audited in the DAG!
    assert len(gr.measurement_channel["raw_roots"]) == 2
    assert all(r["hash_pinned"] for r in gr.measurement_channel["raw_roots"])

    # Real GW150914 physical observables: H1+L1 SNR > 18, H1-L1 lag ~7 ms < 10.01 ms
    assert gr.compute_channel["profiled_net_snr"] > 18.0
    assert gr.measurement_channel["causal_arrival_support"]["subluminal_consistent"] is True
    assert 5.0 < gr.compute_channel["h1_minus_l1_lag_ms"] < 9.0
    assert gr.data_channel["profiled_tension_sigma"] == 0.0

    # Massive gravitons strongly falsified (>10σ) EVEN after freely refitting chirp mass M_c!
    assert mg3.data_channel["profiled_tension_sigma"] > 10.0
    assert mg1.data_channel["profiled_tension_sigma"] > 15.0


def test_distinguish_discovery_engine() -> None:
    d_bd = distinguish_gr_vs_brans_dicke(omega_bd=10_000.0, target_sigma=5.0)
    assert d_bd.found_regime and d_bd.minimax_separation_sigma >= 5.0

    d_sr = distinguish_sr_vs_galilean(frac_lifetime_precision=1e-3, target_sigma=5.0)
    assert d_sr.found_regime and 0.08 < d_sr.optimal_setting["beta_v_over_c"] < 0.12

    d_qed = distinguish_dirac_vs_qed(target_sigma=5.0)
    assert d_qed.found_regime and d_qed.optimal_setting["freq_resolution_mhz"] <= 215.0

    d_gw = distinguish_gr_vs_massive_graviton(m_g_eV=5e-23, target_sigma=5.0)
    assert d_gw.found_regime and d_gw.optimal_setting["f_min_hz"] < 35.0
