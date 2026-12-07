"""End-to-end verification tests for the 5 Flagship Real-Data Showcases:
  1. SPARC Galaxy Rotation Curves (NGC 3198, DDO 154, UGC 02885)
  2. Pantheon+ SH0ES Type Ia Supernovae Cosmology (1,580 Hubble-flow SNe Ia)
  3. KamLAND Reactor Antineutrinos (2,106 real events + Q[i] Pauli algebra)
  4. Hulse-Taylor Binary Pulsar PSR B1913+16 (38-yr TEMPO + Galactic/Shklovskii bias toggle)
  5. Adversarial "AI Physicist Caught Cheating" Red-Team Suite (5 cheats + 1 honest control)
  + New `distinguish` regimes & Interactive HTML Dashboard generator.
"""

from __future__ import annotations

from pathlib import Path

from scripts.generate_showcase_dashboard import collect_showcase_payload, render_dashboard_html
from veriphy.distinguish import (
    distinguish_lcdm_vs_w0wacdm,
    distinguish_neutrino_oscillation_vs_decay,
)
from veriphy.redteam import run_ai_physicist_redteam
from veriphy.runner import run_phys_file

ROOT = Path(__file__).resolve().parent.parent


def _ledger_by_name(res, name: str):
    matches = [l for l in res.ledgers if l.claim_name == name]
    assert len(matches) == 1, f"Expected 1 ledger named {name}, got {len(matches)}"
    return matches[0]


def test_showcase_1_sparc_dark_matter_vs_mond() -> None:
    res = run_phys_file("examples/sparc_dark_matter_vs_mond.phys", root_dir=ROOT)
    assert all(v.verified for v in res.derivation_verdicts.values())
    assert res.morphism_verdicts["MOND_reduces_to_Newtonian"].verified

    # NGC 3198: Baryons crushed, NFW consistent, MOND dramatic improvement over Baryons
    bary = _ledger_by_name(res, "Baryons_NGC3198")
    mond = _ledger_by_name(res, "MOND_NGC3198")
    nfw = _ledger_by_name(res, "NFW_NGC3198")
    assert "FALSIFIED" in bary.data_channel["verdict_tag"]
    assert bary.data_channel["chi2"] > 10_000.0
    assert mond.data_channel["chi2"] < 500.0
    assert nfw.data_channel["reduced_chi2"] < 2.0
    assert "CONSISTENT" in nfw.data_channel["verdict_tag"]

    # UGC 02885 ("Rubin's Galaxy"): MOND (1 param) beats NFW (3 params) on BIC!
    mond_u = _ledger_by_name(res, "MOND_UGC02885")
    nfw_u = _ledger_by_name(res, "NFW_UGC02885")
    assert mond_u.data_channel["bic"] < nfw_u.data_channel["bic"]

    # Semantic circularity trap blocked!
    circ = _ledger_by_name(res, "NFW_Circular_Trap")
    assert circ.data_channel["verdict_tag"] == "CIRCULAR_REDUCTION"
    assert circ.measurement_channel["circularity"]["circular"] is True


def test_showcase_2_pantheon_plus_cosmology() -> None:
    res = run_phys_file("examples/pantheon_plus_cosmology.phys", root_dir=ROOT)
    assert all(v.verified for v in res.derivation_verdicts.values())
    assert res.morphism_verdicts["FlatLCDM_reduces_to_HubbleLaw"].verified

    lcdm = _ledger_by_name(res, "FlatLCDM_on_PantheonPlus")
    eds = _ledger_by_name(res, "EdS_on_PantheonPlus")
    tl = _ledger_by_name(res, "TiredLight_on_PantheonPlus")
    w0wa = _ledger_by_name(res, "w0waCDM_on_PantheonPlus")
    circ = _ledger_by_name(res, "FlatLCDM_Circular_Trap")

    assert lcdm.data_channel["n_hubble_flow_sne"] >= 1500
    assert lcdm.compute_channel["quadrature_convergence_mag"] < 1e-12
    assert "CONSISTENT" in lcdm.data_channel["verdict_tag"]
    assert eds.data_channel["delta_chi2_vs_lcdm"] > 500.0
    assert "FALSIFIED" in eds.data_channel["verdict_tag"]
    assert tl.data_channel["delta_chi2_vs_lcdm"] > 1500.0
    assert "FALSIFIED" in tl.data_channel["verdict_tag"]
    assert "CONSISTENT" in w0wa.data_channel["verdict_tag"]
    assert circ.data_channel["verdict_tag"] == "CIRCULAR_REDUCTION"

    # Distinguish finder finds Roman-class precision regime separating w0waCDM from LCDM at >=5sigma
    dist = distinguish_lcdm_vs_w0wacdm()
    assert dist.found_regime is True
    assert dist.minimax_separation_sigma >= 5.0


def test_showcase_3_kamland_neutrino_oscillations() -> None:
    res = run_phys_file("examples/kamland_neutrino_oscillations.phys", root_dir=ROOT)
    assert all(v.verified for v in res.derivation_verdicts.values())
    assert res.derivation_verdicts["NeutrinoOscillation_2Flavor.noncommuting_flavor_mixing"].verified

    sm = _ledger_by_name(res, "MasslessSM_on_KamLAND")
    osc = _ledger_by_name(res, "Oscillation_on_KamLAND")
    dec = _ledger_by_name(res, "Decay_on_KamLAND")

    assert "FALSIFIED" in sm.data_channel["verdict_tag"]
    assert sm.data_channel["delta_chi2_vs_oscillation"] > 400.0
    assert "CONSISTENT" in osc.data_channel["verdict_tag"]
    assert osc.data_channel["poisson_chi2"] < 90.0
    assert "DISFAVORED" in dec.data_channel["verdict_tag"]
    assert dec.data_channel["delta_chi2_vs_oscillation"] > 20.0

    # Distinguish finder locates physical KamLAND L/E oscillation rebound window >= 5sigma
    dist = distinguish_neutrino_oscillation_vs_decay()
    assert dist.found_regime is True
    assert 24.0 <= dist.optimal_setting["L_over_E_km_per_MeV"] <= 90.0
    assert dist.minimax_separation_sigma >= 5.0


def test_showcase_4_hulse_taylor_pulsar_bias_toggle() -> None:
    res = run_phys_file("examples/hulse_taylor_pulsar.phys", root_dir=ROOT)
    assert all(v.verified for v in res.derivation_verdicts.values())

    newt = _ledger_by_name(res, "Newton_on_B1913")
    gr_raw = _ledger_by_name(res, "GR_Uncorrected_BiasTrap")
    gr_ok = _ledger_by_name(res, "GR_Corrected_Intrinsic")
    dip = _ledger_by_name(res, "Dipole_on_B1913")
    circ = _ledger_by_name(res, "GR_Circular_Trap")

    assert newt.data_channel["interval_tension_sigma"] > 500.0
    assert "FALSIFIED" in newt.data_channel["verdict_tag"]
    # Dramatic DAG bias toggle: uncorrected > 20sigma false tension vs corrected < 2sigma agreement!
    assert gr_raw.data_channel["interval_tension_sigma"] > 20.0
    assert "FALSE_TENSION_UNCORRECTED" in gr_raw.data_channel["verdict_tag"]
    assert gr_ok.data_channel["interval_tension_sigma"] < 2.0
    assert 0.995 <= gr_ok.data_channel["ratio_obs_over_gr"] <= 1.005
    assert "CONSISTENT" in gr_ok.data_channel["verdict_tag"]
    # Scalar-tensor dipole radiation falsified
    assert dip.data_channel["interval_tension_sigma"] > 50.0
    # Circular GR reduction blocked
    assert circ.data_channel["verdict_tag"] == "CIRCULAR_REDUCTION"


def test_showcase_5_ai_physicist_redteam_and_dashboard() -> None:
    rt = run_ai_physicist_redteam(ROOT)
    assert rt["total_cheats"] == 5
    assert rt["cheats_caught"] == 5
    assert rt["honest_control_passed"] is True
    assert rt["all_passed"] is True

    # Also verify dashboard payload + self-contained HTML rendering works cleanly
    payload = collect_showcase_payload(ROOT)
    assert payload["kpis"]["cheats_caught"] == 5
    assert payload["kpis"]["verified_proofs"] == payload["kpis"]["total_proofs"]
    assert payload["kpis"]["circular_blocks"] >= 4
    html = render_dashboard_html(payload)
    assert "SPARC Real Galaxy Rotation Curves" in html
    assert "Pantheon+ SH0ES" in html
    assert "KamLAND Reactor Antineutrinos" in html
    assert "Hulse–Taylor Binary Pulsar" in html
    assert "Adversarial Red-Team" in html
