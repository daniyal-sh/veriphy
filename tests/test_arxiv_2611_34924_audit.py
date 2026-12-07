"""End-to-end tests for the 4-Channel Veriphy Audit of arXiv:2611.34924
("An algebraic quantization of gravity from the null cone", V. Chandrasekaran, Nov 2026).
"""

from __future__ import annotations

from pathlib import Path

from scripts.generate_2611_34924_dashboard import (
    collect_2611_34924_payload,
    render_2611_34924_html,
)
from veriphy.distinguish import distinguish_null_cone_qg_vs_lqg
from veriphy.null_cone_qg import (
    audit_undisclosed_proof_gaps,
    solve_jt_null_cone_clock_and_shock,
    solve_schwarzschild_log_entropy_and_clock,
    solve_uv_focusing_vs_perturbation,
)
from veriphy.runner import run_phys_file

ROOT = Path(__file__).resolve().parent.parent


def _ledger(res, name: str):
    hits = [l for l in res.ledgers if l.claim_name == name]
    assert len(hits) == 1, f"Expected 1 ledger '{name}', found {len(hits)}"
    return hits[0]


def test_arxiv_2611_34924_phys_end_to_end_audit() -> None:
    res = run_phys_file("examples/null_cone_qg_2611_34924.phys", root_dir=ROOT)

    # All 9 Channel 1 derivations + low-energy GR morphism verified in isolated kernel!
    assert len(res.derivation_verdicts) == 9
    assert all(v.verified for v in res.derivation_verdicts.values())
    assert res.morphism_verdicts["NullConeQG_to_SemiclassicalGR"].verified

    # Verify Q[i] Gaussian Fock ladder [a, a†] = 1 & exact provenance buckets (5Δ, 4C)
    v_fock = res.derivation_verdicts["NullConeQG_2611_34924.gaussian_fock_ladder"]
    assert len(v_fock.provenance["postulates_delta"]) == 5
    assert len(v_fock.provenance["conjectures_c"]) == 4

    # Verify exact Sen rational 106/45 and clock ratio 257/302 computed inside kernel
    v_sen = res.derivation_verdicts["NullConeQG_2611_34924.sen_log_entropy_106_45"]
    v_clk = res.derivation_verdicts["NullConeQG_2611_34924.diamond_clock_ratio_257_302"]
    assert v_sen.verified and v_clk.verified

    # Bridge 1: Non-perturbative UV focusing converges while 2-loop diverges quadratically < 0
    l_uv = _ledger(res, "UV_Focusing_vs_2Loop")
    assert l_uv.data_channel["non_commuting_limits_confirmed"] is True
    assert l_uv.data_channel["nonpert_at_max_N"] < 1e-6
    assert l_uv.data_channel["two_loop_at_max_N"] < 0.0
    assert l_uv.data_channel["max_mc_rel_error"] < 0.05

    # Bridge 2: One-loop Schwarzschild entropy matches Sen 106/45 + honest astrophysical gap
    l_ent = _ledger(res, "Schwarzschild_Sen_Entropy")
    assert l_ent.data_channel["all_identities_verified"] is True
    assert l_ent.data_channel["sen_c_M"] == "106/45"
    assert l_ent.data_channel["clock_q"] == "257/302"
    assert l_ent.data_channel["gw150914_fractional_nc_vs_lqg"] < 1e-75

    # Bridge 3: JT Gravity null-shock ODE matches Green integral to < 1e-12
    l_jt = _ledger(res, "JT_Prologue_Shock_ODE")
    assert l_jt.data_channel["rk4_delta_phi_corner"] < 0.0
    assert l_jt.data_channel["ode_vs_integral_error"] < 1e-12

    # Bridge 4: Low-energy GR limit consistent with real SHA-256-pinned LIGO GW150914 data
    l_gw = _ledger(res, "LowEnergy_GR_on_GW150914")
    assert "CONSISTENT" in l_gw.data_channel["verdict_tag"]
    assert l_gw.data_channel["profiled_net_snr"] > 18.0

    # Bridge 5: Sec. 7.5 uncomputed 2->2 graviton S-matrix HARD-BLOCKED by Ω Gate!
    l_om = _ledger(res, "Blocked_2to2_Graviton_SMatrix")
    assert l_om.data_channel["verdict_tag"] == "BLOCKED_UNRESOLVED_OMEGA"
    assert "omega_ibp_boundary_q" in l_om.data_channel["unresolved_omega"]


def test_arxiv_2611_34924_solvers_distinguish_and_dashboard() -> None:
    for s in (25.0, 50.0, 100.0):
        uv = solve_uv_focusing_vs_perturbation(s_area=s)
        assert uv["non_commuting_limits_confirmed"] is True
        assert uv["two_loop_diverges_negative"] is True

    ent = solve_schwarzschild_log_entropy_and_clock()
    assert ent["eq2756_max_error"] < 1e-12
    assert ent["eq3036_exterior_interior_error"] < 1e-12
    assert ent["clock_mean_quad_error"] < 1e-12

    jt = solve_jt_null_cone_clock_and_shock()
    assert jt["clock_strictly_monotone"] is True
    assert jt["ode_vs_integral_error"] < 1e-12

    dist = distinguish_null_cone_qg_vs_lqg()
    assert dist.found_regime is True
    assert dist.minimax_separation_sigma >= 5.0
    assert dist.optimal_setting["mass_M_over_M_planck"] < 10.0

    payload = collect_2611_34924_payload(ROOT)
    assert payload["kpis"]["proofs_ok"] == payload["kpis"]["proofs_total"]
    assert payload["kpis"]["omega_blocked"] == 1
    html = render_2611_34924_html(payload)
    assert "2611.34924" in html
    assert "+106/45" in html
    assert "BLOCKED_UNRESOLVED_OMEGA" in html


def test_arxiv_2611_34924_undisclosed_proof_gap_counterexamples() -> None:
    gaps = audit_undisclosed_proof_gaps()
    assert gaps["all_four_gaps_reproduced"] is True
    assert gaps["gap1_cycle_counterexample"]["sign_flipped_at_r20"] is True
    assert gaps["gap2_weyl_bl_blowup"]["diverges_with_L"] is True
    assert gaps["gap3_conformal_factor_sign"]["dewitt_integrand_coeff_over_s2"] == -4.0
    assert gaps["gap4_delta_gamma_squeeze"]["fractional_boost_phase_mismatch"] > 0.10
