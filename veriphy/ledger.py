"""4-Channel Verification Ledger, Inter-Channel Links, & Theory Workbench Commands.

Every empirical evaluation produces a tamper-evident canonical ledger separating:
  - Channel 1 (Logic): Backend verdict + Δ / C / Ω / Λ + grounding check
  - Channel 2 (Compute): Refinement link + Fidelity classification + certified intervals
  - Channel 3 (Measurement): DAG hash + raw roots + circularity detection + InterpretationMap + Support links
  - Channel 4 (Data): Composite/martingale inference + anti-leakage metadata + multiplicity log

Also provides high-level research operations:
  - `compare_ledgers`: multi-theory side-by-side matrix
  - `audit_assumption_withdrawal`: trace exactly what breaks when a postulate/assumption is withdrawn
  - `constrain_theory_parameter`: compute allowed parameter interval across benchmarks
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from veriphy.backends import BackendVerdict
from veriphy_kernel.canonical import canonical_hash


@dataclass
class VerificationLedger:
    """Complete 4-Channel Empirical Evidence Certificate."""

    claim_name: str
    theory_name: str
    experiment_name: str
    reduction_id: str
    # Channel 1: Logic
    logic_verdict: BackendVerdict
    # Channel 2: Compute
    compute_channel: dict[str, Any]
    # Channel 3: Measurement
    measurement_channel: dict[str, Any]
    # Channel 4: Data
    data_channel: dict[str, Any]
    # Explicit Inter-Channel Links
    links: dict[str, Any] = field(default_factory=dict)

    def overall_flags(self) -> list[str]:
        """Explicit non-collapsing status tags (never hides distinctions in one boolean!)."""
        flags: list[str] = []
        if not self.logic_verdict.verified:
            flags.append("LOGIC_REJECTED")
        else:
            flags.append(f"LOGIC_VERIFIED({self.logic_verdict.backend})")
        if self.logic_verdict.has_conjectures():
            n_c = len(self.logic_verdict.provenance.get("conjectures_c", []))
            flags.append(f"CONDITIONAL({n_c}_conjecture)")
        if self.logic_verdict.unresolved_omega():
            flags.append(f"UNRESOLVED_OMEGA({len(self.logic_verdict.unresolved_omega())})")
        else:
            flags.append("OMEGA_DISCHARGED")

        circ = self.measurement_channel.get("circularity", {})
        if circ.get("circular", False):
            flags.append("CIRCULARITY_DETECTED")

        raw_roots = self.measurement_channel.get("raw_roots", [])
        if any(r.get("provenance_truncated", False) for r in raw_roots):
            flags.append("SUMMARY_ROOT_TRUNCATED")

        data_verdict = self.data_channel.get("verdict_tag")
        if data_verdict:
            flags.append(f"DATA:{data_verdict}")
        return flags

    def can_channel4_consume(self) -> tuple[bool, list[str]]:
        """Operating-point gate: Channel 4 cannot consume a claim with failed logic or undischarged Ω."""
        reasons: list[str] = []
        if not self.logic_verdict.verified:
            reasons.append("Channel 1 logic verification failed")
        if self.logic_verdict.unresolved_omega():
            reasons.append("Undischarged Ω obligations remain at operating point")
        return (len(reasons) == 0, reasons)

    def to_dict(self) -> dict[str, Any]:
        body = {
            "schema_version": "veriphy.ledger.v1",
            "claim_name": self.claim_name,
            "theory_name": self.theory_name,
            "experiment_name": self.experiment_name,
            "reduction_id": self.reduction_id,
            "flags": self.overall_flags(),
            "channel_1_logic": self.logic_verdict.to_dict(),
            "channel_2_compute": self.compute_channel,
            "channel_3_measurement": self.measurement_channel,
            "channel_4_data": self.data_channel,
            "inter_channel_links": self.links,
        }
        body["ledger_sha256"] = canonical_hash(body)
        return body


def audit_assumption_withdrawal(
    ledger: VerificationLedger,
    withdrawn_assumption: str,
) -> dict[str, Any]:
    """Trace precisely whether a claim's derivation or data reduction depends on `withdrawn_assumption`.

    Soundness discipline (per blind review): never equates proof-search timeout with
    logical necessity. Reports exact provenance dependence in BOTH Channel 1 (Δ/C/Ω/Λ)
    and Channel 3 (DAG reduction assumptions).
    """
    prov = ledger.logic_verdict.provenance
    logic_hits: list[dict[str, str]] = []
    for bucket_key in ("postulates_delta", "conjectures_c", "obligations_omega", "library_axioms_lambda"):
        for entry in prov.get(bucket_key, []):
            if entry.get("id") == withdrawn_assumption or withdrawn_assumption in entry.get("statement", ""):
                logic_hits.append({"bucket": bucket_key, "id": entry["id"], "statement": entry["statement"]})

    dag_assumps = ledger.measurement_channel.get("assumptions_introduced", [])
    dag_hit = withdrawn_assumption in dag_assumps

    survives = (len(logic_hits) == 0) and (not dag_hit)
    return {
        "claim_name": ledger.claim_name,
        "theory_name": ledger.theory_name,
        "reduction_id": ledger.reduction_id,
        "withdrawn_assumption": withdrawn_assumption,
        "claim_survives_withdrawal": survives,
        "logic_channel_dependencies": logic_hits,
        "measurement_dag_dependency": dag_hit,
        "explanation": (
            f"Claim SURVIVES withdrawal of '{withdrawn_assumption}': neither the verified proof nor the data reduction relies on it."
            if survives
            else f"Claim BREAKS upon withdrawal of '{withdrawn_assumption}': depended on by "
            + ", ".join(
                (["Channel 1 Logic"] if logic_hits else [])
                + (["Channel 3 Data Reduction"] if dag_hit else [])
            )
            + "."
        ),
    }


def format_ledger_report(ledger: VerificationLedger) -> str:
    """Human-readable terminal rendering of a 4-Channel Verification Ledger."""
    d = ledger.to_dict()
    prov = ledger.logic_verdict.provenance
    lines = [
        f"=== Verification Ledger: {ledger.claim_name} ===",
        f"  Theory: {ledger.theory_name}  |  Experiment: {ledger.experiment_name}.{ledger.reduction_id}",
        f"  Flags : {' | '.join(d['flags'])}",
        f"  Ledger SHA-256: {d['ledger_sha256'][:16]}...",
        "  [Ch1 Logic]",
        f"    Backend: {ledger.logic_verdict.backend}  |  Verified: {ledger.logic_verdict.verified}  |  Cert SHA-256: {ledger.logic_verdict.certificate_sha256[:16]}...",
        f"    Δ postulates ({len(prov.get('postulates_delta', []))}): {[x['id'] for x in prov.get('postulates_delta', [])]}",
        f"    C conjectures ({len(prov.get('conjectures_c', []))}): {[x['id'] for x in prov.get('conjectures_c', [])]}",
        f"    Ω obligations ({len(prov.get('obligations_omega', []))}): {[(x['id'], x['status']) for x in prov.get('obligations_omega', [])]}",
        f"    Λ library ({len(prov.get('library_axioms_lambda', []))}): {[(x['id'], x['status']) for x in prov.get('library_axioms_lambda', [])]}",
        "  [Ch2 Compute]",
        f"    Refinement: {ledger.compute_channel.get('refinement')}  |  Fidelity: {ledger.compute_channel.get('fidelity')}",
        f"    Summary   : {ledger.compute_channel.get('summary')}",
        "  [Ch3 Measurement]",
        f"    DAG Assumptions: {ledger.measurement_channel.get('assumptions_introduced', [])}",
        f"    Circularity    : {ledger.measurement_channel.get('circularity', {}).get('circular', False)}"
        + (
            f" -> COLLISIONS: {ledger.measurement_channel['circularity']['collisions']}"
            if ledger.measurement_channel.get("circularity", {}).get("circular")
            else " (clean)"
        ),
        "  [Ch4 Data]",
        f"    Method : {ledger.data_channel.get('method')}",
        f"    Verdict: {ledger.data_channel.get('verdict_tag')}  |  Details: {ledger.data_channel.get('summary')}",
    ]
    return "\n".join(lines)


def format_comparison_table(ledgers: list[VerificationLedger]) -> str:
    """Side-by-side comparison matrix across rival theories (never collapses channels!)."""
    w_th, w_exp, w_log, w_circ, w_data = 34, 42, 16, 9, 25
    header = (
        f"{'Theory':<{w_th}} | {'Experiment.Reduction':<{w_exp}} | "
        f"{'Ch1 Logic':<{w_log}} | {'Ch3 Circ?':<{w_circ}} | {'Ch4 Data Verdict':<{w_data}}"
    )
    sep = "-" * len(header)
    rows = [header, sep]
    for lg in ledgers:
        logic_str = (
            "REJECTED"
            if not lg.logic_verdict.verified
            else (
                f"COND({len(lg.logic_verdict.provenance.get('conjectures_c', []))}C)"
                if lg.logic_verdict.has_conjectures()
                else f"OK({lg.logic_verdict.backend})"
            )
        )
        circ_str = "CIRCULAR!" if lg.measurement_channel.get("circularity", {}).get("circular") else "clean"
        data_str = str(lg.data_channel.get("verdict_tag", "N/A"))
        exp_str = f"{lg.experiment_name}.{lg.reduction_id}"
        if len(exp_str) > w_exp:
            exp_str = exp_str[: w_exp - 1] + "…"
        th_str = lg.theory_name if len(lg.theory_name) <= w_th else lg.theory_name[: w_th - 1] + "…"
        rows.append(
            f"{th_str:<{w_th}} | {exp_str:<{w_exp}} | "
            f"{logic_str:<{w_log}} | {circ_str:<{w_circ}} | {data_str:<{w_data}}"
        )
    return "\n".join(rows)
