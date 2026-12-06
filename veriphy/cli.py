"""veriphy CLI Workbench (`veriphy run | check | demo | compare | audit | distinguish`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from veriphy.benchmarks import run_bell_delft2015_suite, run_redshift_and_toe_suite
from veriphy.distinguish import DISTINGUISH_REGISTRY
from veriphy.dsl import DSLParseError, parse_phys_file
from veriphy.kg import FormalKnowledgeGraph
from veriphy.ledger import (
    audit_assumption_withdrawal,
    format_comparison_table,
    format_ledger_report,
)
from veriphy.lsp import PhysLSPServer
from veriphy.repl import VeriphyREPL
from veriphy.runner import run_phys_file


def _cmd_check(args: argparse.Namespace) -> int:
    path = Path(args.file)
    try:
        mod = parse_phys_file(path)
    except (DSLParseError, FileNotFoundError) as exc:
        print(f"ERROR parsing {path}: {exc}", file=sys.stderr)
        return 1
    print(f"Parsed {path} cleanly (sha256: {mod.source_sha256[:16]}...)")
    print(f"  Theories   : {[t.name for t in mod.theories]}")
    print(f"  Morphisms  : {[m.name for m in mod.morphisms]}")
    print(f"  Experiments: {[e.name for e in mod.experiments]}")
    print(f"  Bridges    : {[b.name for b in mod.bridges]}")
    if args.json:
        print(json.dumps(mod.to_dict(), indent=2, default=str))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    res = run_phys_file(args.file, root_dir=root)
    print(f"=== veriphy run: {args.file} (sha256: {res.module.source_sha256[:16]}...) ===")
    print("\n--- Verified Derivations (Isolated Kernel Subprocess) ---")
    for key, v in res.derivation_verdicts.items():
        status = "VERIFIED" if v.verified else f"REJECTED ({v.error})"
        print(f"  [{v.backend:<9}] {key:<46} -> {status}")

    if res.morphism_verdicts:
        print("\n--- Verified Inter-Theory Morphisms ---")
        for key, v in res.morphism_verdicts.items():
            status = "VERIFIED" if v.verified else f"REJECTED ({v.error})"
            print(f"  [{v.backend:<9}] {key:<46} -> {status}")

    if res.ledgers:
        print("\n--- 4-Channel Empirical Bridge Comparison ---")
        print(format_comparison_table(res.ledgers))
        if args.verbose:
            for lg in res.ledgers:
                print()
                print(format_ledger_report(lg))

    if res.extra_constraints:
        print("\n--- Derived Joint Parameter Constraints ---")
        for cname, cdata in res.extra_constraints.items():
            print(f"  [{cname}] {json.dumps(cdata, indent=2)}")

    if args.json:
        out = {
            "derivations": {k: v.to_dict() for k, v in res.derivation_verdicts.items()},
            "morphisms": {k: v.to_dict() for k, v in res.morphism_verdicts.items()},
            "ledgers": [lg.to_dict() for lg in res.ledgers],
            "extra_constraints": res.extra_constraints,
        }
        print(json.dumps(out, indent=2))
    return 0


def _cmd_distinguish(args: argparse.Namespace) -> int:
    key = (args.theory_a, args.theory_b)
    if key not in DISTINGUISH_REGISTRY:
        avail = [f"{a} {b}" for a, b in DISTINGUISH_REGISTRY]
        print(f"Unknown theory pair {args.theory_a} vs {args.theory_b}. Available: {avail}", file=sys.stderr)
        return 1
    fn = DISTINGUISH_REGISTRY[key]
    res = fn(target_sigma=args.sigma)
    print(f"=== veriphy distinguish: {res.theory_a} vs {res.theory_b} ===")
    print(f"  Observable       : {res.observable}")
    print(f"  Control Variable : {res.control_variable}")
    print(f"  Optimal Regime   : {res.optimal_setting}")
    print(f"  Minimax Sep.     : {res.minimax_separation_sigma:.2f}σ (power @ 5σ = {res.power_at_5sigma:.3f})")
    print(f"  Nuisance Policy  : {res.nuisance_treatment}")
    print(f"  Summary          : {res.summary}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    print("=" * 84)
    print("  veriphy v0.2 — FULL MULTI-DOMAIN EMPIRICAL PHYSICS VERIFICATION SUITE")
    print("  (Isolated stdlib kernel + Real Delft 2015 Bell + Real LIGO GW150914 + GR/QED/SR)")
    print("=" * 84)

    bell = run_bell_delft2015_suite(root)
    red = run_redshift_and_toe_suite(root)

    # Dynamically execute all 4 new `.phys` benchmark files end-to-end!
    new_phys_files = [
        "examples/ppn_mercury_cassini.phys",
        "examples/hydrogen_spectroscopy.phys",
        "examples/sr_muon_morphism.phys",
        "examples/gw150914_graviton.phys",
    ]
    dynamic_ledgers = []
    morph_verdicts = {}
    ppn_constraint = None
    for pf in new_phys_files:
        if (root / pf).exists():
            r = run_phys_file(pf, root_dir=root)
            dynamic_ledgers.extend(r.ledgers)
            morph_verdicts.update(r.morphism_verdicts)
            if "ppn_2d_and_brans_dicke" in r.extra_constraints:
                ppn_constraint = r.extra_constraints["ppn_2d_and_brans_dicke"]

    print("\n--- PLUGGABLE BACKENDS & INTER-THEORY MORPHISMS ---")
    print(f"  [lean4]      Fine's Theorem attestation : verified={bell['lean4_fines_verdict'].verified} (trust={bell['lean4_fines_verdict'].raw_report.get('trust_tag')})")
    print(f"  [phys-lite]  Eberhard Fin(81) 3-outcome : verified={bell['eberhard_verdict'].verified} (fair_sampling_required=False)")
    for mname, mv in morph_verdicts.items():
        print(f"  [morphism]   {mname:<26} : verified={mv.verified} ({mv.raw_report.get('conclusion', {}).get('prop', '')})")

    all_ledgers = bell["ledgers"] + red["ledgers"] + dynamic_ledgers
    print("\n--- FULL MULTI-THEORY 4-CHANNEL COMPARISON MATRIX ---")
    print(format_comparison_table(all_ledgers))

    if args.verbose:
        print("\n--- DETAILED 4-CHANNEL LEDGERS ---")
        for lg in all_ledgers:
            print()
            print(format_ledger_report(lg))

    print("\n--- ASSUMPTION-WITHDRAWAL AUDIT (`veriphy audit`) ---")
    for label, aud in bell["audits"].items():
        status = "SURVIVES" if aud["claim_survives_withdrawal"] else "BREAKS"
        print(f"  [{status:<8}] {label}: {aud['explanation']}")

    print("\n--- JOINT PARAMETER CONSTRAINTS ---")
    ac = red["alpha_constraint"]
    lo, hi = ac["allowed_interval"]
    print(f"  EEP α (Pound-Snider + Galileo 5/6) : {ac['combined_estimate']:+.2e} +- {ac['combined_1sigma']:.2e}  |  95%: [{lo:+.2e}, {hi:+.2e}]")
    if ppn_constraint:
        print(
            f"  PPN (Cassini + Mercury)            : γ-1={ppn_constraint['gamma_minus_1_est']:+.1e}+-{ppn_constraint['gamma_1sigma']:.1e}, "
            f"β-1={ppn_constraint['beta_minus_1_est']:+.1e}+-{ppn_constraint['beta_1sigma']:.1e}  |  "
            f"Brans-Dicke ω_BD > {ppn_constraint['brans_dicke_omega_2sigma_lower_bound']:,.0f} (2σ)"
        )

    print("\n--- DISCOVERY WORKBENCH (`veriphy distinguish`, >5σ minimax nuisance-profiled) ---")
    for (ta, tb), fn in DISTINGUISH_REGISTRY.items():
        dres = fn(target_sigma=5.0)
        print(f"  [{ta:<6} vs {tb:<15}] -> {dres.summary}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    if args.file:
        all_ledgers = run_phys_file(args.file, root_dir=root).ledgers
    else:
        bell = run_bell_delft2015_suite(root)
        red = run_redshift_and_toe_suite(root)
        all_ledgers = bell["ledgers"] + red["ledgers"]
    assumption = args.withdraw
    print(f"Auditing withdrawal of '{assumption}' across {len(all_ledgers)} verified claims:\n")
    for lg in all_ledgers:
        res = audit_assumption_withdrawal(lg, assumption)
        tag = "SURVIVES" if res["claim_survives_withdrawal"] else "BREAKS  "
        print(f"  [{tag}] {lg.claim_name:<38} -> {res['explanation']}")
    return 0


def _cmd_graph(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    kg = FormalKnowledgeGraph(args.db)
    try:
        files = [Path(args.file)] if args.file else sorted((root / "examples").glob("*.phys"))
        for pf in files:
            r = run_phys_file(pf, root_dir=root)
            kg.index_run_result(r)
        st = kg.stats()
        print(f"Formal Knowledge Graph indexed ({st['nodes']} nodes, {st['edges']} edges): {st['by_kind']}")
        if args.depends_on:
            deps = kg.query_dependents(args.depends_on)
            print(f"Nodes transitively depending on '{args.depends_on}' ({len(deps)}):")
            for d in deps:
                print(f"  - {d}")
        if args.mermaid:
            print("\n```mermaid")
            print(kg.export_mermaid())
            print("```")
    finally:
        kg.close()
    return 0


def _cmd_lsp(_args: argparse.Namespace) -> int:
    PhysLSPServer().serve_stdio()
    return 0


def _cmd_repl(args: argparse.Namespace) -> int:
    VeriphyREPL(args.root).loop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="veriphy", description="veriphy Empirical Physics Verification Engine")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Parse and validate a declarative .phys file")
    p_check.add_argument("file", help="Path to .phys file")
    p_check.add_argument("--json", action="store_true", help="Print compiled AST as JSON")
    p_check.set_defaults(func=_cmd_check)

    p_run = sub.add_parser("run", help="Dynamically compile, kernel-verify, and empirically execute a .phys file")
    p_run.add_argument("file", help="Path to .phys file")
    p_run.add_argument("--root", default=".", help="Workspace root directory")
    p_run.add_argument("-v", "--verbose", action="store_true", help="Print full 4-Channel Ledgers")
    p_run.add_argument("--json", action="store_true", help="Print canonical JSON output")
    p_run.set_defaults(func=_cmd_run)

    p_dist = sub.add_parser("distinguish", help="Find >5σ nuisance-profiled discriminating experiment between two theories")
    p_dist.add_argument("theory_a", help="First theory (e.g. GR, SR, Dirac)")
    p_dist.add_argument("theory_b", help="Second theory (e.g. BransDicke, Galilean, QED, MassiveGraviton)")
    p_dist.add_argument("--sigma", type=float, default=5.0, help="Target minimax separation in sigma")
    p_dist.set_defaults(func=_cmd_distinguish)

    p_demo = sub.add_parser("demo", help="Run full multi-domain verification suite")
    p_demo.add_argument("--root", default=".", help="Workspace root directory")
    p_demo.add_argument("-v", "--verbose", action="store_true", help="Print full 4-Channel Ledgers")
    p_demo.set_defaults(func=_cmd_demo)

    p_compare = sub.add_parser("compare", help="Alias for demo comparison matrix")
    p_compare.add_argument("--root", default=".", help="Workspace root directory")
    p_compare.add_argument("-v", "--verbose", action="store_true")
    p_compare.set_defaults(func=_cmd_demo)

    p_audit = sub.add_parser("audit", help="Trace which claims survive or break if an assumption is withdrawn")
    p_audit.add_argument("--withdraw", required=True, help="Assumption or postulate ID to withdraw")
    p_audit.add_argument("file", nargs="?", default=None, help="Optional .phys file to audit")
    p_audit.add_argument("--root", default=".", help="Workspace root directory")
    p_audit.set_defaults(func=_cmd_audit)

    p_graph = sub.add_parser("graph", help="Build and query the SQLite Formal Knowledge Graph")
    p_graph.add_argument("file", nargs="?", default=None, help="Optional single .phys file (defaults to all examples)")
    p_graph.add_argument("--db", default=":memory:", help="SQLite DB path (default: in-memory)")
    p_graph.add_argument("--depends-on", default=None, help="List all verified nodes depending on this postulate/assumption")
    p_graph.add_argument("--mermaid", action="store_true", help="Export Mermaid dependency flowchart")
    p_graph.add_argument("--root", default=".", help="Workspace root directory")
    p_graph.set_defaults(func=_cmd_graph)

    p_lsp = sub.add_parser("lsp", help="Run the .phys Language Server Protocol (JSON-RPC 2.0 over stdio)")
    p_lsp.set_defaults(func=_cmd_lsp)

    p_repl = sub.add_parser("repl", help="Start interactive physics derivation & verification REPL")
    p_repl.add_argument("--root", default=".", help="Workspace root directory")
    p_repl.set_defaults(func=_cmd_repl)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
