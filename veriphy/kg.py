"""Persistent SQLite Formal Knowledge Graph (inspired by arXiv:2612.02353).

Extracts nodes and typed dependency edges directly from kernel-verified
certificates and 4-Channel Ledgers (never unverified comments), enabling:
  - Instant provenance queries: `dependents(node_id)`, `ancestors(node_id)`
  - Cross-theory reuse statistics
  - Mermaid flowchart export (`export_mermaid`) for visualizing the verified
    Postulate -> Derivation -> Bridge -> Experiment DAG -> Data graph!
"""

from __future__ import annotations

import json
import sqlite3
from collections import deque
from pathlib import Path
from typing import Any

from veriphy.ledger import VerificationLedger
from veriphy.runner import RunResult


class FormalKnowledgeGraph:
    """SQLite-backed dependency graph over kernel-verified veriphy artifacts."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS nodes (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                label TEXT NOT NULL,
                sha256 TEXT,
                meta_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS edges (
                src TEXT NOT NULL,
                dst TEXT NOT NULL,
                rel TEXT NOT NULL,
                PRIMARY KEY (src, dst, rel)
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def add_node(self, node_id: str, kind: str, label: str, sha256: str = "", meta: dict[str, Any] | None = None) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO nodes (id, kind, label, sha256, meta_json) VALUES (?, ?, ?, ?, ?)",
            (node_id, kind, label, sha256, json.dumps(meta or {}, sort_keys=True, default=str)),
        )

    def add_edge(self, src: str, dst: str, rel: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO edges (src, dst, rel) VALUES (?, ?, ?)",
            (src, dst, rel),
        )

    def index_ledger(self, ledger: VerificationLedger) -> None:
        """Index a verified 4-Channel Ledger and all its Ch1/Ch3 dependencies."""
        ld = ledger.to_dict()
        lid = f"ledger:{ledger.claim_name}"
        tid = f"theory:{ledger.theory_name}"
        eid = f"reduction:{ledger.experiment_name}.{ledger.reduction_id}"
        self.add_node(lid, "Ledger", ledger.claim_name, ld["ledger_sha256"], {"flags": ld["flags"]})
        self.add_node(tid, "Theory", ledger.theory_name)
        self.add_node(eid, "Reduction", f"{ledger.experiment_name}.{ledger.reduction_id}", ledger.measurement_channel.get("dag_digest_sha256", ""))

        self.add_edge(lid, tid, "tests_theory")
        self.add_edge(lid, eid, "uses_reduction")

        prov = ledger.logic_verdict.provenance
        for bucket, kind, rel in (
            ("postulates_delta", "Postulate", "uses_postulate"),
            ("conjectures_c", "Conjecture", "uses_conjecture"),
            ("obligations_omega", "Obligation", "lifts_omega"),
            ("library_axioms_lambda", "LibraryAxiom", "uses_axiom"),
        ):
            for entry in prov.get(bucket, []):
                nid = f"{kind.lower()}:{entry['id']}"
                self.add_node(nid, kind, entry["id"], meta={"statement": entry.get("statement", ""), "status": entry.get("status", "")})
                self.add_edge(lid, nid, rel)

        for assum in ledger.measurement_channel.get("assumptions_introduced", []):
            aid = f"dag_assumption:{assum}"
            self.add_node(aid, "DAGAssumption", assum)
            self.add_edge(eid, aid, "introduces_assumption")

        for raw in ledger.measurement_channel.get("raw_roots", []):
            rid = f"raw:{raw['id']}"
            self.add_node(rid, "RawRecord", raw["id"], raw.get("sha256", ""), {"truncated": raw.get("provenance_truncated", False)})
            self.add_edge(eid, rid, "reduces_from")

        self.conn.commit()

    def index_run_result(self, run: RunResult) -> None:
        for mname, mv in run.morphism_verdicts.items():
            mid = f"morphism:{mname}"
            self.add_node(mid, "Morphism", mname, mv.certificate_sha256, {"verified": mv.verified})
        for lg in run.ledgers:
            self.index_ledger(lg)
        self.conn.commit()

    def stats(self) -> dict[str, Any]:
        cur = self.conn.cursor()
        n_nodes = cur.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        n_edges = cur.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        by_kind = dict(cur.execute("SELECT kind, COUNT(*) FROM nodes GROUP BY kind").fetchall())
        return {"nodes": n_nodes, "edges": n_edges, "by_kind": by_kind}

    def query_dependents(self, target_id: str) -> list[str]:
        """Return all node IDs that transitively depend on `target_id` (reverse BFS)."""
        # Allow matching either exact ID or bare suffix (e.g. 'locality' -> 'postulate:locality')
        cur = self.conn.cursor()
        roots = [
            row[0]
            for row in cur.execute("SELECT id FROM nodes WHERE id = ? OR label = ?", (target_id, target_id)).fetchall()
        ]
        visited: set[str] = set()
        q: deque[str] = deque(roots)
        dependents: list[str] = []
        while q:
            node = q.popleft()
            for (src,) in cur.execute("SELECT src FROM edges WHERE dst = ?", (node,)).fetchall():
                if src not in visited:
                    visited.add(src)
                    dependents.append(src)
                    q.append(src)
        return sorted(dependents)

    def query_ancestors(self, start_id: str) -> list[str]:
        """Return all dependency node IDs transitively used by `start_id`."""
        cur = self.conn.cursor()
        roots = [
            row[0]
            for row in cur.execute("SELECT id FROM nodes WHERE id = ? OR label = ?", (start_id, start_id)).fetchall()
        ]
        visited: set[str] = set()
        q: deque[str] = deque(roots)
        ancs: list[str] = []
        while q:
            node = q.popleft()
            for (dst,) in cur.execute("SELECT dst FROM edges WHERE src = ?", (node,)).fetchall():
                if dst not in visited:
                    visited.add(dst)
                    ancs.append(dst)
                    q.append(dst)
        return sorted(ancs)

    def export_mermaid(self, max_edges: int = 80) -> str:
        """Render the verified dependency graph as a GitHub-Flavored Mermaid flowchart."""
        cur = self.conn.cursor()
        nodes = cur.execute("SELECT id, kind, label FROM nodes ORDER BY kind, id").fetchall()
        edges = cur.execute("SELECT src, dst, rel FROM edges ORDER BY src, dst LIMIT ?", (max_edges,)).fetchall()
        id_map = {nid: f"n{i}" for i, (nid, _, _) in enumerate(nodes)}
        lines = ["flowchart LR"]
        for nid, kind, label in nodes:
            safe_lbl = f"{kind}: {label}".replace('"', "'")
            lines.append(f'  {id_map[nid]}["{safe_lbl}"]')
        for src, dst, rel in edges:
            if src in id_map and dst in id_map:
                lines.append(f"  {id_map[src]} -->|{rel}| {id_map[dst]}")
        return "\n".join(lines)
