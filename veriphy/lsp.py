"""Language Server Protocol (LSP) Server for `.phys` files (pure Python 3.12 stdlib).

Implements JSON-RPC 2.0 over stdio (`veriphy lsp`) for VS Code, Neovim, and Helix:
  - `textDocument/didOpen`, `didChange`: live syntax & dimensional homogeneity diagnostics
  - `textDocument/documentSymbol`: outline of theories, postulates, conjectures, derivations,
    calcs, morphisms, experiments, and bridges
  - `textDocument/hover`: hover info for symbols, declared dimensions, and postulates
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any

from veriphy.dsl import DSLParseError, PhysModule, parse_phys_source
from veriphy.expr_lang import DimensionalError, ExprParseError, infer_dim, parse_dim_expr, parse_math_expr


class PhysLSPServer:
    """Self-contained LSP server supporting both stdio transport and direct unit-test dispatch."""

    def __init__(self) -> None:
        self.documents: dict[str, str] = {}
        self.parsed: dict[str, PhysModule] = {}
        self.running = True

    def analyze_document(self, uri: str, text: str) -> list[dict[str, Any]]:
        """Parse `.phys` source and validate dimensional homogeneity; return LSP Diagnostics."""
        self.documents[uri] = text
        diagnostics: list[dict[str, Any]] = []
        try:
            mod = parse_phys_source(text, source_path=uri)
            self.parsed[uri] = mod
        except DSLParseError as exc:
            m = re.search(r"line (\d+), col (\d+)", str(exc))
            line = max(0, int(m.group(1)) - 1) if m else 0
            col = max(0, int(m.group(2)) - 1) if m else 0
            diagnostics.append(
                {
                    "range": {"start": {"line": line, "character": col}, "end": {"line": line, "character": col + 10}},
                    "severity": 1,
                    "source": "veriphy-dsl",
                    "message": str(exc),
                }
            )
            return diagnostics

        # Dimensional analysis diagnostics across declared theory constants, rules, and calcs!
        for th in mod.theories:
            dim_env = {}
            for c in th.consts:
                if "dim" in c:
                    try:
                        dim_env[c["name"]] = parse_dim_expr(str(c["dim"]))
                    except (DimensionalError, ExprParseError) as exc:
                        diagnostics.append(self._make_diag(text, c["name"], f"Invalid dimension on '{c['name']}': {exc}"))
            if dim_env:
                for calc in th.calcs:
                    try:
                        infer_dim(parse_math_expr(str(calc["spec"])), dim_env)
                    except (DimensionalError, ExprParseError) as exc:
                        diagnostics.append(self._make_diag(text, calc["id"], f"Dimensional error in calc '{calc['id']}': {exc}"))
                for r in th.rules:
                    try:
                        infer_dim(parse_math_expr(str(r["spec"])), dim_env)
                    except (DimensionalError, ExprParseError) as exc:
                        diagnostics.append(self._make_diag(text, r["id"], f"Dimensional error in rule '{r['id']}': {exc}"))
        return diagnostics

    def _make_diag(self, text: str, needle: str, message: str) -> dict[str, Any]:
        line_idx = 0
        for i, ln in enumerate(text.splitlines()):
            if needle in ln:
                line_idx = i
                break
        return {
            "range": {"start": {"line": line_idx, "character": 0}, "end": {"line": line_idx, "character": 80}},
            "severity": 1,
            "source": "veriphy-dim",
            "message": message,
        }

    def document_symbols(self, uri: str) -> list[dict[str, Any]]:
        mod = self.parsed.get(uri)
        text = self.documents.get(uri, "")
        if mod is None:
            return []

        def _range_of(name: str) -> dict[str, Any]:
            for i, ln in enumerate(text.splitlines()):
                pos = ln.find(name)
                if pos >= 0:
                    return {"start": {"line": i, "character": pos}, "end": {"line": i, "character": pos + len(name)}}
            return {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}}

        syms: list[dict[str, Any]] = []
        for th in mod.theories:
            children = []
            for p in th.postulates:
                children.append({"name": f"postulate {p['id']}", "kind": 14, "range": _range_of(p["id"]), "selectionRange": _range_of(p["id"])})
            for c in th.conjectures:
                children.append({"name": f"conjecture {c['id']}", "kind": 14, "range": _range_of(c["id"]), "selectionRange": _range_of(c["id"])})
            for d in th.derivations:
                children.append({"name": f"derive {d['id']}", "kind": 12, "range": _range_of(d["id"]), "selectionRange": _range_of(d["id"])})
            syms.append({"name": f"theory {th.name}", "kind": 5, "range": _range_of(th.name), "selectionRange": _range_of(th.name), "children": children})
        for m in mod.morphisms:
            syms.append({"name": f"morphism {m.name}", "kind": 12, "range": _range_of(m.name), "selectionRange": _range_of(m.name)})
        for e in mod.experiments:
            syms.append({"name": f"experiment {e.name}", "kind": 2, "range": _range_of(e.name), "selectionRange": _range_of(e.name)})
        for b in mod.bridges:
            syms.append({"name": f"bridge {b.name}", "kind": 11, "range": _range_of(b.name), "selectionRange": _range_of(b.name)})
        return syms

    def hover(self, uri: str, line: int, character: int) -> dict[str, Any] | None:
        text = self.documents.get(uri, "")
        mod = self.parsed.get(uri)
        lines = text.splitlines()
        if mod is None or line >= len(lines):
            return None
        ln = lines[line]
        # Extract identifier under cursor
        m = None
        for cand in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", ln):
            if cand.start() <= character <= cand.end():
                m = cand.group(0)
                break
        if not m:
            return None
        for th in mod.theories:
            if th.name == m:
                return {"contents": {"kind": "markdown", "value": f"**theory `{th.name}`** — {len(th.postulates)} postulates, {len(th.conjectures)} conjectures, {len(th.derivations)} derivations"}}
            for c in th.consts:
                if c["name"] == m:
                    dim_s = f" `[dim: {c['dim']}]`" if "dim" in c else " (dimensionless)"
                    return {"contents": {"kind": "markdown", "value": f"**const `{m}`** : `{c['type']}`{dim_s}"}}
            for p in th.postulates:
                if p["id"] == m:
                    return {"contents": {"kind": "markdown", "value": f"**Δ postulate `{m}`**: {p['statement']}"}}
            for c in th.conjectures:
                if c["id"] == m:
                    return {"contents": {"kind": "markdown", "value": f"**C conjecture `{m}`** *(CONDITIONAL)*: {c['statement']}"}}
        return None

    def handle_message(self, msg: dict[str, Any]) -> list[dict[str, Any]]:
        """Process one incoming JSON-RPC 2.0 message and return outbound responses/notifications."""
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params", {})

        if method == "initialize":
            return [{
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "capabilities": {
                        "textDocumentSync": 1,
                        "documentSymbolProvider": True,
                        "hoverProvider": True,
                    },
                    "serverInfo": {"name": "veriphy-lsp", "version": "0.2.0"},
                },
            }]
        if method == "shutdown":
            return [{"jsonrpc": "2.0", "id": req_id, "result": None}]
        if method == "exit":
            self.running = False
            return []
        if method == "textDocument/didOpen":
            td = params["textDocument"]
            diags = self.analyze_document(td["uri"], td["text"])
            return [{"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": td["uri"], "diagnostics": diags}}]
        if method == "textDocument/didChange":
            uri = params["textDocument"]["uri"]
            text = params["contentChanges"][-1]["text"]
            diags = self.analyze_document(uri, text)
            return [{"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": diags}}]
        if method == "textDocument/documentSymbol":
            uri = params["textDocument"]["uri"]
            return [{"jsonrpc": "2.0", "id": req_id, "result": self.document_symbols(uri)}]
        if method == "textDocument/hover":
            uri = params["textDocument"]["uri"]
            pos = params["position"]
            return [{"jsonrpc": "2.0", "id": req_id, "result": self.hover(uri, int(pos["line"]), int(pos["character"]))}]
        if req_id is not None:
            return [{"jsonrpc": "2.0", "id": req_id, "result": None}]
        return []

    def serve_stdio(self) -> None:
        """Run JSON-RPC 2.0 stdio loop."""
        stdin = sys.stdin.buffer
        stdout = sys.stdout.buffer
        while self.running:
            headers: dict[str, str] = {}
            while True:
                line = stdin.readline()
                if not line:
                    return
                if line in (b"\r\n", b"\n"):
                    break
                k, _, v = line.decode("ascii").partition(":")
                headers[k.strip().lower()] = v.strip()
            length = int(headers.get("content-length", "0"))
            if length <= 0:
                continue
            body = stdin.read(length)
            msg = json.loads(body.decode("utf-8"))
            for resp in self.handle_message(msg):
                raw = json.dumps(resp).encode("utf-8")
                stdout.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
                stdout.flush()
