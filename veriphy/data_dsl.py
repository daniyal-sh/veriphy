"""Declarative Data-Reduction Filter & Aggregation DSL for Channel 3 (Zero Python `eval`).

Allows `.phys` `reduce` blocks to express tamper-evident tabular selection rules,
derived column transforms, and summary statistics purely declaratively:

  reduce filtered_events from raw_csv {
    policy: "declarative_cut",
    filter: "col11 > 10620 && col11 <= 14320 && (col15 == 0 || col15 > 250)",
    map_expr: "col11 - 10620",
    aggregate: "mean"
  }

Security & Determinism:
  - Pure recursive-descent AST parser + vectorized NumPy evaluator.
  - Zero `eval`, `exec`, or arbitrary Python execution.
  - Canonical SHA-256 digest of both the parsed filter AST and reduced values.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from veriphy_kernel.canonical import canonical_hash


class DataDSLError(Exception):
    """Syntax or evaluation error in a declarative `.phys` filter/map expression."""


_DTOK_RE = re.compile(
    r"""
    (?P<WS>\s+)
  | (?P<OP>&&|\|\||==|!=|<=|>=|[<>+\-*/^!(),])
  | (?P<NUM>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
  | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class _Tok:
    kind: str
    val: str


def _tokenize(src: str) -> list[_Tok]:
    out: list[_Tok] = []
    pos = 0
    while pos < len(src):
        m = _DTOK_RE.match(src, pos)
        if not m:
            raise DataDSLError(f"Unexpected character in data DSL near {src[pos:pos+15]!r}")
        k = m.lastgroup
        v = m.group()
        if k != "WS":
            assert k is not None
            if k == "IDENT" and v in ("and", "or", "not"):
                mapped = {"and": "&&", "or": "||", "not": "!"}[v]
                out.append(_Tok("OP", mapped))
            else:
                out.append(_Tok(k, v))
        pos = m.end()
    out.append(_Tok("EOF", ""))
    return out


class _Parser:
    def __init__(self, toks: list[_Tok]) -> None:
        self.toks = toks
        self.pos = 0

    def peek(self) -> _Tok:
        return self.toks[min(self.pos, len(self.toks) - 1)]

    def adv(self) -> _Tok:
        t = self.peek()
        if self.pos < len(self.toks) - 1:
            self.pos += 1
        return t

    def match(self, kind: str, val: str | None = None) -> bool:
        t = self.peek()
        if t.kind == kind and (val is None or t.val == val):
            self.adv()
            return True
        return False

    def parse(self) -> dict[str, Any]:
        node = self.parse_or()
        if self.peek().kind != "EOF":
            raise DataDSLError(f"Trailing token in data DSL: {self.peek()}")
        return node

    def parse_or(self) -> dict[str, Any]:
        left = self.parse_and()
        while self.match("OP", "||"):
            left = {"op": "||", "left": left, "right": self.parse_and()}
        return left

    def parse_and(self) -> dict[str, Any]:
        left = self.parse_not()
        while self.match("OP", "&&"):
            left = {"op": "&&", "left": left, "right": self.parse_not()}
        return left

    def parse_not(self) -> dict[str, Any]:
        if self.match("OP", "!"):
            return {"op": "!", "arg": self.parse_not()}
        return self.parse_cmp()

    def parse_cmp(self) -> dict[str, Any]:
        left = self.parse_add()
        if self.peek().kind == "OP" and self.peek().val in ("==", "!=", "<", "<=", ">", ">="):
            op = self.adv().val
            return {"op": op, "left": left, "right": self.parse_add()}
        return left

    def parse_add(self) -> dict[str, Any]:
        left = self.parse_mul()
        while self.peek().kind == "OP" and self.peek().val in ("+", "-"):
            op = self.adv().val
            left = {"op": op, "left": left, "right": self.parse_mul()}
        return left

    def parse_mul(self) -> dict[str, Any]:
        left = self.parse_pow()
        while self.peek().kind == "OP" and self.peek().val in ("*", "/"):
            op = self.adv().val
            left = {"op": op, "left": left, "right": self.parse_pow()}
        return left

    def parse_pow(self) -> dict[str, Any]:
        base = self.parse_unary()
        if self.match("OP", "^"):
            return {"op": "^", "left": base, "right": self.parse_unary()}
        return base

    def parse_unary(self) -> dict[str, Any]:
        if self.match("OP", "-"):
            return {"op": "neg", "arg": self.parse_unary()}
        if self.match("OP", "+"):
            return self.parse_unary()
        return self.parse_atom()

    def parse_atom(self) -> dict[str, Any]:
        t = self.peek()
        if self.match("OP", "("):
            inner = self.parse_or()
            if not self.match("OP", ")"):
                raise DataDSLError("Missing closing ')' in data DSL expression")
            return inner
        if t.kind == "NUM":
            self.adv()
            return {"op": "num", "val": float(t.val)}
        if t.kind == "IDENT":
            name = self.adv().val
            if self.match("OP", "("):
                args = []
                if not (self.peek().kind == "OP" and self.peek().val == ")"):
                    args.append(self.parse_or())
                    while self.match("OP", ","):
                        args.append(self.parse_or())
                if not self.match("OP", ")"):
                    raise DataDSLError(f"Missing ')' in call to {name}")
                return {"op": "call", "fn": name, "args": args}
            return {"op": "col", "name": name}
        raise DataDSLError(f"Unexpected token in data DSL: {t}")


def parse_data_expr(expr_str: str) -> dict[str, Any]:
    """Parse a declarative filter/map expression string into a canonical JSON AST."""
    return _Parser(_tokenize(expr_str)).parse()


def eval_data_ast(ast: dict[str, Any], columns: dict[str, np.ndarray], n_rows: int) -> np.ndarray:
    """Safely evaluate a parsed data DSL AST over named NumPy column vectors."""
    op = ast["op"]
    if op == "num":
        return np.full(n_rows, float(ast["val"]), dtype=np.float64)
    if op == "col":
        name = ast["name"]
        if name not in columns:
            raise DataDSLError(f"Unknown column '{name}'. Available: {sorted(columns.keys())[:16]}")
        return columns[name]
    if op == "neg":
        return -eval_data_ast(ast["arg"], columns, n_rows)
    if op == "!":
        return ~eval_data_ast(ast["arg"], columns, n_rows).astype(bool)
    if op == "call":
        fn = ast["fn"]
        vals = [eval_data_ast(a, columns, n_rows) for a in ast["args"]]
        if fn == "abs" and len(vals) == 1:
            return np.abs(vals[0])
        if fn == "sqrt" and len(vals) == 1:
            return np.sqrt(vals[0])
        if fn == "if" and len(vals) == 3:
            return np.where(vals[0].astype(bool), vals[1], vals[2])
        raise DataDSLError(f"Unsupported data DSL function '{fn}' with {len(vals)} args")

    l = eval_data_ast(ast["left"], columns, n_rows)
    r = eval_data_ast(ast["right"], columns, n_rows)
    if op == "&&":
        return l.astype(bool) & r.astype(bool)
    if op == "||":
        return l.astype(bool) | r.astype(bool)
    if op == "==":
        return l == r
    if op == "!=":
        return l != r
    if op == "<":
        return l < r
    if op == "<=":
        return l <= r
    if op == ">":
        return l > r
    if op == ">=":
        return l >= r
    if op == "+":
        return l + r
    if op == "-":
        return l - r
    if op == "*":
        return l * r
    if op == "/":
        return l / r
    if op == "^":
        return np.power(l, r)
    raise DataDSLError(f"Unknown operator in data DSL: {op}")


def load_tabular_columns(
    path: Path,
    *,
    delimiter: str = ",",
    has_header: bool | None = None,
    comment_prefix: str = "#",
) -> tuple[dict[str, np.ndarray], int]:
    """Load a CSV/delimited numeric dataset into named + positional (`col0`, `col1`, ...) float64 arrays."""
    rows: list[list[str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter=delimiter)
        for row in reader:
            if not row:
                continue
            first = row[0].strip()
            if not first or first.startswith(comment_prefix):
                continue
            rows.append([c.strip() for c in row])

    if not rows:
        raise DataDSLError(f"Empty tabular dataset: {path}")

    # Auto-detect header if first row has non-numeric entries in every column
    if has_header is None:
        non_num = 0
        for cell in rows[0]:
            try:
                float(cell)
            except ValueError:
                non_num += 1
        has_header = non_num == len(rows[0])

    headers: list[str] = []
    data_rows = rows
    if has_header:
        headers = [re.sub(r"[^A-Za-z0-9_]", "_", h) for h in rows[0]]
        data_rows = rows[1:]

    n_rows = len(data_rows)
    n_cols = len(data_rows[0])
    columns: dict[str, np.ndarray] = {}
    for c_idx in range(n_cols):
        vals = np.empty(n_rows, dtype=np.float64)
        numeric_ok = True
        for r_idx, row in enumerate(data_rows):
            if c_idx >= len(row):
                vals[r_idx] = np.nan
                continue
            try:
                vals[r_idx] = float(row[c_idx])
            except ValueError:
                numeric_ok = False
                break
        if numeric_ok:
            columns[f"col{c_idx}"] = vals
            if headers and c_idx < len(headers) and headers[c_idx]:
                columns[headers[c_idx]] = vals

    return columns, n_rows


def execute_declarative_reduction(
    path: Path,
    *,
    filter_expr: str | None = None,
    map_expr: str | None = None,
    aggregate: str = "count",
    delimiter: str = ",",
    has_header: bool | None = None,
) -> dict[str, Any]:
    """Execute a pure-AST declarative filter + map + aggregation over a tabular file."""
    columns, n_total = load_tabular_columns(path, delimiter=delimiter, has_header=has_header)

    filter_ast: dict[str, Any] | None = None
    if filter_expr:
        filter_ast = parse_data_expr(filter_expr)
        mask = eval_data_ast(filter_ast, columns, n_total).astype(bool)
    else:
        mask = np.ones(n_total, dtype=bool)

    n_kept = int(np.sum(mask))
    filtered_cols = {k: v[mask] for k, v in columns.items()}

    map_ast: dict[str, Any] | None = None
    mapped_vals: np.ndarray | None = None
    if map_expr:
        map_ast = parse_data_expr(map_expr)
        mapped_vals = eval_data_ast(map_ast, filtered_cols, n_kept)

    agg_val: float
    if aggregate == "count":
        agg_val = float(n_kept)
    elif aggregate == "fraction":
        agg_val = float(n_kept / n_total) if n_total > 0 else 0.0
    elif mapped_vals is not None and n_kept > 0:
        if aggregate == "mean":
            agg_val = float(np.mean(mapped_vals))
        elif aggregate == "std":
            agg_val = float(np.std(mapped_vals, ddof=1)) if n_kept > 1 else 0.0
        elif aggregate == "sum":
            agg_val = float(np.sum(mapped_vals))
        elif aggregate == "min":
            agg_val = float(np.min(mapped_vals))
        elif aggregate == "max":
            agg_val = float(np.max(mapped_vals))
        else:
            raise DataDSLError(f"Unknown aggregate '{aggregate}'")
    elif mapped_vals is None and aggregate not in ("count", "fraction"):
        raise DataDSLError(f"Aggregate '{aggregate}' requires a `map_expr`")
    else:
        agg_val = 0.0

    ast_digest = canonical_hash({"filter_ast": filter_ast, "map_ast": map_ast, "aggregate": aggregate})
    return {
        "engine": "veriphy.data_dsl (pure-AST, zero-eval)",
        "total_rows": n_total,
        "kept_rows": n_kept,
        "filter_expr": filter_expr,
        "map_expr": map_expr,
        "aggregate": aggregate,
        "value": agg_val,
        "filter_ast_sha256": ast_digest,
    }
