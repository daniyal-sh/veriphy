"""Declarative `.phys` Language Lexer, Parser, & Compiler (v0.1).

Provides a clean Lean/Rust-inspired surface syntax for authoring theories,
experiments, and bridges, compiling them to canonical veriphy IR/JSON structures:

  theory LocalHiddenVariables {
    sort LHVModel [traits: PhysicalOntology]
    postulate locality : "Spacelike separated local responses" [supported_by: delft_timing_calibration]
    conjecture custom_bridge : "..."
    derive chsh_bound : "P(win | past) <= 3/4 + 3*(tau + tau^2)" by phys-lite(chsh_fin16, tau=108/10000000)
  }

  experiment Delft2015 {
    raw delft_raw from "data/raw/delft2015/bell_open_data.txt"
    reduce heralded_loophole_free from delft_raw { ... }
  }

  bridge LHV_on_Delft : LocalHiddenVariables -> Delft2015.heralded_loophole_free {
    using chsh_bound
    test supermartingale(bet=1/4)
  }
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from veriphy_kernel.canonical import canonical_hash


class DSLParseError(Exception):
    """Syntax error in a `.phys` file."""


@dataclass(frozen=True)
class Token:
    kind: str  # IDENT | STRING | NUMBER | SYMBOL | EOF
    value: str
    line: int
    col: int


_TOKEN_SPEC = re.compile(
    r"""
    (?P<WS>[ \t\r\n]+)
  | (?P<COMMENT>//[^\n]*|\#[^\n]*)
  | (?P<STRING>"(?:[^"\\]|\\.)*")
  | (?P<ARROW>->|<->)
  | (?P<NUMBER>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:/\d+)?)
  | (?P<IDENT>[A-Za-z_][A-Za-z0-9_\-]*)
  | (?P<SYMBOL>[{}\[\]():=,.;])
    """,
    re.VERBOSE,
)


def tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    line = 1
    line_start = 0
    pos = 0
    n = len(source)
    while pos < n:
        m = _TOKEN_SPEC.match(source, pos)
        if not m:
            col = pos - line_start + 1
            snippet = source[pos : pos + 20].replace("\n", "\\n")
            raise DSLParseError(f"Unexpected character at line {line}, col {col}: {snippet!r}")
        kind = m.lastgroup
        val = m.group()
        col = pos - line_start + 1
        if kind == "WS":
            newlines = val.count("\n")
            if newlines:
                line += newlines
                line_start = pos + val.rfind("\n") + 1
        elif kind == "COMMENT":
            pass
        elif kind == "STRING":
            # Preserve UTF-8 Unicode characters (e.g. †, α, μ, π, √) without Latin-1 mangling
            unquoted = val[1:-1].replace('\\"', '"').replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\")
            tokens.append(Token("STRING", unquoted, line, col))
        elif kind == "ARROW":
            tokens.append(Token("SYMBOL", val, line, col))
        else:
            assert kind is not None
            tokens.append(Token(kind, val, line, col))
        pos = m.end()
    tokens.append(Token("EOF", "", line, pos - line_start + 1))
    return tokens


# ---------------------------------------------------------------------------
# AST Nodes for `.phys` Files
# ---------------------------------------------------------------------------


@dataclass
class TheoryDecl:
    name: str
    tags: list[str] = field(default_factory=list)
    entails: list[str] = field(default_factory=list)
    sorts: list[dict[str, Any]] = field(default_factory=list)
    consts: list[dict[str, Any]] = field(default_factory=list)
    rules: list[dict[str, Any]] = field(default_factory=list)
    postulates: list[dict[str, Any]] = field(default_factory=list)
    conjectures: list[dict[str, Any]] = field(default_factory=list)
    derivations: list[dict[str, Any]] = field(default_factory=list)
    calcs: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ExperimentDecl:
    name: str
    raws: list[dict[str, Any]] = field(default_factory=list)
    calibrations: list[dict[str, Any]] = field(default_factory=list)
    reductions: list[dict[str, Any]] = field(default_factory=list)
    interpretations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class InterpretationDecl:
    """Global operational probe interpretation mapping a Theory's abstract terms to physical observables."""

    name: str
    theory_name: str
    bindings: dict[str, Any] = field(default_factory=dict)


@dataclass
class BridgeDecl:
    name: str
    theory_name: str
    experiment_name: str
    reduction_name: str
    using_claims: list[str] = field(default_factory=list)
    using_interpretation: str | None = None
    operating_box: dict[str, tuple[str, str]] = field(default_factory=dict)
    discharge_omega: dict[str, Any] = field(default_factory=dict)
    allow_conditional_omega: bool = False
    predictions: dict[str, str] = field(default_factory=dict)
    test_method: str = ""
    test_args: dict[str, Any] = field(default_factory=dict)


@dataclass
class MorphismDecl:
    name: str
    source_theory: str
    target_theory: str
    kind: str = "limit"  # limit | coarse_grain | dual_to | effective_match
    regime: str = ""
    backend: str = "phys-lite"
    args: dict[str, Any] = field(default_factory=dict)
    statement: str = ""


@dataclass
class PhysModule:
    source_path: str
    source_sha256: str
    imports: list[str] = field(default_factory=list)
    theories: list[TheoryDecl] = field(default_factory=list)
    experiments: list[ExperimentDecl] = field(default_factory=list)
    interpretations: list[InterpretationDecl] = field(default_factory=list)
    bridges: list[BridgeDecl] = field(default_factory=list)
    morphisms: list[MorphismDecl] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "imports": list(self.imports),
            "theories": [t.__dict__ for t in self.theories],
            "experiments": [e.__dict__ for e in self.experiments],
            "interpretations": [i.__dict__ for i in self.interpretations],
            "bridges": [b.__dict__ for b in self.bridges],
            "morphisms": [m.__dict__ for m in self.morphisms],
        }


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------


class Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def expect(self, kind: str, value: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            exp = f"{kind}({value})" if value is not None else kind
            raise DSLParseError(
                f"Expected {exp} at line {tok.line}, col {tok.col}, got {tok.kind}({tok.value!r})"
            )
        return self.advance()

    def match_sym(self, sym: str) -> bool:
        if self.peek().kind == "SYMBOL" and self.peek().value == sym:
            self.advance()
            return True
        return False

    def match_ident(self, word: str) -> bool:
        if self.peek().kind == "IDENT" and self.peek().value == word:
            self.advance()
            return True
        return False

    def parse_value(self) -> Any:
        tok = self.peek()
        if tok.kind == "STRING":
            return self.advance().value
        if tok.kind == "NUMBER":
            raw = self.advance().value
            if "/" in raw:
                return Fraction(raw)
            if "." in raw or "e" in raw or "E" in raw:
                return float(raw)
            return int(raw)
        if tok.kind == "IDENT":
            v = self.advance().value
            if v == "true":
                return True
            if v == "false":
                return False
            return v
        if tok.kind == "SYMBOL" and tok.value == "[":
            return self.parse_list()
        if tok.kind == "SYMBOL" and tok.value == "{":
            return self.parse_kv_block()
        raise DSLParseError(f"Unexpected value token at line {tok.line}, col {tok.col}: {tok}")

    def parse_list(self) -> list[Any]:
        self.expect("SYMBOL", "[")
        items: list[Any] = []
        while not (self.peek().kind == "SYMBOL" and self.peek().value == "]"):
            items.append(self.parse_value())
            if not self.match_sym(","):
                break
        self.expect("SYMBOL", "]")
        return items

    def parse_kv_block(self) -> dict[str, Any]:
        self.expect("SYMBOL", "{")
        res: dict[str, Any] = {}
        while not (self.peek().kind == "SYMBOL" and self.peek().value == "}"):
            k = self.expect("IDENT").value
            self.expect("SYMBOL", ":")
            v = self.parse_value()
            res[k] = v
            self.match_sym(",")
            self.match_sym(";")
        self.expect("SYMBOL", "}")
        return res

    def parse_bracket_attrs(self) -> dict[str, Any]:
        """Parse optional `[key: value, ...]` attribute annotations."""
        attrs: dict[str, Any] = {}
        if not self.match_sym("["):
            return attrs
        while not (self.peek().kind == "SYMBOL" and self.peek().value == "]"):
            k = self.expect("IDENT").value
            self.expect("SYMBOL", ":")
            v = self.parse_value()
            attrs[k] = v
            if not self.match_sym(","):
                break
        self.expect("SYMBOL", "]")
        return attrs

    def parse_call_args(self) -> dict[str, Any]:
        """Parse `(arg1, key=val, ...)` into dict (positional args under `_pos`)."""
        self.expect("SYMBOL", "(")
        args: dict[str, Any] = {}
        pos_args: list[Any] = []
        while not (self.peek().kind == "SYMBOL" and self.peek().value == ")"):
            if self.peek().kind == "IDENT" and self.peek(1).kind == "SYMBOL" and self.peek(1).value == "=":
                k = self.advance().value
                self.advance()  # '='
                args[k] = self.parse_value()
            else:
                pos_args.append(self.parse_value())
            if not self.match_sym(","):
                break
        self.expect("SYMBOL", ")")
        if pos_args:
            args["_pos"] = pos_args
        return args

    def parse_module(self, source_path: str, source_sha256: str) -> PhysModule:
        mod = PhysModule(source_path=source_path, source_sha256=source_sha256)
        while self.peek().kind != "EOF":
            kw = self.expect("IDENT").value
            if kw == "import":
                mod.imports.append(self.expect("STRING").value)
                self.match_sym(";")
            elif kw == "theory":
                mod.theories.append(self.parse_theory())
            elif kw == "experiment":
                mod.experiments.append(self.parse_experiment())
            elif kw == "interpretation":
                mod.interpretations.append(self.parse_interpretation())
            elif kw == "bridge":
                mod.bridges.append(self.parse_bridge())
            elif kw == "morphism":
                mod.morphisms.append(self.parse_morphism())
            else:
                tok = self.peek()
                raise DSLParseError(f"Unknown top-level keyword '{kw}' near line {tok.line}")
        return mod

    def parse_interpretation(self) -> InterpretationDecl:
        name = self.expect("IDENT").value
        self.expect("IDENT", "for")
        theory_name = self.expect("IDENT").value
        bindings = self.parse_kv_block()
        return InterpretationDecl(name=name, theory_name=theory_name, bindings=bindings)

    def parse_morphism(self) -> MorphismDecl:
        name = self.expect("IDENT").value
        self.expect("SYMBOL", ":")
        src = self.expect("IDENT").value
        self.expect("SYMBOL", "->")
        tgt = self.expect("IDENT").value
        m = MorphismDecl(name=name, source_theory=src, target_theory=tgt)
        self.expect("SYMBOL", "{")
        while not (self.peek().kind == "SYMBOL" and self.peek().value == "}"):
            kw = self.expect("IDENT").value
            if kw == "kind":
                self.expect("SYMBOL", ":")
                m.kind = str(self.parse_value())
            elif kw == "regime":
                self.expect("SYMBOL", ":")
                m.regime = str(self.parse_value())
            elif kw == "statement":
                self.expect("SYMBOL", ":")
                m.statement = str(self.parse_value())
            elif kw == "verify":
                self.expect("IDENT", "by")
                m.backend = self.expect("IDENT").value
                m.args = self.parse_call_args()
            else:
                raise DSLParseError(f"Unknown keyword '{kw}' inside morphism '{name}'")
            self.match_sym(";")
            self.match_sym(",")
        self.expect("SYMBOL", "}")
        return m

    def parse_theory(self) -> TheoryDecl:
        name = self.expect("IDENT").value
        attrs = self.parse_bracket_attrs()
        tags = attrs.get("tags", [])
        if isinstance(tags, str):
            tags = [tags]
        entails = attrs.get("entails", [])
        if isinstance(entails, str):
            entails = [entails]
        th = TheoryDecl(name=name, tags=list(tags), entails=list(entails))
        self.expect("SYMBOL", "{")
        while not (self.peek().kind == "SYMBOL" and self.peek().value == "}"):
            kw = self.expect("IDENT").value
            if kw == "sort":
                sname = self.expect("IDENT").value
                sattrs = self.parse_bracket_attrs()
                th.sorts.append({"name": sname, **sattrs})
            elif kw == "const":
                cname = self.expect("IDENT").value
                self.expect("SYMBOL", ":")
                cty = self.expect("IDENT").value
                cattrs = self.parse_bracket_attrs()
                val = None
                if self.match_sym("="):
                    val = self.parse_value()
                th.consts.append({"name": cname, "type": cty, "value": val, **cattrs})
            elif kw == "rule":
                rname = self.expect("IDENT").value
                self.expect("SYMBOL", ":")
                rspec = self.expect("STRING").value
                rattrs = self.parse_bracket_attrs()
                th.rules.append({"id": rname, "spec": rspec, **rattrs})
            elif kw == "calc":
                cname = self.expect("IDENT").value
                self.expect("SYMBOL", ":")
                cspec = self.expect("STRING").value
                ckv = self.parse_kv_block()
                th.calcs.append({"id": cname, "spec": cspec, **ckv})
            elif kw == "postulate":
                pname = self.expect("IDENT").value
                self.expect("SYMBOL", ":")
                stmt = self.expect("STRING").value
                pattrs = self.parse_bracket_attrs()
                th.postulates.append({"id": pname, "statement": stmt, **pattrs})
            elif kw == "conjecture":
                cname = self.expect("IDENT").value
                self.expect("SYMBOL", ":")
                stmt = self.expect("STRING").value
                cattrs = self.parse_bracket_attrs()
                th.conjectures.append({"id": cname, "statement": stmt, **cattrs})
            elif kw == "derive":
                dname = self.expect("IDENT").value
                self.expect("SYMBOL", ":")
                stmt = self.expect("STRING").value
                self.expect("IDENT", "by")
                backend = self.expect("IDENT").value
                args = self.parse_call_args()
                th.derivations.append({
                    "id": dname,
                    "statement": stmt,
                    "backend": backend,
                    "args": args,
                })
            else:
                raise DSLParseError(f"Unknown keyword '{kw}' inside theory '{name}'")
            self.match_sym(";")
        self.expect("SYMBOL", "}")
        return th

    def parse_experiment(self) -> ExperimentDecl:
        name = self.expect("IDENT").value
        exp = ExperimentDecl(name=name)
        self.expect("SYMBOL", "{")
        while not (self.peek().kind == "SYMBOL" and self.peek().value == "}"):
            kw = self.expect("IDENT").value
            if kw == "raw":
                rid = self.expect("IDENT").value
                self.expect("IDENT", "from")
                path = self.expect("STRING").value
                attrs = self.parse_bracket_attrs()
                exp.raws.append({"id": rid, "path": path, **attrs})
            elif kw == "calibration":
                cid = self.expect("IDENT").value
                kv = self.parse_kv_block()
                exp.calibrations.append({"id": cid, "params": kv})
            elif kw == "reduce":
                rid = self.expect("IDENT").value
                self.expect("IDENT", "from")
                if self.peek().kind == "SYMBOL" and self.peek().value == "[":
                    parents = [str(x) for x in self.parse_list()]
                else:
                    parents = [self.expect("IDENT").value]
                kv = self.parse_kv_block()
                exp.reductions.append({"id": rid, "parents": parents, **kv})
            elif kw == "interpret":
                kv = self.parse_kv_block()
                exp.interpretations.append(kv)
            else:
                raise DSLParseError(f"Unknown keyword '{kw}' inside experiment '{name}'")
            self.match_sym(";")
        self.expect("SYMBOL", "}")
        return exp

    def parse_bridge(self) -> BridgeDecl:
        name = self.expect("IDENT").value
        self.expect("SYMBOL", ":")
        th_name = self.expect("IDENT").value
        self.expect("SYMBOL", "->")
        exp_name = self.expect("IDENT").value
        self.expect("SYMBOL", ".")
        red_name = self.expect("IDENT").value
        br = BridgeDecl(
            name=name,
            theory_name=th_name,
            experiment_name=exp_name,
            reduction_name=red_name,
        )
        self.expect("SYMBOL", "{")
        while not (self.peek().kind == "SYMBOL" and self.peek().value == "}"):
            kw = self.expect("IDENT").value
            if kw == "using":
                br.using_claims.append(self.expect("IDENT").value)
            elif kw == "using_interpretation":
                br.using_interpretation = self.expect("IDENT").value
            elif kw == "operating_box":
                box_kv = self.parse_kv_block()
                for k, v in box_kv.items():
                    if isinstance(v, list) and len(v) == 2:
                        br.operating_box[k] = (str(v[0]), str(v[1]))
            elif kw == "discharge_omega":
                br.discharge_omega.update(self.parse_kv_block())
            elif kw == "allow_conditional_omega":
                self.match_sym(":")
                self.match_sym("=")
                br.allow_conditional_omega = bool(self.parse_value())
            elif kw == "predict":
                obs = self.expect("IDENT").value
                self.expect("SYMBOL", "=")
                val = self.parse_value()
                br.predictions[obs] = str(val)
            elif kw == "test":
                br.test_method = self.expect("IDENT").value
                br.test_args = self.parse_call_args()
            else:
                raise DSLParseError(f"Unknown keyword '{kw}' inside bridge '{name}'")
            self.match_sym(";")
        self.expect("SYMBOL", "}")
        return br


def parse_phys_source(source: str, source_path: str = "<memory>") -> PhysModule:
    """Parse `.phys` source code into a `PhysModule` AST."""
    tokens = tokenize(source)
    return Parser(tokens).parse_module(source_path, canonical_hash(source))


def parse_phys_file(path: Path | str) -> PhysModule:
    p = Path(path)
    src = p.read_text(encoding="utf-8")
    return parse_phys_source(src, source_path=str(p))
