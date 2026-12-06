"""Interactive Physics Derivation & Verification REPL (`veriphy repl`)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from veriphy.backends import verify_certificate_subprocess
from veriphy.engine.calculus import euler_lagrange, symbolic_diff
from veriphy.engine.egraph import ProofProducingEGraph, RewriteRule
from veriphy.engine.operators import CommutationRelation, format_nc_linear, normal_order, expand_nc_expr
from veriphy.engine.tensors import canonicalize_tensor_monomial
from veriphy.expr_lang import BinOp, DimensionalError, format_mexpr, infer_dim, parse_dim_expr, parse_math_expr
from veriphy.runner import run_phys_file
from veriphy_kernel.ir import Dim


class VeriphyREPL:
    """Stateful interactive derivation explorer that emits kernel-verified steps."""

    def __init__(self, root_dir: Path | str = ".") -> None:
        self.root_dir = Path(root_dir).resolve()
        self.dims: dict[str, Dim] = {}
        self.rules: list[RewriteRule] = []

    def eval_command(self, line: str) -> str:
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("//"):
            return ""
        if s in (":help", "help"):
            return (
                "veriphy REPL commands:\n"
                "  :setdim <var> <dim>        Declare physical dimension (e.g. :setdim c m/s)\n"
                "  :dim <expr>                Check dimensional homogeneity of expression\n"
                "  :diff <expr> ; <var>       Symbolic derivative ∂expr/∂var\n"
                "  :lagrange <L> ; <q> <qdot> Derive Euler-Lagrange EOM + scoped Ω\n"
                "  :tensor <monomial>         Validate Einstein indices & Butler-Portugal canonical form\n"
                "  :rule <id> : <lhs ~> rhs>  Add custom algebraic rewrite rule\n"
                "  :prove <lhs = rhs>         Search e-graph proof & verify in isolated veriphy_kernel!\n"
                "  :run <file.phys>           Compile & execute a .phys file end-to-end\n"
                "  :quit                      Exit REPL"
            )
        if s.startswith(":setdim "):
            parts = s[8:].strip().split(None, 1)
            if len(parts) != 2:
                return "Usage: :setdim <var> <dim>"
            d = parse_dim_expr(parts[1])
            self.dims[parts[0]] = d
            return f"Declared dim({parts[0]}) = [{d}]"

        if s.startswith(":dim "):
            expr = parse_math_expr(s[5:].strip())
            try:
                d = infer_dim(expr, self.dims)
                return f"OK: dim({format_mexpr(expr)}) = [{d}]"
            except DimensionalError as exc:
                return f"DIMENSIONAL ERROR: {exc}"

        if s.startswith(":diff "):
            body, _, var = s[6:].partition(";")
            res = symbolic_diff(parse_math_expr(body.strip()), var.strip() or "x")
            return f"∂/∂{var.strip() or 'x'} = {format_mexpr(res)}"

        if s.startswith(":lagrange "):
            body, _, qspec = s[10:].partition(";")
            qparts = qspec.strip().split()
            q = qparts[0] if len(qparts) >= 1 else "q"
            qdot = qparts[1] if len(qparts) >= 2 else "qdot"
            el = euler_lagrange(parse_math_expr(body.strip()), q=q, qdot=qdot)
            oms = "; ".join(o["statement"] for o in el.obligations_omega)
            return f"EOM: {format_mexpr(el.eom_lhs)} = 0\n  [Ω lifted]: {oms}"

        if s.startswith(":tensor "):
            c, form = canonicalize_tensor_monomial(parse_math_expr(s[8:].strip()))
            return f"Canonical: {c} * {form}" if c != 0 else "Canonical: 0 (identically zero by symmetry!)"

        if s.startswith(":rule "):
            rid, _, spec = s[6:].partition(":")
            r = RewriteRule.from_spec(rid.strip(), spec.strip())
            self.rules.append(r)
            return f"Added rule '{r.id}': {r.description}"

        if s.startswith(":prove "):
            eq = parse_math_expr(s[7:].strip())
            if not isinstance(eq, BinOp) or eq.op != "=":
                return "Usage: :prove <lhs> = <rhs>"
            eg = ProofProducingEGraph(self.rules, include_ring_rules=True)
            trace = eg.prove_equiv(eq.left, eq.right)
            if trace is None:
                return "UNKNOWN: e-graph did not find a rewrite path within budget."
            cert = eg.emit_kernel_certificate("repl_claim", eq.left, eq.right, trace)
            verdict = verify_certificate_subprocess(cert, cwd=self.root_dir)
            if verdict.verified:
                return f"KERNEL VERIFIED ({len(trace)} rewrite steps, sha256={verdict.certificate_sha256[:16]}...)"
            return f"KERNEL REJECTED: {verdict.error}"

        if s.startswith(":run "):
            r = run_phys_file(s[5:].strip(), root_dir=self.root_dir)
            return f"Executed {r.module.source_path}: {len(r.derivation_verdicts)} derivations, {len(r.ledgers)} bridges"

        return f"Unknown command: {s!r} (type :help)"

    def loop(self) -> None:
        print("veriphy v0.2 interactive REPL (type :help for commands, :quit to exit)")
        while True:
            try:
                line = input("veriphy> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if line.strip() in (":quit", ":q", "quit", "exit"):
                break
            try:
                out = self.eval_command(line)
                if out:
                    print(out)
            except Exception as exc:
                print(f"ERROR: {exc}")
