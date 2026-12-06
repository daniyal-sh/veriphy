# veriphy

**A standalone, theory-agnostic empirical verification engine for physics.**

`veriphy` connects pluggable formal proof backends (`phys-lite`, `cert-arith`, and `lean4` / [Physlib](https://physlib.io/)) end-to-end to symbolic derivations, reproducible numerical & WebAssembly execution, circularity-aware experimental data DAGs, and composite statistical inference.

Instead of hardcoding General Relativity, Quantum Mechanics, smooth manifolds, or Hilbert spaces, `veriphy` treats physical theories as **provisional, swappable axiom systems** tested against pinned empirical records through an explicit **4-Channel Verification Ledger**:

```text
Postulates (Δ) + Conjectures (C) + Library Axioms (Λ)
   ──[ Ch1: Isolated Proof Kernel + Scoped Obligations (Ω) ]──▶  Verified Prediction / Bound
                                                                        │
   ──[ Ch2: Exact Intervals / Symplectic ODE / 1D QM / WASM ]───────────▼
                                                                 Evaluated Observable
   ──[ Ch3: SHA-256 Experiment DAG + Circularity Detector ]─────────────▼
                                                                Empirical Test (Ch4)
```

---

## Core Architecture

1. **Isolated Dual-Checker Certificate Boundary (De Bruijn Criterion):**
   - Untrusted symbolic search (e-graphs, calculus, tensors, operators, LLMs) never shares a trust boundary with proof checking.
   - All derivations emit canonical JSON certificates (`veriphy.cert.v1`) hashed with SHA-256 and checked in an isolated OS subprocess:
     - **Python kernel (`veriphy_kernel/`):** 100% pure Python 3.12 standard library (zero third-party imports, no `eval`/`exec`/`pickle`).
     - **Independent Rust kernel (`veriphy-kernel-rs/`):** second independent checker verifying the exact same canonical JSON certificates, cross-checked for parity in CI.
   - **Pluggable Proof Backends:** `phys-lite` (locally nameless IR, DML rational dimensions $\mathbb{Q}^k$, `Dist` probability monad, filter-based binder congruence, scoped obligation lifting, grounding & parametric invariance linters, inter-theory `Morphism` rules), `cert-arith` (provably outward-rounded `Fraction` intervals, `Fin(16)` CHSH, `Fin(81)` Eberhard/CH, e-variable supermartingales, exact $\mathbb{Q}(\sqrt{d})$ Non-Commutative Sum-of-Squares for Tsirelson's bound), and `lean4` (Lean 4 / Physlib manifest & axiom audit).
2. **Untrusted Symbolic Engines (`veriphy/engine/`):**
   - Proof-producing e-graph (`egraph.py`) emitting primitive `phys-lite` proof traces
   - Symbolic calculus, Euler–Lagrange variational derivatives with lifted IBP obligations `Ω`, & Taylor/Lagrange extraction (`calculus.py`)
   - Butler–Portugal tensor monomial canonicalizer & Einstein summation checker (`tensors.py`)
   - Non-commutative operator algebra with commutators, anticommutators, & adjoints (`operators.py`)
3. **Channel 2 Execution & Sandboxing (`veriphy/solvers.py`, `veriphy/lowering.py`, `veriphy/sandbox.py`):**
   - Generic symbolic-to-interval, 2nd-order RK4 ODE, and 1D Schrödinger eigenvalue lowering
   - 4th-order Cartesian Yoshida symplectic 1PN orbit integrator (energy conservation $< 10^{-12}$, step-halving convergence)
   - Real LIGO GW150914 1.5PN SPA matched filter profiling freely over nuisance chirp mass $M_c$
   - Zero-import WebAssembly sandbox (`wasm_host.mjs`) + deterministic discrete-simulation runner
4. **Channel 3 & 4 Empirical Integrity (`veriphy/dag.py`, `veriphy/stats.py`, `veriphy/ledger.py`):**
   - SHA-256-pinned raw data roots & honestly flagged summary-statistic roots
   - **Automatic DAG circularity detection** (blocks testing a theory on data reductions that assume that theory!)
   - Anytime-valid **test supermartingales / e-values** (Ville's inequality) + Elkouss–Wehner non-i.i.d. martingale bounds + composite nuisance-profiled inference
   - **Forking-Paths Multiplicity Ledger** & **Assumption-Withdrawal Audit (`veriphy audit`)**
5. **Research Workbench & Tooling:**
   - Declarative `.phys` language (`veriphy check`, `veriphy run`)
   - Nuisance-profiled `>5σ` discriminating-experiment finder (`veriphy distinguish`)
   - SQLite **Formal Knowledge Graph** with Mermaid export (`veriphy graph`)
   - JSON-RPC 2.0 **LSP server** for `.phys` files (`veriphy lsp`) & interactive **REPL** (`veriphy repl`)

---

## Included Real-Data & Multi-Domain `.phys` Benchmarks

| `.phys` File | Physics & Real Data Tested |
| :--- | :--- |
| [`examples/bell_delft2015.phys`](examples/bell_delft2015.phys) | **Real SHA-256-pinned TU Delft 2015 loophole-free Bell trial archive** (4,746 rows → `n=245, k=196, p=0.0392`, verified `1280 m` spacelike margin `+312.6 ns`), `lean4` Fine's theorem attestation, `Fin(81)` Eberhard/CH, noisy Werner QM, & live `fair_sampling` withdrawal toggle. |
| [`examples/gw150914_graviton.phys`](examples/gw150914_graviton.phys) | **Real SHA-256-pinned LIGO GWOSC GW150914 H1 & L1 4096 Hz 32s strain data**: GR massless graviton (`net SNR 19.54`, causal lag `7.08 ms < 10.01 ms`) vs. massive gravitons (`m_g = 3×10⁻²² eV/c²` falsified at `14.8σ` after profiling over $M_c$). |
| [`examples/ppn_mercury_cassini.phys`](examples/ppn_mercury_cassini.phys) | **Beyond-EEP General Relativity**: Newtonian (`1432σ` falsified) vs. GR (`0.02σ` Mercury, `0.91σ` Cassini) vs. Brans–Dicke (`ω=500` falsified at `88σ`, `ω=50000` viable), 4th-order Yoshida symplectic ODE + joint 2D `(γ, β)` & `ω_BD > 39,998` constraint. |
| [`examples/hydrogen_spectroscopy.phys`](examples/hydrogen_spectroscopy.phys) | **Nested Theory Ladder**: Schrödinger passes Balmer/Lyman (`5/27`), fails fine structure (`9.9e5σ`); Dirac fails Lamb shift (`1.0e5σ`); QED passes both (`0.00σ`). |
| [`examples/sr_muon_morphism.phys`](examples/sr_muon_morphism.phys) | **CERN Bailey 1977 Muon Storage Ring (`γ=29.33`)**: Galilean falsified (`1566σ`), SR consistent (`0.9σ`), plus kernel-verified **`morphism SR_reduces_to_Galilean`** certifying Lagrange remainders on `|v/c| <= 0.01`. |
| [`examples/redshift_eep.phys`](examples/redshift_eep.phys) & [`examples/toe_causal_toy.phys`](examples/toe_causal_toy.phys) | **Weak-Field Redshift + Rival ToE**: Pound–Snider 1965 & Galileo 5/6 (live circularity blocking on IGS standard orbit product!) + pre-geometric `DiscreteCausalToy` flagged `CONDITIONAL(1C)` and falsified (`2015σ`). |
| [`examples/harmonic_oscillator_general.phys`](examples/harmonic_oscillator_general.phys) | **Zero-Python General `.phys` Physics**: dimensional checking, e-graph `calc`, symbolic Euler–Lagrange + lifted IBP `Ω`, Butler–Portugal `g[mu,nu]*F[^mu,^nu]=0`, ladder commutator `[a†a, a†]=a†`, lowered to generic RK4 ODE & 1D Schrödinger eigenvalue solvers. |
| [`examples/tsirelson_nc_sos.phys`](examples/tsirelson_nc_sos.phys) | **Tsirelson's Bound (`S ≤ 2√2`)**: dimension-independent quantum bound machine-checked via exact $\mathbb{Q}(\sqrt{2})$ Non-Commutative Sum-of-Squares in both Python and Rust kernels. |

---

## Quickstart

```bash
pip install -e .

# Run full multi-domain verification suite (real Delft 2015 + real LIGO GW150914 + GR/QED/SR/ToE)
python -m veriphy.cli demo

# Dynamically compile, kernel-verify, and execute any .phys file
python -m veriphy.cli run examples/gw150914_graviton.phys -v
python -m veriphy.cli run examples/ppn_mercury_cassini.phys -v
python -m veriphy.cli run examples/harmonic_oscillator_general.phys -v
python -m veriphy.cli run examples/tsirelson_nc_sos.phys -v

# Trace which formal & empirical claims survive or break if an assumption is withdrawn
python -m veriphy.cli audit --withdraw fair_sampling

# Find >5σ nuisance-profiled discriminating experiments between rival theories
python -m veriphy.cli distinguish GR MassiveGraviton
python -m veriphy.cli distinguish GR BransDicke

# Build & query the SQLite Formal Knowledge Graph (with Mermaid export)
python -m veriphy.cli graph --depends-on locality --mermaid

# Interactive derivation & verification REPL / Language Server
python -m veriphy.cli repl
python -m veriphy.cli lsp

# Run full test suite
python -m pytest -v
```

### Independent Rust Kernel Checker
```bash
cd veriphy-kernel-rs
cargo test
cargo build --release
cd ..
python scripts/cross_check_kernels.py veriphy-kernel-rs/target/release/veriphy-kernel-rs
```

---

## Documentation
See [`docs/SPEC.md`](docs/SPEC.md) for the complete formal specification of the locally nameless IR, locality filter table, 4-bucket logic provenance (`Δ/C/Ω/Λ`), certificate schema, and Experiment DAG semantics.

## License
MIT
