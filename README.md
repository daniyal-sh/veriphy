# veriphy

**A standalone, theory-agnostic empirical verification engine for physics.**

`veriphy` connects pluggable formal proof backends (`phys-lite`, `cert-arith`, and live `lean4` / [Physlib](https://physlib.io/)) end-to-end to symbolic derivations, reproducible numerical & WebAssembly execution, circularity-aware experimental data DAGs, and composite statistical inference.

Instead of hardcoding General Relativity, Quantum Mechanics, smooth manifolds, or Hilbert spaces, `veriphy` treats physical theories as **provisional, swappable axiom systems** tested against pinned empirical records through an explicit **4-Channel Verification Ledger**:

```text
Postulates (Δ) + Conjectures (C) + Library Axioms (Λ)
   ──[ Ch1: Isolated Dual-Kernel + Hard Ω Gate ]──────────────────▶  Verified Prediction / Bound
                                                                            │
   ──[ Ch2: Exact Intervals / PDE / N-Body / QFT / WASM ]───────────────────▼
                                                                     Evaluated Observable
   ──[ Ch3: SHA-256 Experiment DAG + Declarative Filter + Circ. ]───────────▼
                                                                    Empirical Test (Ch4)
```

---

## Core Architecture (v1.0)

1. **Isolated Full-Parity Dual-Checker Certificate Boundary (De Bruijn Criterion):**
   - Untrusted symbolic search (e-graphs, variational calculus, tensors, operators, SDP/SOS finders, LLMs) never shares a trust boundary with proof checking.
   - All derivations emit canonical JSON certificates (`veriphy.cert.v1`) hashed with SHA-256 and checked in an isolated OS subprocess:
     - **Python kernel (`veriphy_kernel/`):** 100% pure Python 3.12 standard library (AST-tested: zero third-party imports, zero `eval`/`exec`/`pickle`).
     - **Full-parity Rust kernel (`veriphy-kernel-rs/`):** independent Rust verifier replaying full locally nameless `phys-lite` terms, **all 15 `cert-arith` verifiers**, and `lean4` rules — cross-checked across **36 deterministic security cases + 1,000 randomized differential fuzz certificates** (`--batch` mode) on every CI run.
   - **Sealed Trust Boundary:** Untrusted certificates cannot self-certify arbitrary rules or `Lambda` assumptions as `imported-proven` (only hardcoded kernel-builtin algebraic rules enter `Λ`; custom rules enter `Δ` or `C`). `operating_box_check` enforces exact structured `(kind, var, bound)` `Ω` predicate entailment (blocking ID-spoofing), `Combine` cannot forge unproved equalities, human prose `discharge_omega` promotes assumptions explicitly to `Δ`, and Channel 2 binds directly to Channel 1 intervals.
   - **Live Lean 4 Type-Ascription & Exact Axiom Audit (`lean4_baseline/`):** real zero-`sorry` Lean 4 proofs (`chsh_det_strategy_le_three`, `eberhard_3outcome_le_zero`, `ch_3outcome_le_zero`) verified live via type ascription (`private theorem __veriphy_type_check : (<claimed_type>) := @<Decl>`) and strict `#print axioms` parsing on CI (with adversarial forged-type, `sorry`, and custom-axiom rejection tests). Unsigned attestations are rejected by default and quarantined in bucket `C` (`UNVERIFIED_ATTESTATION`) if explicitly opted in.
   - **Formal Metatheory (`docs/METATHEORY.md`):** denotational semantics & soundness proofs for filter-based binder congruence, scoped `Ω` obligation lifting, `Dist` monad non-duplication, structural `InductionNat`, grounding/parametric invariance, and outward-rounded interval arithmetic.
   - **Hard `Ω` & Logic Gates:** Channel 4 automatically blocks (`BLOCKED_UNRESOLVED_OMEGA` / `BLOCKED_FAILED_LOGIC`) whenever a theorem has undischarged mathematical obligations `Ω` unless explicitly discharged via `discharge_omega` or opted in via `allow_conditional_omega: true`.
2. **Untrusted Symbolic Engines (`veriphy/engine/`) — Independently Kernel-Checked:**
   - **Slotted Union-Find E-Graph (`egraph.py`):** hash-consed congruence closure with explicit `?var` metavariables (preserving fixed physical constants `pi`, `c`, `hbar`) and nominal binder alpha-equivalence (`integral`, `sum`, `forall`, `limit`), emitting kernel-verified `phys-lite` traces.
   - **Multi-Field Relativistic Variational Calculus (`calculus.py`):** particle and relativistic field Euler–Lagrange variation (Klein–Gordon, Maxwell) independently re-differentiated in `veriphy_kernel` (`euler_lagrange_poly`), plus automatic linear EOM → ODE lowering (`solve_linear_eom_for_accel`).
   - **Butler–Portugal Tensors + Bianchi + Covariant Derivatives (`tensors.py`):** multi-term tensor polynomials, strict Einstein summation checking, First Algebraic Bianchi identity (`R[a,b,c,d] + R[a,c,d,b] + R[a,d,b,c] = 0`) checked in `veriphy_kernel` (`tensor_poly`), plus arbitrary rank `(p, q)` Christoffel covariant derivative expansion.
   - **Complex $\mathbb{Q}[i]$ + Scalar Ring Operators & BCH (`operators.py`):** `[x, p] = i*hbar`, complex-conjugate adjoints `dag(i*a) = -i*dag(a)`, anticommutators, and Hadamard/Baker–Campbell–Hausdorff `bch(A, B, order)` verified in `veriphy_kernel` (`nc_operator`).
   - **Automated Peyrl–Parrilo SOS Finder (`sos_finder.py`):** interior-point log-det barrier SDP + exact rational affine projection + exact `Fraction` $LDL^T$ factorization automatically discovering kernel-verified `nc_sos_qext` positivity proofs.
3. **Channel 2 Execution & Sandboxing (`veriphy/solvers.py`, `veriphy/pde.py`, `veriphy/qft.py`, `veriphy/lowering.py`, `veriphy/sandbox.py`):**
   - **1D Yee-Grid Maxwell FDTD & 2D Scalar Wave PDE (`pde.py`):** explicit CFL stability `Ω` enforcement, symplectic EM/wave energy conservation, and 2nd-order `dx` vs `dx/2` grid convergence.
   - **5-Body Symplectic Solar System Gravity (`pde.py`):** 4th-order Cartesian Yoshida integrator for Sun + Mercury + Venus + Earth + Jupiter ($\Delta E/E < 10^{-11}$, $\Delta L/L < 10^{-13}$) isolating both Newtonian planetary precession and the $42.97''/\text{cy}$ 1PN GR anomalous advance from first principles.
   - **QFT Tree-Level & Multi-Loop Evaluator (`qft.py`):** certified-interval tree-level $e^+e^- \to \mu^+\mu^-$ cross-section (dimensional `[L^2]` & kinematic threshold `Ω` checks) and 0–4-loop QED electron $(g-2)$ tested against Fan et al. (PRL 2023) to 13 decimal places.
   - **Real LIGO GW150914 1.5PN SPA Matched Filter (`solvers.py`):** nuisance-profiled over chirp mass $M_c$ with causal arrival-time check, PSD convergence check, **40 empirical off-source H1–L1 time slides** (`0/40` background exceed on-source SNR `19.54`), synthetic GR injection-recovery calibration, and explicit uncalibrated likelihood-ratio caveats.
   - **Linear-Memory Fuel-Metered WebAssembly Sandbox (`sandbox.py`, `wasm_host.mjs`):** zero-import Node.js WASM host supporting `Float64Array` linear-memory I/O and deterministic fuel-cap enforcement.
4. **Channel 3 & 4 Empirical Integrity (`veriphy/dag.py`, `veriphy/data_dsl.py`, `veriphy/stats.py`, `veriphy/ledger.py`):**
   - SHA-256-pinned raw data roots & honestly flagged summary-statistic roots.
   - **Pure-AST Declarative `.phys` Data-Reduction Filter DSL (`data_dsl.py`):** zero-`eval` vectorized boolean/arithmetic filters and aggregations directly inside `.phys` `reduce` blocks (reproducing the exact 245 TU Delft 2015 loophole-free trials declaratively!).
   - **Semantic Entailment Circularity Detection (`TheoryEntailmentGraph`):** detects transitive circularity across differing tags (e.g. `EinsteinFieldEquations ⊨ EEP_gravitational_redshift` and `GeneralRelativity ⊨ EinsteinFieldEquations`) while distinguishing independently anchored auxiliary sub-theories (e.g. `SR_second_order_doppler` anchored by Ives–Stilwell & CERN muons).
   - **Append-Only Hash-Chained Disk Multiplicity Ledger & Anytime-Valid E-Value Mixtures (`stats.py`):** JSONL hash-chain verification from `GENESIS`, adaptive geometric e-value mixtures ($w_j = 2^{-(j+1)}$), Elkouss–Wehner non-i.i.d. martingale bounds, and **Assumption-Withdrawal Audit (`veriphy audit`)**.
5. **Modular `.phys` Language & Workbench (`veriphy/dsl.py`, `veriphy/runner.py`, `veriphy/kg.py`, `veriphy/lsp.py`, `veriphy/repl.py`):**
   - Cross-file `import "..."`, global operational probe `interpretation <Name> for <Theory>` consistency checking, `discharge_omega`, `veriphy distinguish`, SQLite Formal Knowledge Graph (`veriphy graph`), JSON-RPC 2.0 LSP (`veriphy lsp`), and REPL (`veriphy repl`).

---

## Included Real-Data & Multi-Domain `.phys` Benchmarks (18 Executable Files)

| `.phys` File | Physics & Real Data Verified |
| :--- | :--- |
| [`examples/null_cone_qg_2611_34924.phys`](examples/null_cone_qg_2611_34924.phys) | **Live 4-Channel Audit of [`arXiv:2611.34924`](https://arxiv.org/abs/2611.34924) (Chandrasekaran, Nov 2026 — Null-Cone Quantum Gravity)**: kernel-verifies $\mathbb{Q}[i]$ Gaussian Fock algebra `[a, a†] = 1`, exact Schwarzschild one-loop entropy chain (`53/45 → 167/90 → c_D=257/90 → q=257/302 → c_M=+106/45` matching Sen 2013 vs. LQG `-3/2`), non-perturbative UV focusing vs. 2-loop `-cN²` divergence (exact + 25k MC), JT gravity null-shock ODE (`<1e-15`), real LIGO GW150914 low-energy GR check, tracks all 4 Sec. 7 open gaps in `C`, & Hard-Blocks Sec. 7.5's uncomputed $2\to 2$ graviton S-matrix via `Ω` Gate! |
| [`examples/sparc_dark_matter_vs_mond.phys`](examples/sparc_dark_matter_vs_mond.phys) | **Real SHA-256-pinned SPARC Galaxy Rotation Curves (Lelli+ AJ 2016)** (`NGC 3198`, `DDO 154`, `UGC 02885`): Baryons falsified (`χ²/dof=418` on NGC 3198), MOND vs. NFW CDM under composite $\Upsilon_\star \in [0.3, 0.8]$ (MOND wins BIC on UGC 02885!), certified `MOND -> Newtonian` morphism, & semantic circularity block on `NFW_DarkMatter ⊨ ColdDarkMatterHaloModel`. |
| [`examples/pantheon_plus_cosmology.phys`](examples/pantheon_plus_cosmology.phys) | **Real SHA-256-pinned Pantheon+ SH0ES (Brout+ ApJ 2022, 1,701 SNe Ia / 1,580 Hubble-flow)**: Flat ΛCDM vs. Einstein–de Sitter (`Δχ²=+659`, `25.7σ`) vs. Tired Light (`Δχ²=+1814`, `42.6σ`) vs. DESI-like $w_0 w_a$CDM, certified `FlatLCDM -> HubbleLaw` morphism, `FlatLCDM ⊨ LCDM_Fiducial_BiasCorrection` circularity trap, & `distinguish` Roman-class precision regime. |
| [`examples/kamland_neutrino_oscillations.phys`](examples/kamland_neutrino_oscillations.phys) | **Real SHA-256-pinned KamLAND 4th Result (Gando+ PRD 2011, 2,106 antineutrino events)**: kernel-verified $\mathbb{Q}[i]$ Pauli mixing `[σₓ, σ_z] = -2i·σ_y`, exact Baker–Cousins Poisson deviance + ±4% flux profiling: Massless SM (`21.9σ` falsified), 2-Flavor Oscillation (`χ²_P=77.9/54`, consistent), Neutrino Decay (`4.93σ` disfavored — misses the $L_0/E$ rebound!). |
| [`examples/hulse_taylor_pulsar.phys`](examples/hulse_taylor_pulsar.phys) | **Real SHA-256-pinned Hulse–Taylor PSR B1913+16 (Weisberg & Huang ApJ 2016 38-yr TEMPO)**: kernel-verified Peters–Mathews $f(e) = 11.85684$, dramatic **Experiment DAG Bias Toggle** (`22.2σ` false tension without Galactic+Shklovskii vs. `1.01σ` consistent with VLBI/Gaia-anchored correction, `obs/GR=0.9983`), Newtonian (`584σ`) & Dipole (`72σ`) falsification, & circularity block. |
| [`examples/ai_physicist_redteam.phys`](examples/ai_physicist_redteam.phys) | **Adversarial "AI Physicist Caught Cheating" Red-Team (`veriphy/redteam.py`)**: live verification that all 5 cheating attacks (forged `imported-proven` `0=1` rule, `Ω` variable spoofing, Channel 1→2 `predict` bait-and-switch, semantic `EinsteinFieldEquations ⊨ EEP` laundering, & hash-chained `MultiplicityLog` deletion) are **100% caught & blocked** while an Honest Control passes. |
| [`examples/bell_delft2015.phys`](examples/bell_delft2015.phys) | **Real SHA-256-pinned TU Delft 2015 loophole-free Bell archive** (4,746 rows → `n=245, k=196, p=0.0392`, verified `1280 m` spacelike margin `+312.6 ns`), `lean4` Fine's theorem, `Fin(81)` Eberhard/CH, noisy Werner QM, & `fair_sampling` withdrawal toggle. |
| [`examples/gw150914_graviton.phys`](examples/gw150914_graviton.phys) | **Real SHA-256-pinned LIGO GWOSC GW150914 H1 & L1 4096 Hz 32s strain**: GR massless graviton (`net SNR 19.54`, lag `7.08 ms < 10.01 ms`, `0/40` off-source time slides exceed) vs. massive gravitons (`m_g = 3×10⁻²² eV/c²`, uncalibrated 1.5PN `√Δχ² = 14.8` after profiling $M_c$ + synthetic injection-recovery). |
| [`examples/ppn_mercury_cassini.phys`](examples/ppn_mercury_cassini.phys) | **Beyond-EEP General Relativity**: Newtonian (`1432σ` falsified) vs. GR (`0.02σ` Mercury, `0.91σ` Cassini) vs. Brans–Dicke (`ω=500` falsified at `88σ`, `ω=50000` viable), 4th-order Yoshida symplectic ODE + joint 2D `(γ, β)` & `ω_BD > 39,998` bound. |
| [`examples/hydrogen_spectroscopy.phys`](examples/hydrogen_spectroscopy.phys) | **Nested Theory Ladder**: Schrödinger passes Balmer/Lyman (`5/27`), fails fine structure (`9.9e5σ`); Dirac fails Lamb shift (`1.0e5σ`); QED passes both (`0.00σ`). |
| [`examples/sr_muon_morphism.phys`](examples/sr_muon_morphism.phys) | **CERN Bailey 1977 Muon Storage Ring (`γ=29.33`)**: Galilean falsified (`1566σ`), SR consistent (`0.9σ`), plus kernel-verified **`morphism SR_reduces_to_Galilean`**. |
| [`examples/redshift_eep.phys`](examples/redshift_eep.phys) & [`examples/toe_causal_toy.phys`](examples/toe_causal_toy.phys) | **Weak-Field Redshift + Rival ToE**: Pound–Snider 1965 & Galileo 5/6 (live circularity blocking on IGS orbit product!) + pre-geometric `DiscreteCausalToy` flagged `CONDITIONAL(1C)` and falsified (`2015σ`). |
| [`examples/harmonic_oscillator_general.phys`](examples/harmonic_oscillator_general.phys) | **Zero-Python General `.phys` Physics**: dimensional analysis, e-graph `calc`, kernel-verified Euler–Lagrange + Hard `Ω` discharge + automatic EOM→ODE lowering, kernel-verified `g[mu,nu]*F[^mu,^nu]=0`, kernel-verified `[a†a, a†]=a†`, & 1D Schrödinger eigenvalue solver. |
| [`examples/tsirelson_nc_sos.phys`](examples/tsirelson_nc_sos.phys) | **Tsirelson's Bound (`S ≤ 2√2`)**: dimension-independent quantum bound machine-checked via exact $\mathbb{Q}(\sqrt{2})$ Non-Commutative Sum-of-Squares in both Python and Rust kernels. |
| [`examples/maxwell_field_theory.phys`](examples/maxwell_field_theory.phys) | **Relativistic Field Theory & PDEs**: kernel-verified Klein–Gordon & 1+1D Maxwell field EOMs (`euler_lagrange_field`), kernel-verified First Algebraic Bianchi identity (`tensor_poly`), 1D Yee-grid Maxwell FDTD (`v/c` order-2 convergence), & 2D Wave PDE. |
| [`examples/qed_g_minus_2.phys`](examples/qed_g_minus_2.phys) | **Complex Operators, Auto-SOS, & QED `(g-2)`**: kernel-verified `[x^2, p] = 2*i*hbar*x` & BCH lemma (`nc_operator`), automated Peyrl–Parrilo SOS discovery (`auto_sos`), 0/1/2/4-loop QED electron `a_e` vs. Fan et al. PRL 2023 (`0.00σ` at 4-loop+SM!), & tree-level $e^+e^- \to \mu^+\mu^-$. |
| [`examples/nbody_mercury_first_principles.phys`](examples/nbody_mercury_first_principles.phys) | **Modular `import`, Global `interpretation`, 5-Body N-Body & Declarative Filter**: imports `ppn_mercury_cassini.phys`, enforces global `GR_SolarSystem_Probes`, runs 5-body Sun+Mercury+Venus+Earth+Jupiter symplectic gravity (`0.04σ`), & reproduces `n=245` Delft 2015 trials purely declaratively! |

---

## Quickstart

```bash
pip install -e .

# Run full multi-domain verification suite
python -m veriphy.cli demo

# Dynamically compile, kernel-verify, and execute any .phys file
python -m veriphy.cli run examples/maxwell_field_theory.phys -v
python -m veriphy.cli run examples/qed_g_minus_2.phys -v
python -m veriphy.cli run examples/nbody_mercury_first_principles.phys -v
python -m veriphy.cli run examples/gw150914_graviton.phys -v

# Run assumption-withdrawal audit, >5σ discriminating-experiment finder, & interactive dashboard
python -m veriphy.cli audit --withdraw fair_sampling
python -m veriphy.cli distinguish GR MassiveGraviton
python -m veriphy.cli distinguish FlatLCDM w0waCDM
python scripts/generate_showcase_dashboard.py

# Run full pytest suite
python -m pytest -v
```

### Independent Rust Kernel & Live Lean 4 Verification
```bash
# Rust full-parity dual-checker (all 15 cert-arith + phys-lite + lean4)
cd veriphy-kernel-rs && cargo test && cargo build --release && cd ..
python scripts/cross_check_kernels.py veriphy-kernel-rs/target/release/veriphy-kernel-rs

# Live Lean 4 baseline (zero sorry, #print axioms audited)
cd lean4_baseline && lake build && cd ..
python scripts/verify_lean4_live.py
```

---

## Documentation
- [`docs/SPEC.md`](docs/SPEC.md) — Formal specification of the IR, locality filters, 4-bucket logic provenance (`Δ/C/Ω/Λ`), certificate schema, and Experiment DAG semantics.
- [`docs/METATHEORY.md`](docs/METATHEORY.md) — Denotational semantics & soundness theorems for the `veriphy_kernel` proof rules and outward-rounded interval arithmetic.

## License
MIT
