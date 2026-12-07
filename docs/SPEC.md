# veriphy v0.2 — Architecture & Formal Specification (v3)

> **veriphy** is a standalone, general-purpose empirical verification engine for physical theories. It connects pluggable formal proof backends (`phys-lite`, `cert-arith`, and `lean4` / Physlib) end-to-end to reproducible execution, circularity-aware experimental data DAGs, inter-theory morphisms, and composite statistical inference.

---

## 1. Design Philosophy & Scope Boundaries

veriphy does **not** try to replace Lean 4, Mathlib, or [Physlib](https://physlib.io/). Instead, it fills the missing end-to-end verification layer between formal theory and empirical reality:

1. **Separate the Four Contracts:** Every empirical claim produces a **4-Channel Verification Ledger** rather than a single pass/fail score:
   - **Channel 1 — Logic:** Does the formal claim follow from stated assumptions?
   - **Channel 2 — Compute:** Does the executed number approximate the derived expression?
   - **Channel 3 — Measurement:** Does the apparatus and data-reduction pipeline validly measure that observable without circularly assuming the theory under test?
   - **Channel 4 — Data:** How strongly do the recorded observations discriminate among the specified (possibly composite) hypotheses, accounting for non-i.i.d. protocols, nuisance parameters, and analysis multiplicity?
2. **Explicit Inter-Channel Links:** Soundness gaps happen *between* channels. veriphy treats four bridge records as first-class audited artifacts:
   - **Refinement (`Logic ↔ Compute`):** `extracted` | `verified-interpreter` | `asserted-implementation` (counted as a conjecture `C`).
   - **Interpretation Map (`Theory ↔ Data`):** binds formal symbols to exact dataset columns, physical units, sign conventions, and outcome encodings (e.g., `click -> +1`, `no-click -> -1` or `∅`).
   - **Support Links (`Δ ↔ Measurement DAG`):** connects physical postulates (such as spacelike `locality`) to concrete apparatus calibration/timing records in the DAG.
   - **Formal-to-Statistical Bridge (`Logic ↔ Data`):** links proven composite per-trial bounds (`𝔼[T_i | past] ≤ 1` or interval-bounded predictions) directly into valid statistical tests (test supermartingales / Ville's inequality, exact binomial martingale bounds, and profile/nuisance likelihoods).
3. **Separate-Process Certificate Trust Model (De Bruijn Criterion):**
   - Untrusted search engines (algebraic rewriters, e-graphs, LP/SDP solvers, LLMs) never run in the same trust boundary as verification.
   - All search emits **canonical JSON certificates** hashed with SHA-256.
   - The trusted **`veriphy_kernel`** runs as an **isolated subprocess** using **100% Python 3.12 standard library only** (zero third-party imports, no `eval`, no `pickle`), making it small, auditable, and straightforward to duplicate with an independent Rust checker once the certificate format freezes.
4. **Theory-Agnostic Core:** No spacetime manifold, metric, Lagrangian, or Hilbert space is hardcoded into the kernel. Physical dimensions are optional (`Qty(Dim)` vanishes for dimensionless/pre-geometric theories).

---

## 2. Channel 1: Core IR, Type System, & Pluggable Proof Backends

### 2.1 Term Language (Locally Nameless)
To guarantee deterministic canonical serialization, SHA-256 content addressing, and structural α-equivalence (syntactic identity without a separate `Alpha` rule), the Core IR uses **locally nameless** representation (de Bruijn indices `BVar(i)` for bound variables, named `FVar(name)` for free variables):

```text
Expr ::= BVar(index: int)
       | FVar(name: str, ty: Ty)
       | Const(sym: str, ty: Ty)
       | Lit(kind: "rat"|"int"|"bool"|"str", value: canonical)
       | App(fn: Expr, arg: Expr)
       | Lam(param_ty: Ty, body: Expr)
       | Let(val: Expr, body: Expr)
```

All higher-order operators (`∫`, `∑`, `∂`, `lim`, `∀`, `𝔼`, `bind`) are `Const` symbols applied to `Lam(...)` terms, giving one uniform syntax for binding while preserving operator-specific semantics via the Locality Filter Table (§2.4).

### 2.2 Type System (DML-Style Decidable Indexed Types)
veriphy explicitly avoids full dependent type theory (CIC) in `phys-lite` by separating **value terms** from a **decidable index sort**:
- **Ground Sorts:** `Bool`, `Int`, `Rat`, `Real`, `Complex`, `Unit`, `Prop`, `Str`.
- **Parameterized Sorts:**
  - `Fin(n)` — finite discrete set `{0, ..., n-1}` where `n` is a Presburger size index.
  - `Qty(D)` — real/complex scalar indexed by a rational dimension vector $D \in \mathbb{Q}^k$ (covering fractional exponents like $\text{Hz}^{-1/2}$), unified as an abelian group; `Qty(0)` is dimensionless.
  - `Dist(A)` — probability distribution **monad** over `A`. Random values may *only* be introduced via `bind : Dist(A) -> (A -> Dist(B)) -> Dist(B)` and eliminated via `E : Dist(Real) -> Real` (preventing unsound `let x = sample D in x + x` inlining).
  - `Set(A)` — sets and composite hypothesis families (`Set(Dist(A))` replaces any separate `Family` constructor).
  - `Fn(A, B)`, `Tuple(A, B, ...)`, `Abstract(name, traits)` (user-declared ontologies such as `Manifold`, `Hilbert`, `CausalGraph`, `Octonion`).
- **Trait Discipline:** Rules declare algebraic trait bounds (`Field`, `CommRing`, `LinearOp`, `MetricSpace`). Trait violations are hard type errors and may *never* be downgraded to `Ω` obligations.

### 2.3 Four-Bucket Logic Provenance Ledger (`Δ / C / Ω / Λ`)
Every verified judgment has the form:
$$\Gamma \;;\; \Delta \;;\; \mathcal{C} \;;\; \Omega \;;\; \Lambda \;\vdash\; P$$

| Bucket | Meaning | Example |
| :--- | :--- | :--- |
| **`Δ` (Physical Postulates)** | Provisional physical hypotheses under test; may carry `supported_by` links to DAG records. | `locality`, `measurement_independence`, `einstein_equivalence_principle` |
| **`C` (Conjectures)** | Quantitatively typed, unproven mathematical/modeling bridges (flags result as `CONDITIONAL`). | `continuum_limit_metric`, `asserted_numeric_kernel` |
| **`Ω` (Scoped Math Obligations)** | Analytic side-conditions lifted and closed over enclosing binders; **must be satisfiable and discharged on the operating-point box before Channel 4 consumes a prediction.** | `∀ x ∈ [r_min, r_max], x > 0`, `|Φ/c²| < 10⁻⁶` |
| **`Λ` (Library Axioms)** | Core mathematical facts outside conservative definitions, each tagged as `definitional`, `imported-proven` (e.g., Lean 4 / Physlib theorem + commit/statement hash), or `asserted`. | `villes_inequality [imported-proven]`, `fines_theorem_chsh [imported-proven]` |

### 2.4 Filter-Based Binder Congruence & Scoped Obligation Lifting
Unconditional e-class merging and universal `μ-a.e.` congruence are both unsound (`∂` requires neighborhood equality, not `a.e.`). Every binder head in `Λ` declares its **locality filter**:

| Binder Head | Locality Filter `F` | Congruence Rule |
| :--- | :--- | :--- |
| `Forall(S, λx. P)` / `FinSum(n, λi. f)` | `everywhere(S)` (`⊤`) | `∀ x ∈ S, f(x) = g(x) ⊢ Op(f) = Op(g)` |
| `Integral(S, μ, λx. f)` / `Expect(μ, λx. f)` | `ae(S, μ)` | `∀ᶠ x in ae(S, μ), f(x) = g(x) ⊢ Op(f) = Op(g)` |
| `Deriv(x0, λx. f)` | `nhds(x0)` | `∀ᶠ x in nhds(x0), f(x) = g(x) ⊢ Deriv(x0, f) = Deriv(x0, g)` |
| `Limit(F, λx. f)` | `F` (`atTop` / `nhds`) | `∀ᶠ x in F, f(x) = g(x) ⊢ Limit(F, f) = Limit(F, g)` |

**Scoped Obligation Lifting Rule (`ApplyCond`):**
When applying a conditional rewrite rule `cond => lhs = rhs` inside binder context $\Gamma = [x_1 \in F_1, \dots, x_k \in F_k]$:
1. If an explicit sub-proof of `cond` is supplied, discharge immediately (`Ω` unchanged).
2. Otherwise, verify that all free variables of `cond` are bound in $\Gamma$ or top-level parameters (reject illegal scope escapes).
3. Close `cond` under all enclosing binder filters (`∀ᶠ x₁ in F₁, ..., cond`) and append the closed proposition to `Ω` (with deduplication).
4. **Operating-Point Gate:** Before Channel 4 consumes a prediction on calibrated parameter box `B`, `cert-arith` verifies that every `Ω` obligation holds on `B` (catching vacuous/contradictory `Ω` such as `∀x ∈ ℝ, x ≠ 0`).

### 2.5 Core Kernel Rules (`phys-lite`)
1. `Define` — conservative definitional extension (`definitional` in `Λ`, checked acyclic & well-typed).
2. `Assump` — introduce a formula from $\Gamma$, $\Delta$, $\mathcal{C}$, or $\Lambda$.
3. `Refl` / `Sym` / `Trans` — equational equivalence.
4. `CongApp` / `CongFilter` — congruence under application and filter-declared binders.
5. `Beta` / `LetExpand` — capture-avoiding substitution on locally nameless terms.
6. `ApplyRule` / `ApplyCond` — instantiate a rule with trait checking and optional scoped obligation lifting.
7. `Intro` / `Elim` / `FinCases` / `Induction` — propositional/quantifier connectives, exhaustive case-split over `Fin(n)` (or finite product `Fin(n₁) × ...`), and natural-number induction.
8. `ArithCert` — delegate exact rational linear/algebraic inequalities, convex hull / Farkas certificates, and exact rational-interval / Taylor-remainder certificates to `cert-arith`.
9. `GroundingCheck` (inspired by `arXiv:2612.02353`) — deterministic linter enforcing that physics claims and bridges reference declared postulate/operational interfaces rather than bypassing them, and that symmetry invariance is established via declared equivariance/parametricity interfaces.

### 2.6 Pluggable Proof Backend Protocol
Any proof backend emits a canonical **Proof Certificate Envelope**:
```json
{
  "schema_version": "veriphy.cert.v1",
  "backend": "phys-lite | cert-arith | lean4",
  "claim_id": "chsh_lhv_bound",
  "statement": { "...canonical operational claim signature..." },
  "provenance": {
    "postulates_delta": [...],
    "conjectures_c": [...],
    "obligations_omega": [...],
    "library_axioms_lambda": [...]
  },
  "grounding": { "postulate_layer_checked": true, "invariance_mode": "parametric | explicit | n/a" },
  "payload": { "...backend-specific proof trace / interval cert / lean4 manifest+decl hash..." }
}
```
- **`phys-lite`:** Executed in an isolated Python 3.12 stdlib-only subprocess (`python -m veriphy_kernel.check <cert.json>`).
- **`cert-arith`:** Exact `fractions.Fraction` rational arithmetic + rational interval arithmetic (`[lo, hi]` with provable outward rounding via exact rational Taylor polynomials for `√`, `cos`, `sin`, `exp`, `ln`, and Lagrange remainders).
- **`lean4`:** Adapter protocol verifying a pinned `lake-manifest.json` SHA-256, Lean toolchain version, declaration name, statement fingerprint, and absence of `sorryAx` (invoking `lake env lean` live when Lean 4 is installed, or validating pre-generated signed Lean 4 attestations as `imported-proven` entries in `Λ`).

---

## 3. Channel 2: Execution & Numerical Fidelity

Predictions lower from verified claims into explicit executable forms, each paired with a **Refinement Link** and a **Fidelity Classification**:
- **Refinement:** `extracted` (evaluated directly from canonical IR expression) | `verified-interpreter` | `asserted-implementation` (adds a `C` conjecture to Channel 1).
- **Fidelity Levels:**
  - `ExactRational` — exact `Fraction` result.
  - `CertifiedInterval` — exact rational interval `[lo, hi]` bounding both algebraic/transcendental evaluation and Lagrange truncation remainders.
  - `SmallResidual` — numerical solver residual `< tol` (explicitly warning conditioning `‖A⁻¹‖` is unbounded).
  - `ConvergenceChecked` — refinement across resolutions/sample sizes.

---

## 4. Channel 3: Circularity-Aware Experiment DAG

Every empirical dataset is represented as a content-addressed DAG:
1. **`RawRecordNode`:** Immutable file path + SHA-256 hash + acquisition metadata (or explicitly flagged `provenance_truncated: summary_statistic_from_publication` when raw apparatus records are unpublished, e.g., Pound–Snider 1965).
2. **`CalibrationNode`:** Instrument calibration parameters with uncertainties (e.g., lab distance `L = 1280 m`, RNG bias `τ = 1.08×10⁻⁵`, local gravity `g`, orbit parameters).
3. **`ReductionNode`:** Pure deterministic transformation with explicit:
   - `selection_rules` (e.g., herald timing window, readout window, invalid-marker filter, no-click policy),
   - `assumptions_introduced` (e.g., `fair_sampling` if no-click trials are dropped rather than modeled as an outcome),
   - `theory_dependencies` (e.g., `["IERS_GR_relativistic_clock_corrections"]` for IGS Galileo orbit/clock products).
4. **Automatic Circularity Detector:** When testing `Theory T` against a `ReductionNode`, veriphy walks all ancestor DAG nodes and raises a **`CIRCULARITY_WARNING / BLOCK`** if any reduction or calibration node declares a dependency on `T` (or a stronger postulate implied by `T`).
5. **`InterpretationMap`:** Explicit typed mapping from formal IR symbols to dataset columns, units, and outcome encodings.

---

## 5. Channel 4: Statistical Inference & Anti-Leakage Engine

1. **Test Supermartingales / E-Values (Default for Sequential / Composite Nulls):**
   - For trial-by-trial processes $Z_1, \dots, Z_n$ with composite non-i.i.d. null (e.g., Bell memory loophole: every trial conditional on the past is LHV-compatible with RNG bias $\tau$), Channel 1 certifies a per-trial e-variable $E_i \ge 0$ satisfying $\mathbb{E}[E_i \mid \mathcal{F}_{i-1}] \le 1$.
   - Channel 4 accumulates the test supermartingale $M_n = \prod_{i=1}^n E_i$ and applies **Ville's inequality** (`imported-proven` in `Λ`): $p_{\text{martingale}} = \min(1, 1/M_n)$, alongside the exact Elkouss–Wehner binomial martingale bound when applicable.
2. **Composite Interval / Profile Likelihood Tests (Continuous Parametric Models):**
   - Evaluates models with nuisance parameters $\nu$ (e.g., Bell readout visibility/noise, redshift temperature systematics) via profile likelihood / $\chi^2$ with certified interval bounds on both prediction and truncation remainder.
3. **Anti-Leakage & Garden of Forking Paths:**
   - Every analysis run appends an immutable hash-chained entry to the **Variant Multiplicity Log** (recording exact selection cuts, parameter sweeps, and Bonferroni/e-value averaging impact when cuts are mutated).
   - Tracks theory version vs. dataset pin timestamp (`frozen_theory_hash`, `dataset_sha256`, `pre_registered` vs. `exploratory`).

---

## 6. Declarative `.phys` Language (v0.1 Minimal Grammar)

`.phys` files provide clean Lean/Rust-inspired blocks that compile straight into canonical JSON certificates and DAG manifests:

```text
theory <Name> {
  sort <SortName> [traits: ...]
  const <name> : <Ty> [= <expr>]
  postulate <name> : <Prop> [supported_by: <dag_node>]
  conjecture <name> : <Prop>
  derive <name> : <Prop> by <backend>(<strategy_args>)
}

experiment <Name> {
  raw <node> from "<path>" sha256 "<hash>" [summary_only: true]
  calibration <node> { <key>: <value> +- <unc>, ... }
  reduce <node> from <parent> {
    policy: <name>
    introduces: [<assumption>, ...]
    theory_deps: [<theory_tag>, ...]
  }
  interpret { <term_sym> <-> <col_or_expr> [encoding: ...] }
}

bridge <Name> : <Theory> -> <Experiment>.<ReductionNode> {
  using <cert_or_theorem>
  operating_box { <param>: [<lo>, <hi>], ... }
  predict <observable> = <expr>
  test <method>(<params>)
}
```

---

## 7. Multi-Domain Executable `.phys` Benchmark Suite (`veriphy run` & `veriphy demo`)

1. **Benchmark 1 — Real Delft 2015 Loophole-Free Bell Test** (`examples/bell_delft2015.phys`, 4TU DOI `10.4121/UUID:6E19E9B2-4A2D-40B5-8DD3-A660BF3C0A31`):
   - Hash-pinned `bell_open_data.txt` (4,746 raw two-photon herald records → 245 valid Bell trials, `k = 196` wins, `S = 2.42 ± 0.20`, exact Elkouss–Wehner `p = 0.0392` + sequential test supermartingale e-value + verified `1280 m` spacelike separation support link).
   - Pluggable `lean4` Fine's theorem attestation + `phys-lite`/`cert-arith` `Fin(16)` CHSH and `Fin(81)` 3-outcome CH/Eberhard bounds + noisy Werner QM composite family + live `fair_sampling` withdrawal audit + timing-cut multiplicity ledger.
2. **Benchmark 2 — Weak-Field Gravitational Redshift** (`examples/redshift_eep.phys`):
   - Absolute Time (`α = -1`) vs. EEP Metric Theory (`α = 0`) on Pound–Snider (1965) and Galileo 5/6 (Delva et al. 2018), with exact Lagrange remainder certification, operating-point `Ω` box discharge, parametric diffeomorphism invariance, and live DAG circularity blocking on standard IGS clock products.
3. **Benchmark 3 — Rival Pre-Geometric ToE with Tracked Conjecture `C`** (`examples/toe_causal_toy.phys`):
   - `DiscreteCausalToy` (`α = +0.05` via explicit continuum-limit `conjecture`), flagged `CONDITIONAL(1_conjecture)` in Channel 1 while empirically falsified (`>2000σ`) in Channel 4.
4. **Benchmark 4 — Beyond-EEP General Relativity: Mercury Perihelion + Cassini Shapiro Delay** (`examples/ppn_mercury_cassini.phys`):
   - Contrasts `NewtonianGravity`, `GeneralRelativity (γ=1, β=1)`, `BransDicke_w500`, and `BransDicke_w50000`.
   - Runs **both** exact rational-interval PPN formulas (`cert-arith`) and a **4th-order Yoshida Cartesian symplectic 1PN orbit integrator** (verifying energy conservation `< 10⁻¹⁰`, machine-precision angular momentum, and `dt` vs `dt/2` convergence), plus joint 2D `(γ, β)` and Brans–Dicke `ω_BD > 40,000` constraints.
5. **Benchmark 5 — Precision Hydrogen Spectroscopy Ladder** (`examples/hydrogen_spectroscopy.phys`):
   - Contrasts `SchrodingerHydrogen` (passes Balmer/Lyman `5/27`, falsified on fine structure) → `DiracHydrogen` (falsified on `1057.845 MHz` Lamb shift) → `QED_Hydrogen` (Barker–Glover recoil + 2-loop Schwinger + Bethe/Uehling Lamb shift, passing all three!).
6. **Benchmark 6 — Special Relativity & Formal `reduces_to` Morphism** (`examples/sr_muon_morphism.phys`):
   - Contrasts `GalileanRelativity` vs. `SpecialRelativity` on Bailey et al. (1977) CERN Muon Storage Ring (`γ = 29.33`), plus a kernel-verified `morphism SR_reduces_to_Galilean` certifying exact Lagrange remainders for time dilation and kinetic energy on `|v/c| <= 0.01`.
7. **Benchmark 7 — Real Public LIGO GW150914 Strain Data** (`examples/gw150914_graviton.phys`):
   - SHA-256-pinned GWOSC H1 & L1 4096 Hz 32s strain archives (`data/raw/gw150914/`).
   - Runs Welch whitening + `[35, 250] Hz` 1.5PN SPA matched filter profiling freely over nuisance chirp mass $M_c \in [24, 38]\ M_\odot$, verifies Hanford–Livingston causal arrival lag (`~7.1 ms < 10.01 ms`), checks PSD-resolution convergence, calibrates background via **40 empirical off-source H1–L1 time slides** (`0/40` exceed on-source SNR `19.54`) + synthetic injection-recovery, and reports an honestly labeled **uncalibrated 1.5PN $\sqrt{\Delta\chi^2}$ likelihood-ratio separation statistic** against massive gravitons (explicitly distinguished from LIGO's full IMR Bayesian 90% C.L. bound).
8. **Discovery Engine (`veriphy distinguish TheoryA TheoryB`):**
   - Nuisance-profiled minimax search for `>5σ` discriminating experimental regimes (`GR vs BransDicke`, `SR vs Galilean`, `Dirac vs QED`, `GR vs MassiveGraviton`).
9. **Benchmarks 8–12 (v1.0 Complete Core):**
   - **Benchmark 8** (`examples/harmonic_oscillator_general.phys`): zero-Python dimensional analysis, e-graph `calc`, kernel-verified Euler–Lagrange + Hard `Ω` Gate discharge + automatic EOM→ODE lowering, kernel-verified `tensor_poly` & `nc_operator`, and 1D Schrödinger eigenvalue solver.
   - **Benchmark 9** (`examples/tsirelson_nc_sos.phys`): dimension-independent Tsirelson's bound (`2√2·I - B_CHSH >= 0`) over exact $\mathbb{Q}(\sqrt{2})$.
   - **Benchmark 10** (`examples/maxwell_field_theory.phys`): multi-field relativistic Euler–Lagrange (Klein–Gordon & 1+1D Maxwell) verified inside `veriphy_kernel`, First Algebraic Bianchi identity verified inside `veriphy_kernel`, 1D Yee-grid Maxwell FDTD (CFL `Ω` + EM energy + order-2 convergence), & 2D Wave PDE.
   - **Benchmark 11** (`examples/qed_g_minus_2.phys`): complex $\mathbb{Q}[i]$ `[x^2, p] = 2*i*hbar*x` & BCH lemma verified inside `veriphy_kernel`, automated Peyrl–Parrilo rational SOS discovery (`auto_sos`), 0–4-loop QED electron $(g-2)$ vs. Fan et al. (PRL 2023), & tree-level $e^+e^- \to \mu^+\mu^-$.
   - **Benchmark 12** (`examples/nbody_mercury_first_principles.phys`): `.phys` `import`, global operational probe `interpretation` enforcement, 5-Body Symplectic Solar System Gravity (`Sun + Mercury + Venus + Earth + Jupiter`), & pure-AST declarative filter DSL reproducing the exact `n=245` TU Delft 2015 loophole-free Bell trial cut.

---

## 8. v1.0 Kernel Hardening, Full Rust Parity, & Live Lean 4

- **Formal Metatheory (`docs/METATHEORY.md`):** Denotational soundness proofs for `CongFilter`, scoped `ApplyCond` obligation lifting, `Dist` monad non-duplication, structural `InductionNat`, grounding/parametric invariance, and outward-rounded `RInterval`.
- **Symbolic Engines Outside the Trust Base:** `euler_lagrange_poly` (particle + multi-field), `tensor_poly` (multi-term + First Bianchi), `nc_operator` ($\mathbb{Q}[i]$ + scalar ring), and `nc_sos_qext` (auto-discovered via Peyrl–Parrilo SDP rounding) are all independently re-verified inside BOTH pure-stdlib Python `veriphy_kernel` AND full-parity Rust `veriphy-kernel-rs`.
- **Hard `Ω` & Logic Gates:** Channel 4 refuses empirical verdicts whenever Channel 1 fails or leaves undischarged `Ω` obligations without `discharge_omega` / `allow_conditional_omega: true`.
- **Live Lean 4 CI (`lean4_baseline/`):** Zero-`sorry` Lean 4 proofs (`chsh_det_strategy_le_three`, `eberhard_3outcome_le_zero`, `ch_3outcome_le_zero`) built via `lake build` and live-audited via `#print axioms` inside `lean4_adapter.py`.
- **Linear-Memory Fuel-Metered WASM Sandbox (`veriphy/sandbox.py`, `veriphy/wasm_host.mjs`):** Zero-import Node.js host passing `Float64Array` linear-memory buffers with deterministic fuel-cap enforcement.

