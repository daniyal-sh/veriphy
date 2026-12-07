# veriphy Formal Semantics & Soundness Metatheory

This document specifies the denotational semantics of `veriphy_kernel` (`phys-lite` + `cert-arith`) and states the soundness theorems justifying filter-based binder congruence, scoped obligation lifting, the `Dist` probability monad, and invariance by abstraction.

---

## 1. Semantic Domain & Models

A **theory signature** $\Sigma = (\mathcal{S}, \mathcal{F}, \mathcal{T})$ consists of base/indexed sorts $\mathcal{S}$, typed constants $\mathcal{F}$, and algebraic traits $\mathcal{T}$.

A **model** $\mathcal{M}$ of a verified judgment
$$\Gamma \;;\; \Delta \;;\; \mathcal{C} \;;\; \Omega \;;\; \Lambda \;\vdash\; P$$
consists of:
1. A non-empty carrier set $\llbracket A \rrbracket_{\mathcal{M}}$ for every sort $A \in \mathcal{S}$, with:
   - $\llbracket \text{Bool} \rrbracket = \{\bot, \top\}$, $\llbracket \text{Int} \rrbracket = \mathbb{Z}$, $\llbracket \text{Rat} \rrbracket = \mathbb{Q}$, $\llbracket \text{Real} \rrbracket = \mathbb{R}$, $\llbracket \text{Complex} \rrbracket = \mathbb{C}$,
   - $\llbracket \text{Fin}(n) \rrbracket = \{0, \dots, n-1\}$,
   - $\llbracket \text{Qty}(D) \rrbracket = \mathbb{R}$ paired with rational exponent vector $D \in \mathbb{Q}^k$ (dimensional homogeneity is erased dynamically after static checking),
   - $\llbracket \text{Dist}(A) \rrbracket = \mathcal{P}(\llbracket A \rrbracket)$, the space of Borel probability measures on $\llbracket A \rrbracket$ forming the Giry monad $(\eta, \text{bind})$,
   - $\llbracket \text{Set}(A) \rrbracket = 2^{\llbracket A \rrbracket}$.
2. Interpretations of constants $\llbracket c \rrbracket_{\mathcal{M}}$ respecting trait axioms and dimensional indices.
3. Truth of all four assumption buckets in $\mathcal{M}$:
   $$\mathcal{M} \models \Delta \land \mathcal{M} \models \mathcal{C} \land \mathcal{M} \models \Omega \land \mathcal{M} \models \Lambda.$$

Notice that `Lit(rat)` denotes exact rational numbers $q \in \mathbb{Q} \subset \mathbb{R}$, while irrational constants ($\pi$, $\sqrt{2}$, $\cos(\pi/8)$) are never represented as unverified floats: they are represented either symbolically in algebraic extensions $\mathbb{Q}(\sqrt{d})$ (`nc_sos_qext`) or via provably outward-rounded rational intervals `RInterval(lo, hi)` satisfying $lo \le x \le hi$ (`cert-arith`).

---

## 2. Soundness of Filter-Based Binder Congruence (`CongFilter`)

Each binder-head operator $\text{Op} : (A \to B) \to C$ declares a **locality filter** $F_{\text{Op}}$ on $A$ (a proper filter on $\mathcal{P}(A)$, recorded as an audited axiom in $\Lambda$):
- `Forall`, `Exists`, `FinSum`: $F = \top = \{A\}$ (equality everywhere on domain $A$).
- `Integral(S, μ)`, `Expect(μ)`, `DistBind(μ)`: $F = \text{ae}(S, \mu) = \{E \subseteq S : \mu(S \setminus E) = 0\}$.
- `Deriv(x_0)`: $F = \text{nhds}(x_0) = \{U \subseteq \mathbb{R} : \exists \delta > 0, (x_0 - \delta, x_0 + \delta) \subseteq U\}$.
- `Limit(F_0)`: $F = F_0$.

**Axiom Schema (Filter Locality):** $\text{Op}$ is $F$-local iff for all $f, g : A \to B$,
$$\{x \in A : f(x) = g(x)\} \in F \implies \text{Op}(f) = \text{Op}(g).$$

**Filter Entailment Order:** $F_1 \preceq F_2$ iff $F_2 \subseteq F_1$ (every set in $F_2$ is in $F_1$, so holding $F_1$-eventually implies holding $F_2$-eventually). In particular:
- $\text{everywhere} \preceq \text{nhds}(x_0)$ and $\text{everywhere} \preceq \text{ae}(S, \mu)$,
- $\text{ae}(S, \mu) \not\preceq \text{nhds}(x_0)$ (for Lebesgue measure, $\mathbf{1}_{\{x_0\}} = 0$ a.e. yet derivatives differ).

**Theorem 1 (Soundness of `CongFilter`).** *If $\Gamma, x : A \;;\; \Delta; \mathcal{C}; \Omega; \Lambda \vdash_{F_{\text{prov}}} f(x) = g(x)$ and $F_{\text{prov}} \preceq F_{\text{Op}}$, then $\Gamma \;;\; \Delta; \mathcal{C}; \Omega'; \Lambda \cup \{\text{locality}(\text{Op})\} \vdash_{\text{everywhere}} \text{Op}(\lambda x. f(x)) = \text{Op}(\lambda x. g(x))$, where $\Omega'$ closes every newly lifted obligation in $\Omega$ under $\forall^{\text{f}} x \in F_{\text{Op}}$.*

*Proof sketch.* Fix a model $\mathcal{M} \models \Delta \cup \mathcal{C} \cup \Omega' \cup \Lambda$ and environment $\rho$ for $\Gamma$. For any $x$ lying in the $F_{\text{Op}}$-large set $S_{\Omega'}$ where all lifted obligations hold, $\mathcal{M}, \rho[x \mapsto a] \models \Omega$, hence $f(a) = g(a)$ on a set in $F_{\text{prov}} \supseteq F_{\text{Op}}$. By filter closure under finite intersections, $\{a : f(a) = g(a)\} \in F_{\text{Op}}$. By $F_{\text{Op}}$-locality of $\text{Op}$, $\text{Op}(f) = \text{Op}(g)$. $\square$

---

## 3. Soundness of Scoped Obligation Lifting (`ApplyCond`) & Operating-Point Discharge

Suppose a conditional rewrite rule $Q(\vec{z}) \implies \ell(\vec{z}) = r(\vec{z})$ is invoked inside active binder stack $\Gamma = [(x_1, F_1), \dots, (x_m, F_m)]$ with instantiation $\sigma$.
1. **Scope Check:** The kernel rejects the step if $\text{FV}(\sigma(Q)) \not\subseteq \text{dom}(\Gamma) \cup \text{FV}_{\text{top}}$ (preventing unsound variable capture or scope escape).
2. **Closure:** The lifted obligation is
   $$\widehat{Q} \;\equiv\; \forall^{\text{f}} x_1 \in F_1,\; \dots,\; \forall^{\text{f}} x_m \in F_m,\; \sigma(Q).$$
   Because $\widehat{Q}$ universally quantifies over all enclosing filters (even inside negative or existential positions), $\widehat{Q}$ is logically **at least as strong** as the pointwise precondition required at the rewrite site. Therefore lifting $\widehat{Q}$ into $\Omega$ is strictly conservative (never proves a falsehood from true $\Omega$).
3. **Anti-Vacuity Gate (Operating-Point Box Check):** A lifted $\widehat{Q}$ could still be unsatisfiable (making $\Delta \cup \Omega \vdash P$ vacuously true). Before Channel 4 consumes a prediction on calibrated operating box $B$, `cert-arith:omega_operating_box` verifies via exact outward-rounded rational intervals that every obligation in $\Omega$ holds strictly across the entire box $B$, guaranteeing both satisfiability and operating-point truth.

---

## 4. Soundness of `Dist` Monad & Non-Duplication

Because `veriphy_kernel` supports `LetExpand` (`let x = v in body ~> body[v/x]`), representing random draws as ordinary terms of type `Real` would permit the unsound derivation:
`let x = sample(D) in x - x  ~>  sample(D) - sample(D) != 0`.

**Enforcement:**
- `raw_sample` is statically banned by the kernel typechecker.
- Values of type `Dist(A)` denote deterministic *measures* $\mu \in \mathcal{P}(\llbracket A \rrbracket)$, so duplicating a `Dist(A)` term via `LetExpand` is referentially transparent.
- Correlated draws occur solely through `DistBind : Dist(A) -> (A -> Dist(B)) -> Dist(B)` (where the lambda parameter $x : A$ is a deterministic realization in the support of $\mu$), and elimination occurs solely via `Expect : Dist(Real) -> Real`.

---

## 5. Invariance by Abstraction (Parametricity Theorem)

Let a symmetry group $G$ act on abstract sorts $S_1, \dots, S_k$ (e.g., diffeomorphisms on `Manifold`, unitaries on `Hilbert`, gauge transformations on `Bundle`). Suppose every primitive operation $c \in \mathcal{F}_{\text{eq}}$ declared in the postulate layer satisfies equivariance:
$$\forall g \in G,\; g \cdot \llbracket c \rrbracket(x_1, \dots, x_r) = \llbracket c \rrbracket(g \cdot x_1, \dots, g \cdot x_r),$$
and observables map into ground sorts (`Real`, `Qty(D)`, `Dist(Fin(n))`) equipped with the trivial $G$-action ($g \cdot y = y$).

**Theorem 2 (Parametric Symmetry Invariance).** *Any closed observable expression $O$ constructed solely from equivariant primitives $\mathcal{F}_{\text{eq}}$ and binder heads (enforced mechanically by the kernel's `GroundingCheck` linter with `invariance_mode: "parametric"`) satisfies*
$$\forall g \in G,\; \llbracket O \rrbracket(g \cdot s, g \cdot a) = \llbracket O \rrbracket(s, a).$$

*Proof sketch.* Define the logical relation $\mathcal{R}_g$ indexed by types: $(x, x') \in \mathcal{R}_g(S) \iff x' = g \cdot x$ on abstract sorts, equality on ground sorts, and standard function/monad lifting on `Fn` and `Dist`. Every $c \in \mathcal{F}_{\text{eq}}$ preserves $\mathcal{R}_g$ by its equivariance declaration in $\Lambda$. By structural induction over locally nameless terms (the Fundamental Theorem of Logical Relations), every well-typed closed term built from $\mathcal{F}_{\text{eq}}$ preserves $\mathcal{R}_g$. At ground observable output types, $\mathcal{R}_g$ is equality, yielding exact invariance of the composed system+apparatus prediction. $\square$

---

## 6. Soundness of Outward-Rounded `cert-arith` & Exact $\mathbb{Q}(\sqrt{d})$ NC-SOS

- **Rational Intervals (`RInterval`):** Every operation (`+`, `-`, `*`, `/`, `pow_int`, integer `isqrt`, Machin alternating series for $\pi$, Taylor polynomials with exact Lagrange remainder bounds, and `outward_round` using `floor` on lower bounds and `ceil` on upper bounds) maintains the invariant $x \in [lo, hi]$ over $\mathbb{Q}$ with zero IEEE-754 floating-point rounding inside the trusted checker.
- **Non-Commutative SOS over $\mathbb{Q}(\sqrt{d})$:** In any $C^*$-algebra or Hilbert space representation $\pi$ respecting the declared involutory/commuting relations, $w_k > 0$ (verified exactly in $\mathbb{Q}(\sqrt{d})$ without floats via quadratic inequality $a^2 \gtrless d b^2$) implies $\pi(w_k P_k^\dagger P_k) = w_k \pi(P_k)^\dagger \pi(P_k) \succeq 0$. Exact algebraic identity $\sum_k w_k P_k^\dagger P_k = T$ therefore implies $\pi(T) \succeq 0$ across **all** Hilbert-space dimensions simultaneously.


---

## 7. De Bruijn Trust Boundary & Adversarial Threat Model

Under an adversarial certificate generator (e.g., an untrusted LLM or symbolic search agent):

1. **No Self-Certified `imported-proven` Rules or Assumptions:**
   - Untrusted certificates supplying `payload["rules"]` CANNOT claim `provenance_status` of `imported-proven` or `definitional` unless `(lhs, rhs)` structurally matches the kernel's hardcoded primitive algebraic table (`KERNEL_BUILTIN_RULE_SIGNATURES`).
   - Custom physics rules must be declared `postulate` (routed to $\Delta$) or `asserted` (routed to $C$, never silently hidden in $\Lambda$).
   - `Assump(bucket="Lambda", status="imported-proven")` is rejected unless backed by an embedded live-checked Lean 4 certificate; offline citations must declare `status="external-ref"`.
2. **Lean 4 Type-Ascription & Exact Transitive Axiom Audit:**
   - Unsigned Lean 4 attestations are **rejected by default**; explicit opt-in (`allow_unverified_attestation: true`) quarantines the entry into bucket $C$ (`UNVERIFIED_ATTESTATION`), never $\Lambda$.
   - Live mode invokes Lean 4 to type-check `private theorem __veriphy_type_check : (<claimed_type>) := @<Module>.<Decl>` AND strictly parses `#print axioms <Module>.<Decl>` against the allowed axiom whitelist.
3. **Structured $\Omega$ Predicate Binding:**
   - Conditional rules carry a structured `side_condition_pred`; `ApplyCond` mechanically substitutes bound variables into `omega_predicate`, and `operating_box_check` enforces exact `(kind, var, bound)` entailment (blocking string-ID spoofing and weaker-bound attacks).
   - Human prose `discharge_omega` justifications in `.phys` bridges never silently erase obligations — they are explicitly promoted into $\Delta$ (`promoted_boundary_postulates_delta`, `mechanically_proved: false`).
4. **Combine & Channel 1 $\to$ Channel 2 Binding:**
   - `Combine` requires $\ge 1$ premise and cannot assert an equality `(lhs, rhs)` absent from its premises.
   - Channel 2 pulls verified prediction intervals directly from Channel 1 kernel verdicts and rejects contradictory `.phys` `predict` overrides.
5. **Local Multiplicity Log Threat Boundary:**
   - Append-only JSONL hash chains detect post-hoc modification, deletion, or reordering within the log, and use anytime-valid geometric e-value mixtures ($w_j = 2^{-(j+1)}$). Defending against wholesale local file replacement requires anchoring `head_sha256` to an external witness (signed git commit, transparency log, or OSF pre-registration).
