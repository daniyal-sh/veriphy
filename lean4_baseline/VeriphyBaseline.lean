/-!
# veriphy Lean 4 Baseline Proofs (Live Pluggable Backend)

Machine-checked in pure Lean 4 (zero `sorry`, zero extra axioms) to serve as:
  1. Live verification target for `veriphy_kernel/lean4_adapter.py` (`verification_mode = "live"`).
  2. Friction baseline and `imported-proven` Λ source for veriphy Bell & relativity benchmarks.
-/

namespace VeriphyBaseline

/-- Outcome indicator: CHSH win iff (x == y) == !(a && b). -/
def chshWin (a b x y : Bool) : Nat :=
  if (x == y) == !(a && b) then 1 else 0

/-- Total winning input pairs (out of 4) for deterministic local strategy (a0, a1, b0, b1). -/
def chshWins (a0 a1 b0 b1 : Bool) : Nat :=
  chshWin false false a0 b0 +
  chshWin false true  a0 b1 +
  chshWin true  false a1 b0 +
  chshWin true  true  a1 b1

/-- Theorem 1: Every one of the 16 deterministic local CHSH strategies wins at most 3 of 4 pairs (P(win) <= 3/4). -/
theorem chsh_det_strategy_le_three :
    ∀ a0 a1 b0 b1 : Bool, chshWins a0 a1 b0 b1 ≤ 3 := by
  decide

/-- Indicator for '+' click on 3-outcome alphabet Fin 3 (0 = '+', 1 = '-', 2 = no_click). -/
def isPlus (o : Fin 3) : Int :=
  if o.val == 0 then 1 else 0

/-- Eberhard expression J on 3-outcome deterministic local strategies (NO fair sampling!). -/
def eberhardJ (a0 a1 b0 b1 : Fin 3) : Int :=
  let pa0 := isPlus a0
  let pa1 := isPlus a1
  let pb0 := isPlus b0
  let pb1 := isPlus b1
  pa0 * pb0 - pa0 * (1 - pb1) - (1 - pa1) * pb0 - pa1 * pb1

/-- Theorem 2: Every one of the 81 3-outcome deterministic local strategies satisfies Eberhard J <= 0. -/
theorem eberhard_3outcome_le_zero :
    ∀ a0 a1 b0 b1 : Fin 3, eberhardJ a0 a1 b0 b1 ≤ 0 := by
  decide

/-- Clauser-Horne expression CH on 3-outcome deterministic local strategies (NO fair sampling!). -/
def chExpr (a0 a1 b0 b1 : Fin 3) : Int :=
  let pa0 := isPlus a0
  let pa1 := isPlus a1
  let pb0 := isPlus b0
  let pb1 := isPlus b1
  pa0 * pb0 + pa0 * pb1 + pa1 * pb0 - pa1 * pb1 - pa0 - pb0

/-- Theorem 3: Every one of the 81 3-outcome deterministic local strategies satisfies CH <= 0. -/
theorem ch_3outcome_le_zero :
    ∀ a0 a1 b0 b1 : Fin 3, chExpr a0 a1 b0 b1 ≤ 0 := by
  decide

end VeriphyBaseline
