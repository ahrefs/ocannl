import Shape.Generation

/-!
# What endpoint alignment preserves

A comparison can refine broadcast atoms around an exact block. If the
operand marker is at an endpoint, the block survives contiguously. The
result marker and both ranks are unconstrained.
-/

namespace Shape.Contiguous

open Binding Generation
open Caps (Word checks)

variable {A : Type}

/-- An operand can take all additional axes on just one side. -/
def Endpoint (a : Row A) : Prop := a.left = [] ∨ a.right = []

private theorem exactPrefix {x c tail : Word A} (exact : none ∉ x)
    (ok : checks c (x ++ tail)) : ∃ rest, c = x ++ rest := by
  induction x generalizing c with
  | nil => exact ⟨c, rfl⟩
  | cons a x ih =>
    cases c with
    | nil => contradiction
    | cons b c =>
      have ⟨agree, more⟩ := ok
      obtain ⟨rest, rfl⟩ := ih (by simp_all) more
      have : b = a := agree.resolve_left (by intro e; simp [e] at exact)
      exact ⟨rest, by rw [this]; rfl⟩

/-- A literal with a trailing marker fixes the prefix of every result. -/
theorem literal {x : Word A} {c : Row A} (exact : none ∉ x)
    (ok : accepts c ⟨x, []⟩) : ∃ rest, c.flat = x ++ rest := by
  have h := ((Caps.fits_iff ..).mp ((accepts_iff ..).mp ok)).2.1
  exact exactPrefix (tail := []) exact (by simpa using h)

private theorem checked {x a c : Word A} (exact : none ∉ x)
    (block : x <:+: a) (ok : checks c a) : x <:+: c := by
  obtain ⟨front, back, rfl⟩ := block
  induction front generalizing c with
  | nil =>
    obtain ⟨rest, eq⟩ := exactPrefix exact ok
    exact ⟨[], rest, eq.symm⟩
  | cons _ _ ih =>
    cases c with
    | nil => contradiction
    | cons b c =>
      obtain ⟨before, after, eq⟩ := ih ok.2
      exact ⟨b :: before, after, by simp [eq]⟩

/-- Only the marked operand needs the endpoint restriction. -/
theorem survives {x : Word A} {a c : Row A} (exact : none ∉ x)
    (block : x <:+: a.flat) (endpoint : Endpoint a) (ok : accepts c a) :
    x <:+: c.flat := by
  have ⟨_, left, right⟩ := (Caps.fits_iff ..).mp ((accepts_iff ..).mp ok)
  rcases endpoint with eq | eq
  · simp [Row.flat, eq] at block
    have h := checked (x := x.reverse) (by simpa) block.reverse right
    simpa using h.reverse
  · exact checked exact (by simpa [Row.flat, eq] using block) left

private theorem pairGap (gap tail : Word A) :
    pair (gap ++ tail) (List.replicate gap.length none ++ tail) := by
  induction gap with
  | nil => induction tail <;> simp_all [pair]
  | cons _ _ ih => simp [List.replicate_succ, pair, ih]

/-- Inserting any word between the operand flanks produces a legal
result, regardless of how the resulting word is itself split. -/
theorem insert {c a : Row A} (gap : Word A)
    (eq : c.flat = a.left ++ gap ++ a.right) : accepts c a := by
  refine ⟨gap.length, ?_⟩
  rw [eq, List.append_assoc, List.append_assoc]
  generalize a.left = l
  induction l with
  | nil => exact pairGap gap _
  | cons _ _ ih => simp [pair, ih]

#print axioms survives
#print axioms insert

end Shape.Contiguous
