import Shape.Forwarding
import Shape.Decision

/-!
# Separate paths cannot choose a shared witness independently

The two projections below have a path each. Their joint store is
inconsistent even if the hidden row may include broadcast tops.
-/

namespace Shape.Fork
open Binding Forwarding

private def c : Caps.Word Nat := [some 2, some 3]
private def w : Row Nat := ⟨[some 3], []⟩
private def z : Row Nat := ⟨[], [some 2]⟩

private def ground (r : Row Nat) : Term Nat Empty Unit :=
  ⟨r.left.map Sum.inr, none, r.right.map Sum.inr⟩

private def fork : Store Nat Empty Unit :=
  let e := Term.var ()
  [.fits (ground ⟨[], c⟩) e, .fits e (ground w), .fits e (ground z)]

theorem paths : Path 1 c w ∧ Path 1 c z := by
  constructor
  · apply Path.via (e := ⟨[], [some 3]⟩) _ (Path.last _)
    all_goals simp [accepts, Caps.fits, Caps.checks, c, w, Row.flat]
  · apply Path.via (e := ⟨[some 2], []⟩) _ (Path.last _)
    all_goals simp [accepts, Caps.fits, Caps.checks, c, z, Row.flat]

theorem impossible : ¬ ∃ g, Models g fork := by
  rintro ⟨g, ok⟩
  have h : accepts c (g.row ()) := by
    have e := ok (.fits (ground ⟨[], c⟩) (.var ())) (by simp [fork])
    simpa [Constraint.holds, ground, Term.eval, Term.var, Row.flat, Val.axis, c, accepts] using e
  have upper : (g.row ()).flat.length ≤ 2 := by
    rw [Row.flat, List.length_append]
    exact h.1
  have no : (Decision.solve 2 fork).isSome = false := by decide
  have yes := (Decision.solve_iff 2 fork).mpr ⟨g,ok,fun _ => upper⟩
  simp [no] at yes

#print axioms paths
#print axioms impossible
end Shape.Fork
