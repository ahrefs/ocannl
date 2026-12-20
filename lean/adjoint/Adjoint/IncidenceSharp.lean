import Adjoint.IncidenceBinary

/-!
# Equality and implication need different probe alphabets

On one assignment, every monotone two-by-two score table induces
at least one extra implication. Two left values and three right
values suffice, and both operands must vary.
-/

namespace Adjoint.Tropical.Rounded.Incidence.Sharp

/-- Outputs 0 and 1 compare three and four corners. Outputs 2 and 3
compare different selected pairs against the same rival. Both arrays
use the same two addresses for all four outputs. -/
def fixture : Assignment (Nat × Bool × Bool) Bool Bool Nat :=
  ⟨[(0,false,false),(0,true,false),(0,false,true),
    (1,false,false),(1,true,false),(1,false,true),(1,true,true),
    (2,false,true),(2,true,false),(3,false,false),(3,true,false)],
    fun (_,u,_) => u, fun (_,_,v) => v, fun (o,_,_) => o⟩

def Implies {X Y : Type} (s : OrderTest X Y) (i j : Nat × Bool × Bool) :=
  ∀ x y, gate fixture s x y i = true → gate fixture s x y j = true

private theorem corner (f : Bool → Bool → Int)
    (l : ∀ v, f false v ≤ f true v) (r : ∀ u, f u false ≤ f u true)
    (fails : ¬ Implies (compareScores f) (0,false,false) (1,false,false)) :
    f false false = f true false ∧ f false false = f false true ∧
      f false false < f true true := by
  apply Classical.byContradiction
  intro bad
  apply fails
  intro x y
  simp [gate, Assignment.describe, fixture, compareScores]
  have h1 := l false
  have h2 := l true
  have h3 := r false
  have h4 := r true
  cases x false <;> cases x true <;> cases y false <;> cases y true <;> omega

private theorem arrow (f : Bool → Bool → Int)
    (h : f false false = f true false ∧ f false false = f false true ∧
      f false false < f true true) :
    Implies (compareScores f) (2,false,true) (3,false,false) := by
  intro x y
  simp [gate, Assignment.describe, fixture, compareScores]
  cases x false <;> cases x true <;> cases y false <;> cases y true <;> omega

/-- A binary subalphabet in each operand, fixed for all addresses and
tests, cannot decide all implications by evaluating every assignment.
The integer scores can just be the ranks of the four table entries. -/
theorem binary_insufficient (f : Bool → Bool → Int)
    (l : ∀ v, f false v ≤ f true v) (r : ∀ u, f u false ≤ f u true) :
    ∃ i ∈ fixture.events, ∃ j ∈ fixture.events,
      Implies (compareScores f) i j ∧ ¬ Implies (compareScores Integral.add) i j := by
  by_cases ok : Implies (compareScores f) (0,false,false) (1,false,false)
  · refine ⟨(0,false,false), by decide, (1,false,false), by decide, ok, ?_⟩
    intro h
    have bad : test fixture rounded true (true,true) (0,false,false) = true →
        test fixture rounded true (true,true) (1,false,false) = true := h _ _
    exact (by decide : test fixture rounded true (true,true) (1,false,false) ≠ true)
      (bad (by decide))
  · refine ⟨(2,false,true), by decide, (3,false,false), by decide, arrow f (corner f l r ok), ?_⟩
    intro h
    have bad : test fixture rounded false (false,false) (2,false,true) = true →
        test fixture rounded false (false,false) (3,false,false) = true := h _ _
    exact (by decide : test fixture rounded false (false,false) (3,false,false) ≠ true)
      (bad (by decide))

/-- A single value on either side would identify two gates at output
zero which select different pairs but share the other address. -/
theorem both_must_vary {X Y : Type} (s : OrderTest X Y)
    (constant : (∀ x x' : X, x = x') ∨ (∀ y y' : Y, y = y')) :
    ∃ i ∈ fixture.events, ∃ j ∈ fixture.events,
      Implies s i j ∧ ¬ Implies (compareScores Integral.add) i j := by
  rcases constant with left | right
  · refine ⟨(0,false,false), by decide, (0,true,false), by decide, ?_, ?_⟩
    · intro x y
      simp only [gate, Assignment.describe, fixture]
      rw [left (x false) (x true)]
      exact id
    · intro h
      have bad : test fixture rounded true (false,false) (0,false,false) = true →
          test fixture rounded true (false,false) (0,true,false) = true := h _ _
      exact (by decide : test fixture rounded true (false,false) (0,true,false) ≠ true)
        (bad (by decide))
  · refine ⟨(0,false,false), by decide, (0,false,true), by decide, ?_, ?_⟩
    · intro x y
      simp only [gate, Assignment.describe, fixture]
      rw [right (y false) (y true)]
      exact id
    · intro h
      have bad : test fixture rounded true (false,false) (0,false,false) = true →
          test fixture rounded true (false,false) (0,false,true) = true := h _ _
      exact (by decide : test fixture rounded true (false,false) (0,false,true) ≠ true)
        (bad (by decide))

/-- Four apart at 2^25, the two rounded scores are always 2^25 or
2^25+4. Before rounding the six sums exceed 2^25 by [0,2,3] and
[2,4,5], respectively. -/
def row (b : Bool) : Int := if b then 33554426 else 33554424

def col : Offset → Int
  | .zero => 8
  | .one => 10
  | .high => 11

def restricted : OrderTest Bool Offset :=
  compareScores (fun u v => Integral.add (row u) (col v))

def asymmetric : Contrast restricted where
  left high marked := high == marked
  right high marked := if marked then .one else if high then .zero else .high
  agrees := by
    intro high a b c d
    cases high <;> cases a <;> cases b <;> cases c <;> cases d <;> decide

/-- A fixed alphabet of two left values and three right values recovers
every implication on every assignment. -/
theorem two_by_three {I A B C : Type} [DecidableEq A] [DecidableEq B] [DecidableEq C]
    (a : Assignment I A B C) (i : I) {j : I} (hj : j ∈ a.events) :
    (∀ x y, gate a restricted x y i = true → gate a restricted x y j = true) ↔
    ∀ x y, gate a (compareScores Integral.add) x y i = true →
      gate a (compareScores Integral.add) x y j = true :=
  (entails_iff a asymmetric i hj).symm.trans (entails_iff a rounded i hj)

#print axioms both_must_vary
#print axioms two_by_three
#print axioms binary_insufficient
end Adjoint.Tropical.Rounded.Incidence.Sharp
