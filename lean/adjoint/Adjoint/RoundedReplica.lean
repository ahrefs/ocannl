import Adjoint.RoundedLayout

/-!
# A compact writer with a fixed representative

Every replica r reads the same operands at each tap. The writer for
(i,j,k) compares the score at k to the maximum at (i,j,r₀). Both
backward scatters continue to read the cotangent at their own r.
-/

namespace Adjoint.Tropical.Rounded
open Storage Routing

variable {I J R K B X Y S : Type} [Max S] [LE S] [DecidableLE S] [DecidableEq S] [Std.IsLinearOrder S]
  [Std.LawfulOrderMax S]

/-- Compare scores after all rounding steps. -/
def compareScores (score : X → Y → S) : OrderTest X Y :=
  ⟨fun a b c d => decide (score a b ≤ score c d), by simp⟩

namespace Matrix

variable (m : Matrix I (J × R) K B)

def best (score : X → Y → S) (x : I × K → X) (y : B → Y) (i : I) (j : J) (r : R) :=
  (m.taps.map fun k => score (x (i,k)) (y (m.addr (j,r) k))).max?

def compact (r₀ : R) (score : X → Y → S) (x : I × K → X) (y : B → Y)
    (i : I) (j : J) (k : K) : Bool :=
  decide (m.best score x y i j r₀ = some (score (x (i,k)) (y (m.addr (j,r₀) k))))

/-- Every active (i,j,k) has a representative output to read.
Only addresses at active taps have to agree with this replica. -/
def Broadcast (r₀ : R) : Prop :=
  ∀ j r, (j,r) ∈ m.cols → (j,r₀) ∈ m.cols ∧ ∀ k ∈ m.taps, m.addr (j,r) k = m.addr (j,r₀) k

theorem compact_eq {r₀ : R} (ok : m.Broadcast r₀)
    (score : X → Y → S) (x : I × K → X) (y : B → Y) (i : I) (j : J) (r : R) (k : K)
    (h : (i,(j,r),k) ∈ m.assignment.events) :
    (i,(j,r₀),k) ∈ m.assignment.events ∧
    m.compact r₀ score x y i j k = m.gate (compareScores score) x y (i,(j,r),k) := by
  obtain ⟨hi,hj,hk⟩ := m.mem.mp h
  obtain ⟨active,eq⟩ := ok j r hj
  refine ⟨m.mem.mpr ⟨hi,active,hk⟩, ?_⟩
  rw [Bool.eq_iff_iff, compact, decide_eq_true_eq, best, List.max?_eq_some_iff, gate,
    List.all_eq_true]
  constructor
  · intro win l hl
    rw [compareScores, decide_eq_true_eq, eq l hl, eq k hk]
    exact win.2 _ (List.mem_map_of_mem hl)
  · intro win
    refine ⟨List.mem_map_of_mem hk, ?_⟩
    intro v hv
    obtain ⟨l,hl,rfl⟩ := List.mem_map.mp hv
    specialize win l hl
    rw [compareScores, decide_eq_true_eq, eq l hl, eq k hk] at win
    exact win

theorem compact_pullbacks [DecidableEq I] [DecidableEq K] [DecidableEq B]
    {r₀ : R} (ok : m.Broadcast r₀)
    (score : X → Y → S) (x : I × K → X) (y : B → Y) (z : I × J × R → Int) :
    m.assignment.gradients (fun (i,(j,_),k) => m.compact r₀ score x y i j k) z =
    m.assignment.gradients (m.gate (compareScores score) x y) z := by
  unfold Assignment.gradients
  apply Prod.ext <;> apply scatter_congr <;> rintro ⟨i,⟨j,r⟩,k⟩ h <;>
    simp only [(m.compact_eq ok score x y i j r k h).2]

#print axioms compact_eq
#print axioms compact_pullbacks

end Matrix

namespace Integral

/-- Retain 24 significant bits of a nonnegative integer. Round to the
nearest multiple of the spacing, choosing the even quotient on a tie.
This model has unbounded exponent range. -/
def roundMag (n : Nat) : Nat :=
  let gap := 2 ^ (n.log2 - 23)
  let q := n / gap
  let twice := 2 * (n % gap)
  if twice > gap ∨ (twice = gap ∧ q % 2 = 1) then (q+1) * gap else q * gap

def add (a b : Int) : Int :=
  let n := a + b
  let v := Int.ofNat (roundMag n.natAbs)
  if n < 0 then -v else v

def left (a : Bool) := Int.ofNat a.toNat

def right : Offset → Int
  | .zero => 0
  | .one => 1
  | .high => 2^24

/-- Check all 36 comparisons by reduction. -/
def witness : Witness (compareScores add) where
  left := left
  right := right
  agrees := by
    intro a b c d
    cases a <;> cases b <;> cases c <;> cases d <;> decide

#guard add 1 (2^24) == 2^24
#guard add 3 (2^24) == 2^24 + 4
#guard add (-4) (2^24) == 2^24 - 4

#print axioms witness

/-! Same projection, data and cotangents as gate_rounded.ml. -/
def exampleGrid : Matrix Nat (Nat × Nat) Nat Nat :=
  ⟨[0,1], [(0,0),(0,1),(0,2),(1,0),(1,1),(1,2)], [0,1,2], fun (j,_) _ => j⟩

-- The compact writer drops the replica r but keeps j.
def layout : Layout (Nat × (Nat × Nat) × Nat) :=
  ⟨12, fun (i,(j,_),k) => (2*i + j)*3 + k⟩

theorem minimum :
    exampleGrid.Safe (compareScores add) layout ∧
      ∀ p, exampleGrid.Safe (compareScores add) p → 12 ≤ p.cells := by
  constructor
  · rw [← exampleGrid.supports_iff_safe witness]
    decide
  · intro p safe
    have low := (exampleGrid.packed_optimal witness).2 p safe
    rw [exampleGrid.capacity_eq] at low
    exact low

private def x : Nat × Nat → Int
  | (0,0) => 1
  | (0,2) => -4
  | (1,1) | (1,2) => 4
  | _ => 0

private def z (j : Nat) : Int := if j = 0 then 0 else 2^24

private def dy : Nat × Nat × Nat → Int
  | (i,j,r) => 2^((2*i+j)*3+r)

private def grads :=
  exampleGrid.assignment.gradients
    (fun (i,(j,_),k) => exampleGrid.compact 0 add x z i j k) dy

#guard exampleGrid.assignment.events.length == 36
#guard !exampleGrid.compact 0 add x z 0 0 1
#guard exampleGrid.compact 0 add x z 0 1 1
#guard [0,1].map (fun i => [0,1,2].map (fun k => grads.1 (i,k))) ==
  [[63,56,0],[0,4032,4032]]
#guard [0,1].map grads.2 == [903,7280]

#print axioms minimum

end Integral
end Adjoint.Tropical.Rounded
