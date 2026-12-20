import Adjoint.Tropical
import Adjoint.Routing
import Adjoint.Storage

/-!
# From projections to the two tropical gradient scatters

The input is the list of active product occurrences and the three
projections of a max-of-sums assignment. No dependency key is supplied.
A repeated tap still contributes once per occurrence in each gradient.
-/

namespace Adjoint.Tropical
open Storage Routing

structure Assignment (I A B C : Type) where
  events : List I
  left : I → A
  right : I → B
  output : I → C

namespace Assignment
variable {I A B C : Type} [DecidableEq C] (s : Assignment I A B C)

/-- Compare each occurrence with exactly the taps at the same output. -/
def describe (i : I) : Event A B :=
  ⟨s.left i, s.right i,
    (s.events.filter fun t => decide (s.output t = s.output i)).map fun t => (s.left t, s.right t)⟩

def gate (x : A → Int) (y : B → Int) (i : I) : Bool := wins (s.describe i) x y

theorem gate_iff (x : A → Int) (y : B → Int) (i : I) :
    s.gate x y i = true ↔ ∀ t ∈ s.events, s.output t = s.output i →
      x (s.left t) + y (s.right t) ≤ x (s.left i) + y (s.right i) := by
  simp only [gate, describe, wins, List.all_map, List.all_eq_true, List.mem_filter,
    Function.comp_apply, decide_eq_true_eq, and_imp]
  exact ⟨fun h t mem eq => of_decide_eq_true (h t mem eq),
    fun h t mem eq => decide_eq_true (h t mem eq)⟩

variable [DecidableEq A] [DecidableEq B]

def signature (i : I) : List Bool :=
  key (s.events.map s.describe) (s.describe i)

theorem signature_iff {i j : I} (hi : i ∈ s.events) (hj : j ∈ s.events) :
    s.signature i = s.signature j ↔ ∀ x y, s.gate x y i = s.gate x y j :=
  key_iff (List.mem_map_of_mem hi) (List.mem_map_of_mem hj)

/-- A layout must be chosen once, before seeing the inputs. Its contents
depend on the actual inputs. -/
def Safe (p : Layout I) : Prop := ∀ x y, Stores s.events p (s.gate x y)

theorem universal_iff (p : Layout I) :
    Universal s.events s.signature p ↔ s.Safe p := by
  constructor
  · intro valid x y
    obtain ⟨bounds, same⟩ := store_iff.mp (valid (List Bool) id)
    exact store_iff.mpr ⟨bounds, fun i hi j hj eq =>
      (s.signature_iff hi hj).mp (same i hi j hj eq) x y⟩
  · intro safe V inst f
    refine store_iff.mpr ⟨(store_iff.mp (safe (fun _ => 0) (fun _ => 0))).1, ?_⟩
    intro i hi j hj eq
    exact congrArg f ((s.signature_iff hi hj).mpr fun x y =>
      (store_iff.mp (safe x y)).2 i hi j hj eq)

theorem supports_iff_gate (p : Layout I) :
    supports s.events s.signature p = true ↔ s.Safe p :=
  supports_iff.trans (s.universal_iff p)

/-- An independent exhaustive oracle needs only binary arrays. -/
theorem binary_safe (p : Layout I) :
    (∀ x y, Binary x → Binary y → Stores s.events p (s.gate x y)) ↔ s.Safe p := by
  constructor
  · intro all x y
    have imp : ∀ i ∈ s.events, ∀ j ∈ s.events, p.slot i = p.slot j →
        s.gate x y i = true → s.gate x y j = true := by
      intro i hi j hj eq
      refine (binary_iff (s.describe i) (s.describe j)).mp ?_ x y
      intro u v bu bv win
      have same := (store_iff.mp (all u v bu bv)).2 i hi j hj eq
      exact same.symm.trans win
    have zero := all (fun _ => 0) (fun _ => 0) (fun _ => .inl rfl) (fun _ => .inl rfl)
    exact store_iff.mpr ⟨(store_iff.mp zero).1, fun i hi j hj eq =>
      Bool.eq_iff_iff.mpr ⟨imp i hi j hj eq, imp j hj i hi eq.symm⟩⟩
  · exact fun h x y _ _ => h x y

theorem packed_optimal :
    s.Safe (packed s.events s.signature) ∧
    ∀ p, s.Safe p → (packed s.events s.signature).cells ≤ p.cells :=
  ⟨(s.universal_iff _).mp (packed_safe _ _),
    fun _ h => packed_minimal ((s.universal_iff _).mpr h)⟩

/-- Minimize within a supplied family, such as the two operand layouts
and the existing product slot. A refusal excludes every candidate. -/
theorem selection (ps : List (Layout I)) :
    match choose s.events s.signature ps with
    | none => ∀ p ∈ ps, ¬s.Safe p
    | some p => p ∈ ps ∧ s.Safe p ∧ ∀ q ∈ ps, s.Safe q → p.cells ≤ q.cells := by
  have spec := choose_spec s.events s.signature ps
  cases eq : choose s.events s.signature ps <;> rw [eq] at spec <;>
    simpa only [Best, s.universal_iff] using spec

/-- Every winning occurrence contributes the full cotangent to both
inputs. A layout affects only where the bit is read. -/
def gradients (mask : I → Bool) (z : C → Int) : (A → Int) × (B → Int) :=
  let delta := fun i => if mask i then z (s.output i) else 0
  (scatter s.events s.left delta, scatter s.events s.right delta)

def reload (p : Layout I) (mask : I → Bool) (i : I) : Bool :=
  if h : p.slot i < p.cells then materialize s.events p mask ⟨p.slot i, h⟩ else false

theorem pullbacks {p : Layout I} (safe : s.Safe p) (x : A → Int) (y : B → Int) (z : C → Int) :
    s.gradients (s.reload p (s.gate x y)) z = s.gradients (s.gate x y) z := by
  obtain ⟨bounds, same⟩ := store_iff.mp (safe x y)
  have read : ∀ i ∈ s.events, s.reload p (s.gate x y) i = s.gate x y i := by
    intro i hi
    unfold reload
    rw [dite_eq_left (bounds i hi)]
    exact materialize_read same i hi _
  unfold gradients
  apply Prod.ext <;> apply scatter_congr <;> intro i hi <;> rw [read i hi]

#print axioms gate_iff
#print axioms supports_iff_gate
#print axioms binary_safe
#print axioms packed_optimal
#print axioms selection
#print axioms pullbacks

end Assignment
end Adjoint.Tropical

namespace Adjoint.Tropical.Examples
open Storage

private def pairs {T : Type} (as : List Nat) (bs : List T) :=
  as.flatMap fun i => bs.map fun j => (i,j)

private def window (stride : Nat) : Assignment (Nat × Nat) Nat Nat Nat :=
  ⟨pairs [0,1] [0,1], fun (o,k) => stride * o + k, Prod.snd, Prod.fst⟩

private def minCells {I : Type} (s : Assignment I Nat Nat Nat) :=
  (packed s.events s.signature).cells

private def byLeft {I : Type} (s : Assignment I Nat Nat Nat) (cells : Nat) :=
  supports s.events s.signature ⟨cells, s.left⟩

-- o<+k; k => o and 2*o<+k; k => o. Both require four cells.
-- The former cannot save a bit per left address. The latter can.
#guard minCells (window 1) == 4
#guard minCells (window 2) == 4
#guard !byLeft (window 1) 3
#guard byLeft (window 2) 4

private def gradients (stride : Nat) (x : Nat → Int) :=
  let s := window stride
  let mask := s.reload (packed s.events s.signature) (s.gate x (fun _ => 0))
  let (dx, dy) := s.gradients mask (fun o => if o = 0 then 7 else 11)
  ((List.range (stride+2)).map dx, [0,1].map dy)

#guard gradients 1 (fun i => 3 - (i : Int)) == ([7,11,0], [18,0])
#guard gradients 1 (fun _ => 7) == ([7,18,11], [18,18])
#guard gradients 2 (fun i => if i = 0 then 3 else if i = 1 then 2 else 1) ==
  ([7,0,11,11], [18,11])

-- ik; j => ij vs ik; jk => ij for two rows, three columns and two taps.
private def matrix (vary : Bool) : Assignment (Nat × Nat × Nat) Nat Nat Nat :=
  ⟨pairs [0,1] (pairs [0,1,2] [0,1]), fun (i,_,k) => 2*i+k,
    fun (_,j,k) => if vary then 2*j+k else j, fun (i,j,_) => 3*i+j⟩

#guard minCells (matrix false) == 4
#guard minCells (matrix true) == 12
#guard byLeft (matrix false) 4
#guard !byLeft (matrix true) 4

end Adjoint.Tropical.Examples
