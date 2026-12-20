import Adjoint.Margins

/-!
# A binary oracle for rounded layout safety

Implication uses two contrast tables. For equality a *single* table
suffices. In addition to isolating each pair as a unique peak, lower
each individual operand address against a uniformly high background.
-/

namespace Adjoint.Tropical.Rounded.Incidence
open Storage

/-- A Boolean pair scores high exactly when both operands are high. -/
def binary : OrderTest Bool Bool :=
  ⟨fun x y u v => !(x && y) || (u && v), by intro x y; cases x <;> cases y <;> rfl⟩

variable {I A B C X Y : Type} (a : Assignment I A B C)
  [DecidableEq C] [DecidableEq A] [DecidableEq B]

private theorem rated (x : A → Bool) (y : B → Bool) (i : I) :
    gate a binary x y i = true ↔
      ∀ p ∈ rivals a i, x p.1 = true → y p.2 = true →
        x (pair a i).1 = true ∧ y (pair a i).2 = true := by
  rw [by_rivals]
  simp [binary]
  grind

def high (p : A × B) :=
  gate a binary (fun u => decide (u = p.1)) (fun v => decide (v = p.2))

private theorem isolated (p : A × B) (i : I) :
    high a p i = true ↔ p ∉ rivals a i := by
  rw [high, rated]
  simp only [decide_eq_true_eq]
  constructor
  · intro h mem
    exact ((mem_rivals a i p).mp mem).1 (Prod.ext (h p mem rfl rfl).1 (h p mem rfl rfl).2).symm
  · exact fun h q mem x y => False.elim (h ((Prod.ext x y : q = p) ▸ mem))

/-- Lower one address in either input. A loss identifies that coordinate of
the selection. If no rival departs from this address the test is silent. -/
private theorem left_low (l : A) (i : I) :
    gate a binary (fun u => decide (u ≠ l)) (fun _ => true) i = true ↔
      ∀ q ∈ rivals a i, q.1 ≠ l → (pair a i).1 ≠ l := by
  rw [rated]
  simp

private theorem right_low (r : B) (i : I) :
    gate a binary (fun _ => true) (fun v => decide (v ≠ r)) i = true ↔
      ∀ q ∈ rivals a i, q.2 ≠ r → (pair a i).2 ≠ r := by
  rw [rated]
  simp

omit [DecidableEq A] [DecidableEq B] in
private theorem recover {D : Type} {rs : List (A × B)} (many : rs ≠ [])
    (coord : A × B → D) (u v : D)
    (hu : (∀ q ∈ rs, coord q ≠ u → u ≠ u) ↔ (∀ q ∈ rs, coord q ≠ u → v ≠ u))
    (hv : (∀ q ∈ rs, coord q ≠ v → u ≠ v) ↔ (∀ q ∈ rs, coord q ≠ v → v ≠ v)) :
    u = v := by
  obtain ⟨q,hq⟩ := List.exists_mem_of_ne_nil _ many
  apply Classical.byContradiction
  intro ne
  have l := hu.mpr (fun _ _ _ => Ne.symm ne) q hq
  have r := hv.mp (fun _ _ _ => ne) q hq
  grind

/-- The event, left and right domains need not be finite. Only active
projections contribute tests. -/
def Checked (p : Layout I) : Prop :=
  (∀ t ∈ keys (pair a) a.events, Stores a.events p (high a t)) ∧
  (∀ l ∈ keys a.left a.events,
    Stores a.events p (gate a binary (fun u => decide (u ≠ l)) (fun _ => true))) ∧
  (∀ r ∈ keys a.right a.events,
    Stores a.events p (gate a binary (fun _ => true) (fun v => decide (v ≠ r))))

theorem checked_iff (p : Layout I) :
    Checked a p ↔ Universal a.events (key a) p := by
  constructor
  · rintro ⟨peaks,left,right⟩ V inst f
    refine store_iff.mpr ⟨?_,?_⟩
    · intro i hi
      exact (store_iff.mp (peaks _ (mem_keys.mpr ⟨i,hi,rfl⟩))).1 i hi
    · intro i hi j hj eq
      apply congrArg f
      have same : rivals a i = rivals a j := by
        apply List.filter_congr
        intro t ht
        rw [Bool.eq_iff_iff, decide_eq_true_eq, decide_eq_true_eq, ← mem_rivals, ← mem_rivals]
        have h := Bool.eq_iff_iff.mp ((store_iff.mp (peaks t ht)).2 i hi j hj eq)
        rw [isolated, isolated] at h
        grind
      unfold key
      rw [← same]
      split
      · rfl
      · next many =>
        have l (u : A) (hu : u ∈ keys a.left a.events) :=
          Bool.eq_iff_iff.mp ((store_iff.mp (left u hu)).2 i hi j hj eq)
        have r (v : B) (hv : v ∈ keys a.right a.events) :=
          Bool.eq_iff_iff.mp ((store_iff.mp (right v hv)).2 i hi j hj eq)
        simp only [left_low, right_low, ← same] at l r
        have choice : pair a i = pair a j := Prod.ext
          (recover many Prod.fst _ _ (l _ (mem_keys.mpr ⟨i,hi,rfl⟩))
            (l _ (mem_keys.mpr ⟨j,hj,rfl⟩)))
          (recover many Prod.snd _ _ (r _ (mem_keys.mpr ⟨i,hi,rfl⟩))
            (r _ (mem_keys.mpr ⟨j,hj,rfl⟩)))
        rw [choice]
  · intro u
    have safe := safe_of_universal a u binary
    exact ⟨fun _ _ => safe _ _,fun _ _ => safe _ _,fun _ _ => safe _ _⟩

theorem checked_levels {s : OrderTest X Y} (l : Bool → X) (r : Bool → Y)
    (table : ∀ u v x y, s.le (l u) (r v) (l x) (r y) = binary.le u v x y) (p : Layout I) :
    Checked a p ↔ ∀ x y, Stores a.events p (gate a s (l ∘ x) (r ∘ y)) := by
  refine ⟨fun tests _ _ => safe_of_universal a ((checked_iff a p).mp tests) s _ _, ?_⟩
  intro tests
  have ok (x : A → Bool) (y : B → Bool) : Stores a.events p (gate a binary x y) := by
    have eq : gate a s (l ∘ x) (r ∘ y) = gate a binary x y := by
      funext i
      simp [gate,table]
    rw [← eq]
    exact tests _ _
  exact ⟨fun _ _ => ok _ _,fun _ _ => ok _ _,fun _ _ => ok _ _⟩

/-- A single 2-by-2 score table suffices for exact layout classification.
Each array can be restricted to the two levels exhibited here. -/
theorem binary_iff {s : OrderTest X Y} (l : Bool → X) (r : Bool → Y)
    (table : ∀ u v x y, s.le (l u) (r v) (l x) (r y) = binary.le u v x y) (p : Layout I) :
    (∀ x y, Stores a.events p (gate a s (l ∘ x) (r ∘ y))) ↔ Safe a s p := by
  refine ⟨?_,fun safe _ _ => safe _ _⟩
  exact fun tests => safe_of_universal a
    ((checked_iff a p).mp ((checked_levels a l r table p).mpr tests)) s

theorem two_levels (p : Layout I) :
    (∀ x y, Stores a.events p (gate a (compareScores Integral.add)
      (value true ∘ x) (value true ∘ y))) ↔ Safe a (compareScores Integral.add) p := by
  apply binary_iff
  intro u v x y
  exact rounded.agrees true u v x y

/-- Even an observer of the two final integer gradients alone can
certify a layout from those same two levels, using unit cotangents. -/
theorem binary_margins {s : OrderTest X Y} (l : Bool → X) (r : Bool → Y)
    (table : ∀ u v x y, s.le (l u) (r v) (l x) (r y) = binary.le u v x y) (p : Layout I) :
    (∀ x y, ∃ b, Stores a.events p b ∧
      ∀ o, a.gradients b (unitAt o) =
        a.gradients (gate a s (l ∘ x) (r ∘ y)) (unitAt o)) ↔ Safe a s p := by
  refine ⟨?_, fun safe x y => ⟨_,safe (l ∘ x) (r ∘ y),fun _ => rfl⟩⟩
  intro checks
  apply (binary_iff a l r table p).mp
  intro x y
  obtain ⟨b,⟨data,read⟩,eq⟩ := checks x y
  let bit := fun (u : Bool) => (u.toNat : Int)
  let f := fun (n : Int) => if n < 2 then (0 : Int) else 1
  have mono : ∀ n m, n ≤ m → f n ≤ f m := by intro n m; unfold f; omega
  have lift (u v i j : Bool) :
      s.le (l u) (r v) (l i) (r j) =
        decide (f (bit u + bit v) ≤ f (bit i + bit j)) := by
    rw [table]
    cases u <;> cases v <;> cases i <;> cases j <;> decide
  have same : gate a s (l ∘ x) (r ∘ y) =
      gate a (compareScores (fun u v => f (u + v))) (bit ∘ x) (bit ∘ y) := by
    funext i
    simp [gate, compareScores, lift]
  rw [same] at eq ⊢
  refine ⟨data, fun i hi => ?_⟩
  obtain ⟨h,e⟩ := read i hi
  exact ⟨h,e.trans (monotone_forced a f mono _ _ b eq i hi)⟩

#print axioms binary_margins
#print axioms checked_iff
#print axioms binary_iff
#print axioms checked_levels
#print axioms two_levels
end Adjoint.Tropical.Rounded.Incidence

namespace Adjoint.Tropical.Rounded.Incidence.Examples

-- The two-level table does not suffice for all one-way implications.
-- Both outputs have rival (1,0). Against that rival, the selected
-- (0,1) must win only if (0,0) wins as well on the binary table.
private def arrow : Assignment (Nat × Nat × Nat) Nat Nat Nat :=
  ⟨[(0,0,1),(0,1,0),(1,0,0),(1,1,0)],
   fun (_,i,_) => i, fun (_,_,j) => j, fun (o,_,_) => o⟩

private theorem arrow_binary (x y : Nat → Bool) :
    gate arrow binary x y (0,0,1) = true → gate arrow binary x y (1,0,0) = true := by
  simp [gate, arrow, Assignment.describe, binary]
  grind

-- A third level depresses (0,0) alone.
#guard test arrow rounded false (0,0) (0,0,1)
#guard !test arrow rounded false (0,0) (1,0,0)
end Adjoint.Tropical.Rounded.Incidence.Examples
