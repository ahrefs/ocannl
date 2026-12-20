import Adjoint.TropicalLayout

/-!
# A closed-form dependence test for a family of projections

The left operand reads (row,tap). The right reads (column,label tap).
A constant label models a broadcast over the reduction axis. An arbitrary
label permits repeated right addresses. This test inspects the reduction
axis alone, without constructing the product's implication matrix.
-/

namespace Adjoint.Tropical.Axes

open Storage

variable {I J K D : Type}

structure Grid (I J K D : Type) where
  rows : List I
  cols : List J
  taps : List K
  label : K → D

namespace Grid
variable (g : Grid I J K D)

def assignment : Assignment (I × J × K) (I × K) (J × D) (I × J) :=
  ⟨g.rows.flatMap fun i => g.cols.flatMap fun j => g.taps.map fun k => (i,j,k),
    fun (i,_,k) => (i,k), fun (_,j,k) => (j,g.label k), fun (i,j,_) => (i,j)⟩

theorem mem {i : I} {j : J} {k : K} :
    (i,j,k) ∈ g.assignment.events ↔ i ∈ g.rows ∧ j ∈ g.cols ∧ k ∈ g.taps := by
  simp [assignment]
  exact ⟨by rintro ⟨_, ha, _, hb, _, hc, rfl, rfl, rfl⟩; exact ⟨ha,hb,hc⟩,
    fun ⟨hi,hj,hk⟩ => ⟨i,hi,j,hj,k,hk,rfl,rfl,rfl⟩⟩

variable [DecidableEq I] [DecidableEq J]

/-- For an active product index, rivals vary
only in the tap coordinate. -/
theorem gate {i : I} {j : J} {k : K} (h : (i,j,k) ∈ g.assignment.events)
    (x : I × K → Int) (y : J × D → Int) :
    g.assignment.gate x y (i,j,k) = true ↔ ∀ l ∈ g.taps,
      x (i,l) + y (j,g.label l) ≤ x (i,k) + y (j,g.label k) := by
  rw [Assignment.gate_iff]
  obtain ⟨hi,hj,_⟩ := g.mem.mp h
  constructor
  · exact fun p l hl => p (i,j,l) (g.mem.mpr ⟨hi,hj,hl⟩) rfl
  · rintro p ⟨a,b,l⟩ hl eq
    change (a,b) = (i,j) at eq
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
    exact p l (g.mem.mp hl).2.2

variable [DecidableEq K] [DecidableEq D]

/-- Discard both operands for a single distinct tap. Otherwise
keep the left address and retain the column exactly when the right
operand varies across taps. -/
def symbolic : I × J × K → Option ((I × K) × Option J)
  | (i,j,k) =>
    if g.taps.all (fun l => decide (l = k)) then none
    else some ((i,k), if g.taps.all (fun l => decide (g.label l = g.label k))
                       then none else some j)

omit [DecidableEq D] in
private theorem recoverLeft {i a : I} {j b : J} {k c : K}
    (h : (i,j,k) ∈ g.assignment.events) (f : (a,b,c) ∈ g.assignment.events)
    (same : ∀ x y, g.assignment.gate x y (i,j,k) = g.assignment.gate x y (a,b,c))
    (diff : ¬∀ l ∈ g.taps, l = k) : (i,k) = (a,c) := by
  apply Decidable.byContradiction
  intro ne
  let x := fun p => if p = (i,k) then (0 : Int) else 1
  have yes : g.assignment.gate x (fun _ => 0) (a,b,c) = true := by
    apply (g.gate f _ _).mpr
    intro l _
    simp [x, Ne.symm ne]
    split <;> decide
  rw [← same] at yes
  apply diff
  intro l hl
  have bound := (g.gate h _ _).mp yes l hl
  apply Decidable.byContradiction
  intro neq
  simp [x, neq] at bound

omit [DecidableEq K] in
private theorem recoverRight {i a : I} {j b : J} {k c : K}
    (h : (i,j,k) ∈ g.assignment.events) (f : (a,b,c) ∈ g.assignment.events)
    (same : ∀ x y, g.assignment.gate x y (i,j,k) = g.assignment.gate x y (a,b,c))
    (diff : ¬∀ l ∈ g.taps, g.label l = g.label k) : j = b := by
  apply Decidable.byContradiction
  intro ne
  let y := fun p => if p = (j,g.label k) then (0 : Int) else 1
  have yes : g.assignment.gate (fun _ => 0) y (a,b,c) = true := by
    apply (g.gate f _ _).mpr
    intro l _
    simp [y, Ne.symm ne]
  rw [← same] at yes
  apply diff
  intro l hl
  have bound := (g.gate h _ _).mp yes l hl
  apply Decidable.byContradiction
  intro neq
  simp [y, neq] at bound

theorem symbolic_iff {e f : I × J × K} (h : e ∈ g.assignment.events)
    (hf : f ∈ g.assignment.events) :
    g.symbolic e = g.symbolic f ↔
      ∀ x y, g.assignment.gate x y e = g.assignment.gate x y f := by
  obtain ⟨i,j,k⟩ := e
  obtain ⟨a,b,c⟩ := f
  simp only [symbolic, List.all_eq_true, decide_eq_true_eq]
  by_cases one : ∀ l ∈ g.taps, l = k
  · have eq := one c (g.mem.mp hf).2.2
    subst c
    rw [ite_eq_left one, ite_eq_left one, eq_self, true_iff]
    intro x y
    rw [Bool.eq_iff_iff, g.gate h, g.gate hf]
    constructor <;> intro _ l hl <;> rw [one l hl] <;> exact Int.le_refl _
  have many : ¬∀ l ∈ g.taps, l = c := by
    intro single
    apply one
    exact fun l hl => (single l hl).trans (single k (g.mem.mp h).2.2).symm
  simp only [one, many, ↓reduceIte, Option.some.injEq, Prod.mk.injEq]
  constructor
  · rintro ⟨⟨rfl,rfl⟩,right⟩ x y
    by_cases fixed : ∀ l ∈ g.taps, g.label l = g.label k
    · rw [Bool.eq_iff_iff, g.gate h, g.gate hf]
      constructor <;> intro comp l hl <;> have bound := comp l hl <;>
        rw [fixed l hl] at bound ⊢ <;> omega
    · simp [fixed] at right
      subst b
      rfl
  · intro same
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (g.recoverLeft h hf same one)
    refine ⟨⟨rfl,rfl⟩, ?_⟩
    split
    · rfl
    · next diff => exact congrArg some (g.recoverRight h hf same diff)

/-- The symbolic key can replace the finite signature for every layout. -/
theorem safe_iff (p : Layout (I × J × K)) :
    g.assignment.Safe p ↔
    InBounds g.assignment.events p ∧ Respects g.assignment.events p g.symbolic := by
  rw [← Assignment.supports_iff_gate, supports]
  simp only [List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · intro ok
    refine ⟨fun e he => (ok e he).1, ?_⟩
    intro e he f hf eq
    exact (g.symbolic_iff he hf).mpr ((g.assignment.signature_iff he hf).mp
      ((ok e he).2 f hf eq))
  · rintro ⟨bounds,same⟩ e he
    exact ⟨bounds e he, fun f hf eq => (g.assignment.signature_iff he hf).mpr
      ((g.symbolic_iff he hf).mp (same e he f hf eq))⟩

private def uniform {T : Type} [DecidableEq T] : List T → Bool
  | [] => true
  | t :: ts => ts.all fun u => decide (u = t)

private theorem uniform_iff {T : Type} [DecidableEq T] (xs : List T) :
    uniform xs = true ↔ ∀ x ∈ xs, ∀ y ∈ xs, x = y := by
  cases xs with
  | nil => simp [uniform]
  | cons t ts =>
    simp only [uniform, List.all_eq_true, decide_eq_true_eq]
    constructor
    · intro h x hx y hy
      have all : ∀ z ∈ t :: ts, z = t := by
        intro z hz
        rcases List.mem_cons.mp hz with eq | tail
        · exact eq
        · exact h z tail
      exact (all x hx).trans (all y hy).symm
    · intro h u hu
      exact h u (by simp [hu]) t (by simp)

/-- Linear scans of the column list and reduction axis suffice to
certify one gate cell per left address, independently of row count. -/
def shareLeft : Bool :=
  g.rows.isEmpty || uniform g.cols || uniform (g.taps.map g.label)

omit [DecidableEq K] in
theorem shareLeft_iff :
    g.shareLeft = true ↔ ∀ e ∈ g.assignment.events, ∀ f ∈ g.assignment.events,
      g.assignment.left e = g.assignment.left f →
      ∀ x y, g.assignment.gate x y e = g.assignment.gate x y f := by
  simp only [shareLeft, Bool.or_eq_true, List.isEmpty_iff, uniform_iff]
  constructor
  · rintro ok ⟨i,j,k⟩ h ⟨a,b,c⟩ hf eq
    change (i,k) = (a,c) at eq
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
    obtain ⟨hi,hj,hk⟩ := g.mem.mp h
    rcases ok with (empty | cols) | labels
    · simp [empty] at hi
    · rw [cols j hj b (g.mem.mp hf).2.1]
      exact fun _ _ => rfl
    · intro x y
      rw [Bool.eq_iff_iff, g.gate h, g.gate hf]
      constructor <;> intro comp l hl <;> have bound := comp l hl <;>
        rw [labels _ (List.mem_map_of_mem hl) _ (List.mem_map_of_mem hk)] at bound ⊢ <;>
        omega
  · intro accept
    by_cases empty : g.rows = []
    · exact .inl (.inl empty)
    by_cases cols : ∀ j ∈ g.cols, ∀ b ∈ g.cols, j = b
    · exact .inl (.inr cols)
    right
    obtain ⟨i, hi⟩ := List.exists_mem_of_ne_nil g.rows empty
    intro u hu v hv
    obtain ⟨l, hl, rfl⟩ := List.mem_map.mp hu
    obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hv
    apply Decidable.byContradiction
    intro diff
    apply cols
    intro j hj b hb
    have h := g.mem.mpr ⟨hi,hj,hk⟩
    have hf := g.mem.mpr ⟨hi,hb,hk⟩
    exact g.recoverRight h hf (accept _ h _ hf rfl) (fun all => diff (all l hl))

/-- Connect the scan to an actual allocation. The caller must separately
prove that the slot function faithfully linearizes the left projection
into the allocated array. -/
theorem leftLayout (p : Layout (I × J × K)) (bounds : InBounds g.assignment.events p)
    (slots : ∀ e ∈ g.assignment.events, ∀ f ∈ g.assignment.events,
      p.slot e = p.slot f ↔ g.assignment.left e = g.assignment.left f) :
    g.shareLeft = true ↔ g.assignment.Safe p := by
  rw [g.shareLeft_iff, g.safe_iff]
  constructor
  · intro accepted
    exact ⟨bounds, fun e he f hf eq => (g.symbolic_iff he hf).mpr
      (accepted e he f hf ((slots e he f hf).mp eq))⟩
  · rintro ⟨_,same⟩ e he f hf eq
    exact (g.symbolic_iff he hf).mp (same e he f hf ((slots e he f hf).mpr eq))

#print axioms symbolic_iff
#print axioms safe_iff
#print axioms shareLeft_iff
#print axioms leftLayout

end Grid

#guard (Grid.mk [0,1] [0,1,2] [0,1] (fun _ => 0)).shareLeft
#guard !(Grid.mk [0,1] [0,1,2] [0,1] id).shareLeft
#guard (Grid.mk [0,1] [0,0] [0,1] id).shareLeft
#guard (Grid.mk [0,1] [0,1,2] [0,2] (· % 2)).shareLeft
#guard !(Grid.mk [0,1] [0,1,2] [0,1,2] (· % 2)).shareLeft

end Adjoint.Tropical.Axes
