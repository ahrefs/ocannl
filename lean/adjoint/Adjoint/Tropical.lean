import Std

/-!
# Exact dependencies of a binary tropical gate

An event compares its selected sum to the sums at all active taps of
the same output. Two occurrences may have different output addresses,
different rival sets, or even different selected addresses and still
compute the same gate on every input.
-/

namespace Adjoint.Tropical

structure Event (A B : Type) where
  a : A
  b : B
  taps : List (A × B)

variable {A B : Type}

/-- Both input arrays contain arbitrary independent integers, including
negative values. Every tied maximum passes the gate. -/
def wins (e : Event A B) (x : A → Int) (y : B → Int) : Bool :=
  e.taps.all fun t => decide (x t.1 + y t.2 ≤ x e.a + y e.b)

theorem wins_iff {e : Event A B} {x : A → Int} {y : B → Int} :
    wins e x y = true ↔ ∀ i j, (i,j) ∈ e.taps → x i + y j ≤ x e.a + y e.b := by
  simp [wins, List.all_eq_true]

variable [DecidableEq A] [DecidableEq B]

/-- Does winning at e imply the comparison of (i,j) with (a,b)?
Cancel a common offset in either operand. Each remaining selected address
must agree with e. A mixed comparison can also follow from two unary ones. -/
def covers (e : Event A B) (a : A) (b : B) (i : A) (j : B) : Bool :=
  if i = a then
    if j = b then true
    else decide (b = e.b ∧ (e.a,j) ∈ e.taps)
  else if j = b then decide (a = e.a ∧ (i,e.b) ∈ e.taps)
  else decide (a = e.a ∧ b = e.b ∧
    ((i,j) ∈ e.taps ∨ (i,e.b) ∈ e.taps ∧ (e.a,j) ∈ e.taps))

def Binary {X : Type} (x : X → Int) : Prop := ∀ i, x i = 0 ∨ x i = 1

/-- Given matching selected addresses, these are all ways a mixed
comparison can follow. Use binary inputs to isolate a missing tap. -/
private theorem mixed {e : Event A B} {i : A} {j : B} (di : i ≠ e.a) (dj : j ≠ e.b)
    (h : ∀ x y, Binary x → Binary y → wins e x y = true → x i + y j ≤ x e.a + y e.b) :
    (i,j) ∈ e.taps ∨ (i,e.b) ∈ e.taps ∧ (e.a,j) ∈ e.taps := by
  by_cases direct : (i,j) ∈ e.taps
  · exact Or.inl direct
  right
  constructor
  · apply Decidable.byContradiction; intro missing
    let x := fun k => if k = i then (1 : Int) else 0
    let y := fun l => if l = j ∨ l = e.b then (1 : Int) else 0
    have pass : wins e x y = true := by
      apply wins_iff.mpr
      intro k l mem
      simp only [x, y, Ne.symm di, ↓reduceIte, or_true]
      by_cases ki : k = i
      · subst k
        have lj : l ≠ j := by rintro rfl; contradiction
        have lb : l ≠ e.b := by rintro rfl; contradiction
        simp [lj, lb]
      · simp only [ki, ↓reduceIte]
        split <;> decide
    simpa [x, y, Ne.symm di] using h x y (by intro k; unfold x; split <;> simp)
      (by intro l; unfold y; split <;> simp) pass
  · apply Decidable.byContradiction; intro missing
    let x := fun k => if k = i ∨ k = e.a then (1 : Int) else 0
    let y := fun l => if l = j then (1 : Int) else 0
    have pass : wins e x y = true := by
      apply wins_iff.mpr
      intro k l mem
      simp only [x, y, Ne.symm dj, ↓reduceIte, or_true]
      by_cases lj : l = j
      · subst l
        have ki : k ≠ i := by rintro rfl; contradiction
        have ka : k ≠ e.a := by rintro rfl; contradiction
        simp [ki, ka]
      · simp only [lj, ↓reduceIte]
        split <;> decide
    simpa [x, y, Ne.symm dj] using h x y (by intro k; unfold x; split <;> simp)
      (by intro l; unfold y; split <;> simp) pass

private theorem sound {e : Event A B} {a : A} {b : B} {i : A} {j : B}
    (ok : covers e a b i j = true) (x : A → Int) (y : B → Int)
    (win : wins e x y = true) : x i + y j ≤ x a + y b := by
  have le := wins_iff.mp win
  unfold covers at ok
  split at ok
  · next same =>
    split at ok
    · next eq => simp [same, eq]
    · obtain ⟨rfl, mem⟩ := of_decide_eq_true ok
      have := le _ _ mem
      rw [same]
      omega
  · split at ok
    · next same =>
      obtain ⟨rfl, mem⟩ := of_decide_eq_true ok
      have := le _ _ mem
      rw [same]
      omega
    · obtain ⟨rfl, rfl, mem | ⟨left, right⟩⟩ := of_decide_eq_true ok
      · exact le _ _ mem
      · have := le _ _ left
        have := le _ _ right
        omega

private theorem complete {e : Event A B} {a : A} {b : B} {i : A} {j : B}
    (h : ∀ x y, Binary x → Binary y → wins e x y = true → x i + y j ≤ x a + y b) :
    covers e a b i j = true := by
  have left : i ≠ a → a = e.a := by
    intro diff
    apply Decidable.byContradiction; intro other
    let x := fun k => if k = a then (0 : Int) else 1
    have pass : wins e x (fun _ => 0) = true := by
      apply wins_iff.mpr
      intro k l _
      simp [x, Ne.symm other]
      split <;> decide
    simpa [x, diff] using h _ _ (by intro k; unfold x; split <;> simp)
      (by intro k; simp) pass
  have right : j ≠ b → b = e.b := by
    intro diff
    apply Decidable.byContradiction; intro other
    let y := fun l => if l = b then (0 : Int) else 1
    have pass : wins e (fun _ => 0) y = true := by
      apply wins_iff.mpr
      intro k l _
      simp [y, Ne.symm other]
      split <;> decide
    simpa [y, diff] using h _ _ (by intro k; simp)
      (by intro k; unfold y; split <;> simp) pass
  unfold covers
  split
  · next same =>
    subst i
    split
    · rfl
    · next diff =>
      have eq := right diff
      subst b
      apply decide_eq_true
      refine ⟨rfl, ?_⟩
      apply Decidable.byContradiction; intro missing
      let x := fun k => if k = e.a then (1 : Int) else 0
      let y := fun l => if l = j then (1 : Int) else 0
      have pass : wins e x y = true := by
        apply wins_iff.mpr
        intro k l mem
        simp only [x, y, Ne.symm diff, ↓reduceIte]
        split <;> split <;> first | decide | subst_vars; contradiction
      have fail := h _ _ (by intro k; unfold x; split <;> simp)
          (by intro k; unfold y; split <;> simp) pass
      simp [x, y, Ne.symm diff] at fail
      omega
  · next diff =>
    have eq := left diff
    subst a
    split
    · next same =>
      subst j
      apply decide_eq_true
      refine ⟨rfl, ?_⟩
      apply Decidable.byContradiction; intro missing
      let x := fun k => if k = i then (1 : Int) else 0
      let y := fun l => if l = e.b then (1 : Int) else 0
      have pass : wins e x y = true := by
        apply wins_iff.mpr
        intro k l mem
        simp only [x, y, Ne.symm diff, ↓reduceIte]
        split <;> split <;> first | decide | subst_vars; contradiction
      have fail := h _ _ (by intro k; unfold x; split <;> simp)
          (by intro k; unfold y; split <;> simp) pass
      simp [x, y, Ne.symm diff] at fail
      omega
    · next other =>
      have eq := right other
      subst b
      exact decide_eq_true ⟨rfl, rfl, mixed diff other h⟩

theorem covers_iff (e : Event A B) (a : A) (b : B) (i : A) (j : B) :
    covers e a b i j = true ↔
    ∀ x y, wins e x y = true → x i + y j ≤ x a + y b :=
  ⟨fun ok => sound ok, fun h => complete fun x y _ _ => h x y⟩

/-- Test every comparison of f in the context of a win by e. -/
def implies (e f : Event A B) : Bool :=
  f.taps.all fun t => covers e f.a f.b t.1 t.2

theorem implies_iff (e f : Event A B) :
    implies e f = true ↔ ∀ x y, wins e x y = true → wins f x y = true := by
  simp only [implies, List.all_eq_true, covers_iff]
  constructor
  · intro h x y win
    exact wins_iff.mpr fun i j mem => h (i,j) mem x y win
  · intro h t mem x y win
    exact wins_iff.mp (h x y win) _ _ mem

/-- Exhaustive binary inputs suffice even if deployment allows arbitrary integers. -/
theorem binary_iff (e f : Event A B) :
    (∀ x y, Binary x → Binary y → wins e x y = true → wins f x y = true) ↔
    ∀ x y, wins e x y = true → wins f x y = true := by
  constructor
  · intro h
    rw [← implies_iff, implies, List.all_eq_true]
    intro t mem
    exact complete fun x y bx by' win => wins_iff.mp (h _ _ bx by' win) _ _ mem
  · exact fun h x y _ _ => h x y

theorem same_iff (e f : Event A B) :
    (∀ x y, wins e x y = wins f x y) ↔ implies e f = true ∧ implies f e = true := by
  rw [implies_iff, implies_iff]
  constructor
  · intro same
    exact ⟨fun x y win => same x y ▸ win, fun x y win => (same x y).symm ▸ win⟩
  · rintro ⟨ef, fe⟩ x y
    exact Bool.eq_iff_iff.mpr ⟨ef x y, fe x y⟩

/-- A finite signature for use by the existing layout selector. Compute
the row of the implication matrix for each event. Equality of rows
recovers both implications by looking at the two diagonal entries. -/
def key (domain : List (Event A B)) (e : Event A B) : List Bool :=
  domain.map (implies e)

theorem key_iff {domain : List (Event A B)} {e f : Event A B}
    (he : e ∈ domain) (hf : f ∈ domain) :
    key domain e = key domain f ↔ ∀ x y, wins e x y = wins f x y := by
  rw [key, key, List.map_inj_left]
  constructor
  · intro eq
    rw [same_iff, eq f hf, ← eq e he, implies_iff, implies_iff]
    exact ⟨fun _ _ => id, fun _ _ => id⟩
  · intro same g _
    rw [Bool.eq_iff_iff, implies_iff, implies_iff]
    simp only [same]

section Examples
-- The two unilateral comparisons already entail the diagonal.
private def box : Event Nat Nat := ⟨0, 0, [(0,0), (1,0), (0,1)]⟩
private def full : Event Nat Nat := ⟨0, 0, [(0,0), (1,0), (0,1), (1,1)]⟩
#guard implies box full && implies full box

-- Removing one side leaves a genuine mixed constraint. The two
-- tap sets have the same projections on both operand spaces.
private def triangle : Event Nat Nat := ⟨0, 0, [(0,0), (1,0), (1,1)]⟩
#guard implies full triangle && !implies triangle full
#guard wins triangle (fun i => if i = 0 then 1 else 0) (fun j => if j = 0 then 0 else 1)
#guard !wins full (fun i => if i = 0 then 1 else 0) (fun j => if j = 0 then 0 else 1)

-- RHS2 varies between outputs but is a common offset within each.
private def shift (j : Nat) : Event Nat Nat := ⟨0, j, [(0,j), (1,j)]⟩
#guard implies (shift 3) (shift 7) && implies (shift 7) (shift 3)
end Examples

#print axioms covers_iff
#print axioms binary_iff
#print axioms same_iff
#print axioms key_iff

end Adjoint.Tropical
