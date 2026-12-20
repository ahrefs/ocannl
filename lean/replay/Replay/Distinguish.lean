import Replay.Instantiate

/-! A finite family of separating observers for equality summaries. -/

namespace Replay.Observe

abbrev Eqn := Atom × Atom

def pins (e : Eqn) (i j : Nat) : System := [(e.1, .dim i), (e.2, .dim j)]

/-- A residual equation can mention only ports or constants. -/
theorem visible {cs : System} {e : Eqn} (h : e ∈ trace cs) :
    pivot temporary e.1 = none ∧ pivot temporary e.2 = none := by
  unfold trace at h
  fun_induction project temporary cs with
  | case1 => contradiction
  | case2 _ _ _ _ _ ih | case3 _ _ _ _ _ _ ih => exact ih h
  | case4 a b cs hb ha ih =>
    rcases List.mem_cons.mp h with rfl | tail
    · exact ⟨ha,hb⟩
    · exact ih tail

def literal : Atom → List Nat
  | .var _ => []
  | .dim k => [k]

def constants (cs : System) : List Nat :=
  0 :: cs.flatMap (fun e => literal e.1 ++ literal e.2)

def spare (cs : System) := (constants cs).max (by simp [constants]) + 1

def samples (cs : System) := spare cs :: (spare cs + 1) :: constants cs

/-- Preserve the constants. Map one chosen size to the first spare and
    all other unmentioned sizes to the second. -/
def shrink (cs : System) (chosen n : Nat) : Nat :=
  if n ∈ constants cs then n
  else if n = chosen then spare cs else spare cs + 1

theorem sampled (cs : System) (chosen n : Nat) :
    shrink cs chosen n ∈ samples cs := by
  unfold shrink
  split
  · simp_all [samples]
  · split <;> simp [samples]

theorem distinct {x y : Nat} (cs : System) (ne : x ≠ y) :
    shrink cs x x ≠ shrink cs x y := by
  have small (n : Nat) (h : n ∈ constants cs) : n < spare cs :=
    Nat.lt_succ_of_le (List.le_max_of_mem h)
  by_cases a : x ∈ constants cs <;> by_cases b : y ∈ constants cs
  · simpa [shrink, a, b] using ne
  · have := small x a
    simp [shrink, a, b, Ne.symm ne]
    omega
  · have := small y b
    simp [shrink, a, b]
    omega
  · simp [shrink, a, b, Ne.symm ne]

theorem rename (cs : System) (chosen : Nat) (ρ : Env) (e : Eqn) (mem : e ∈ cs) :
    value (shrink cs chosen ∘ ρ) e.1 = shrink cs chosen (value ρ e.1) ∧
    value (shrink cs chosen ∘ ρ) e.2 = shrink cs chosen (value ρ e.2) := by
  have ev (a : Atom) (h : ∀ n ∈ literal a, n ∈ constants cs) :
      value (shrink cs chosen ∘ ρ) a = shrink cs chosen (value ρ a) := by
    cases a with
    | var => rfl
    | dim n => simp [value, shrink, h n (by simp [literal])]
  constructor
  · apply ev
    intro n hn
    exact List.mem_cons_of_mem _ (List.mem_flatMap.mpr ⟨e,mem,List.mem_append_left _ hn⟩)
  · apply ev
    intro n hn
    exact List.mem_cons_of_mem _ (List.mem_flatMap.mpr ⟨e,mem,List.mem_append_right _ hn⟩)

/-- Test the two sides of a proposed equation at incompatible sizes. -/
def refuted (cs : System) (e : Eqn) : Bool :=
  let sizes := samples (e :: cs)
  sizes.any fun i => sizes.any fun j =>
    decide (i ≠ j) && consistent (cs ++ pins e i j)

theorem refuted_iff (cs : System) (e : Eqn) :
    refuted cs e = true ↔ ∃ ρ, Solves ρ cs ∧ value ρ e.1 ≠ value ρ e.2 := by
  simp only [refuted, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq,
    consistent_iff, solves_append, pins, solves_cons, value]
  constructor
  · rintro ⟨i,_,j,_,ne,ρ,sat,x,y,_⟩
    exact ⟨ρ,sat,by rwa [x,y]⟩
  · rintro ⟨ρ,sat,ne⟩
    let f := shrink (e :: cs) (value ρ e.1)
    refine ⟨_,sampled _ (value ρ e.1) (value ρ e.1),_,
      sampled _ (value ρ e.1) (value ρ e.2),distinct _ ne,f ∘ ρ,?_,?_,?_,by simp [Solves]⟩
    · intro p hp
      obtain ⟨a,b⟩ := rename (e :: cs) (value ρ e.1) ρ p (by simp [hp])
      rw [a,b,sat p hp]
    · exact (rename _ _ _ e (List.mem_cons_self ..)).1
    · exact (rename _ _ _ e (List.mem_cons_self ..)).2

def implies (a b : System) : Bool := b.all fun e => !(refuted a e)

theorem implies_iff (a b : System) :
    implies a b = true ↔ ∀ ρ, Solves ρ a → Solves ρ b := by
  simp only [implies, List.all_eq_true, Bool.not_eq_true', ← Bool.not_eq_true, refuted_iff]
  constructor
  · intro h ρ sat e mem
    apply Classical.byContradiction
    intro ne
    exact h e mem ⟨ρ,sat,ne⟩
  · rintro h e mem ⟨ρ,sat,ne⟩
    exact ne (h ρ sat e mem)

def same (a b : System) : Bool :=
  implies (trace a) (trace b) && implies (trace b) (trace a)

theorem same_iff (a b : System) :
    same a b = true ↔ Equivalent (trace a) (trace b) := by
  simp only [same, Bool.and_eq_true, implies_iff]
  exact ⟨fun ⟨f,g⟩ ρ => ⟨f ρ, g ρ⟩, fun h => ⟨fun ρ => (h ρ).mp, fun ρ => (h ρ).mpr⟩⟩

/-- On failure even the two *visible* sides of a single equation suffice
    for a separating caller. Both sizes come from the finite palette. -/
theorem distinguish {a b : System} (h : same a b = false) :
    ∃ (e : Eqn) (i j : Nat), pivot temporary e.1 = none ∧ pivot temporary e.2 = none ∧
      (∃ cs ∈ [trace a, trace b], i ∈ samples (e :: cs) ∧ j ∈ samples (e :: cs)) ∧
      consistent (trace a ++ pins e i j) ≠ consistent (trace b ++ pins e i j) := by
  have direction (s t : System) (no : implies (trace s) (trace t) = false) :
      ∃ (e : Eqn) (i j : Nat), pivot temporary e.1 = none ∧ pivot temporary e.2 = none ∧
        i ∈ samples (e :: trace s) ∧ j ∈ samples (e :: trace s) ∧
        consistent (trace s ++ pins e i j) ≠ consistent (trace t ++ pins e i j) := by
    simp only [implies, List.all_eq_false, Bool.not_eq_true', Bool.not_eq_false, refuted,
      List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq] at no
    obtain ⟨e,mem,i,hi,j,hj,ne,ok⟩ := no
    obtain ⟨left,right⟩ := visible mem
    refine ⟨e,i,j,left,right,hi,hj,?_⟩
    intro eq
    rw [eq, consistent_iff] at ok
    obtain ⟨τ, hτ⟩ := ok
    obtain ⟨ht, eqs⟩ := (solves_append ..).mp hτ
    simp only [pins, solves_cons, value] at eqs
    exact ne (eqs.1.symm.trans ((ht e mem).trans eqs.2.1))
  rcases Bool.and_eq_false_iff.mp h with bad | bad
  · obtain ⟨e,i,j,l,r,hi,hj,ne⟩ := direction a b bad
    exact ⟨e,i,j,l,r,⟨trace a, by simp,hi,hj⟩,ne⟩
  · obtain ⟨e,i,j,l,r,hi,hj,ne⟩ := direction b a bad
    exact ⟨e,i,j,l,r,⟨trace b, by simp,hi,hj⟩,ne.symm⟩

/-- Replacing one summary by another is undetectable with arbitrary further
    constraints exactly when these finite, two-pin observations agree. -/
theorem contexts (a b : System) :
    same a b = true ↔ ∀ extra : System,
      consistent (trace a ++ extra) = consistent (trace b ++ extra) := by
  constructor
  · intro h extra
    exact ((same_iff a b |>.mp h).append (fun _ => Iff.rfl : Equivalent extra extra)).consistency
  · intro agree
    cases h : same a b with
    | true => rfl
    | false =>
      obtain ⟨e,i,j,_,_,_,ne⟩ := distinguish h
      exact False.elim (ne (agree (pins e i j)))

/-- One pin cannot reveal a lost equality between two open ports. -/
def shared : System := [(.var (.param 0), .var (.result 0))]

theorem one_pin (x : Var) (n : Nat) :
    consistent (shared ++ [(.var x, .dim n)]) = true ∧
    consistent ([] ++ [(.var x, .dim n)]) = true := by
  constructor <;> rw [consistent_iff] <;>
    exact ⟨fun _ => n, by simp [shared, Solves, value]⟩

example : same shared [] = false := by decide +kernel
example : same shared [(.var (.param 0), .var (.tmp 4)),
    (.var (.tmp 4), .var (.result 0))] = true := by decide +kernel

#print axioms visible
#print axioms refuted_iff
#print axioms same_iff
#print axioms distinguish
#print axioms contexts
#print axioms one_pin

end Replay.Observe
