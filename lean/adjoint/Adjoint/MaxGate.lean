import Adjoint.Storage

/-!
# Exact sharing of max gates with ties

Each active event is one occurrence of an address in a finite maximum.
The selected address is implicit in the window, alongside the listed taps.
Inputs are arbitrary natural numbers. Every maximizer wins, including ties.
Duplicate occurrences still contribute separately to the pullback.
This model addresses direct Boolean reads, not an encoding or its write schedule.
-/

namespace Adjoint.MaxGate
open Adjoint.Storage

structure Event (n : Nat) where
  addr : Fin n
  taps : List (Fin n)

variable {n : Nat}

/-- A direct comparison against all the other scores. -/
def wins (x : Fin n → Nat) (e : Event n) : Bool :=
  e.taps.all fun j => decide (x j ≤ x e.addr)

/-- A sorted list of distinct rivals, independent of tap order or multiplicity. -/
def rivals (e : Event n) : List (Fin n) :=
  (List.finRange n).filter fun j => decide (j ≠ e.addr ∧ j ∈ e.taps)

def key (e : Event n) : Option (Fin n × List (Fin n)) :=
  if rivals e = [] then none else some (e.addr, rivals e)

theorem mem_rivals (e : Event n) (j : Fin n) :
    j ∈ rivals e ↔ j ≠ e.addr ∧ j ∈ e.taps := by
  simp [rivals, List.mem_finRange]

def eval (x : Fin n → Nat) : Option (Fin n × List (Fin n)) → Bool
  | none => true
  | some (i, js) => js.all fun j => decide (x j ≤ x i)

theorem eval_key (x : Fin n → Nat) (e : Event n) : eval x (key e) = wins x e := by
  have h : wins x e = (rivals e).all (fun j => decide (x j ≤ x e.addr)) := by
    rw [Bool.eq_iff_iff]
    simp only [wins, List.all_eq_true, decide_eq_true_eq, mem_rivals]
    constructor
    · exact fun f j hj => f j hj.2
    · intro f j hj
      by_cases eq : j = e.addr
      · simp [eq]
      · exact f j ⟨eq, hj⟩
  rw [h]
  unfold key
  split
  · next empty => simp [empty, eval]
  · rfl

/-- Raising only j detects exactly whether j is a rival. -/
theorem peak (e : Event n) (j : Fin n) :
    wins (fun k => if k = j then 1 else 0) e = false ↔ j ∈ rivals e := by
  rw [mem_rivals]
  constructor
  · intro h
    apply Classical.byContradiction
    intro bad
    have yes : wins (fun k => if k = j then 1 else 0) e = true := by
      simp only [wins, List.all_eq_true, decide_eq_true_eq]
      intro k hk
      by_cases eq : k = j
      · subst k
        have : j = e.addr := Classical.byContradiction fun ne => bad ⟨ne, hk⟩
        simp [this]
      · simp [eq]
    simp [yes] at h
  · rintro ⟨ne, mem⟩
    apply Bool.eq_false_iff.mpr
    intro yes
    simp only [wins, List.all_eq_true, decide_eq_true_eq] at yes
    simpa [Ne.symm ne] using yes j mem

/-- Only 0/1 inputs are needed to separate different keys. -/
theorem same_iff (e f : Event n) :
    (∀ x, wins x e = wins x f) ↔ key e = key f := by
  constructor
  · intro same
    have eq : rivals e = rivals f := by
      apply List.filter_congr
      intro j _
      rw [Bool.eq_iff_iff, decide_eq_true_eq, decide_eq_true_eq,
        ← mem_rivals, ← mem_rivals, ← peak, ← peak, same]
    unfold key
    rw [← eq]
    split
    · rfl
    · next nonempty =>
      have addr : e.addr = f.addr := by
        apply Classical.byContradiction
        intro ne
        rw [List.eq_nil_iff_forall_not_mem] at nonempty
        obtain ⟨j, hj⟩ := Classical.not_forall.mp nonempty
        have hj := Classical.byContradiction hj
        obtain ⟨diff, mem⟩ := (mem_rivals e j).mp hj
        let x := fun k => if k = e.addr then 0 else 1
        have yes : wins x f = true := by
          simp only [wins, List.all_eq_true, decide_eq_true_eq]
          intro k _
          simp [x, Ne.symm ne]
          split <;> decide
        rw [← same] at yes
        simp only [wins, List.all_eq_true, decide_eq_true_eq] at yes
        simpa [x, diff] using yes j mem
      rw [addr]
  · intro h x
    rw [← eval_key, ← eval_key, h]

/-- The event identity is arbitrary. Different occurrences can choose
different slots, even when they have the same descriptor. -/
theorem universal_iff {I : Type} (events : List I) (desc : I → Event n) (p : Layout I) :
    (∀ x, Stores events p (wins x ∘ desc)) ↔ Universal events (key ∘ desc) p := by
  constructor
  · intro allInputs V inst g
    refine store_iff.mpr ⟨(store_iff.mp (allInputs (fun _ => 0))).1, ?_⟩
    intro e he f hf collide
    exact congrArg g ((same_iff (desc e) (desc f)).mp fun x =>
      (store_iff.mp (allInputs x)).2 e he f hf collide)
  · intro univ x
    have h : wins x ∘ desc = eval x ∘ (key ∘ desc) := funext fun e => (eval_key x (desc e)).symm
    rw [h]
    exact univ Bool (eval x)

/-- Specialize the finite layout checker to the actual family of max gates. -/
theorem supports_iff_wins {I : Type} (events : List I) (desc : I → Event n) (p : Layout I) :
    supports events (key ∘ desc) p = true ↔ ∀ x, Stores events p (wins x ∘ desc) :=
  supports_iff.trans (universal_iff _ _ _).symm

/-- The packed store attains the minimum over all fixed direct layouts. -/
theorem optimal {I : Type} (events : List I) (desc : I → Event n) :
    (∀ x, Stores events (packed events (key ∘ desc)) (wins x ∘ desc)) ∧
    ∀ p, (∀ x, Stores events p (wins x ∘ desc)) → (packed events (key ∘ desc)).cells ≤ p.cells :=
  ⟨(universal_iff _ _ _).mpr (packed_safe _ _), fun _ h => packed_minimal ((universal_iff _ _ _).mp h)⟩

/-- All occurrences stay in the event list, even when their masks coincide. -/
def window (xs : List (Fin n)) : List (Event n) := xs.map fun i => ⟨i, xs⟩

def cells (windows : List (List (Fin n))) : Nat :=
  (packed (windows.flatMap window) key).cells

-- Overlapping windows with distinct competitors.
#guard cells (n := 3) [[0,1], [1,2]] == 4
-- Permuted windows and repeated taps. Five events, two cells.
#guard cells (n := 3) [[0,1], [1,0,1]] == 2
-- All comparisons are tautologies. A constant could be rematerialized
-- at zero cost in cells only if we relaxed the direct-read requirement.
#guard cells (n := 3) [[0], [1,1], [2]] == 1
#guard cells (n := 3) [] == 0
#guard ((window (n := 3) [1,0,1]).map (wins (fun _ => 7))) == [true,true,true]

#print axioms same_iff
#print axioms supports_iff_wins
#print axioms optimal
end Adjoint.MaxGate
