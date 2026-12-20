import Adjoint.Incidence

/-!
# A linear lower bound for simultaneous gate probes

A common suite of inputs is to decide semantic equality of *every*
pair of active gates by comparing their output bits on the suite.
This is a lower bound on suite length, independent of how the inputs
are chosen. It says nothing about symbolic tests on addresses.
-/

namespace Adjoint.Tropical.Rounded.Incidence.ProbeBound
open Storage

variable {X Y : Type}

/-- Output 0 sees the selection 0 and n rivals. Output i+1 omits
only rival i+1. All pairs read the same right address. -/
def omissions (n : Nat) : Assignment (Nat × Nat) Nat Unit Nat :=
  ⟨(List.range (n+1)).flatMap fun o =>
    (((List.range (n+1)).filter fun p => p == 0 || p != o).map fun p => (o,p)),
    Prod.snd, fun _ => (), Prod.fst⟩

private theorem active (n o p : Nat) :
    (o,p) ∈ (omissions n).events ↔ o ≤ n ∧ p ≤ n ∧ (p = 0 ∨ p ≠ o) := by
  simp [omissions, Nat.lt_succ_iff]

/-- Count distinct input address pairs, irrespective of repeated uses. -/
theorem pair_count (n : Nat) :
    (keys (pair (omissions n)) (omissions n).events).length = n+1 := by
  let ps := (List.range (n+1)).map fun p => (p, ())
  have nd : ps.Nodup := by
    apply List.pairwise_map.mpr
    exact List.nodup_range.imp fun h eq => h (Prod.mk.inj eq).1
  have same (q : Nat × Unit) :
      q ∈ keys (pair (omissions n)) (omissions n).events ↔ q ∈ ps := by
    obtain ⟨p,⟨⟩⟩ := q
    simp only [ps, List.mem_map, Prod.mk.injEq, and_true, exists_eq_right,
      List.mem_range, Nat.lt_succ_iff, mem_keys]
    constructor
    · rintro ⟨⟨o,k⟩,h,e⟩
      have : k = p := congrArg Prod.fst e
      subst p
      exact ((active n o k).mp h).2.1
    · intro hp
      exact ⟨(0,p), (active ..).mpr ⟨Nat.zero_le _, hp, by omega⟩, rfl⟩
  rw [← show ps.length = n+1 by simp [ps]]
  exact Nat.le_antisymm ((keys_nodup _ _).length_le_of_subset fun _ => (same _).mp)
    (nd.length_le_of_subset fun _ => (same _).mpr)

private theorem selected (n o : Nat) (ho : o ≤ n) (s : OrderTest X Y) (x : Nat → X) (y : Unit → Y) :
    gate (omissions n) s x y (o,0) = true ↔
    ∀ i < n, i+1 ≠ o → s.le (x (i+1)) (y ()) (x 0) (y ()) = true := by
  rw [gate_iff]
  constructor
  · intro h i hi ne
    exact h (o,i+1) ((active ..).mpr ⟨by omega, by omega, .inr ne⟩) rfl
  · rintro h ⟨c,p⟩ hp he
    change c = o at he
    subst c
    obtain ⟨_,len,allowed⟩ := (active ..).mp hp
    cases p with
    | zero => exact s.refl _ _
    | succ i => exact h i (by omega) (by omega)

private theorem distinct {s : OrderTest X Y} (w : Contrast s) {n i : Nat} (hi : i < n) :
    ∃ (x : Nat → X) (y : Unit → Y),
      gate (omissions n) s x y (0,0) ≠ gate (omissions n) s x y (i+1,0) := by
  refine ⟨fun u => w.left true (decide (u = i+1)), fun _ => w.right true true, ?_⟩
  intro eq
  have h := Bool.eq_iff_iff.mp eq
  rw [selected n 0 (by omega), selected n (i+1) (by omega)] at h
  have no := h.mpr (by
    intro j hj ne
    simp [w.agrees, level]; omega) i hi (by omega)
  simp [w.agrees, level] at no

/-- At most one omission can turn a loss at output 0 into a win.
No assumptions about the score order are needed for this part. -/
private theorem unique {s : OrderTest X Y} {n i j : Nat} (hi : i < n) (hj : j < n)
    {x : Nat → X} {y : Unit → Y}
    (a : gate (omissions n) s x y (0,0) ≠ gate (omissions n) s x y (i+1,0))
    (b : gate (omissions n) s x y (0,0) ≠ gate (omissions n) s x y (j+1,0)) :
    i = j := by
  rw [ne_eq, Bool.eq_iff_iff, selected n 0 (by omega), selected n (i+1) (by omega)] at a
  rw [ne_eq, Bool.eq_iff_iff, selected n 0 (by omega), selected n (j+1) (by omega)] at b
  apply Classical.byContradiction
  intro ne
  apply a
  constructor
  · intro h k hk _
    exact h k hk (by omega)
  · intro h k hk _
    by_cases eq : k = i
    · apply Classical.byContradiction
      intro lost
      apply b
      constructor
      · intro f l hl _
        exact f l hl (by omega)
      · intro g
        exact False.elim (lost (g k hk (by omega)))
    · exact h k hk (by omega)

/-- Complete for equality by observations alone, with a common input
suite for all events. The reverse implication is automatic. -/
def Complete {I A B C : Type} [DecidableEq C] (a : Assignment I A B C)
    (s : OrderTest X Y) (suite : List ((A → X) × (B → Y))) : Prop :=
  ∀ i ∈ a.events, ∀ j ∈ a.events,
    (∀ t ∈ suite, gate a s t.1 t.2 i = gate a s t.1 t.2 j) →
    ∀ x y, gate a s x y i = gate a s x y j

/-- With m = n+1 distinct pairs, even deciding just equality can
require m−1 input assignments. Each omission needs a different probe. -/
theorem lower {s : OrderTest X Y} (w : Contrast s) (n : Nat)
    (suite : List ((Nat → X) × (Unit → Y))) (h : Complete (omissions n) s suite) :
    n ≤ suite.length := by
  have witness (i : Fin n) : ∃ t ∈ suite,
      gate (omissions n) s t.1 t.2 (0,0) ≠ gate (omissions n) s t.1 t.2 (i.val+1,0) := by
    apply Classical.byContradiction
    intro no
    obtain ⟨x,y,ne⟩ := distinct w i.isLt
    apply ne
    apply h (0,0) (by simp [active]) (i.val+1,0) (by simp [active]; omega)
    exact fun t ht => Classical.byContradiction fun bad => no ⟨t,ht,bad⟩
  let f (i : Fin n) := Classical.choose (witness i)
  have nd : ((List.finRange n).map f).Nodup := by
    apply List.pairwise_map.mpr
    apply (List.nodup_finRange n).imp
    intro i j ne eq
    have a := (Classical.choose_spec (witness i)).2
    have b := (Classical.choose_spec (witness j)).2
    unfold f at eq
    rw [eq] at a
    exact ne (Fin.ext (unique i.isLt j.isLt a b))
  have sub : (List.finRange n).map f ⊆ suite := by
    intro t ht
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp ht
    exact (Classical.choose_spec (witness i)).1
  simpa using nd.length_le_of_subset sub

/-- The two tests per pair for implication also form a common suite
for equality. The bound counts input assignments. Work per run may vary. -/
theorem upper {I A B C : Type} [DecidableEq A] [DecidableEq B] [DecidableEq C]
    (a : Assignment I A B C) {s : OrderTest X Y} (w : Contrast s) :
    ∃ suite, Complete a s suite ∧ suite.length = 2 * (keys (pair a) a.events).length := by
  let sample (p : A × B) (high : Bool) :=
    (fun u => w.left high (decide (u = p.1)), fun v => w.right high (decide (v = p.2)))
  let suite := (keys (pair a) a.events).flatMap fun p => [sample p true, sample p false]
  refine ⟨suite, ?_, ?_⟩
  · intro i hi j hj same
    have eq (p : A × B) (hp : p ∈ keys (pair a) a.events) (high : Bool) :
        test a w high p i = test a w high p j := by
      apply same (sample p high)
      exact List.mem_flatMap.mpr ⟨p,hp,by cases high <;> simp⟩
    apply (key_iff a w hi hj).mp
    rw [key_entails, ← tests_iff a w i hj, ← tests_iff a w j hi]
    exact ⟨fun p hp b h => (eq p hp b).symm.trans h, fun p hp b h => (eq p hp b).trans h⟩
  · unfold suite
    induction keys (pair a) a.events with
    | nil => simp
    | cons p ps ih => simp only [List.flatMap_cons, List.length_append, List.length_cons,
        List.length_nil, ih]; omega

#print axioms pair_count
#print axioms lower
#print axioms upper

end Adjoint.Tropical.Rounded.Incidence.ProbeBound
