import Adjoint.Incidence

/-! # Direct mask storage from the rounded incidence criterion -/

namespace Adjoint.Tropical.Rounded.Incidence
open Storage Routing

variable {I A B C X Y : Type} (a : Assignment I A B C) [DecidableEq C]

def Safe (s : OrderTest X Y) (p : Layout I) : Prop :=
  ∀ x y, Stores a.events p (gate a s x y)

theorem reload_eq {s : OrderTest X Y} {p : Layout I} (safe : Safe a s p) (x : A → X) (y : B → Y)
    (i : I) (hi : i ∈ a.events) :
    a.reload p (gate a s x y) i = gate a s x y i := by
  obtain ⟨bounds, same⟩ := store_iff.mp (safe x y)
  unfold Assignment.reload
  rw [dite_eq_left (bounds i hi)]
  exact materialize_read same i hi _

/-- Any update, including rounded accumulation, in the original order. -/
theorem replay {s : OrderTest X Y} {p : Layout I} (safe : Safe a s p) (x : A → X) (y : B → Y)
    {State : Type} (step : State → I → Bool → State) (init : State) :
    a.events.foldl (fun v i => step v i (a.reload p (gate a s x y) i)) init =
    a.events.foldl (fun v i => step v i (gate a s x y i)) init := by
  let stream (g : I → Bool) := a.events.map fun i => (i, g i)
  have eq : stream (a.reload p (gate a s x y)) = stream (gate a s x y) :=
    List.map_congr_left fun i hi => congrArg (Prod.mk i) (reload_eq a safe x y i hi)
  have same := congrArg (fun l => List.foldl (fun v t => step v t.1 t.2) init l) eq
  simpa only [stream, List.foldl_map] using same

variable [DecidableEq A] [DecidableEq B]

theorem pullbacks {s : OrderTest X Y} {p : Layout I} (safe : Safe a s p)
    (x : A → X) (y : B → Y) (z : C → Int) :
    a.gradients (a.reload p (gate a s x y)) z = a.gradients (gate a s x y) z := by
  unfold Assignment.gradients
  apply Prod.ext <;> apply scatter_congr <;> intro i hi <;> rw [reload_eq a safe x y i hi]

/-- A practical exhaustive oracle with only two runs per distinct pair.
If there are no pairs then there cannot even be an out-of-bounds event. -/
theorem probes_iff {s : OrderTest X Y} (w : Contrast s) (p : Layout I) :
    (∀ q ∈ keys (pair a) a.events, ∀ high, Stores a.events p (test a w high q)) ↔ Safe a s p := by
  constructor
  · intro tests x y
    have pass {i j : I} (hi : i ∈ a.events) (hj : j ∈ a.events) (eq : p.slot i = p.slot j) :
        gate a s x y i = true → gate a s x y j = true := by
      apply entails_sound
      apply (tests_iff a w i hj).mp
      intro q hq high
      rw [(store_iff.mp (tests q hq high)).2 i hi j hj eq]
      exact id
    refine store_iff.mpr ⟨?_, fun i hi j hj eq => Bool.eq_iff_iff.mpr
      ⟨pass hi hj eq, pass hj hi eq.symm⟩⟩
    intro i hi
    exact (store_iff.mp (tests (pair a i) (mem_keys.mpr ⟨i,hi,rfl⟩) true)).1 i hi
  · exact fun safe _ _ _ => safe _ _

/-- The analysis is sound even for a comparison without contrast probes. -/
theorem safe_of_universal {p : Layout I} (u : Universal a.events (key a) p) (s : OrderTest X Y) :
    Safe a s p := by
  intro x y
  obtain ⟨bounds, same⟩ := store_iff.mp (u _ id)
  exact store_iff.mpr ⟨bounds, fun i hi j hj eq => key_sound a (same i hi j hj eq) s x y⟩

theorem universal_iff {s : OrderTest X Y} (w : Contrast s) (p : Layout I) :
    Universal a.events (key a) p ↔ Safe a s p := by
  refine ⟨fun u => safe_of_universal a u s, ?_⟩
  intro safe V inst v
  obtain ⟨bounds,_⟩ := store_iff.mp (safe (fun _ => w.left true false) (fun _ => w.right true false))
  refine store_iff.mpr ⟨bounds, ?_⟩
  intro i hi j hj eq
  exact congrArg v ((key_iff a w hi hj).mpr fun x y => (store_iff.mp (safe x y)).2 i hi j hj eq)

theorem supports_iff_safe {s : OrderTest X Y} (w : Contrast s) (p : Layout I) :
    supports a.events (key a) p = true ↔ Safe a s p :=
  supports_iff.trans (universal_iff a w p)

theorem packed_optimal {s : OrderTest X Y} (w : Contrast s) :
    Safe a s (packed a.events (key a)) ∧
    ∀ p, Safe a s p → (packed a.events (key a)).cells ≤ p.cells :=
  ⟨safe_of_universal a (packed_safe _ _) s,
    fun _ safe => packed_minimal ((universal_iff a w _).mpr safe)⟩

theorem selection {s : OrderTest X Y} (w : Contrast s) (ps : List (Layout I)) :
    match choose a.events (key a) ps with
    | none => ∀ p ∈ ps, ¬ Safe a s p
    | some p => p ∈ ps ∧ Safe a s p ∧ ∀ q ∈ ps, Safe a s q → p.cells ≤ q.cells := by
  have spec := choose_spec a.events (key a) ps
  cases eq : choose a.events (key a) ps <;> rw [eq] at spec <;>
    simpa only [Best, universal_iff a w] using spec

#print axioms replay
#print axioms pullbacks
#print axioms probes_iff
#print axioms supports_iff_safe
#print axioms packed_optimal
#print axioms selection
end Adjoint.Tropical.Rounded.Incidence
