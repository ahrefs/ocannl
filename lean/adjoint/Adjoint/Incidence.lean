import Adjoint.RoundedReplica

/-!
# Exact rounded gates from arbitrary active incidences

Each event reads two independently assignable arrays. Its competitors
are the address pairs at the same output. The input need not factor
as a rectangular grid. Under two small comparison tables, two input
arrays per distinct pair suffice to decide *all* gate implications.
-/

namespace Adjoint.Tropical.Rounded.Incidence
open Storage

variable {I A B C X Y : Type}

/-- For a distinguished pair, flag each coordinate that matches.
With high=true only that pair scores high. With high=false only
that pair scores low. We use only the resulting comparison bits. -/
def level (high a b : Bool) : Bool :=
  (a && b) == high

structure Contrast (s : OrderTest X Y) where
  left : Bool → Bool → X
  right : Bool → Bool → Y
  agrees : ∀ high a b c d,
    s.le (left high a) (right high b) (left high c) (right high d) =
      (!(level high a b) || level high c d)

/-- Choose the marked entry at H+1, all other entries at H or H+2,
where H = 2^23. The half-way sums 2H+1 and 2H+3 round *away* from 2H+2. -/
def value (high marked : Bool) : Int :=
  if marked then 8388609 else if high then 8388608 else 8388610

def rounded : Contrast (compareScores Integral.add) where
  left := value
  right := value
  agrees := by
    intro high a b c d
    cases high <;> cases a <;> cases b <;> cases c <;> cases d <;> decide

#print axioms rounded

variable (a : Assignment I A B C)

def pair (i : I) := (a.left i, a.right i)

variable [DecidableEq C]

/-- Every occurrence at a common output must tie or lose to the selection. -/
def gate (s : OrderTest X Y) (x : A → X) (y : B → Y) (i : I) : Bool :=
  (a.describe i).taps.all fun p => s.le (x p.1) (y p.2) (x (a.left i)) (y (a.right i))

theorem gate_iff (s : OrderTest X Y) (x : A → X) (y : B → Y) (i : I) :
    gate a s x y i = true ↔ ∀ j ∈ a.events, a.output j = a.output i →
      s.le (x (a.left j)) (y (a.right j)) (x (a.left i)) (y (a.right i)) = true := by
  simp [gate, Assignment.describe]
  grind

variable [DecidableEq A] [DecidableEq B]

/-- All competitors other than the selected pair, in one canonical order
for this assignment. Discard tap order and multiplicity only here. -/
def rivals (i : I) : List (A × B) :=
  (keys (pair a) a.events).filter fun p => decide (p ≠ pair a i ∧ p ∈ (a.describe i).taps)

theorem mem_rivals (i : I) (p : A × B) :
    p ∈ rivals a i ↔ p ≠ pair a i ∧ p ∈ (a.describe i).taps := by
  rw [rivals, List.mem_filter, decide_eq_true_eq, and_iff_right_of_imp]
  intro h
  obtain ⟨j,hj,e⟩ := List.mem_map.mp h.2
  exact mem_keys.mpr ⟨j, (List.mem_filter.mp hj).1, e⟩

def key (i : I) : Option ((A × B) × List (A × B)) :=
  if rivals a i = [] then none else some (pair a i, rivals a i)

theorem by_rivals (s : OrderTest X Y) (x : A → X) (y : B → Y) (i : I) :
    gate a s x y i = true ↔ ∀ p ∈ rivals a i,
      s.le (x p.1) (y p.2) (x (pair a i).1) (y (pair a i).2) = true := by
  rw [gate, List.all_eq_true]
  constructor
  · exact fun ok p h => ok p ((mem_rivals a i p).mp h).2
  · intro h p mem
    by_cases eq : p = pair a i
    · subst p; exact s.refl _ _
    · exact h p ((mem_rivals a i p).mpr ⟨eq, mem⟩)

/-- For every distinct pair in the assignment, use two sparse changes
to constant inputs. The two arrays are independently assignable. -/
def test {s : OrderTest X Y} (w : Contrast s) (high : Bool) (p : A × B) :=
  gate a s (fun u => w.left high (decide (u = p.1)))
    (fun v => w.right high (decide (v = p.2)))

private theorem test_iff {s : OrderTest X Y} (w : Contrast s) (high : Bool)
    (p : A × B) (i : I) :
    test a w high p i = true ↔ ∀ q ∈ rivals a i,
      ((decide (q = p)) == high) = true → ((decide (pair a i = p)) == high) = true := by
  rw [test, by_rivals]
  have eq (q : A × B) : (decide (q.1 = p.1) && decide (q.2 = p.2)) = decide (q = p) := by
    simp [Prod.ext_iff]
  simp only [w.agrees, level, eq]
  simp
  grind

/-- An elevated pair separates a missing rival, even if *both* rivals
sharing just one of its coordinates are present. -/
theorem peak {s : OrderTest X Y} (w : Contrast s) (p : A × B) (i : I) :
    test a w true p i = true ↔ p ∉ rivals a i := by
  rw [test_iff]
  simp only [beq_iff_eq, decide_eq_true_eq]
  constructor
  · exact fun h mem => ((mem_rivals a i p).mp mem).1 (h p mem rfl).symm
  · rintro h q mem rfl
    contradiction

/-- A depressed selection separates every nonconstant gate from all
gates selecting a different pair. -/
theorem pit {s : OrderTest X Y} (w : Contrast s) (p : A × B) (i : I) :
    test a w false p i = true ↔ rivals a i = [] ∨ pair a i ≠ p := by
  rw [test_iff]
  simp only [beq_iff_eq, decide_eq_false_iff_not]
  constructor
  · intro h
    by_cases eq : pair a i = p
    · left
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro q mem
      subst p
      exact h q mem ((mem_rivals a i q).mp mem).1 rfl
    · exact .inr eq
  · rintro (empty | ne) q mem _
    · simp [empty] at mem
    · exact ne

/-- A symbolic implication test on the projections alone. -/
def Entails (i j : I) : Prop :=
  rivals a j = [] ∨ pair a i = pair a j ∧ rivals a j ⊆ rivals a i

/-- No contrast assumption is needed for sharing in the positive direction. -/
theorem entails_sound {i j : I} (h : Entails a i j) (s : OrderTest X Y)
    (x : A → X) (y : B → Y) :
    gate a s x y i = true → gate a s x y j = true := by
  rw [by_rivals, by_rivals]
  intro ok p mem
  rcases h with empty | ⟨eq, sub⟩
  · simp [empty] at mem
  · rw [← eq]
    exact ok p (sub mem)

/-- Two tests per distinct pair suffice for the full implication relation. -/
theorem tests_iff {s : OrderTest X Y} (w : Contrast s) (i : I) {j : I} (hj : j ∈ a.events) :
    (∀ p ∈ keys (pair a) a.events, ∀ high,
      test a w high p i = true → test a w high p j = true) ↔ Entails a i j := by
  constructor
  · intro h
    by_cases empty : rivals a j = []
    · exact .inl empty
    right
    constructor
    · have here := h (pair a j) (mem_keys.mpr ⟨j,hj,rfl⟩) false
      rw [pit, pit] at here
      exact Classical.byContradiction fun ne => (here (.inr ne)).elim empty (· rfl)
    · intro p mem
      have active := (List.mem_filter.mp mem).1
      have rival := h p active true
      rw [peak, peak] at rival
      exact Classical.byContradiction fun ne => (rival ne) mem
  · exact fun h _ _ _ => entails_sound a h s _ _

theorem entails_iff {s : OrderTest X Y} (w : Contrast s) (i : I) {j : I} (hj : j ∈ a.events) :
    Entails a i j ↔ ∀ x y, gate a s x y i = true → gate a s x y j = true :=
  ⟨fun h => entails_sound a h s, fun h => (tests_iff a w i hj).mp fun _ _ _ => h _ _⟩

/-- The canonical key computes the symmetric part of implication. -/
theorem key_entails (i j : I) :
    key a i = key a j ↔ Entails a i j ∧ Entails a j i := by
  constructor
  · unfold key
    split <;> split
    · next h g => exact fun _ => ⟨.inl g,.inl h⟩
    · intro h; contradiction
    · intro h; contradiction
    · intro h
      obtain ⟨eq, same⟩ := Prod.mk.inj (Option.some.inj h)
      exact ⟨.inr ⟨eq, same ▸ List.Subset.refl _⟩, .inr ⟨eq.symm, same ▸ List.Subset.refl _⟩⟩
  · rintro ⟨ij, ji⟩
    have sub {k l : I} (h : Entails a k l) : rivals a l ⊆ rivals a k := by
      rcases h with empty | ⟨_,sub⟩
      · simp [empty]
      · exact sub
    have eq : rivals a i = rivals a j := by
      apply List.filter_congr
      intro p _
      rw [Bool.eq_iff_iff, decide_eq_true_eq, decide_eq_true_eq, ← mem_rivals, ← mem_rivals]
      exact ⟨fun h => sub ji h, fun h => sub ij h⟩
    unfold key
    rw [eq]
    split
    · rfl
    · next many => rw [(ij.resolve_left many).1]

theorem key_sound {i j : I} (eq : key a i = key a j) (s : OrderTest X Y)
    (x : A → X) (y : B → Y) : gate a s x y i = gate a s x y j := by
  obtain ⟨f,b⟩ := (key_entails a i j).mp eq
  exact Bool.eq_iff_iff.mpr ⟨entails_sound a f s x y, entails_sound a b s x y⟩

theorem key_iff {s : OrderTest X Y} (w : Contrast s) {i j : I} (hi : i ∈ a.events)
    (hj : j ∈ a.events) :
    key a i = key a j ↔ ∀ x y, gate a s x y i = gate a s x y j := by
  refine ⟨fun eq => key_sound a eq s, ?_⟩
  intro h
  rw [key_entails, entails_iff a w i hj, entails_iff a w j hi]
  exact ⟨fun x y => (Bool.eq_iff_iff.mp (h x y)).mp,
    fun x y => (Bool.eq_iff_iff.mp (h x y)).mpr⟩

#print axioms gate_iff
#print axioms tests_iff
#print axioms entails_iff
#print axioms key_sound
#print axioms key_iff
end Adjoint.Tropical.Rounded.Incidence
