import Adjoint.IncidenceLayout

/-!
# Observing only the two accumulated results

The observer sees both integer scatters, never the winner bits. A different
Boolean assignment may use any contents in the direct slots. The same bits
must be used for every output cotangent, as in saving a mask on the forward
pass. One-hot cotangents expose the two margins of each output separately.
-/

namespace Adjoint.Tropical.Rounded.Incidence
open Routing Storage

variable {I A B C X Y : Type}

private theorem dot_add (is : List I) (v x y : I → Int) :
    dot is v (fun i => x i + y i) = dot is v x + dot is v y := by
  induction is with
  | nil => simp [dot]
  | cons i rest ih =>
    simp only [dot, Int.mul_add, ih]
    omega

private theorem margin [DecidableEq A] (is : List I) (l : I → A)
    (u v : I → Int) (same : scatter is l u = scatter is l v) (x : A → Int) :
    dot is u (fun i => x (l i)) = dot is v (fun i => x (l i)) := by
  have covers (i : I) (h : i ∈ is) : l i ∈ keys l is := mem_keys.mpr ⟨i, h, rfl⟩
  rw [← dot_scatter _ _ _ _ _ (keys_nodup l is) covers, same,
      dot_scatter _ _ _ _ _ (keys_nodup l is) covers]

private theorem unique_max (is : List I) (u v w : I → Int)
    (h : ∀ i ∈ is, u i * w i ≤ v i * w i ∧ (u i * w i = v i * w i → u i = v i)) :
    dot is u w ≤ dot is v w ∧ (dot is u w = dot is v w → ∀ i ∈ is, u i = v i) := by
  induction is with
  | nil => simp [dot]
  | cons i rest ih =>
    obtain ⟨lt, eq⟩ := h i (by simp)
    obtain ⟨lt', eq'⟩ := ih (fun j hj => h j (List.mem_cons_of_mem i hj))
    simp only [dot]
    refine ⟨by omega, ?_⟩
    intro e j hj
    rcases List.mem_cons.mp hj with rfl | hj
    · apply eq; omega
    · apply eq' _ j hj; omega

variable (a : Assignment I A B C)

/-- Each output can use its own separating potentials. All copies of a
pair count, including repeated occurrences of the same event. -/
def Separated (g : I → Bool) : Prop :=
  ∀ o, ∃ (l : A → Int) (r : B → Int), ∀ i ∈ a.events, a.output i = o →
    if g i then 0 < l (a.left i) + r (a.right i) else l (a.left i) + r (a.right i) < 0

variable [DecidableEq C] [DecidableEq A] [DecidableEq B]

def unitAt (o : C) : C → Int := fun c => if c = o then 1 else 0

/-- Against a separating potential, including a loser or omitting a
winner incurs a strict loss. The two accumulated margins determine the
total pairing, so a tie forces the same mask occurrence by occurrence. -/
theorem forced {g b : I → Bool} (sep : Separated a g)
    (same : ∀ o, a.gradients b (unitAt o) = a.gradients g (unitAt o))
    (i : I) (hi : i ∈ a.events) : b i = g i := by
  obtain ⟨l, r, sign⟩ := sep (a.output i)
  let contribution (f : I → Bool) (j : I) := if f j then unitAt (a.output i) (a.output j) else 0
  let score (j : I) := l (a.left j) + r (a.right j)
  have total : dot a.events (contribution b) score = dot a.events (contribution g) score := by
    unfold score
    rw [dot_add _ _ (fun j => l (a.left j)) (fun j => r (a.right j)),
        dot_add _ (contribution g) (fun j => l (a.left j)) (fun j => r (a.right j))]
    rw [margin a.events a.left (contribution b) (contribution g)
          (congrArg Prod.fst (same (a.output i))) l,
        margin a.events a.right (contribution b) (contribution g)
          (congrArg Prod.snd (same (a.output i))) r]
  have eq : contribution b i = contribution g i := by
    apply (unique_max a.events (contribution b) (contribution g) score ?_).2 total i hi
    intro j hj
    by_cases e : a.output j = a.output i
    · have sg := sign j hj e
      cases bg : b j <;> cases gg : g j <;>
        simp [contribution, unitAt, e, bg, gg, score] at * <;> omega
    · simp [contribution, unitAt, e]
  cases bb : b i <;> cases gg : g i <;> simp_all [contribution, unitAt]


private theorem probe_sign {s : OrderTest X Y} (w : Contrast s)
    (p : A × B) (high : Bool) {i j : I}
    (same : a.output i = a.output j) (lost : ¬ test a w high p j = true) :
    test a w high p i = true ↔ if high then pair a i = p else pair a i ≠ p := by
  have taps : (a.describe i).taps = (a.describe j).taps := by
    simp [Assignment.describe, same]
  cases high with
  | true =>
    simp only [peak, mem_rivals, Classical.not_not, taps, ite_true] at lost ⊢
    exact ⟨fun h => (Classical.byContradiction fun ne => h ⟨Ne.symm ne, lost.2⟩),
      fun eq h => h.1 eq.symm⟩
  | false =>
    rw [pit] at lost ⊢
    have many : rivals a j ≠ [] := fun h => lost (.inl h)
    have selected : pair a j = p := Classical.byContradiction (fun h => lost (.inr h))
    simp only [Bool.false_eq_true, ite_false]
    refine ⟨?_, Or.inr⟩
    rintro (empty|ne)
    · intro eq
      apply many
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro q hq
      have h : q ∈ rivals a i := by
        rw [mem_rivals, taps, eq, ← selected, ← mem_rivals]
        exact hq
      simp [empty] at h
    · exact ne

/-- Peak and pit probes are separable without any ordering assumption
outside their two comparison tables. If anyone loses, the peak test
selects exactly p, the pit test exactly its complement. -/
theorem probe_separated {s : OrderTest X Y} (w : Contrast s)
    (p : A × B) (high : Bool) : Separated a (test a w high p) := by
  intro o
  by_cases all : ∀ i ∈ a.events, a.output i = o → test a w high p i = true
  · refine ⟨fun _ => 1, fun _ => 0, fun i hi e => ?_⟩
    simp [all i hi e]
  simp only [Classical.not_forall] at all
  obtain ⟨j, _, ej, lost⟩ := all
  let side := if high then (1 : Int) else -1
  refine ⟨fun u => if u = p.1 then side else -3 * side,
          fun v => if v = p.2 then side else -3 * side, ?_⟩
  intro i _ ei
  simp only [probe_sign a w p high (ei.trans ej.symm) lost]
  cases high <;> by_cases l : a.left i = p.1 <;> by_cases r : a.right i = p.2 <;>
    simp [side, pair, Prod.ext_iff, l, r]


/-- Existential storage contents may depend on both input arrays. The
candidate need only reproduce the scatter results, using one shared bit
per event for the two sides. -/
def ScatterSafe (s : OrderTest X Y) (p : Layout I) : Prop :=
  ∀ x y, ∃ b, Stores a.events p b ∧
    ∀ z, a.gradients b z = a.gradients (gate a s x y) z

/-- Even the restricted observation of the two margins on the probes
and one-hot cotangents forces exactly the direct-storage criterion. -/
theorem margins_iff {s : OrderTest X Y} (w : Contrast s) (p : Layout I) :
    (∀ q ∈ keys (pair a) a.events, ∀ high, ∃ b, Stores a.events p b ∧
      ∀ o, a.gradients b (unitAt o) = a.gradients (test a w high q) (unitAt o)) ↔
    Safe a s p := by
  constructor
  · intro pass
    apply (probes_iff a w p).mp
    intro q hq high
    obtain ⟨b, ⟨data, load⟩, same⟩ := pass q hq high
    refine ⟨data, fun i hi => ?_⟩
    obtain ⟨h, eq⟩ := load i hi
    exact ⟨h, eq.trans (forced a (probe_separated a w q high) same i hi)⟩
  · exact fun safe q _ high => ⟨test a w high q, safe _ _, fun _ => rfl⟩

theorem scatter_iff {s : OrderTest X Y} (w : Contrast s) (p : Layout I) :
    ScatterSafe a s p ↔ Safe a s p := by
  refine ⟨fun h => (margins_iff a w p).mp ?_,
    fun safe x y => ⟨gate a s x y, safe x y, fun _ => rfl⟩⟩
  intro q _ high
  obtain ⟨b, store, eq⟩ := h (fun u => w.left high (decide (u = q.1)))
    (fun v => w.right high (decide (v = q.2)))
  exact ⟨b, store, fun o => eq (unitAt o)⟩

theorem scatter_optimal {s : OrderTest X Y} (w : Contrast s) :
    ScatterSafe a s (packed a.events (key a)) ∧
    ∀ p, ScatterSafe a s p → (packed a.events (key a)).cells ≤ p.cells := by
  simpa only [scatter_iff a w] using packed_optimal a w


omit [DecidableEq A] [DecidableEq B] in
/-- For any nondecreasing transformation of the exact integer sum,
the winners at each output form a final segment of the untransformed
scores. Pick a threshold half a unit below the least winning sum.
This result does not require a contrast table. -/
theorem monotone_separated (f : Int → Int) (mono : ∀ u v, u ≤ v → f u ≤ f v)
    (x : A → Int) (y : B → Int) :
    Separated a (gate a (compareScores (fun u v => f (u + v))) x y) := by
  intro o
  let score (i : I) := x (a.left i) + y (a.right i)
  let g := gate a (compareScores (fun u v => f (u + v))) x y
  have win (i : I) : g i = true ↔ ∀ j ∈ a.events, a.output j = a.output i →
      f (score j) ≤ f (score i) := by
    simp only [g, gate_iff, compareScores, score, decide_eq_true_eq]
  let ws := (a.events.filter fun i => decide (a.output i = o) && g i).map score
  have mem (n : Int) : n ∈ ws ↔ ∃ i ∈ a.events, a.output i = o ∧ g i = true ∧ score i = n := by
    simp only [ws, List.mem_map, List.mem_filter, Bool.and_eq_true, decide_eq_true_eq, and_assoc]
  cases threshold : ws.min? with
  | none =>
    refine ⟨fun _ => -1, fun _ => 0, fun i hi ei => ?_⟩
    have loses : ¬ g i = true := by
      intro gi
      have h := (mem _).mpr ⟨i, hi, ei, gi, rfl⟩
      simp [List.min?_eq_none_iff.mp threshold] at h
    rw [ite_eq_right loses]
    exact (by decide : (-1 : Int) + 0 < 0)
  | some t =>
    obtain ⟨ht, least⟩ := List.min?_eq_some_iff.mp threshold
    obtain ⟨j, _, ej, gj, scorej⟩ := (mem t).mp ht
    refine ⟨fun u => 2 * x u, fun v => 2 * y v - 2 * t + 1, fun i hi ei => ?_⟩
    have wins : g i = true ↔ t ≤ score i := by
      refine ⟨fun gi => least _ ((mem _).mpr ⟨i, hi, ei, gi, rfl⟩), fun h => (win i).mpr ?_⟩
      intro k hk ek
      exact Int.le_trans ((win j).mp gj k hk (ek.trans (ei.trans ej.symm)))
        (mono _ _ (scorej ▸ h))
    split
    · next gi =>
      have h := wins.mp gi
      unfold score at h
      dsimp only
      omega
    · next gi =>
      have h := mt wins.mpr gi
      unfold score at h
      dsimp only
      omega

theorem monotone_forced (f : Int → Int) (mono : ∀ u v, u ≤ v → f u ≤ f v)
    (x : A → Int) (y : B → Int) (b : I → Bool)
    (same : ∀ o, a.gradients b (unitAt o) =
      a.gradients (gate a (compareScores (fun u v => f (u + v))) x y) (unitAt o))
    (i : I) (hi : i ∈ a.events) :
    b i = gate a (compareScores (fun u v => f (u + v))) x y i :=
  forced a (monotone_separated a f mono x y) same i hi

#print axioms forced
#print axioms probe_separated
#print axioms margins_iff
#print axioms scatter_iff
#print axioms scatter_optimal
#print axioms monotone_forced

end Adjoint.Tropical.Rounded.Incidence
