import Shape.Preflight

/-!
# Rank conflicts between proposed ground commitments

Starting with a feasible batch of comparisons, a failed simultaneous
choice of exact ground ranks already fails on one or two choices. Test
each proposed lower bound separately. Its least extension must stay below
every proposed upper bound, including its own. The pointwise maximum of
these extensions realizes every choice simultaneously.
-/

namespace Shape.Rank.Closing
open Check Preflight

structure Pin where
  id : Nat
  value : Nat

def Pin.job (p : Pin) : Input :=
  ⟨⟨some p.id, 0, 0⟩, ⟨none, 0, p.value⟩, true⟩

def Pin.floor (p : Pin) : Edge := ⟨some p.id, 0, none, p.value⟩

def extend (xs : List Input) (ps : List Pin) := xs ++ ps.map Pin.job

private theorem join {es : List Edge} {r s : Values}
    (a : Model es r) (b : Model es s) : Model es (fun i => max (r i) (s i)) := by
  refine ⟨by simp [a.1, b.1], ?_⟩
  intro e mem
  have u := a.2 e mem
  have v := b.2 e mem
  simp only [Edge.Holds] at u v ⊢
  omega

theorem realizes (xs : List Input) (ps : List Pin) (r : Values) :
    Model (graph (extend xs ps)) r ↔
      Model (graph xs) r ∧ ∀ p ∈ ps, r (some p.id) = p.value := by
  have aux (zero : r none = 0) (p : Pin) :
      (∀ e ∈ p.job.edges, e.Holds r) ↔ r (some p.id) = p.value := by
    simp [Pin.job, Input.edges, Edge.Holds, edge, Side.row, Deferred.Row.width, zero]
    omega
  simp only [Model, extend, graph, List.flatMap_append, List.mem_append, List.mem_flatMap,
    List.mem_map]
  constructor
  · rintro ⟨z, h⟩
    refine ⟨⟨z, fun e he => h e (.inl he)⟩, ?_⟩
    intro p m
    exact (aux z p).mp fun e he => h e (.inr ⟨_, ⟨p, m, rfl⟩, he⟩)
  · rintro ⟨⟨z, h⟩, pins⟩
    refine ⟨z, ?_⟩
    rintro e (he | ⟨_, ⟨p, m, rfl⟩, he⟩)
    · exact h e he
    · exact (aux z p).mpr (pins p m) _ he

private def below (ps : List Pin) (r : Values) :=
  ∀ p ∈ ps, r (some p.id) ≤ p.value

private theorem build {es : List Edge} {ps : List Pin}
    (base : ∃ r, Model es r ∧ below ps r)
    (one : ∀ p ∈ ps, ∃ r, Model es r ∧ below ps r ∧ p.value ≤ r (some p.id))
    (qs : List Pin) (sub : qs ⊆ ps) :
    ∃ r, Model es r ∧ below ps r ∧ ∀ q ∈ qs, r (some q.id) = q.value := by
  induction qs with
  | nil =>
    obtain ⟨r, h, b⟩ := base
    exact ⟨r, h, b, by simp⟩
  | cons q qs ih =>
    obtain ⟨mem, ss⟩ := List.cons_subset.mp sub
    obtain ⟨r, h, b, ok⟩ := ih ss
    obtain ⟨s, k, c, lb⟩ := one q mem
    refine ⟨_, join h k, fun p m => Nat.max_le.mpr ⟨b p m, c p m⟩, ?_⟩
    intro p m
    have br := b p (sub m)
    have bs := c p (sub m)
    rcases List.mem_cons.mp m with eq | m'
    · subst p; omega
    · have := ok p m'
      omega

/-- Pin pairs are drawn with replacement. A conflict with a single
commitment is witnessed by the diagonal pair. -/
theorem pairs (xs : List Input) (ps : List Pin) :
    accepts (graph (extend xs ps)) = true ↔
      accepts (graph xs) = true ∧
      ∀ p ∈ ps, ∀ q ∈ ps, accepts (graph (extend xs [p,q])) = true := by
  simp only [accepts_iff, realizes]
  constructor
  · rintro ⟨r, m, ok⟩
    refine ⟨⟨r, m⟩, fun p hp q hq => ⟨r, m, ?_⟩⟩
    simp [ok p hp, ok q hq]
  · rintro ⟨⟨r, m⟩, pair⟩
    have b : below ps (candidate (graph xs)) := by
      intro q hq
      obtain ⟨s, hs, pins⟩ := pair q hq q hq
      exact Nat.le_trans (least hs _ _) (Nat.le_of_eq (pins q (by simp)))
    have one : ∀ p ∈ ps, ∃ s, Model (graph xs) s ∧ below ps s ∧ p.value ≤ s (some p.id) := by
      intro p hp
      let es := p.floor :: graph xs
      have ext (q : Pin) (hq : q ∈ ps) : ∃ s, Model es s ∧ s (some q.id) = q.value := by
        obtain ⟨s, hs, pins⟩ := pair p hp q hq
        refine ⟨s, ⟨hs.1, List.forall_mem_cons.mpr ⟨?_, hs.2⟩⟩, pins q (by simp)⟩
        simp [Pin.floor, Edge.Holds, hs.1, pins p (by simp)]
      obtain ⟨s, hs, _⟩ := ext p hp
      have yes := complete hs
      obtain ⟨lo, rest⟩ := List.forall_mem_cons.mp yes.2
      refine ⟨candidate es, ⟨yes.1, rest⟩, ?_, ?_⟩
      · intro q hq
        obtain ⟨t, ht, h⟩ := ext q hq
        exact Nat.le_trans (least ht _ _) (Nat.le_of_eq h)
      · simpa [Pin.floor, Edge.Holds, yes.1] using lo
    obtain ⟨s, hs, _, eq⟩ := build ⟨_, complete m, b⟩ one ps (fun _ h => h)
    exact ⟨s, hs, eq⟩

private def rel : List Input :=
  [⟨⟨some 0,0,0⟩, ⟨some 1,0,0⟩, false⟩]

-- Setting the operand rank to one forces the previous zero result up.
-- Each commitment alone works. Together they do not.
example : witness (extend rel [⟨1,1⟩]) 0 = 1 := by decide
example : accepts (graph (extend rel [⟨1,1⟩])) = true := by decide
example : accepts (graph (extend rel [⟨0,0⟩])) = true := by decide
example : accepts (graph (extend rel [⟨0,0⟩,⟨1,1⟩])) = false := by decide

#print axioms realizes
#print axioms pairs

end Shape.Rank.Closing
