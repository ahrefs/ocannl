import Shape.Rank

/-!
# From pending and stored comparisons to anchored growth

A rank-only worklist. Names of current heads can change arbitrarily. A slot
tracks one chain, so a fresh template does not allocate a slot. Between
substitutions each row has an immutable flank count plus the exposure of its
slot. Only total flank counts matter here, even when the two splits differ.
-/

namespace Shape.Rank.Worklist

structure Row (C : Type) where
  slot : C
  flank : Nat
  deriving Repr, DecidableEq

/-- The left row must cover the right. An equality can instead bind
the left head to a residual of the right. -/
structure Job (C : Type) where
  lhs : Row C
  rhs : Row C
  equality : Bool := false
  deriving Repr, DecidableEq

structure Edge where
  src : Nat
  dst : Nat
  weight : Nat
  deriving Repr

def Holds (p : Nat → Nat) (e : Edge) := p e.src ≥ p e.dst + e.weight

structure State (C : Type) where
  height : C → Nat
  head : C → Nat
  graph : List Edge
  todo : List (Job C)
  stored : List (Job C)
  live : List C

variable {C : Type}

def State.carries (s : State C) (p : Nat → Nat) :=
  ∀ e ∈ s.graph, Holds p e

def State.consistent (s : State C) := ∃ p, s.carries p

def State.width (s : State C) (r : Row C) := s.height r.slot + r.flank

def State.gap (s : State C) (j : Job C) := s.width j.rhs - s.width j.lhs

def State.jobs (s : State C) := s.todo ++ s.stored

def State.park (s : State C) (j : Job C) (rest : List (Job C)) :=
  { s with todo := rest, stored := j :: s.stored }

variable [DecidableEq C]

/-- Commit a deficit, its template binding and its immediate anchor together.
Requeue all jobs, including the one responsible for the deficit. -/
def State.expand (s : State C) (j : Job C) (fresh : Nat) :=
  let i := j.lhs.slot
  let d := s.gap j
  let operand := s.head j.rhs.slot
  { s with
    height := fun c => if c = i then s.height c + d else s.height c
    head := fun c => if c = i then fresh else s.head c
    graph := ⟨s.head i, fresh, d⟩ :: ⟨s.head i, operand, d⟩ ::
      ⟨fresh, operand, 0⟩ :: s.graph
    todo := s.jobs, stored := [] }

/-- The scheduler may select any pending occurrence. Parking even a
processable job enlarges the transition relation for this termination
argument. Reopening a parked job needs a binding. -/
inductive Inspect : State C → State C → Prop
  | park {s : State C} {j rest} (pick : s.todo.Perm (j :: rest)) :
      Inspect s (s.park j rest)
  | grow {s : State C} {j fresh} (pick : j ∈ s.todo) (ineq : j.equality = false)
      (positive : 0 < s.gap j) (guarded : (s.expand j fresh).consistent) :
      Inspect s (s.expand j fresh)

/-- A finite segment without changes of representative. -/
inductive Segment : State C → Nat → State C → Prop
  | nil (s) : Segment s 0 s
  | cons {s t u k} : Inspect s t → Segment t k u → Segment s (k+1) u

private def Small (s : State C) (B L : Nat) :=
  (∀ j ∈ s.jobs, j.rhs.flank ≤ B) ∧ s.jobs.length = L

private def prepend {α : Type} (a : α) (f : Nat → α) : Nat → α
  | 0 => a
  | n+1 => f n

/-- Recover the growth-only trace by discarding parking steps. One
potential on the *last* graph suffices for the entire segment. -/
private theorem extract [Inhabited C] {s u : State C} {k B L : Nat} {p : Nat → Nat}
    (seg : Segment s k u) (small : Small s B L) (ok : u.carries p) :
    s.carries p ∧ ∃ (n : Nat) (a : Trace C n B) (q : Nat → C → Nat),
      a.h 0 = s.height ∧ q 0 = p ∘ s.head ∧ a.Basic q ∧ a.Anchors q ∧
      k ≤ s.todo.length + (L + 1) * n := by
  induction seg with
  | nil s =>
    let a : Trace C 0 B :=
      ⟨fun _ => s.height, fun _ => default, fun _ => default,
        by simp, by simp, by simp⟩
    exact ⟨ok, 0, a, fun _ => p ∘ s.head, rfl, rfl,
      ⟨by simp, by simp, by simp⟩, by simp [Trace.Anchors], by simp⟩
  | @cons s t u k step _ ih =>
    cases step with
    | @park j rest pick =>
      have same : (s.park j rest).jobs.Perm s.jobs := by
        unfold State.jobs State.park
        exact (List.perm_middle.trans (pick.symm.append_right s.stored))
      obtain ⟨carry, n, a, q, first, start, basic, anchors, length⟩ :=
        ih ⟨fun j mem => small.1 j (same.mem_iff.mp mem),
          same.length_eq.trans small.2⟩ ok
      refine ⟨carry, n, a, q, first, start, basic, anchors, ?_⟩
      simp only [State.park] at length
      rw [pick.length_eq, List.length_cons]
      omega
    | @grow j fresh pick _ positive _ =>
      let t := s.expand j fresh
      have all : t.jobs = s.jobs := by simp [t, State.expand, State.jobs]
      have small' : Small t B L := by unfold Small; rw [all]; exact small
      obtain ⟨carry, n, a, q, first, start, basic, anchors, length⟩ := ih small' ok
      have edges := carry
      simp only [State.carries, State.expand, List.forall_mem_cons, Holds] at edges
      have bound := small.1 j (List.mem_append_left _ pick)
      let i := j.lhs.slot
      let o := j.rhs.slot
      let a' : Trace C (n+1) B := {
        h := prepend s.height a.h
        src := prepend i a.src
        op := prepend o a.op
        grows := by
          rintro (_|m) lt
          · simp [prepend, first, State.expand, i, positive]
          · exact a.grows m (by omega)
        bounded := by
          rintro (_|m) lt
          · simp only [prepend, first, State.expand, i, o, ↓reduceIte]
            unfold State.gap State.width at *
            omega
          · exact a.bounded m (by omega)
        stay := by
          rintro (_|m) lt c ne
          · change c ≠ j.lhs.slot at ne
            simp [prepend, first, State.expand, ne]
          · exact a.stay m (by omega) c ne }
      let q' := prepend (p ∘ s.head) q
      refine ⟨edges.2.2.2, n+1, a', q', rfl, rfl, ⟨?_, ?_, ?_⟩, ?_, ?_⟩
      · rintro (_|m) lt c ne
        · change c ≠ j.lhs.slot at ne
          simp [q', prepend, start, State.expand, ne]
        · exact basic.same m (by omega) c ne
      · rintro (_|m) lt
        · simpa [a', q', prepend, first, start, State.expand, i] using edges.1
        · exact basic.bind m (by omega)
      · rintro (_|m) lt
        · simpa [a', q', prepend, first, start, State.expand, i, o] using edges.2.1
        · exact basic.deficit m (by omega)
      · rintro (_|m) lt
        · simpa [a', q', prepend, start, State.expand, i, o] using edges.2.2.1
        · exact anchors m (by omega)
      · change k ≤ s.jobs.length + (L + 1) * n at length
        rw [small.2] at length
        rw [Nat.mul_succ]
        omega


/-- Count every inspection, including unsuccessful probes of parked work
after a binding. This bound uses only the initial state of the segment. -/
theorem inspection_bound [Inhabited C] {s u : State C} {k H B : Nat}
    (seg : Segment s k u) (ok : u.consistent)
    (init : ∀ c, s.height c ≤ H) (flanks : ∀ j ∈ s.jobs, j.rhs.flank ≤ B)
    (slots : List C) (cover : ∀ c, c ∈ slots) :
    k ≤ s.todo.length + (s.jobs.length + 1) * ((H + B * slots.length) * slots.length) := by
  obtain ⟨_, _, a, q, first, _, basic, anchors, length⟩ :=
    extract seg ⟨flanks, rfl⟩ ok.choose_spec
  have h₀ : ∀ c, a.h 0 c ≤ H := by rw [first]; exact init
  exact Nat.le_trans length (Nat.add_le_add_left
    (Nat.mul_le_mul_left _ (a.anchored_length basic anchors h₀ slots cover)) _)

/-- A self-deficit cannot be committed. The contradiction already
follows from the new binding and anchor. -/
theorem self_blocked (s : State C) (j : Job C) (fresh : Nat)
    (same : j.lhs.slot = j.rhs.slot) (pos : 0 < s.gap j) :
    ¬ (s.expand j fresh).consistent := by
  rintro ⟨p, ok⟩
  simp only [State.carries, State.expand, List.forall_mem_cons, Holds, same] at ok
  omega

#print axioms inspection_bound
#print axioms self_blocked


/-!
## Elimination and closing passes

Binding i to k explicit axes around j folds all current exposures into
the rows. Each old occurrence of i acquires k more axes and names j.
No other chain changes representative. A later comparison can therefore
have a larger offset than any initial one.
-/

def Row.replace (s : State C) (j : Job C) (r : Row C) : Row C :=
  if r.slot = j.lhs.slot then ⟨j.rhs.slot, s.width r + s.gap j⟩
  else ⟨r.slot, s.width r⟩

def Job.replace (s : State C) (j b : Job C) : Job C :=
  { b with lhs := b.lhs.replace s j, rhs := b.rhs.replace s j }

def State.bind (s : State C) (j : Job C) (rest : List (Job C)) : State C :=
  { s with
    height := fun _ => 0
    live := s.live.erase j.lhs.slot
    graph := ⟨s.head j.lhs.slot, s.head j.rhs.slot, s.gap j⟩ :: s.graph
    todo := (rest ++ s.stored).map (Job.replace s j)
    stored := [] }

omit [DecidableEq C] in
/-- The ranking equation for this binding is precisely the consumed
equality, when oriented to leave a nonnegative residual. -/
theorem binding_iff (s : State C) (j : Job C) (ranks : C → Nat)
    (oriented : s.width j.lhs ≤ s.width j.rhs) :
    s.width j.lhs + ranks j.lhs.slot = s.width j.rhs + ranks j.rhs.slot ↔
      ranks j.lhs.slot = ranks j.rhs.slot + s.gap j := by
  unfold State.gap
  omega

/-- Re-emitting a stored row through a binding preserves its total rank,
including when the eliminated slot occurs on both sides of a job. -/
theorem replace_rank (s : State C) (j : Job C) (rest : List (Job C)) (r : Row C)
    (ranks : C → Nat) (binding : ranks j.lhs.slot = ranks j.rhs.slot + s.gap j) :
    (s.bind j rest).width (r.replace s j) + ranks (r.replace s j).slot =
      s.width r + ranks r.slot := by
  by_cases h : r.slot = j.lhs.slot
  · simp [State.bind, Row.replace, h, State.width, binding, Nat.add_assoc,
      Nat.add_comm, Nat.add_left_comm]
  · simp [State.bind, Row.replace, h, State.width]

def State.reopen (s : State C) := { s with todo := s.stored, stored := [] }

/-- The natural number counts remaining external passes. Only a change
of pass may wake jobs in the absence of growth or substitution. -/
inductive Step : (Nat × State C) → (Nat × State C) → Prop
  | inspect {s t : State C} {r} : Inspect s t → Step (r, s) (r, t)
  | bind {s : State C} {j rest r} (pick : s.todo.Perm (j :: rest))
      (eq : j.equality = true) (active : j.lhs.slot ∈ s.live)
      (diff : j.lhs.slot ≠ j.rhs.slot) (oriented : s.width j.lhs ≤ s.width j.rhs)
      (guarded : (s.bind j rest).consistent) : Step (r, s) (r, s.bind j rest)
  | reopen {s : State C} {r} (empty : s.todo = []) :
      Step (r+1, s) (r, s.reopen)

private theorem bounded {α : Type} (xs : List α) (f : α → Nat) :
    ∃ b, ∀ x ∈ xs, f x ≤ b := by
  induction xs with
  | nil => exact ⟨0, by simp⟩
  | cons x xs ih =>
    obtain ⟨b, h⟩ := ih
    refine ⟨max (f x) b, ?_⟩
    intro y mem
    rcases List.mem_cons.mp mem with rfl | mem
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (h _ mem) (Nat.le_max_right _ _)

private theorem inconsistent_end {s u : State C} {k : Nat}
    (seg : Segment s k u) (bad : ¬ u.consistent) :
    ¬ s.consistent ∧ k ≤ s.todo.length := by
  induction seg with
  | nil => exact ⟨bad, Nat.zero_le _⟩
  | cons step _ ih =>
    specialize ih bad
    cases step with
    | grow _ _ _ good => exact absurd good ih.1
    | park pick =>
      refine ⟨ih.1, ?_⟩
      rw [pick.length_eq, List.length_cons]
      exact Nat.succ_le_succ ih.2

private def Budget (s : State C) (N : Nat) :=
  ∀ {k u}, Segment s k u → k ≤ N

private theorem budget_exists [Inhabited C] (s : State C)
    (slots : List C) (cover : ∀ c, c ∈ slots) : ∃ N, Budget s N := by
  obtain ⟨H, init⟩ := bounded slots s.height
  obtain ⟨B, small⟩ := bounded s.jobs (fun j => j.rhs.flank)
  refine ⟨s.todo.length + (s.jobs.length + 1) * ((H + B * slots.length) * slots.length), ?_⟩
  intro k u seg
  by_cases ok : u.consistent
  · exact inspection_bound seg ok (fun c => init c (cover c)) small slots cover
  · exact Nat.le_trans (inconsistent_end seg ok).2 (Nat.le_add_right _ _)

/-- Every branch of the worklist is finite. The outer measure decreases
at substitutions or changes of pass. The inner measure is a bound on
*all* remaining inspections before such a change, recomputed from the
new job list at every change. A rank solution is unnecessary. -/
theorem terminates [Inhabited C] (slots : List C) (cover : ∀ c, c ∈ slots) :
    WellFounded (fun y x : Nat × State C => Step x y) := by
  constructor
  rintro ⟨r, s⟩
  generalize hn : s.live.length + r = n
  induction n using Nat.strongRecOn generalizing r s with
  | ind n outer =>
    obtain ⟨N, bound⟩ := budget_exists s slots cover
    induction N using Nat.strongRecOn generalizing s with
    | ind N inner =>
      constructor
      rintro ⟨r', t⟩ step
      change Step (r, s) (r', t) at step
      cases step with
      | bind _ _ active _ _ _ =>
        apply outer _ _ _ _ rfl
        simp only [State.bind, List.length_erase_of_mem active]
        have := List.length_pos_of_mem active
        omega
      | reopen _ =>
        apply outer _ _ _ _ rfl
        simp only [State.reopen]
        omega
      | inspect step =>
        have same : t.live = s.live := by cases step <;> rfl
        have pos : 1 ≤ N := bound (.cons step (.nil _))
        refine inner (N-1) (by omega) t (by rw [same, hn]) ?_
        intro k u seg
        have := bound (.cons step seg)
        omega

#print axioms replace_rank
#print axioms terminates


namespace Example

-- b + 1 ≥ a is parked. The equality a = b + 2 wakes it as b + 1 ≥ b + 2.
private def eqn : Job Bool := ⟨⟨false, 0⟩, ⟨true, 2⟩, true⟩
private def old : Job Bool := ⟨⟨true, 1⟩, ⟨false, 0⟩, false⟩
private def before : State Bool :=
  ⟨fun _ => 0, fun b => if b then 1 else 0, [], [eqn], [old], [false, true]⟩
private def after := before.bind eqn []
private def woken : Job Bool := ⟨⟨true, 1⟩, ⟨true, 2⟩, false⟩

example : Step (0, before) (0, after) := by
  apply Step.bind (j := eqn) (rest := []) (List.Perm.refl _) rfl
    (by decide) (by decide) (by decide)
  refine ⟨fun v => if v = 0 then 2 else 0, ?_⟩
  simp only [State.carries, State.bind, before, List.forall_mem_cons, List.not_mem_nil,
    false_implies, implies_true, and_true]
  exact Nat.le_refl 2

example : after.todo = [woken] := by decide
example (v : Nat) : ¬ (after.expand woken v).consistent :=
  self_blocked after woken v rfl (by decide)

end Example
end Shape.Rank.Worklist
