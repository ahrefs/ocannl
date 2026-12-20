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

end Shape.Rank.Worklist
