import Shape.Production

/-!
# Open equations under the repaired Stage1 rank guard

One slot follows a moving row head. Its numeric id in the guard changes
on each crossing, and its explicit axes are substituted in *every*
occurrence. Cancellation can discard different amounts at either end.
No solution of the input equations, bounding rank, or a priori bound on
the number of row ids is needed.
-/

namespace Shape.Rank.Production.EqualityPass
open Worklist (Edge Holds)

abbrev Slot (n : Nat) := Fin (n + 1)

structure Side (n : Nat) where
  slot : Slot n
  left : Nat
  right : Nat
  deriving DecidableEq, Repr

structure Eqn (n : Nat) where
  a : Side n
  b : Side n
  deriving DecidableEq, Repr

variable {n : Nat}

def Side.width (a : Side n) := a.left + a.right

def Eqn.flip (e : Eqn n) : Eqn n := ⟨e.b, e.a⟩

/-- A genuine crossing after a possible swap. Neither side contains
the other on both flanks. -/
def Eqn.crossed (e : Eqn n) :=
  (e.a.left > e.b.left ∧ e.a.right < e.b.right) ∨
  (e.a.left < e.b.left ∧ e.a.right > e.b.right)

/-- With equal widths on different heads, cancel the common flanks
and orient the surplus prefix on the left. Same-head shifted equations
are deferred verbatim. -/
def Eqn.park (e : Eqn n) : Eqn n :=
  if e.a.slot = e.b.slot then e
  else if e.a.left > e.b.left then
    ⟨⟨e.a.slot, e.a.left - e.b.left, 0⟩, ⟨e.b.slot, 0, e.a.left - e.b.left⟩⟩
  else
    ⟨⟨e.b.slot, e.b.left - e.a.left, 0⟩, ⟨e.a.slot, 0, e.b.left - e.a.left⟩⟩

def Eqn.waits (e : Eqn n) := e.a.width = e.b.width ∧ e.a.left ≠ e.b.left

theorem parked {e : Eqn n} (h : e.waits) : e.park.waits ∧ e.park.park = e.park := by
  unfold Eqn.waits at h ⊢
  by_cases same : e.a.slot = e.b.slot
  · simp [Eqn.park, same, h]
  by_cases gt : e.a.left > e.b.left
  · simp [Eqn.park, same, gt, Side.width, Nat.sub_pos_of_lt gt, Nat.ne_of_gt (Nat.sub_pos_of_lt gt)]
  · have pos : 0 < e.b.left - e.a.left := by omega
    simp [Eqn.park, same, Ne.symm same, gt, Side.width, pos, Nat.ne_of_gt pos]

/-- After a pass without bindings, one more such pass reproduces the
same residual list, even if the first pass refreshed stale references. -/
theorem stable (xs : List (Eqn n)) (h : ∀ e ∈ xs, e.waits) :
    (xs.map Eqn.park).map Eqn.park = xs.map Eqn.park := by
  rw [List.map_map]
  exact List.map_congr_left (fun e m => (parked (h e m)).2)

def Side.subst (x : Slot n) (u : Side n) (a : Side n) : Side n :=
  if a.slot = x then ⟨u.slot, a.left + u.left, a.right + u.right⟩ else a

def Eqn.subst (x : Slot n) (u : Side n) (e : Eqn n) : Eqn n :=
  ⟨Side.subst x u e.a, Side.subst x u e.b⟩

/-- Orient by total width for the binding, independently of which side
unification put on the left. The slot of the shorter side continues with
the fresh head. The added flank points away from its surplus. -/
def Eqn.gap (e : Eqn n) := e.b.width - e.a.width

def Eqn.piece (e : Eqn n) : Side n :=
  if e.a.left > e.b.left then ⟨e.a.slot, 0, e.gap⟩ else ⟨e.a.slot, e.gap, 0⟩

def Eqn.grow (e : Eqn n) := Eqn.subst e.a.slot e.piece

def Eqn.asym (e : Eqn n) := e.crossed ∧ e.a.slot ≠ e.b.slot ∧ e.a.width < e.b.width

/-- The recursive call on the residual really does take the balanced
arm. The two heads differ, so it records both zero edges. -/
theorem balanced {e : Eqn n} (h : e.asym) :
    (e.grow e).waits ∧ (e.grow e).a.slot = e.a.slot ∧ (e.grow e).b.slot = e.b.slot := by
  rcases h with ⟨cross, ne, lt⟩
  unfold Eqn.crossed at cross
  simp only [Eqn.grow, Eqn.piece, Eqn.waits, Eqn.subst, Side.subst, Ne.symm ne, ↓reduceIte]
  split <;> simp [Eqn.gap, Side.width] at * <;> omega

structure State (n : Nat) where
  name : Slot n → Nat
  edges : List Edge
  parked : List (Eqn n)
  todo : List (Eqn n)
  /-- The raw input of this pass, or none if a preceding binding left
  stale ids. A stale list may always trigger an extra comparison pass. -/
  entry : Option (List (Eqn n))
  changed : Bool

def State.jobs (s : State n) := s.parked ++ s.todo

def State.zeros (s : State n) (e : Eqn n) :=
  if e.a.slot = e.b.slot then s.edges
  else ⟨s.name e.b.slot, s.name e.a.slot, 0⟩ ::
    ⟨s.name e.a.slot, s.name e.b.slot, 0⟩ :: s.edges

def State.park (s : State n) (e : Eqn n) (rest : List (Eqn n)) : State n :=
  {s with edges := s.zeros e, parked := s.parked ++ [e.park], todo := rest}

/-- Newest edge first. The order of the two zero edges does not affect
acceptance of a completed dispatch. -/
def State.cross (s : State n) (e : Eqn n) (rest : List (Eqn n)) (fresh : Nat) : State n :=
  let y := s.name e.b.slot
  { name := fun c => if c = e.a.slot then fresh else s.name c
    edges := ⟨y, fresh, 0⟩ :: ⟨fresh, y, 0⟩ :: ⟨s.name e.a.slot, fresh, e.gap⟩ :: s.edges
    parked := s.parked.map e.grow ++ [(e.grow e).park]
    todo := rest.map e.grow
    entry := s.entry
    changed := true }

def State.retry (s : State n) : State n :=
  {s with
    parked := [], todo := s.parked, changed := false,
    entry := if s.changed then none else some s.parked}

def State.ready (s : State n) := (replay s.edges).isSome = true

/-- Clearing an equation or binding one head to a nested row strictly
reduces the count. Allow any effect on the surviving equations.
Repeat the pass if either a binding or the list changed, treating a
possibly stale list as changed. A failed dispatch has no successor. -/
inductive Step (s : State n) : State n → Prop
  | erase {t} (less : t.jobs.length < s.jobs.length) : Step s t
  | cross {e rest fresh} (pick : s.todo = e :: rest ∨ s.todo = e.flip :: rest)
      (h : e.asym) (ok : (s.cross e rest fresh).ready) : Step s (s.cross e rest fresh)
  | park {e rest} (pick : s.todo = e :: rest) (wait : e.waits)
      (ok : (s.park e rest).ready) : Step s (s.park e rest)
  | again (empty : s.todo = []) (difference : s.changed = true ∨ s.entry ≠ some s.parked) :
      Step s s.retry

/-- Compare *differences* of flank totals after subtracting the exposures
of the two slots. Either absolute flank total can grow without this bound
changing. -/
def Eqn.Bounded (h : Slot n → Nat) (B : Nat) (e : Eqn n) :=
  e.a.width + h e.b.slot ≤ e.b.width + h e.a.slot + B ∧
  e.b.width + h e.a.slot ≤ e.a.width + h e.b.slot + B

variable {h : Slot n → Nat} {B : Nat} {e : Eqn n}

theorem park_bound (wait : e.waits) (small : e.Bounded h B) : e.park.Bounded h B := by
  simp only [Eqn.Bounded, Eqn.waits, Side.width, Eqn.park] at *
  split
  · exact small
  split <;> simp <;> omega

def Eqn.bump (e : Eqn n) (h : Slot n → Nat) (c : Slot n) :=
  if c = e.a.slot then h c + e.gap else h c

private theorem side (e : Eqn n) (h : Slot n → Nat) (u : Side n) :
    let v := Side.subst e.a.slot e.piece u
    v.width + h u.slot = u.width + e.bump h v.slot := by
  simp only [Side.subst, Eqn.piece, Side.width, Eqn.bump]
  split
  · rename_i same
    split <;> simp [same] <;> omega
  · simp

theorem grow_bound {j : Eqn n} (small : j.Bounded h B) : (e.grow j).Bounded (e.bump h) B := by
  have := side e h j.a
  have := side e h j.b
  simp only [Eqn.Bounded, Eqn.grow, Eqn.subst] at *
  omega

/-- The simulation needs no fixed list of input offsets. Supply every
possible nonnegative pair up to B. This finite list exists only in the
proof. Real equations can be flipped, cancelled, and re-emitted. -/
def table (n B : Nat) : List (Worklist.Job (Slot n)) :=
  (List.finRange (n+1)).flatMap fun x =>
    (List.finRange (n+1)).flatMap fun y =>
      (List.range (B+1)).flatMap fun a =>
        (List.range (B+1)).map fun b => ⟨⟨x,a⟩, ⟨y,b⟩, false⟩

abbrev Shadow (n : Nat) := Worklist.State (Slot n)

/-- Each model of the *actual* guard pays for the shadow graph. No
condition on the models of the input equations is imposed. -/
structure Tracks (s : State n) (w : Shadow n) (B : Nat) : Prop where
  names : w.head = s.name
  cover : ∀ j ∈ table n B, j ∈ w.todo
  pays : ∀ p, (∀ a ∈ s.edges, Holds p a) → w.carries p
  small : ∀ j ∈ s.jobs, j.Bounded w.height B

private theorem member_sum {a : Nat} {xs : List Nat} (h : a ∈ xs) : a ≤ xs.sum := by
  induction xs with
  | nil => contradiction
  | cons b bs ih =>
    rw [List.sum_cons]
    rcases List.mem_cons.mp h with rfl | m
    · exact Nat.le_add_right _ _
    · exact Nat.le_trans (ih m) (Nat.le_add_left _ _)

theorem initial (s : State n) : ∃ B w, Tracks s w B := by
  let B := (s.jobs.map (fun j => j.a.width + j.b.width)).sum
  let w : Shadow n := ⟨fun _ => 0, s.name, [], table n B, [], []⟩
  refine ⟨B, w, rfl, fun _ m => m, (fun _ _ _ m => nomatch m), ?_⟩
  intro j mem
  have le : j.a.width + j.b.width ≤ B := member_sum
    (by exact List.mem_map.mpr ⟨j, mem, rfl⟩)
  simp only [Eqn.Bounded, w]
  omega

variable {s : State n} {w : Shadow n}

/-- The adjusted flank offset is realized by cancelling the common part
of two (possibly large) sums. Only the residuals index the table. -/
theorem lookup (sim : Tracks s w B) (small : e.Bounded w.height B) (lt : e.a.width < e.b.width) :
    ∃ j ∈ w.todo, j.equality = false ∧ j.lhs.slot = e.a.slot ∧ j.rhs.slot = e.b.slot ∧
      w.gap j = e.gap := by
  let a := e.a.width + w.height e.b.slot
  let b := e.b.width + w.height e.a.slot
  let j : Worklist.Job (Slot n) := ⟨⟨e.a.slot, a-b⟩, ⟨e.b.slot, b-a⟩, false⟩
  change a ≤ b + B ∧ b ≤ a + B at small
  refine ⟨j, sim.cover _ ?_, rfl, rfl, rfl, ?_⟩
  · exact List.mem_flatMap.mpr ⟨_, List.mem_finRange e.a.slot, List.mem_flatMap.mpr
      ⟨_, List.mem_finRange e.b.slot, List.mem_flatMap.mpr
        ⟨a-b, List.mem_range.mpr (by omega), List.mem_map.mpr
          ⟨b-a, List.mem_range.mpr (by omega), rfl⟩⟩⟩⟩
  · simp only [Worklist.State.gap, Worklist.State.width, Eqn.gap, j, a, b]
    omega

theorem cross_step {rest : List (Eqn n)} {fresh : Nat}
    (sim : Tracks s w B) (pick : s.todo = e :: rest ∨ s.todo = e.flip :: rest)
    (asym : e.asym) (ok : (s.cross e rest fresh).ready) :
    ∃ v, Worklist.Inspect w v ∧ Tracks (s.cross e rest fresh) v B := by
  have small : e.Bounded w.height B := by
    rcases pick with h | h
    · exact sim.small _ (by simp [State.jobs, h])
    · have := sim.small e.flip (by simp [State.jobs, h])
      exact And.symm this
  obtain ⟨j, mem, ineq, left, right, gap⟩ := lookup sim small asym.2.2
  let v := w.expand j fresh
  have pays (p) (good : ∀ a ∈ (s.cross e rest fresh).edges, Holds p a) : v.carries p := by
    simp only [State.cross, List.forall_mem_cons] at good
    have old := sim.pays p good.2.2.2
    simp only [Worklist.State.carries, v, Worklist.State.expand, List.forall_mem_cons,
      left, right, gap, sim.names]
    refine ⟨good.2.2.1, ?_, good.2.1, old⟩
    simp only [Holds] at good ⊢
    omega
  have pos : 0 < w.gap j := gap ▸ Nat.sub_pos_of_lt asym.2.2
  obtain ⟨p, valid⟩ := (rank_iff _).mp ok
  refine ⟨v, .grow mem ineq pos ⟨p, pays p valid⟩, ?_, ?_, pays, ?_⟩
  · simp only [State.cross, v, Worklist.State.expand, left, sim.names]
  · exact fun a h => List.mem_append_left _ (sim.cover a h)
  · have hh : v.height = e.bump w.height := by
      funext c
      simp only [v, Worklist.State.expand, Eqn.bump, left, gap]
    rw [hh]
    intro f used
    simp only [State.jobs, State.cross, List.mem_append, List.mem_map, List.mem_singleton] at used
    rcases used with ((⟨u, m, rfl⟩ | rfl) | ⟨u, m, rfl⟩)
    · exact grow_bound (sim.small u (List.mem_append_left _ m))
    · exact park_bound (balanced asym).1 (grow_bound small)
    · apply grow_bound
      apply sim.small
      apply List.mem_append_right
      rcases pick with h | h <;> rw [h] <;> exact List.mem_cons_of_mem _ m

theorem park_step {rest : List (Eqn n)} (sim : Tracks s w B) (pick : s.todo = e :: rest)
    (wait : e.waits) : Tracks (s.park e rest) w B := by
  refine ⟨sim.names, sim.cover, ?_, ?_⟩
  · intro p good
    apply sim.pays
    simp only [State.park, State.zeros] at good
    split at good
    · exact good
    · simp only [List.forall_mem_cons] at good
      exact good.2.2
  · intro j m
    simp only [State.park, State.jobs, List.mem_append, List.mem_singleton] at m
    rcases m with (old | rfl) | old
    · exact sim.small _ (List.mem_append_left _ old)
    · exact park_bound wait (sim.small e (by simp [State.jobs, pick]))
    · exact sim.small j (List.mem_append_right _ (by simp [pick, old]))

/-- Predict the list left at the end of an inert pass. A binding or
a non-canonical parked prefix can cost an extra refresh. These numbers
are a consequence of the comparison rule and never gate a transition. -/
def State.phase (s : State n) : Nat :=
  if s.changed = true ∨ s.parked.map Eqn.park ≠ s.parked then 2
  else if s.entry = some (s.parked ++ s.todo.map Eqn.park) then 0 else 1

theorem park_phase {rest : List (Eqn n)} (pick : s.todo = e :: rest) (wait : e.waits) :
    (s.park e rest).phase = s.phase := by
  simp only [State.phase, State.park, pick, List.map_append, List.map_cons, List.map_nil,
    (parked wait).2, ne_eq, List.append_cancel_right_eq, List.append_assoc,
    List.cons_append, List.nil_append]

theorem retry_phase (empty : s.todo = [])
    (difference : s.changed = true ∨ s.entry ≠ some s.parked) : s.retry.phase < s.phase := by
  cases changed : s.changed
  · have ne := difference.resolve_left (by simp [changed])
    by_cases canonical : s.parked.map Eqn.park = s.parked <;>
      simp [State.retry, State.phase, changed, empty, ne, canonical]
    split <;> decide
  · simp [State.retry, State.phase, changed]

private def turn (s : State n) := s.phase * (s.jobs.length + 1) + s.todo.length

/-- Each nested binding removes an equation, so start a new simulation.
Between removals every fresh head is paid for by a shadow expansion.
Within a fixed shadow state at most two further sweeps are needed. -/
theorem terminates (n : Nat) : WellFounded (fun t s : State n => Step s t) := by
  have wf : WellFounded (fun v w : Shadow n => Worklist.Inspect w v) := by
    have wf' := Worklist.terminates (List.finRange (n+1)) List.mem_finRange
    constructor
    intro w
    have sub (z : Nat × Shadow n) (acc : Acc (fun y x => Worklist.Step x y) z) :
        Acc (fun t s => Worklist.Inspect s t) z.2 := by
      induction acc with
      | intro z _ ih =>
        constructor
        intro t step
        exact ih (z.1,t) (.inspect step)
    exact sub (0,w) (wf'.apply _)
  constructor
  intro s
  generalize len : s.jobs.length = l
  induction l using Nat.strongRecOn generalizing s with
  | ind l outer =>
    obtain ⟨B,w,sim⟩ := initial s
    induction w using wf.induction generalizing s with
    | h w grow =>
      generalize turnEq : turn s = k
      induction k using Nat.strongRecOn generalizing s with
      | ind k idle =>
        constructor
        intro t step
        cases step with
        | erase less => exact outer _ (len ▸ less) _ rfl
        | cross pick asym ok =>
          obtain ⟨v, inspect, sim'⟩ := cross_step sim pick asym ok
          apply grow v inspect _ _ sim'
          rcases pick with h | h <;>
            simpa [State.cross, State.jobs, h, Nat.add_assoc] using len
        | park pick wait _ =>
          have sim' := park_step sim pick wait
          apply idle _ _ _ _ sim' rfl
          · rw [← turnEq]
            unfold turn
            rw [park_phase pick wait]
            simp only [State.park, State.jobs, pick, List.length_append,
              List.length_cons, List.length_nil]
            rw [Nat.add_assoc s.parked.length 1, Nat.add_comm 1]
            omega
          · simpa [State.park, State.jobs, pick, Nat.add_assoc, Nat.add_comm,
              Nat.add_left_comm] using len
        | again empty difference =>
          have later := retry_phase empty difference
          apply idle _ _ _ _ _ rfl
          · rw [← turnEq]
            simp only [turn, State.jobs, State.retry, empty, List.length_append, List.length_nil,
              Nat.zero_add, Nat.add_zero]
            have le := Nat.mul_le_mul_right (s.parked.length + 1) later
            unfold State.retry at le
            rw [Nat.succ_mul] at le
            omega
          · simpa [State.jobs, State.retry, empty] using len
          · refine ⟨sim.names, sim.cover, sim.pays, ?_⟩
            simpa [State.jobs, State.retry, empty] using sim.small

#print axioms balanced
#print axioms stable
#print axioms retry_phase
#print axioms cross_step
#print axioms terminates

end Shape.Rank.Production.EqualityPass
