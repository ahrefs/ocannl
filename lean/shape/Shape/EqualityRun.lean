import Shape.EqualityPass

/-!
# Executing the open-equation projection

All flank letters are copies of the same literal. Process equalities in
order, retaining balanced rotations in that order. This interpreter reads
the two flank lengths at each occurrence, not a supplied growth trace.
It uses eager substitution and keeps all observed edges. The guard
checks one copy of each distinct edge.
-/

namespace Shape.Rank.Production.EqualityPass
open Worklist (Edge)

variable {n : Nat}

inductive Halt where
  | fixed
  | occurs
  | cycle
  deriving Repr, DecidableEq

inductive Tick (s : State n) where
  | halt (reason : Halt)
  | next (t : State n) (fresh : Nat) (step : Step s t)

def State.retire (s : State n) (rest : List (Eqn n)) : State n :=
  {s with todo := rest}

/-- A nested open binding removes the job. Substitute the residual
prefix and suffix around the surviving slot in both queues. -/
def State.bind (s : State n) (e : Eqn n) (rest : List (Eqn n)) : State n :=
  let u := Side.mk e.b.slot (e.b.left - e.a.left) (e.b.right - e.a.right)
  let subst := Eqn.subst e.a.slot u
  {s with
    name := fun i => if i = e.a.slot then s.name e.b.slot else s.name i
    edges := ⟨s.name e.a.slot, s.name e.b.slot, u.width⟩ :: s.edges
    parked := s.parked.map subst
    todo := rest.map subst
    changed := true}

theorem size_of_binding {e : Eqn n} (left : e.a.left ≤ e.b.left)
    (right : e.a.right ≤ e.b.right) :
    (Side.mk e.b.slot (e.b.left - e.a.left) (e.b.right - e.a.right)).width = e.gap := by
  simp only [Side.width, Eqn.gap]
  omega

/-- Having oriented the shorter side first, a non-crossing pair always
permits the nested binding, even with exactly equal totals. -/
theorem nested {e : Eqn n} (short : e.a.width ≤ e.b.width) (nc : ¬ e.crossed) :
    e.a.left ≤ e.b.left ∧ e.a.right ≤ e.b.right := by
  unfold Eqn.crossed at nc
  unfold Side.width at short
  omega

instance (e : Eqn n) : Decidable e.crossed := by unfold Eqn.crossed; infer_instance
local instance : DecidableEq Edge := by
  rintro ⟨a, b, k⟩ ⟨x, y, w⟩
  simp only [Edge.mk.injEq]
  infer_instance

/-- Keep duplicate edges for observation, but avoid replaying the same
potential repairs for every occurrence and every refresh. Only feasibility
is observed, so the retained copy of a repeated edge is immaterial. -/
theorem distinct_ready (s : State n) :
    (replay s.edges.eraseDups).isSome = true ↔ s.ready := by
  unfold State.ready
  rw [rank_iff, rank_iff]
  simp only [List.mem_eraseDups]

instance (s : State n) : Decidable s.ready :=
  decidable_of_iff _ (distinct_ready s)

def directed (s : State n) (fresh : Nat) (e : Eqn n) (rest : List (Eqn n))
    (pick : s.todo = e :: rest ∨ (s.todo = e.flip :: rest ∧ e.a.width < e.b.width))
    (diff : e.a.slot ≠ e.b.slot) (short : e.a.width ≤ e.b.width) : Tick s :=
  if cross : e.crossed then
    if lt : e.a.width < e.b.width then
      if ok : (s.cross e rest fresh).ready then
        .next _ (fresh+1) (.cross (pick.imp_right And.left) ⟨cross, diff, lt⟩ ok)
      else .halt .cycle
    else
      have eq := pick.resolve_right (fun h => lt h.2)
      have wait : e.waits := by
        unfold Eqn.crossed at cross
        unfold Eqn.waits
        omega
      if ok : (s.park e rest).ready then .next _ fresh (.park eq wait ok)
      else .halt .cycle
  else if (s.bind e rest).ready then
    .next (s.bind e rest) fresh (.erase (by
      rcases pick with h | ⟨h,_⟩ <;> simp [State.jobs, State.bind, h]))
  else .halt .cycle

def dispatch (s : State n) (fresh : Nat) : Tick s :=
  match pick : s.todo with
  | [] =>
    if s.parked = [] then .halt .fixed
    else if diff : s.changed = true ∨ s.entry ≠ some s.parked then
      .next _ fresh (.again pick diff)
    else .halt .fixed
  | e :: rest =>
    if same : e.a.slot = e.b.slot then
      if widths : e.a.width = e.b.width then
        if lead : e.a.left = e.b.left then
          .next (s.retire rest) fresh (.erase (by simp [State.jobs, State.retire, pick]))
        else if ok : (s.park e rest).ready then .next _ fresh (.park pick ⟨widths,lead⟩ ok)
        else .halt .cycle
      else .halt .occurs
    else if short : e.a.width ≤ e.b.width then
      directed s fresh e rest (.inl pick) same short
    else
      directed s fresh e.flip rest (.inr ⟨pick, Nat.lt_of_not_le short⟩)
        (Ne.symm same) (Nat.le_of_not_le short)

structure Result (n : Nat) where
  reason : Halt
  residual : List (Eqn n)
  /-- Accepted complete dispatches only, before any failing dispatch. -/
  edges : List Edge
  /-- The first unconsumed id in the same prefix. -/
  fresh : Nat
  deriving Repr

local instance : WellFoundedRelation (State n) := ⟨fun t s => Step s t, terminates n⟩

def run (s : State n) (fresh : Nat) : Result n :=
  match dispatch s fresh with
  | .halt reason => ⟨reason, s.jobs, s.edges, fresh⟩
  | .next t next _ => run t next
termination_by s
decreasing_by assumption

/-- Allow an initial refresh even for unchanged widths. The actual row
records can acquire combined provenance on their first dispatch. -/
def solve (xs : List (Eqn n)) : Result n :=
  run ⟨Fin.val, [], [], xs, none, false⟩ (n+1)

#print axioms distinct_ready
#print axioms nested
#print axioms run

private def cycle : List (Eqn 1) :=
  [⟨⟨0,1,0⟩, ⟨1,0,2⟩⟩, ⟨⟨1,1,0⟩, ⟨0,0,2⟩⟩]

private def sibling : List (Eqn 2) :=
  [⟨⟨0,0,0⟩, ⟨1,1,0⟩⟩, ⟨⟨0,0,0⟩, ⟨2,0,1⟩⟩]

-- The second dispatch fails. Each crossing is checked as a unit, so
-- the returned graph describes the first completed dispatch.
#guard (solve cycle).reason == .cycle
#guard (solve cycle).edges.length == 3
#guard (solve sibling).reason == .fixed
#guard (solve sibling).residual == [⟨⟨1,1,0⟩, ⟨2,0,1⟩⟩]

-- Flipping the equation or the side with the larger surplus still
-- allocates one fresh head and leaves exactly one parked equation.
private def turns : List (Eqn 1) :=
  [⟨⟨0,2,0⟩, ⟨1,0,1⟩⟩, ⟨⟨1,0,1⟩, ⟨0,2,0⟩⟩,
   ⟨⟨0,1,0⟩, ⟨1,0,2⟩⟩, ⟨⟨1,0,2⟩, ⟨0,1,0⟩⟩]

#guard turns.all (fun e =>
  let r := solve [e]
  r.reason == .fixed && r.fresh == 3 && r.residual == [⟨⟨0,1,0⟩, ⟨1,0,1⟩⟩])

-- Each occurrence contributes two edges on the initial sweep and on
-- the refresh. All copies remain visible, including duplicate zero edges.
#guard (let e : Eqn 1 := ⟨⟨0,1,0⟩, ⟨1,0,1⟩⟩
        let r := solve (List.replicate 128 e)
        r.reason == .fixed && r.edges.length == 512 &&
          r.edges.eraseDups.length == 2 && r.residual == List.replicate 128 e)

-- Same-head rotation is a genuine residual. An unequal width fails.
#guard (solve (n := 0) [⟨⟨0,1,0⟩, ⟨0,0,1⟩⟩]).residual.length == 1
#guard (solve (n := 0) [⟨⟨0,1,0⟩, ⟨0,0,2⟩⟩]).reason == .occurs

end Shape.Rank.Production.EqualityPass
