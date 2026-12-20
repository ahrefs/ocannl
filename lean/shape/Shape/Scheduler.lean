import Shape.Preflight

/-!
# Waking a deferred row queue from dimension inference

The rank machine pays for row rewrites, including deficit requests. Between
such rewrites, dimension propagation may still increase the runnable queue.
A new cap can fan out along many edges. A binding can replay the whole
store. Even a pin replaces one job by another.

Here a dimension epoch has finitely many names and literal atoms. A row
rewrite can introduce a larger epoch. A binding restarts propagation on
the rewritten facts, and a genuinely new fact wakes every parked row.
A deferred inspection must park its row. Row actions can replace the
dimension store arbitrarily, and the rank machine still allows drop.
This gives an upper bound on the possible transitions for studying
termination only. There is no simulation of the production driver or
proof of solution preservation here.
-/

namespace Shape.Rank.Scheduler

/-- Separate name and atom spaces, each embedded in an epoch's finite range.
Exact width one, like other atoms, is distinct from the broadcast top. -/
inductive Term (n : Nat) where
  | var (x : Fin n)
  | atom (d : Fin n)
  | top
  deriving DecidableEq

inductive Task (n : Nat) where
  | eqn (a b : Term n)
  | le (a b : Term n)
  deriving DecidableEq

inductive Fact (n : Nat) where
  | cap (x d : Fin n)
  | edge (x y : Fin n)
  deriving DecidableEq

structure Store (n : Nat) where
  live : List (Fin n)
  seen : List (Fact n)
  todo : List (Task n)
  deriving DecidableEq

variable {n : Nat}

def Fact.task : Fact n → Task n
  | .cap x d => .le (.atom d) (.var x)
  | .edge x y => .le (.var x) (.var y)

/-- Either arrival order of an edge and a cap forwards the cap. -/
def forward : Fact n → Fact n → Option (Task n)
  | .cap x d, .edge y z | .edge y z, .cap x d =>
    if x = y then some (.le (.atom d) (.var z)) else none
  | _, _ => none

def Term.subst (x : Fin n) (v : Term n) : Term n → Term n
  | .var y => if x = y then v else .var y
  | a => a

def Task.subst (x : Fin n) (v : Term n) : Task n → Task n
  | .eqn a b => .eqn (Term.subst x v a) (Term.subst x v b)
  | .le a b => .le (Term.subst x v a) (Term.subst x v b)

inductive Event (n : Nat) where
  | fail
  | consume
  | pin (x : Fin n) (v : Term n)
  | bind (x : Fin n) (v : Term n)
  | insert (f : Fact n)

/-- Compare a job in the current epoch. Two distinct caps force top. -/
def event (seen : List (Fact n)) : Task n → Event n
  | .eqn a b =>
    if a = b then .consume else
    match a, b with
    | .var x, v | v, .var x => .bind x v
    | _, _ => .fail
  | .le _ .top => .consume
  | .le .top (.atom _) => .fail
  | .le .top (.var x) => .pin x .top
  | .le (.var x) (.atom d) => .pin x (.atom d)
  | .le (.atom d) (.atom e) => if d = e then .consume else .fail
  | .le (.var x) (.var y) => if x = y then .consume else .insert (.edge x y)
  | .le (.atom d) (.var x) =>
    if seen.any (fun f => match f with
        | .cap y e => x == y && d != e
        | _ => false) then .pin x .top
    else .insert (.cap x d)

/-- A successful dispatch returns a wake flag and the remaining work.
A binding consumes a live name, substitutes and re-emits even facts
unrelated to the binding. This abstracts away substitution output. -/
def Store.next (s : Store n) : Option (Bool × Store n) :=
  match s.todo with
  | [] => none
  | j :: rest =>
    match event s.seen j with
    | .fail => none
    | .consume => some (false, { s with todo := rest })
    | .pin x v => some (false, { s with todo := .eqn (.var x) v :: rest })
    | .bind x v =>
      if x ∈ s.live then
        some (true, ⟨s.live.erase x, [], (rest ++ s.seen.map Fact.task).map (.subst x v)⟩)
      else none
    | .insert f =>
      if f ∈ s.seen then some (false, { s with todo := rest })
      else some (true, ⟨s.live, f :: s.seen, rest ++ s.seen.filterMap (forward f)⟩)

/-- Missing facts are counted for the proof only. No dispatch scans this
quadratic universe. -/
def missing (seen : List (Fact n)) :=
  let names := List.finRange n
  let all := names.flatMap fun x => names.flatMap fun y => [Fact.edge x y, Fact.cap x y]
  all.filter (fun f => decide (f ∉ seen))

theorem missing_lt {seen : List (Fact n)} {f : Fact n} (new : f ∉ seen) :
    (missing (f :: seen)).length < (missing seen).length := by
  have m : f ∈ missing seen := by
    unfold missing
    simp only [List.mem_filter, decide_eq_true_eq]
    refine ⟨?_, new⟩
    cases f with
    | cap x y | edge x y =>
      exact List.mem_flatMap.mpr ⟨x, List.mem_finRange _, List.mem_flatMap.mpr
        ⟨y, List.mem_finRange _, by simp⟩⟩
  have h : missing (f :: seen) = (missing seen).filter (fun g => decide (g ≠ f)) := by
    unfold missing
    rw [List.filter_filter]
    apply List.filter_congr
    intro g _
    simp
  rw [h, List.length_filter_lt_length_iff_exists]
  exact ⟨f, m, by simp⟩

def Task.cost : Task n → Nat
  | .eqn .. => 1
  | .le .. => 2

def Store.key (s : Store n) :=
  (s.live.length, (missing s.seen).length, (s.todo.map Task.cost).sum)

abbrev DimLt : Nat × Nat × Nat → Nat × Nat × Nat → Prop :=
  Prod.Lex (· < ·) (Prod.Lex (· < ·) (· < ·))

/-- No bound on the fan-out is required. A pin consumes the extra unit of
its inequality before the equality is dispatched. -/
theorem dispatch_lt {s t : Store n} {wake : Bool} (h : s.next = some (wake, t)) :
    DimLt t.key s.key := by
  unfold Store.next at h
  split at h
  · contradiction
  next j rest jobs =>
    split at h
    · contradiction
    · cases h
      exact .right _ (.right _ (by
        simp [jobs]
        cases j <;> simp [Task.cost] <;> omega))
    · rename_i x v pin
      cases h
      have isLe : j.cost = 2 := by
        cases j with
        | le => rfl
        | eqn a b =>
          simp only [event] at pin
          split at pin
          · contradiction
          split at pin <;> contradiction
      exact .right _ (.right _ (by
        simp [jobs, isLe]
        simp [Task.cost]))
    · split at h
      · rename_i mem
        cases h
        exact .left _ _ (by
          rw [List.length_erase_of_mem mem]
          have := List.length_pos_of_mem mem
          omega)
      · contradiction
    · split at h
      · cases h
        exact .right _ (.right _ (by
          simp [jobs]
          cases j <;> simp [Task.cost] <;> omega))
      · rename_i new
        cases h
        exact .right _ (.left _ _ (missing_lt new))

open Deferred (Job Action)

structure State where
  size : Nat
  dims : Store size
  parked : List Job
  todo : List Job
  passes : Nat

/-- The rank projection stores every job as parked, so waking any number of
rows preserves its cost exactly. Runnable rows are counted separately. -/
def State.shadow (s : State) : Deferred.State :=
  ⟨[], s.parked ++ s.todo, s.passes⟩

def State.key (s : State) (R : Nat → Nat) :=
  (s.shadow.ticks R, s.dims.key, s.todo.length)

def State.after (s : State) (wake : Bool) (d : Store s.size) : State :=
  if wake then ⟨s.size, d, [], s.parked ++ s.todo, s.passes⟩
  else { s with dims := d }

theorem after_shadow (s : State) (w : Bool) (d : Store s.size) :
    (s.after w d).shadow = s.shadow := by
  cases w <;> rfl

inductive Status where
  | busy
  | failed
  | blocked
  | drained
  deriving DecidableEq

/-- A blocked queue still owes comparisons. A drained queue can still
carry dimension facts. Neither status certifies a ground solution. Failed
includes a dimension clash or a malformed request to bind a dead name. -/
def State.status (s : State) : Status :=
  if s.dims.next.isSome then .busy
  else if s.dims.todo ≠ [] then .failed
  else if s.todo ≠ [] ∨ s.passes ≠ 0 then .busy
  else if s.parked ≠ [] then .blocked
  else .drained

/-- Either queue may run. Row rewrites and external passes can start any
finite dimension epoch, including one with fresh names. Only a row rewrite
changes the multiset of row jobs. A pass reopens all parked work. -/
inductive Move (s : State) : State → Prop
  | act {j rest ys k t} (pick : s.todo = j :: rest)
      (act : Action (s.parked ++ rest) j ys k)
      (put : (t.parked ++ t.todo).Perm ys) (same : t.passes = s.passes) : Move s t
  | park {j rest} (pick : s.todo = j :: rest) :
      Move s { s with parked := s.parked ++ [j], todo := rest }
  | dim {w d} (take : s.dims.next = some (w, d)) : Move s (s.after w d)
  | pass {r m} (d : Store m) (empty : s.todo = []) (idle : s.dims.todo = [])
      (more : s.passes = r+1) : Move s ⟨m, d, [], s.parked, r⟩

def Step (s t : State) := s.status = .busy ∧ Move s t

theorem progress (s : State) : (∃ t, Step s t) ↔ s.status = .busy := by
  refine ⟨fun ⟨_, h, _⟩ => h, fun busy => ?_⟩
  cases next : s.dims.next with
  | some out => exact ⟨_, busy, .dim next⟩
  | none =>
    have idle : s.dims.todo = [] := by
      by_cases h : s.dims.todo = []
      · exact h
      · simp [State.status, next, h] at busy
    cases pick : s.todo with
    | cons j rest => exact ⟨_, busy, .park pick⟩
    | nil =>
      cases more : s.passes with
      | succ r => exact ⟨_, busy, .pass s.dims pick idle more⟩
      | zero =>
        simp [State.status, next, idle, pick, more] at busy
        split at busy <;> contradiction

abbrev Earlier : Nat × (Nat × Nat × Nat) × Nat → Nat × (Nat × Nat × Nat) × Nat → Prop :=
  Prod.Lex (· < ·) (Prod.Lex DimLt (· < ·))

/-- A row action or an external pass strictly decreases the first coordinate
by deferred accounting. A dimension step lowers the middle triple even if
every row wakes. Parking leaves those four coordinates unchanged. -/
theorem decreases {s t : State} {R : Nat → Nat} (ok : s.shadow.Valid R) (step : Step s t) :
    t.shadow.Valid R ∧ Earlier (t.key R) (s.key R) := by
  cases step.2 with
  | @act j rest ys k t pick act put same =>
    have row : Deferred.Step s.shadow t.shadow k := by
      refine .act ?_ act put same
      simp only [State.shadow, Deferred.State.jobs, List.nil_append, pick]
      exact (List.perm_cons_append_cons j (.refl _)).symm
    obtain ⟨valid, _, lt⟩ := Deferred.accounting ok row
    exact ⟨valid, .left _ _ lt⟩
  | park pick =>
    simp only [State.key, State.shadow, pick, List.append_assoc, List.cons_append,
      List.nil_append, List.length_cons] at ok ⊢
    exact ⟨ok, .right _ (.right _ (Nat.lt_succ_self _))⟩
  | @dim w d take =>
    have lt := dispatch_lt take
    unfold State.key
    rw [after_shadow]
    refine ⟨ok, .right _ (.left _ _ ?_)⟩
    cases w <;> exact lt
  | @pass r m d empty _ more =>
    have row : Deferred.Step s.shadow (State.mk m d [] s.parked r).shadow 0 := by
      refine .reopen ?_ ?_
      · simp [State.shadow, Deferred.State.jobs, empty]
      · simp [State.shadow, more]
    obtain ⟨valid, _, lt⟩ := Deferred.accounting ok row
    exact ⟨valid, .left _ _ lt⟩

theorem terminates {s : State} {R : Nat → Nat} (ok : s.shadow.Valid R) :
    Acc (fun t s => Step s t) s := by
  have wf : WellFounded Earlier :=
    (Prod.lex Nat.lt_wfRel (Prod.lex (Prod.lex Nat.lt_wfRel
      (Prod.lex Nat.lt_wfRel Nat.lt_wfRel)) Nat.lt_wfRel)).wf
  generalize h : s.key R = k
  induction k using wf.induction generalizing s with
  | h k ih =>
    constructor
    intro t step
    obtain ⟨valid, lt⟩ := decreases ok step
    exact ih _ (h ▸ lt) valid rfl

open Preflight (Input graph witness)

def start (xs : List Input) (passes : Nat) (ds : List (Task n)) : State :=
  ⟨n, ⟨List.finRange n, [], ds⟩, [], xs.map Input.job, passes⟩

/-- Reject rank inconsistency before dispatch. A passing rank check buys
termination for this scheduler even when dimension propagation subsequently
fails or the queue blocks. No fairness assumption is needed. -/
theorem dichotomy (xs : List Input) (passes : Nat) (ds : List (Task n)) :
    let s := start xs passes ds
    if Check.accepts (graph xs) then
      s.shadow.Valid (witness xs) ∧ Acc (fun t s => Step s t) s
    else ¬ ∃ R, s.shadow.Valid R := by
  have proj (R) : (start xs passes ds).shadow.Valid R ↔ (Preflight.start xs passes).Valid R := by
    simp [start, State.shadow, Preflight.start, Deferred.State.Valid, Deferred.State.jobs]
  dsimp only
  split
  · rename_i accepts
    have ok := (proj _).mpr (Preflight.checked accepts passes)
    exact ⟨ok, terminates ok⟩
  · rename_i rejected
    rintro ⟨R, valid⟩
    exact rejected (Preflight.least_witness ((proj R).mp valid)).1

#print axioms dispatch_lt
#print axioms progress
#print axioms decreases
#print axioms terminates
#print axioms dichotomy

section Controls

-- Pinning preserves queue length. Only the subsequent equality wakes rows.
private def pin : Store 2 := ⟨[0,1], [.edge 0 1], [.le (.var 0) (.atom 1)]⟩
private def eqn : Store 2 := { pin with todo := [.eqn (.var 0) (.atom 1)] }

example : pin.next = some (false, eqn) := by decide
example : eqn.next = some (true, ⟨[1], [], [.le (.atom 1) (.var 1)]⟩) := by decide

-- Ordinary propagation increases queue length. Late edge insertion also
-- forwards, while replay over an already recorded edge consumes silently.
private def fan : Store 3 :=
  ⟨[0,1,2], [.edge 0 1, .edge 0 2], [.le (.atom 2) (.var 0)]⟩

example : fan.next = some (true, ⟨fan.live, .cap 0 2 :: fan.seen,
    [.le (.atom 2) (.var 1), .le (.atom 2) (.var 2)]⟩) := by decide

private def late : Store 2 :=
  ⟨[0,1], [.cap 0 1], [.le (.var 0) (.var 1)]⟩

example : late.next = some (true, ⟨late.live, .edge 0 1 :: late.seen,
    [.le (.atom 1) (.var 1)]⟩) := by decide

private def duplicate : Store 2 := { late with seen := .edge 0 1 :: late.seen }
example : duplicate.next = some (false, { duplicate with todo := [] }) := by decide

-- A forwarded cap travels around a cycle. The returning duplicate has
-- no wake flag and emits nothing, despite the outgoing edge.
private def back : Store 2 :=
  ⟨[0,1], [.edge 1 0, .edge 0 1, .cap 0 1], [.le (.atom 1) (.var 1)]⟩
private def returned : Store 2 :=
  ⟨back.live, .cap 1 1 :: back.seen, [.le (.atom 1) (.var 0)]⟩

example : back.next = some (true, returned) := by decide
example : returned.next = some (false, { returned with todo := [] }) := by decide

-- The rank shadow of x [5,3] ≈ [3,5] x. Parking, a wakeup after cap
-- forwarding, and another parking can leave a blocked queue. No free
-- retry is possible, even though the rank preflight succeeds.
private def rotation : Input := ⟨⟨some 0, 0, 2⟩, ⟨some 0, 2, 0⟩, true⟩
private def pending : State := ⟨2, late, [], [rotation.job], 0⟩
private def waiting : State := ⟨2, late, [rotation.job], [], 0⟩
private def sent : Store 2 :=
  ⟨late.live, .edge 0 1 :: late.seen, [.le (.atom 1) (.var 1)]⟩
private def received : Store 2 := ⟨late.live, .cap 1 1 :: sent.seen, []⟩
private def stopped : State := ⟨2, received, [rotation.job], [], 0⟩

example : Check.accepts (graph [rotation]) = true := by decide
example : Step pending waiting := ⟨by decide, .park rfl⟩
example : Step waiting (waiting.after true sent) := ⟨by decide, .dim (by decide)⟩
example : (waiting.after true sent).todo = [rotation.job] := by decide
example : Step (waiting.after true sent) (pending.after true received) :=
  ⟨by decide, .dim (s := waiting.after true sent) (w := true) (d := received) (by decide)⟩
example : Step (pending.after true received) stopped := ⟨by decide, .park rfl⟩
example : stopped.status = .blocked := by decide
example : ¬ ∃ t, Step stopped t := by
  rw [progress]
  decide

example : (start [] 0 [Task.le (.atom (0 : Fin 2)) (.atom 1)]).status = .failed := by decide
example : (start [] 0 ([] : List (Task 0))).status = .drained := by decide

end Controls

end Shape.Rank.Scheduler
