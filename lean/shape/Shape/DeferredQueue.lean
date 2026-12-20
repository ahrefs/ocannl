import Shape.Deferred

/-!
# Arbitrarily interleaved template requests

The inequality taking a deficit step persists exactly once, with its
new flanks. Its *additional* equality may stay pending through any
number of other steps. A binding rewrites all occurrences, including
those in parked comparisons. No operation duplicates inequalities.
-/

namespace Shape.Rank.Deferred

structure State where
  todo : List Job
  parked : List Job
  passes : Nat

def State.jobs (s : State) := s.todo ++ s.parked

def State.Valid (s : State) (R : Nat → Nat) := ∀ j ∈ s.jobs, j.Holds R

def charge (R : Nat → Nat) (xs : List Job) := (xs.map (·.credit R)).sum

/-- A binding consumes one job. A split produces two from one and
spends at least one unit of charge, hence the coefficient two. -/
def State.budget (s : State) (R : Nat → Nat) :=
  2 * charge R s.jobs + s.jobs.length + s.passes

/-- A loose bound on all steps, allowing the entire queue to wake
even when a single equation is processed. -/
def State.ticks (s : State) (R : Nat → Nat) :=
  s.budget R * s.budget R + s.todo.length

/-- One operation consuming the indicated occurrence. A binding
may orient the equality in either direction. -/
inductive Action (rest : List Job) : Job → List Job → Nat → Prop
  | split {j} (ineq : j.equality = false) (short : j.lhs.width < j.rhs.width) :
      Action rest j (j.request :: j.retry :: rest) j.gap
  | bind {j a b t} (eq : j.equality = true)
      (orient : (a = j.lhs ∧ b = j.rhs) ∨ (a = j.rhs ∧ b = j.lhs))
      (room : a.width + t ≤ b.width) (active : a.head ≠ .closed) (diff : a.head ≠ b.head) :
      Action rest j (rest.map (·.replace a.head (a.residual b t))) 0
  | drop {j} : Action rest j rest 0

/-- Scheduling overapproximation. Any active move can choose even a
stored comparison and redistribute the resulting multiset arbitrarily.
Inert dispatch must shorten the pending queue or spend a pass. The last
argument counts exposed positions, not inserted cache keys. -/
inductive Step (s t : State) : Nat → Prop
  | act {j rest ys k} (pick : s.jobs.Perm (j :: rest)) (doit : Action rest j ys k)
      (put : t.jobs.Perm ys) (same : t.passes = s.passes) : Step s t k
  | park (perm : s.jobs.Perm t.jobs) (same : t.passes = s.passes)
      (less : t.todo.length < s.todo.length) : Step s t 0
  | reopen (perm : s.jobs.Perm t.jobs) (less : t.passes < s.passes) : Step s t 0

private theorem subst_list {R : Nat → Nat} {v : Head} {u : Row} {xs : List Job}
    (bind : v.rank R = u.rank R) (ok : ∀ j ∈ xs, j.Holds R) :
    (∀ j ∈ xs.map (·.replace v u), j.Holds R) ∧
    charge R (xs.map (·.replace v u)) ≤ charge R xs := by
  induction xs with
  | nil => simp
  | cons j js ih =>
    simp only [List.forall_mem_cons] at ok
    obtain ⟨h, cost⟩ := replace_job bind ok.1
    obtain ⟨hs, costs⟩ := ih ok.2
    simp only [List.map_cons, List.forall_mem_cons]
    refine ⟨⟨h, hs⟩, ?_⟩
    simp only [charge, List.map_cons, List.sum_cons] at costs ⊢
    exact Nat.add_le_add cost costs

private theorem active {R : Nat → Nat} {j : Job} {xs ys : List Job} {k : Nat}
    (act : Action xs j ys k) (ok : ∀ b ∈ j :: xs, b.Holds R) :
    (∀ b ∈ ys, b.Holds R) ∧ charge R ys + k ≤ charge R (j :: xs) ∧
    2 * charge R ys + ys.length < 2 * charge R (j :: xs) + (j :: xs).length := by
  simp only [List.forall_mem_cons] at ok
  cases act with
  | split ineq short =>
    obtain ⟨_, _, req, retry, cost⟩ := split ok.1 ineq short
    have pos : 0 < j.gap := Nat.sub_pos_of_lt short
    simp only [List.forall_mem_cons, charge, List.map_cons, List.sum_cons, List.length_cons]
    exact ⟨⟨req, retry, ok.2⟩, by omega, by omega⟩
  | @bind a b _ eq orient room _ _ =>
    have same : a.rank R = b.rank R := by
      rcases orient with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
      · exact ok.1.2 eq
      · exact (ok.1.2 eq).symm
    obtain ⟨h, cost⟩ := subst_list (residual_rank same room) ok.2
    refine ⟨h, ?_⟩
    simp only [charge, List.map_cons, List.sum_cons, List.length_map, List.length_cons] at cost ⊢
    omega
  | drop =>
    refine ⟨ok.2, ?_⟩
    simp only [charge, List.map_cons, List.sum_cons, List.length_cons]
    omega

private theorem progress {s t : State} {R : Nat → Nat} (lt : t.budget R < s.budget R) :
    t.ticks R < s.ticks R := by
  have le : t.todo.length ≤ t.budget R := by
    simp only [State.budget, State.jobs, List.length_append]
    omega
  have sq := Nat.mul_le_mul (Nat.succ_le_of_lt lt) (Nat.succ_le_of_lt lt)
  simp only [Nat.succ_mul, Nat.mul_succ] at sq
  unfold State.ticks
  omega

private theorem charge_perm {xs ys : List Job} (R : Nat → Nat) (p : xs.Perm ys) :
    charge R xs = charge R ys :=
  (p.map (fun j : Job => j.credit R)).sum_nat

theorem accounting {s t : State} {k : Nat} {R : Nat → Nat}
    (ok : s.Valid R) (step : Step s t k) :
    t.Valid R ∧ charge R t.jobs + k ≤ charge R s.jobs ∧ t.ticks R < s.ticks R := by
  cases step with
  | act pick act put same =>
    obtain ⟨h, cost, lt⟩ := active act (fun j hj => ok j (pick.mem_iff.mpr hj))
    refine ⟨fun j hj => h j (put.mem_iff.mp hj), ?_, progress ?_⟩
    · rwa [charge_perm R put,
        charge_perm R pick]
    · unfold State.budget
      rw [charge_perm R put,
        charge_perm R pick,
        put.length_eq, pick.length_eq, same]
      omega
  | park perm same less =>
    have c : charge R s.jobs = charge R t.jobs := charge_perm R perm
    refine ⟨fun j hj => ok j (perm.mem_iff.mpr hj), by omega, ?_⟩
    unfold State.ticks State.budget
    rw [same, c, perm.length_eq]
    omega
  | reopen perm less =>
    have c : charge R s.jobs = charge R t.jobs := charge_perm R perm
    refine ⟨fun j hj => ok j (perm.mem_iff.mpr hj), by omega, progress ?_⟩
    unfold State.budget
    rw [c, perm.length_eq]
    omega

/-- Finite prefixes count dispatches, then total exposure. -/
inductive Run : State → State → Nat → Nat → Prop
  | nil (s) : Run s s 0 0
  | cons {s t u k n d} : Step s t k → Run t u n d → Run s u (n+1) (k+d)

/-- Each template request exposes at least one position, so the bound
on their total exposure also bounds the number of requests, including
repeated requests at the same key. -/
theorem bounds {s u : State} {R : Nat → Nat} {n d : Nat}
    (ok : s.Valid R) (run : Run s u n d) :
    d ≤ charge R s.jobs ∧ n ≤ s.ticks R := by
  induction run with
  | nil => exact ⟨Nat.zero_le _, Nat.zero_le _⟩
  | cons step _ ih =>
    obtain ⟨valid, cost, lt⟩ := accounting ok step
    specialize ih valid
    omega

/-- No assumed fairness, fixed slot count, bound on signed offsets,
or rank-graph consistency test. A rank model of the input is needed. -/
theorem terminates {s : State} {R : Nat → Nat} (h : s.Valid R) :
    Acc (fun t s => ∃ k, Step s t k) s := by
  generalize ht : s.ticks R = n
  induction n using Nat.strongRecOn generalizing s with
  | ind n ih =>
    constructor
    rintro t ⟨k, step⟩
    obtain ⟨ok, _, lt⟩ := accounting h step
    exact ih _ (ht ▸ lt) ok rfl

#print axioms accounting
#print axioms bounds
#print axioms terminates

end Shape.Rank.Deferred
