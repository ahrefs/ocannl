import Shape.Preflight

/-!
# Checked schedules for deferred templates

Choose the first deficit or nested oriented binding. Append emitted
requests behind the old jobs. This exercises queue interleavings in
`Deferred.Step`, not the complete OCaml scheduling policy.
-/

namespace Shape.Rank.Deferred.Controls
open Preflight Check

def ready (j : Job) := decide
  ((j.equality = false ∧ j.lhs.width < j.rhs.width) ∨
   (j.equality = true ∧ j.lhs.beg ≤ j.rhs.beg ∧ j.lhs.tail ≤ j.rhs.tail ∧
     j.lhs.head ≠ .closed ∧ j.lhs.head ≠ j.rhs.head))

def pending (xs : List Job) : State := ⟨xs, [], 0⟩

structure Prefix (xs : List Job) where
  remaining : List Job
  steps : Nat
  exposed : Nat
  keys : List Head
  valid : Run (pending xs) (pending remaining) steps exposed

def empty (xs : List Job) : Prefix xs := ⟨xs, 0, 0, [], .nil _⟩

def play (xs : List Job) : Nat → Prefix xs
  | 0 => empty xs
  | n+1 =>
    match found : xs.find? ready with
    | none => empty xs
    | some j =>
      let rest := xs.erase j
      have pick : (pending xs).jobs.Perm (j :: rest) := by
        simpa [pending, State.jobs] using List.perm_cons_erase (List.mem_of_find?_eq_some found)
      have ok := of_decide_eq_true (show ready j = true from List.find?_some found)
      if q : j.equality = false then
        let next := rest ++ [j.request, j.retry]
        have short := (ok.resolve_right (fun he => by simp [q] at he)).2
        have put : (pending next).jobs.Perm (j.request :: j.retry :: rest) := by
          simpa [pending, next, State.jobs] using List.perm_append_comm (l₁ := rest)
            (l₂ := [j.request, j.retry])
        have step : Step (pending xs) (pending next) j.gap :=
          .act pick (.split q short) put rfl
        let out := play next n
        ⟨out.remaining, out.steps+1, j.gap+out.exposed, j.key :: out.keys, .cons step out.valid⟩
      else
        let t := j.rhs.tail - j.lhs.tail
        let next := rest.map (·.replace j.lhs.head (j.lhs.residual j.rhs t))
        have bind := ok.resolve_left (fun h => q h.1)
        have room : j.lhs.width + t ≤ j.rhs.width := by
          simp only [Row.width, t]
          omega
        have step : Step (pending xs) (pending next) 0 :=
          .act pick (.bind bind.1 (.inl ⟨rfl,rfl⟩) room bind.2.2.2.1 bind.2.2.2.2)
            (by simp [pending, State.jobs, next]) rfl
        let out := play next n
        ⟨out.remaining, out.steps+1, 0+out.exposed, out.keys, .cons step out.valid⟩

def run (js : List Input) :=
  play (start js 0).jobs ((start js 0).budget (witness js))

def summary (js : List Input) :=
  let r := run js
  (charge (witness js) (start js 0).jobs, r.exposed, r.keys.eraseDups.length)

/-- In `test_row_crossed_templates.ml`, each four-tuple denotes (leading
and trailing result lengths, leading and trailing operand lengths). -/
private def siblings : List Input :=
  [(1,0,0,2), (2,0,1,2), (0,1,2,0), (0,2,2,1), (0,0,0,1), (0,0,1,0)].zipIdx.map
    fun ((l,r,u,v),i) => ⟨⟨some 0,l,r⟩, ⟨some (i+1),u,v⟩, false⟩

private def alias (early : Bool) : List Input :=
  let eq : Input := ⟨⟨some 0,0,0⟩, ⟨some 1,0,0⟩, true⟩
  let js : List Input :=
    [⟨⟨some 0,0,0⟩, ⟨some 2,0,1⟩, false⟩,
     ⟨⟨some 1,0,0⟩, ⟨some 3,0,1⟩, false⟩]
  if early then eq :: js else js ++ [eq]

def stairs (n : Nat) : List Input :=
  (List.range n).map fun i => ⟨⟨some i,0,0⟩, ⟨some (i+1),0,1⟩, false⟩

example : summary siblings = (6,6,4) := by decide
example : summary (alias true) = (2,2,1) := by decide
example : summary (alias false) = (2,2,2) := by decide
example : summary (stairs 3) = (6,6,6) := by decide
example : summary (stairs 5) = (15,15,15) := by decide

theorem stairs_model (n : Nat) :
    (start (stairs n) 0).Valid (fun i => n-i) := by
  simp [State.Valid, start, State.jobs, stairs, Input.job, Job.Holds, Side.row,
    Row.rank, Row.width, Head.rank]
  omega

theorem lower {R : Nat → Nat} {n : Nat} (ok : (start (stairs n) 0).Valid R) (i : Nat) :
    n-i ≤ R i := by
  simp [State.Valid, start, State.jobs, stairs, Input.job, Job.Holds, Side.row,
    Row.rank, Row.width, Head.rank] at ok
  generalize e : n-i = k
  induction k generalizing i with
  | zero => omega
  | succ k ih =>
    have lt : i < n := by omega
    have := ok i lt
    have := ih (i+1) (by omega)
    omega

theorem stairs_witness (n i : Nat) : witness (stairs n) i = n-i := by
  obtain ⟨yes,le⟩ := least_witness (stairs_model n)
  exact Nat.le_antisymm (le i) (lower (checked yes 0) i)

theorem stairs_cost (n : Nat) :
    2 * charge (witness (stairs n)) (start (stairs n) 0).jobs = n * (n+1) := by
  rw [show witness (stairs n) = (fun i => n-i) from funext (stairs_witness n)]
  simp [charge, stairs, start, State.jobs, Input.job, Job.credit, Side.row, Head.rank, Function.comp_def]
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.mul_succ] at ih
    simp [List.range_succ_eq_map, Function.comp_def, Nat.succ_mul, Nat.mul_succ]
    omega

theorem stairs_bound {n m d : Nat} {u : State}
    (r : Run (start (stairs n) 0) u m d) : 2 * d ≤ n * (n+1) := by
  have ok := checked (least_witness (stairs_model n)).1 0
  rw [← stairs_cost]
  exact Nat.mul_le_mul_left _ (bounds ok r).1

-- A crossing creates a new head despite zero inequality credit.
-- [2].<a> = <b>.[2,2,2] binds a := <fresh>.[2,2].
-- Keep the common suffix as context on the balanced equation.
private def cross : Job := ⟨⟨.root 0,1,0⟩, ⟨.root 1,0,3⟩, true⟩

private def balanced : Job :=
  ⟨⟨.fresh 0 (.root 0) 2,1,2⟩, ⟨.root 1,0,3⟩, true⟩

example : Step (pending [cross]) (pending [balanced]) 0 :=
  .act (j := cross) (rest := []) (.refl _)
    (.cross 0 false rfl (.inl ⟨rfl, rfl⟩) (by decide) (by decide) (by decide))
    (.refl _) rfl

private def ranks (i : Nat) := if i = 0 then 2 else 0

example : cross.Holds ranks ∧ balanced.Holds ranks ∧
    charge ranks [cross] = 0 ∧ charge ranks [balanced] = 0 ∧
    work ranks [cross] = 2 ∧ work ranks [balanced] = 0 := by
  simp [cross, balanced, Job.Holds, Row.rank, Row.width, Head.rank,
    ranks, charge, Job.credit, work, Job.work]

-- Start at the last inequality and bind immediately. The next request
-- then exposes two positions at once, and so on up the staircase.
private def plain (n : Nat) := (start (stairs n) 0).jobs

private def top (n k : Nat) (h : Head) : Job :=
  ⟨⟨.root n, 0, 0⟩, ⟨h, 0, k+1⟩, false⟩

private def chain (k : Nat) (h : Head) : Nat → List Job
  | 0 => []
  | n+1 => top n k h :: plain n

private theorem unroll (n : Nat) :
    plain (n+1) = plain n ++ [top n 0 (.root (n+1))] := by
  simp [plain, State.jobs, start, stairs, List.range_succ, top, Input.job, Side.row]

private theorem first (n : Nat) : (plain n).Perm (chain 0 (.root n) n) := by
  cases n with
  | zero => exact .refl _
  | succ n =>
    rw [unroll]
    exact List.perm_append_comm

private theorem untouched (n : Nat) (u : Row) (m : Nat) (lt : n < m) :
    (plain n).map (·.replace (.root m) u) = plain n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have ne₁ : n ≠ m := by omega
    have ne₂ : n+1 ≠ m := by omega
    rw [unroll, List.map_append, ih (by omega)]
    simp [top, Job.replace, Row.replace, ne₁, ne₂]

private theorem advance (n k : Nat) (h : Head) :
    ((plain n).map (·.replace (.root n) ⟨h,0,k⟩)).Perm (chain k h n) := by
  cases n with
  | zero => exact .refl _
  | succ n =>
    rw [unroll, List.map_append, untouched _ _ _ (by omega)]
    simp [chain, top, Job.replace, Row.replace, Nat.add_comm]

private theorem consume (n k : Nat) (h : Head) (s : State) (zero : s.passes = 0)
    (pick : s.jobs.Perm (chain k h n)) :
    ∃ m d u, Run s u m d ∧ 2 * d = n * (n+1+2*k) := by
  induction n generalizing k h s with
  | zero => exact ⟨_, _, _, .nil _, by simp⟩
  | succ n ih =>
    let j := top n k h
    let x := pending (j.request :: j.retry :: plain n)
    have issue : Step s x j.gap :=
      .act (rest := plain n) (j := j) pick
        (.split (j := j) rfl (by simp [j, top, Row.width])) (by simp [x, pending, State.jobs]) zero.symm
    let a := j.request.lhs
    let b := j.request.rhs
    let u := a.residual b (k+1)
    have shape : u = ⟨j.key, 0, k+1⟩ := by
      simp [u, a, b, j, top, Job.request, Row.residual, Job.template, Job.gap, Row.width]
    let y := pending ((j.retry :: plain n).map (·.replace a.head u))
    have bind : Step x y 0 := by
      have room : a.width + (k+1) ≤ b.width := by
        simp [a, b, j, top, Job.request, Job.template, Job.gap, Row.width]
      exact .act (rest := j.retry :: plain n) (j := j.request) (by simp [x, pending, State.jobs])
        (.bind rfl (.inl ⟨rfl,rfl⟩) room (by simp [j,top,Job.request])
          (by simp [j,top,Job.request,Job.template,Job.key]))
        (by simp [y, pending, State.jobs, u, a, b]) rfl
    let z := pending ((plain n).map (·.replace a.head u))
    have drop : Step y z 0 :=
      .act (j := j.retry.replace a.head u) (rest := z.todo) (by simp [y, z, pending, State.jobs])
        .drop (by simp [z,pending,State.jobs]) rfl
    have next : z.jobs.Perm (chain (k+1) j.key n) := by
      simp only [z, pending, State.jobs, List.append_nil, shape]
      exact advance n (k+1) j.key
    obtain ⟨m,d,w,r,e⟩ := ih (k+1) j.key z rfl next
    refine ⟨_, _, _, .cons issue (.cons bind (.cons drop r)), ?_⟩
    rw [show j.gap = k+1 by simp [j, top, Job.gap, Row.width]]
    simp only [Nat.succ_mul, Nat.mul_add, Nat.mul_one] at e ⊢
    omega

theorem attainable (n : Nat) :
    ∃ m d u, Run (start (stairs n) 0) u m d ∧ 2 * d = n * (n+1) := by
  simpa using consume n 0 (.root n) (start (stairs n) 0) rfl (first n)

#print axioms stairs_bound
#print axioms attainable

end Shape.Rank.Deferred.Controls
