import Std

/-!
# Ordered retries during a stationary solver epoch

A job produces a list of residual jobs. This file assumes that each job
keeps producing that same ordered list throughout the epoch. A symbol can
represent an equivalence class only if emission respects that equivalence.
The input here is a list, so repeated residuals count.
-/

namespace Shape.Epoch

variable {α : Type} (emit : α → List α)

def step (xs : List α) := xs.flatMap emit

/-- Production accumulates each batch on the left, then reverses once. -/
theorem fold_order (raw : α → List α) (jobs acc : List α) :
    (jobs.foldl (fun r a => raw a ++ r) acc).reverse =
      acc.reverse ++ step (fun a => (raw a).reverse) jobs := by
  induction jobs generalizing acc with
  | nil => simp [step]
  | cons x xs ih =>
    rw [List.foldl_cons, ih]
    simp [step]

def run : Nat → List α → List α
  | 0, xs => xs
  | n+1, xs => run n (step emit xs)

theorem run_last (n : Nat) (xs : List α) :
    run emit (n+1) xs = step emit (run emit n xs) := by
  induction n generalizing xs with
  | zero => rfl
  | succ n ih => exact ih (step emit xs)

theorem run_append (n : Nat) (xs ys : List α) :
    run emit n (xs ++ ys) = run emit n xs ++ run emit n ys := by
  induction n generalizing xs ys with
  | zero => rfl
  | succ n ih =>
    simp only [run, step, List.flatMap_append]
    apply ih

/-- This is a sufficient condition for the ordered equality test. -/
def Stable (n : Nat) (xs : List α) := run emit (n+1) xs = run emit n xs

theorem word_stable {n : Nat} {xs : List α}
    (each : ∀ x ∈ xs, Stable emit n [x]) : Stable emit n xs := by
  induction xs with
  | nil =>
    simp only [Stable, run, step, List.flatMap_nil]
  | cons x xs ih =>
    have head := each x (by simp)
    have tail := ih (fun y hy => each y (by simp [hy]))
    unfold Stable at *
    change run emit _ ([x] ++ xs) = run emit _ ([x] ++ xs)
    rw [run_append, run_append, head, tail]

/-- Two ways to certify a job. A retained job can have transient
neighbours on either side. A replaced job can have persistent children
provided their own ordered words settle one round earlier. -/
inductive Certificate : Nat → α → Prop where
  | retain {n x l r} (rule : emit x = l ++ [x] ++ r)
      (left : run emit n l = []) (right : run emit n r = []) :
      Certificate n x
  | replace {n x} (child : ∀ y ∈ emit x, Certificate n y) :
      Certificate (n+1) x

theorem certified {n : Nat} {xs : List α}
    (certs : ∀ x ∈ xs, Certificate emit n x) :
    Stable emit n xs := by
  apply word_stable
  intro x hx
  have cert := certs x hx
  clear certs hx
  induction cert with
  | retain rule left right =>
    simp only [Stable, run, step, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, rule, run_append, left, right, List.nil_append]
  | replace _ ih =>
    change run emit _ (step emit [_]) = run emit _ (step emit [_])
    simpa [Stable, step] using word_stable emit ih

private theorem retained {x : α} (fixed : emit x = [x]) (n : Nat) :
    Certificate emit n x := by
  have dead : run emit n [] = [] := by
    induction n with
    | zero => rfl
    | succ n ih => simpa [run, step] using ih
  exact Certificate.retain fixed dead dead

/-- The corrected sum and shifted traces issue the overlap once and
retry the unmatched middle. An unresolved equation may persist. -/
theorem factored {row i middle eq normal : α}
    (split : emit row = [i, middle])
    (retry : emit middle = [middle])
    (compare : emit i = [eq])
    (reduce : emit eq = [normal])
    (wait : emit normal = [normal]) :
    Stable emit 3 [row] := by
  apply certified
  simp only [List.mem_singleton, forall_eq]
  apply Certificate.replace
  rw [split]
  simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]
  refine ⟨Certificate.replace ?_, retained emit retry 2⟩
  rw [compare]
  simp only [List.mem_singleton, forall_eq]
  apply Certificate.replace
  rw [reduce]
  simp only [List.mem_singleton, forall_eq]
  exact retained emit wait 0

/-- gh-ocannl-2986. If the stationary suffix produces an extra copy of a
persistent job, every pass adds one occurrence. The job can be an old
constraint, so no variable or distinct constraint needs to be allocated. -/
theorem growing {x : α} {q : List α}
    (repeatJob : emit x = [x]) (spawn : step emit q = x :: q) (n : Nat) :
    run emit n q = List.replicate n x ++ q := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have aux : run emit n [x] = [x] := by
      clear ih
      induction n with
      | zero => rfl
      | succ n ih => rw [run_last, ih]; simp [step, repeatJob]
    rw [run, spawn, show x :: q = [x] ++ q by rfl, run_append, aux, ih,
        List.replicate_succ]
    rfl

theorem never_stable {x : α} {q : List α}
    (repeatJob : emit x = [x]) (spawn : step emit q = x :: q) (n : Nat) :
    ¬ Stable emit n q := by
  intro eq
  have h := congrArg List.length eq
  rw [growing emit repeatJob spawn, growing emit repeatJob spawn,
      List.length_append, List.length_append, List.length_replicate, List.length_replicate] at h
  exact Nat.succ_ne_self n (Nat.add_right_cancel h)

#print axioms fold_order
#print axioms certified
#print axioms factored
#print axioms growing
#print axioms never_stable

end Shape.Epoch
