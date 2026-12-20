import Shape.GenerationRank

/-!
# Simultaneous suffix restriction at leading markers

When every marker is at the start, a comparison aligns from the end.
Any pointwise decrease that still solves the rank problem preserves
a witness by keeping suffixes. Apply this to the signed rank preflight,
then eliminate all holes in favour of scalar variables. Sharing is
unrestricted and the comparison graph can contain cycles.
-/

namespace Shape.Leading
open Binding GenerationRank

variable {A D R : Type}

def Syntax : Constraint A D R → Prop
  | .same .. | .below .. => True
  | .flat t u | .fits t u | .marked t u => t.left = [] ∧ u.left = []

def Fragment (cs : Store A D R) := ∀ c ∈ cs, Syntax c

def Leads (g : Val A D R) := ∀ x, (g.row x).left = []

def cut (n : R → Nat) (g : Val A D R) : Val A D R :=
  ⟨g.dim, fun x => ⟨[], ((g.row x).right.reverse.take (n x)).reverse⟩⟩

private theorem check_take {x y : Caps.Word A} {m n : Nat} (le : n ≤ m)
    (ok : Caps.checks x y) : Caps.checks (x.take m) (y.take n) := by
  induction n generalizing x y m with
  | zero => simp [Caps.checks]
  | succ n ih =>
    cases m with
    | zero => omega
    | succ m =>
      cases y with
      | nil => simp [Caps.checks]
      | cons b y =>
        cases x with
        | nil => cases ok
        | cons a x => exact ⟨ok.1, ih (by omega) ok.2⟩

private theorem left {g : Val A D R} (lead : Leads g) {t : Term A D R}
    (h : t.left = []) : (t.eval g).left = [] := by
  obtain ⟨l, _ | x, r⟩ := t <;> simp [Term.eval, lead _, show l = [] from h]

private theorem rev {g : Val A D R} (n : R → Nat) (t : Term A D R)
    (h : t.left = []) :
    (t.eval (cut n g)).right.reverse = (t.eval g).right.reverse.take (size n t) := by
  obtain ⟨l, _ | x, r⟩ := t <;> simp [Term.eval, cut, size, show l = [] from h,
    List.take_append, List.take_of_length_le, Val.axis]

private theorem len {g : Val A D R} (lead : Leads g) (n : R → Nat) (t : Term A D R)
    (h : t.left = []) (bound : ∀ x ∈ t.hole.toList, n x ≤ lengths g x) :
    (t.eval (cut n g)).right.length = size n t := by
  obtain ⟨l, _ | x, r⟩ := t
  · simp [Term.eval, cut, size, show l = [] from h]
  · have le : n x ≤ (g.row x).right.length := by
      simpa [lengths, Row.flat, lead x] using bound x (by simp)
    simp [Term.eval, cut, size, show l = [] from h, Nat.min_eq_left le]

private theorem trimEq {g : Val A D R} (lead : Leads g) (n : R → Nat)
    {t u : Term A D R} (ht : t.left = []) (hu : u.left = [])
    (eq : (t.eval g).flat = (u.eval g).flat) (r : size n t = size n u) :
    t.eval (cut n g) = u.eval (cut n g) := by
  have lead' : Leads (cut n g) := fun _ => rfl
  simp only [Row.flat, left lead ht, left lead hu, List.nil_append] at eq
  have same : (t.eval (cut n g)).right.reverse = (u.eval (cut n g)).right.reverse := by
    rw [rev n t ht, rev n u hu, eq, r]
  rw [marked_iff]
  simp [Row.flat, left lead' ht, left lead' hu, List.reverse_inj.mp same]

/-- The same scalar assignment works after any simultaneous rank decrease
that respects the rank constraints. Only occurring names need bounds. -/
theorem restrict {cs : Store A D R} {g : Val A D R} {n : R → Nat}
    (frag : Fragment cs) (lead : Leads g) (ok : Models g cs) (r : ranks cs n)
    (bound : ∀ x ∈ cs.flatMap Decision.holes, n x ≤ lengths g x) :
    Models (cut n g) cs := by
  intro c mem
  have small : ∀ x ∈ Decision.holes c, n x ≤ lengths g x :=
    fun x h => bound x (List.mem_flatMap.mpr ⟨c, mem, h⟩)
  have p := ok c mem
  have q := r c mem
  have l := frag c mem
  cases c with
  | same | below => exact p
  | flat t u => exact congrArg Row.flat (trimEq lead n l.1 l.2 p q)
  | marked t u => exact trimEq lead n l.1 l.2 (congrArg Row.flat p) q
  | fits t u =>
    have lead' : Leads (cut n g) := fun _ => rfl
    simp only [Decision.holes, List.forall_mem_append] at small
    simp only [Constraint.holds, Caps.fits_iff, Row.flat, left lead l.1, left lead l.2,
      List.nil_append] at p
    simp only [Constraint.holds, Caps.fits_iff, Row.flat, left lead' l.1, left lead' l.2,
      List.nil_append, List.length_nil, Nat.zero_add, len lead n t l.1 small.1,
      len lead n u l.2 small.2, rev n t l.1, rev n u l.2]
    exact ⟨q, by simp [Caps.checks], check_take q p.2.2⟩

variable [DecidableEq R]

def minimum (cs : Store A D R) : R → Nat :=
  Rank.Preflight.witness (inputs cs) ∘ index cs

/-- The same leading assignment can be restricted to the preflight
ranks simultaneously. In particular the ranks are attainable, even
on a cyclic graph, if there is any leading witness. -/
theorem minimum_model {cs : Store A D R} {g : Val A D R}
    (frag : Fragment cs) (lead : Leads g) (ok : Models g cs) :
    Models (cut (minimum cs) g) cs ∧
      ∀ x ∈ cs.flatMap Decision.holes, lengths (cut (minimum cs) g) x = minimum cs x := by
  have yes := (check_iff cs).mpr ⟨_, necessary ok⟩
  refine ⟨restrict frag lead ok (witness_ranks yes) (fun _ h => lower_bound ok h), ?_⟩
  intro x h
  have le : minimum cs x ≤ (g.row x).right.length := by
    simpa only [minimum, Function.comp_apply, Row.flat, lead x, List.nil_append] using lower_bound ok h
  simp [lengths, Row.flat, cut, Nat.min_eq_left le]

#print axioms restrict
#print axioms minimum_model

end Shape.Leading
