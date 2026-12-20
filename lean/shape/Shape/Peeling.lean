import Shape.Binding

/-!
# Removing paired outer flanks from a deferred row comparison

Emit each paired dimension inequality once and retain the smaller row
comparison. These are independent store entries, so later substitutions
must reach both. The two holes may coincide, differ or already be closed.
-/

namespace Shape.Peeling

open Binding
open Caps (Word checks fits)

variable {A D R E S : Type}

private theorem checks_split (x y l r : Word A) (len : x.length = y.length) :
    checks (x ++ l) (y ++ r) ↔ checks x y ∧ checks l r := by
  induction x generalizing y with
  | nil => cases y <;> simp_all [checks]
  | cons a x ih =>
    cases y with
    | nil => simp at len
    | cons b y =>
      simp only [List.length_cons, Nat.succ.injEq] at len
      simp [checks, ih y len, and_assoc]

/-- Strip the same number of axes at each end of the *flat* result
and the marked operand. Padding inside the operand is unchanged. -/
theorem fits_split (c l r a b u v : Word A)
    (front : a.length = u.length) (back : b.length = v.length) :
    fits (a ++ c ++ b) (u ++ l) (r ++ v) ↔ fits c l r ∧ checks a u ∧ checks b v := by
  have rank : (u ++ l).length + (r ++ v).length ≤ (a ++ c ++ b).length ↔
      l.length + r.length ≤ c.length := by
    simp only [List.length_append]
    omega
  have gap : (a ++ c ++ b).length - ((u ++ l).length + (r ++ v).length) =
      c.length - (l.length + r.length) := by
    simp only [List.length_append]
    omega
  unfold fits
  rw [rank, gap]
  by_cases len : l.length + r.length ≤ c.length
  · let m := l ++ List.replicate (c.length - (l.length + r.length)) none ++ r
    have same : c.length = m.length := by
      simp only [m, List.length_append, List.length_replicate]
      omega
    have eq : u ++ l ++ List.replicate (c.length - (l.length + r.length)) none ++ (r ++ v) =
        u ++ (m ++ v) := by simp [m, List.append_assoc]
    rw [eq, List.append_assoc, checks_split a u _ _ front, checks_split c m _ _ same]
    simp only [m, and_assoc, and_left_comm]
  · simp [len]

/-- Keep scalar checks as syntax even if their value is presently unknown. -/
def pairs (x y : List (Dim A D)) : Store A D R := List.zipWith Constraint.below x y

private theorem pairs_iff (g : Val A D R) (x y : List (Dim A D))
    (len : x.length = y.length) :
    Models g (pairs x y) ↔ checks (x.map g.axis) (y.map g.axis) := by
  induction x generalizing y with
  | nil => cases y <;> simp_all [pairs, checks, Models]
  | cons a x ih =>
    cases y with
    | nil => simp at len
    | cons b y =>
      simp only [List.length_cons, Nat.succ.injEq] at len
      unfold pairs at *
      simp [checks, Constraint.holds, ih y len]

def wrap (a : List (Dim A D)) (t : Term A D R) (b : List (Dim A D)) : Term A D R :=
  ⟨a ++ t.left, t.hole, t.right ++ b⟩

private theorem wrap_eval (a b : List (Dim A D)) (t : Term A D R) (g : Val A D R) :
    (wrap a t b).eval g =
    ⟨a.map g.axis ++ (t.eval g).left, (t.eval g).right ++ b.map g.axis⟩ := by
  simp [wrap, Term.eval, List.append_assoc]

private theorem models_append (g : Val A D R) (cs ds : Store A D R) :
    Models g (cs ++ ds) ↔ Models g cs ∧ Models g ds := by
  simp [Models, or_imp, forall_and]

/-- Factor any equal-length outer blocks. No alignment between the two
markers, restriction on ranks, or distinctness of holes is needed. -/
theorem factor (g : Val A D R) (t w : Term A D R) (a b u v : List (Dim A D))
    (front : a.length = u.length) (back : b.length = v.length) :
    (Constraint.fits (wrap a t b) (wrap u w v)).holds g ↔
    Models g (.fits t w :: (pairs a u ++ pairs b v)) := by
  rw [models_cons, models_append, pairs_iff _ _ _ front, pairs_iff _ _ _ back]
  have split := fits_split (t.eval g).flat (w.eval g).left (w.eval g).right
    (a.map g.axis) (b.map g.axis) (u.map g.axis) (v.map g.axis)
    (by simpa) (by simpa)
  simpa only [Constraint.holds, wrap_eval, Row.flat, List.append_assoc] using split

/-- Take the smaller flank length on each side. Keep both suffixes in
their original order, as in the outer comparisons of solve_row_ineq. -/
def width (t w : Term A D R) := min t.left.length w.left.length

def depth (t w : Term A D R) := min t.right.length w.right.length

def trim (p q : Nat) (t : Term A D R) : Term A D R :=
  ⟨t.left.drop p, t.hole, (t.right.reverse.drop q).reverse⟩

def outer (p q : Nat) (t w : Term A D R) : Store A D R :=
  pairs (t.left.take p) (w.left.take p) ++
    pairs (t.right.reverse.take q).reverse (w.right.reverse.take q).reverse

def peel (t w : Term A D R) : Store A D R :=
  let p := width t w
  let q := depth t w
  .fits (trim p q t) (trim p q w) :: outer p q t w

private theorem rebuild (p q : Nat) (t : Term A D R) :
    wrap (t.left.take p) (trim p q t) (t.right.reverse.take q).reverse = t := by
  have eq := congrArg List.reverse (List.take_append_drop q t.right.reverse)
  simp only [List.reverse_append, List.reverse_reverse] at eq
  simp [wrap, trim, eq]

theorem peel_iff (g : Val A D R) (t w : Term A D R) :
    Models g (peel t w) ↔ (Constraint.fits t w).holds g := by
  let p := width t w
  let q := depth t w
  have h := factor g (trim p q t) (trim p q w)
    (t.left.take p) (t.right.reverse.take q).reverse
    (w.left.take p) (w.right.reverse.take q).reverse
    (by simp [p, width]) (by simp [q, depth])
  rw [rebuild, rebuild] at h
  exact h.symm

/-- A replay may substitute open or closed rows and change dimension
names or pin them. It must retain the scalar obligations alongside the
residual comparison. All other store entries are carried through. -/
theorem replay (σ : Sub A D R E S) (g : Val A E S) (t w : Term A D R) (cs : Store A D R) :
    Models g ((peel t w ++ cs).map (Constraint.sub σ)) ↔
    Models g ((.fits t w :: cs).map (Constraint.sub σ)) := by
  rw [models_sub, models_sub, models_append, models_cons, peel_iff]

#print axioms fits_split
#print axioms factor
#print axioms peel_iff
#print axioms replay
end Shape.Peeling
