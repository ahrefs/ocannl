import Shape.Binding

/-!
# Removing paired outer flanks from a deferred row comparison

Emit all paired dimension inequalities. The row comparison may retain
any subsequence of pairs on each flank. Later substitutions must reach
both the row and scalar checks. The two holes may coincide, differ or
already be closed.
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

/-! ## Counting emitted scalar checks under maximal removal -/

/-- Number of paired explicit axes currently visible from the two ends. -/
def overlap (t w : Term A D R) := width t w + depth t w

def residual (t w : Term A D R) : Term A D R := trim (width t w) (depth t w) t

def emitted (t w : Term A D R) : Store A D R := outer (width t w) (depth t w) t w

theorem peel_eq (t w : Term A D R) :
    peel t w = .fits (residual t w) (residual w t) :: emitted t w := by
  simp only [peel, residual, emitted, width, depth, Nat.min_comm]

theorem count (t w : Term A D R) : (emitted t w).length = overlap t w := by
  simp [emitted, outer, pairs, overlap, width, depth]

private theorem exhausted (t w : Term A D R) :
    width (residual t w) (residual w t) = 0 ∧ depth (residual t w) (residual w t) = 0 := by
  simp only [width, depth, residual, trim, List.length_drop, List.length_reverse]
  omega

/-- A retry without new outer material emits nothing and cannot
replace the deferred comparison with a distinct one. -/
theorem stable (t w : Term A D R) :
    peel (residual t w) (residual w t) = [.fits (residual t w) (residual w t)] := by
  obtain ⟨l, r⟩ := exhausted t w
  simp [peel, l, r, trim, outer, pairs]

/-- Number of new explicit dimensions exposed at a hole by substitution.
A closed row and a simple variable alias expose none. -/
def added (σ : Sub A D R E S) : Option R → Nat
  | none => 0
  | some x => (σ.row x).left.length + (σ.row x).right.length

theorem overlap_sub (σ : Sub A D R E S) (t w : Term A D R) (same : t.hole = w.hole) :
    overlap (t.sub σ) (w.sub σ) = overlap t w + added σ t.hole := by
  rw [same]
  cases hole : w.hole <;>
    simp [overlap, width, depth, Term.sub, same, hole, added] <;> omega

/-- Follow a single comparison through arbitrary retries and simultaneous
substitutions. Counts are the number of scalar checks emitted and the
total length of new material exposed through the shared hole. -/
inductive History (A : Type) :
    {D R E S : Type} → Term A D R → Term A D R → Term A E S → Term A E S →
      Nat → Nat → Prop where
  | start {D R : Type} (t w : Term A D R) (same : t.hole = w.hole) :
      History A t w t w 0 0
  | retry {D R E S : Type} {t w : Term A D R} {u v : Term A E S} {n k : Nat}
      (h : History A t w u v n k) :
      History A t w (residual u v) (residual v u) (n + (emitted u v).length) k
  | subst {D R E S F T : Type} {t w : Term A D R} {u v : Term A E S} {n k : Nat}
      (h : History A t w u v n k) (σ : Sub A E S F T) :
      History A t w (u.sub σ) (v.sub σ) n (k + added σ u.hole)

/-- A persistent check is charged once. Exposing a shared row adds only
its own explicit axes to the budget, even though the term occurs twice. -/
theorem budget {t w : Term A D R} {u v : Term A E S} {n k : Nat}
    (h : History A t w u v n k) :
    u.hole = v.hole ∧ n + overlap u v = overlap t w + k := by
  induction h with
  | start t w same => simp [same]
  | @retry _ _ _ _ u v n k h ih =>
    refine ⟨ih.1, ?_⟩
    obtain ⟨l, r⟩ := exhausted u v
    rw [count, ← ih.2]
    simp [overlap, l, r]
  | subst h σ ih =>
    refine ⟨by simp [Term.sub, ih.1], ?_⟩
    rw [overlap_sub σ _ _ ih.1, ← Nat.add_assoc, ih.2, Nat.add_assoc]

#print axioms peel_eq
#print axioms count
#print axioms stable
#print axioms overlap_sub
#print axioms budget

/-! ## Selective removal with all checks emitted -/

abbrev Block (A D : Type) := List (Dim A D × Dim A D)

def frontPairs (t w : Term A D R) : Block A D :=
  (t.left.take (width t w)).zip (w.left.take (width t w))

def backPairs (t w : Term A D R) : Block A D :=
  (t.right.reverse.take (depth t w)).reverse.zip (w.right.reverse.take (depth t w)).reverse

/-- Retain the given ordered pairs around the maximally trimmed rows.
Both components of a pair must be kept together. -/
def selective (t w : Term A D R) (front back : Block A D) : Store A D R :=
  .fits (wrap (front.map Prod.fst) (residual t w) (back.map Prod.fst))
        (wrap (front.map Prod.snd) (residual w t) (back.map Prod.snd)) ::
    emitted t w

private theorem retained {g : Val A D R} {x y : List (Dim A D)} {z : Block A D}
    (sel : z.Sublist (x.zip y)) (all : Models g (pairs x y)) :
    Models g (pairs (z.map Prod.fst) (z.map Prod.snd)) := by
  have sub := sel.map (Function.uncurry (Constraint.below (R := R)))
  rw [List.map_uncurry_zip_eq_zipWith] at sub
  rw [pairs, List.zipWith_map, List.zipWith_self]
  exact fun c h => all c (sub.subset h)

/-- Only the selected pairs remain visible on a retry. Keeping a pair
duplicates its check inside the residual row, imposing no extra condition
because the full list of scalar checks is still present. -/
theorem selective_iff (g : Val A D R) (t w : Term A D R) {front back : Block A D}
    (left : front.Sublist (frontPairs t w)) (right : back.Sublist (backPairs t w)) :
    Models g (selective t w front back) ↔ (Constraint.fits t w).holds g := by
  rw [← peel_iff, peel_eq, selective, models_cons, models_cons,
    factor _ _ _ _ _ _ _ (by simp) (by simp), models_cons, models_append]
  constructor
  · rintro ⟨⟨row, _⟩, scalar⟩
    exact ⟨row, scalar⟩
  · rintro ⟨row, scalar⟩
    have checks := (models_append g _ _).mp scalar
    exact ⟨⟨row, retained left checks.1, retained right checks.2⟩, scalar⟩

theorem selective_replay (σ : Sub A D R E S) (g : Val A E S) (t w : Term A D R)
    (cs : Store A D R) {front back : Block A D}
    (left : front.Sublist (frontPairs t w)) (right : back.Sublist (backPairs t w)) :
    Models g ((selective t w front back ++ cs).map (Constraint.sub σ)) ↔
    Models g ((.fits t w :: cs).map (Constraint.sub σ)) := by
  rw [models_sub, models_sub, models_append, models_cons, selective_iff _ _ _ left right]

/-- Immediately after selective removal, the only paired positions
available for another emission are exactly those retained. -/
theorem next_pairs (t w : Term A D R) (front back : Block A D) :
    let u := wrap (front.map Prod.fst) (residual t w) (back.map Prod.fst)
    let v := wrap (front.map Prod.snd) (residual w t) (back.map Prod.snd)
    frontPairs u v = front ∧ backPairs u v = back := by
  obtain ⟨l, r⟩ := exhausted t w
  simp only [width, depth] at l r
  simp only [wrap, frontPairs, backPairs, width, depth, List.length_append, List.length_map,
    Nat.add_min_add_left, Nat.add_min_add_right, l, r, Nat.add_zero, Nat.zero_add,
    List.reverse_append]
  simp [List.zip_map']

#print axioms next_pairs
#print axioms selective_iff
#print axioms selective_replay

/-! In the example of issue 2986 a scalar variable stands for the
eventual value of the composite axis. No arithmetic reduction is modeled. -/

private def result : Term Nat Unit Unit :=
  ⟨[.inr (some 2)], some (), [.inr (some 4)]⟩

private def operand : Term Nat Unit Unit := ⟨[], some (), [.inl ()]⟩

private def assign (n : Nat) (l : Word Nat) : Val Nat Unit Unit :=
  ⟨fun _ => some n, fun _ => ⟨l, []⟩⟩

/-- Good assignment, wrong scalar, wrong row. Each part of the peeled
store can be satisfied while the other fails. -/
theorem controls :
    let scalar := emitted result operand
    let row := Constraint.fits (residual result operand) (residual operand result)
    Models (assign 4 []) (peel result operand) ∧
    (row.holds (assign 5 []) ∧ ¬ Models (assign 5 []) scalar) ∧
    (Models (assign 4 [some 3]) scalar ∧ ¬ row.holds (assign 4 [some 3])) := by
  simp [peel_eq, Models, Constraint.holds, residual, trim, emitted, outer, pairs, width, depth,
    result, operand, assign, Term.eval, Row.flat, Val.axis, Sum.elim, fits, checks]

#print axioms controls

end Shape.Peeling
