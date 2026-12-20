import Std

/-!
# Deferred deficit templates and their ranks

The cache key in `solve_row_ineq` contains *signed* differences, trailing
first. Within one persistent cache, name a template by that key and its
parent, recursively. This models reuse without numbering allocations.
A child's parent is part of its name, not a subexpression to substitute.
-/

namespace Shape.Rank.Deferred

inductive Head where
  | closed
  | root (id : Nat)
  | fresh (id : Nat) (parent : Head) (removed : Nat)
  | child (parent : Head) (trail lead : Int)
  deriving DecidableEq, Repr

structure Row where
  head : Head
  beg : Nat
  tail : Nat
  deriving DecidableEq, Repr

structure Job where
  lhs : Row
  rhs : Row
  equality : Bool := false
  deriving DecidableEq, Repr

/-- Extend a rank model on the original variables to cache names. On
a positive deficit, `split` proves the subtraction cannot underflow. -/
def Head.rank (R : Nat → Nat) : Head → Nat
  | .closed => 0
  | .root i => R i
  | .fresh _ p k => p.rank R - k
  | .child p t b => p.rank R - (t + b).toNat

def Row.width (r : Row) := r.beg + r.tail

def Row.rank (r : Row) (R : Nat → Nat) := r.head.rank R + r.width

def Job.Holds (j : Job) (R : Nat → Nat) :=
  j.lhs.rank R ≥ j.rhs.rank R ∧ (j.equality = true → j.lhs.rank R = j.rhs.rank R)

/-- Only inequalities can request a template. Charge the hidden result
rank to each occurrence, even when several occurrences use one name. -/
def Job.credit (j : Job) (R : Nat → Nat) :=
  if j.equality then 0 else j.lhs.head.rank R

def Job.gap (j : Job) := j.rhs.width - j.lhs.width

def Job.key (j : Job) :=
  Head.child j.lhs.head (j.rhs.tail - (j.lhs.tail : Int)) (j.rhs.beg - (j.lhs.beg : Int))

/-- Fill trailing positions first. Positive signed differences on one
side can exceed the entire deficit when the opposite flank shrinks. -/
def Job.template (j : Job) : Row :=
  let t := min j.gap (j.rhs.tail - j.lhs.tail)
  let b := min (j.gap - t) (j.rhs.beg - j.lhs.beg)
  ⟨j.key, j.lhs.beg + b, j.lhs.tail + t⟩

def Job.request (j : Job) : Job := ⟨j.lhs, j.template, true⟩
def Job.retry (j : Job) : Job := ⟨j.template, j.rhs, false⟩

theorem template_width {j : Job} (short : j.lhs.width < j.rhs.width) :
    j.template.width = j.rhs.width := by
  unfold Row.width at short
  simp only [Job.template, Row.width, Job.gap]
  omega

theorem cached_rank (j : Job) (R : Nat → Nat) :
    j.template.head.rank R = j.lhs.head.rank R - j.gap := by
  simp only [Job.template, Job.key, Head.rank, Job.gap, Row.width]
  omega

/-- The rank witness validates the weighted deficit, immediate anchor
and deferred binding, whether the cache entry is new or already used.
The charge drops *before* any equality is processed. -/
theorem split {j : Job} {R : Nat → Nat} (h : j.Holds R)
    (ineq : j.equality = false) (short : j.lhs.width < j.rhs.width) :
    j.lhs.head.rank R ≥ j.rhs.head.rank R + j.gap ∧
    j.template.head.rank R ≥ j.rhs.head.rank R ∧
    j.request.Holds R ∧ j.retry.Holds R ∧
    j.request.credit R + j.retry.credit R + j.gap = j.credit R := by
  have valid := h.1
  unfold Row.rank at valid
  simp only [Job.Holds, Job.credit, Job.request, Job.retry, ineq, Row.rank,
    template_width short, cached_rank, Bool.false_eq_true, ↓reduceIte, Job.gap]
  simp only [true_implies, false_implies, and_true]
  omega

/-- Replacing a variable inserts two flanks. Both occurrences and
bindings retain the leading/trailing distinction. -/
def Row.replace (r : Row) (v : Head) (u : Row) : Row :=
  if r.head = v then ⟨u.head, r.beg + u.beg, r.tail + u.tail⟩ else r

def Job.replace (j : Job) (v : Head) (u : Row) :=
  { j with lhs := j.lhs.replace v u, rhs := j.rhs.replace v u }

theorem replace_rank (r : Row) {R : Nat → Nat} {v : Head} {u : Row}
    (bind : v.rank R = u.rank R) :
    (r.replace v u).rank R = r.rank R ∧
    (r.replace v u).head.rank R ≤ r.head.rank R := by
  unfold Row.replace
  split
  · rename_i eq
    simp only [Row.rank, Row.width, eq] at bind ⊢
    omega
  · exact ⟨rfl, Nat.le_refl _⟩

theorem replace_job {j : Job} {R : Nat → Nat} {v : Head} {u : Row}
    (bind : v.rank R = u.rank R) (h : j.Holds R) :
    (j.replace v u).Holds R ∧ (j.replace v u).credit R ≤ j.credit R := by
  rcases replace_rank j.lhs bind with ⟨l, le⟩
  simp only [Job.replace, Job.Holds, Job.credit, l, (replace_rank j.rhs bind).1]
  exact ⟨h, by by_cases hq : j.equality = true <;> simp [hq, le]⟩

/-- At rank level an equality can bind the head on the shorter
side to any split of the difference. The actual dimension-level
unifier may instead defer, for instance with crossed flanks. -/
def Row.residual (a b : Row) (trailing : Nat) : Row :=
  ⟨b.head, b.width - a.width - trailing, trailing⟩

theorem residual_rank {a b : Row} {R : Nat → Nat} {t : Nat}
    (same : a.rank R = b.rank R) (room : a.width + t ≤ b.width) :
    a.head.rank R = (a.residual b t).rank R := by
  unfold Row.rank at same
  simp only [Row.residual, Row.rank, Row.width] at same room ⊢
  omega

#print axioms split
#print axioms replace_job
#print axioms residual_rank

namespace Example

/-- A single new trailing position is needed for every k, yet the
signed cache keys (k+1, -k) are all different. -/
def shifted (k : Nat) : Job :=
  ⟨⟨.root 0, k, 0⟩, ⟨.root 1, 0, k+1⟩, false⟩

theorem signed (k : Nat) :
    (shifted k).template = ⟨.child (.root 0) (k+1) (-(k : Int)), k, 1⟩ ∧
    (shifted k).Holds (fun i => if i = 0 then 1 else 0) := by
  simp [shifted, Job.template, Job.key, Job.gap, Row.width, Job.Holds, Row.rank, Head.rank]
  omega

-- A different operand with the same pair of differences reuses the key.
example : (shifted 0).key = (Job.mk ⟨.root 0, 2, 3⟩ ⟨.root 2, 2, 4⟩ false).key := by
  decide

-- Equal exposure does not imply the same key, even at the same parent.
example : (shifted 1).template.head ≠ (shifted 0).template.head := by decide

end Example

end Shape.Rank.Deferred
