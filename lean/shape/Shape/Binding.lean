import Shape.Caps

/-!
# Source equality and solver binding

Each row term has at most one hole. A source equation compares flattened
words. A solver binding determines both flanks, because a subsequent use
can insert axes at the marker. We model simultaneous substitution, a
bare row binding and matching an open term against a closed one.
The store includes every remaining constraint, including dormant work.
No assumptions about a scheduler enter here.
-/

namespace Shape.Binding

open Caps (Word)

/-- The type A indexes exact (width, basis) atoms. Only none is broadcast. -/
structure Row (A : Type) where
  left : Word A
  right : Word A

/-- D and R are separate scopes of dimension and row variables. -/
structure Val (A D R : Type) where
  dim : D → Option A
  row : R → Row A

abbrev Dim (A D : Type) := D ⊕ Option A

structure Term (A D R : Type) where
  left : List (Dim A D)
  hole : Option R
  right : List (Dim A D)

structure Sub (A D R E S : Type) where
  dim : D → Dim A E
  row : R → Term A E S

variable {A D R E S : Type}

def Row.flat (r : Row A) := r.left ++ r.right

theorem marked_iff (u v : Row A) :
    u = v ↔ u.flat = v.flat ∧ u.left.length = v.left.length := by
  constructor
  · rintro rfl
    exact ⟨rfl, rfl⟩
  · rintro ⟨eq, len⟩
    cases u
    cases v
    obtain ⟨rfl, rfl⟩ := (List.append_eq_append_iff_of_size_eq_left len).mp eq
    rfl

def Val.axis (g : Val A D R) : Dim A D → Option A := Sum.elim g.dim id

def Term.var (x : R) : Term A D R := ⟨[], some x, []⟩

def Term.eval (g : Val A D R) (t : Term A D R) : Row A :=
  let u := (t.hole.map g.row).getD ⟨[], []⟩
  ⟨t.left.map g.axis ++ u.left, u.right ++ t.right.map g.axis⟩

@[simp] theorem eval_var (g : Val A D R) (x : R) :
    (Term.var x).eval g = g.row x := by simp [Term.eval, Term.var]

def Sub.axis (σ : Sub A D R E S) : Dim A D → Dim A E := Sum.elim σ.dim Sum.inr

def Term.sub (σ : Sub A D R E S) (t : Term A D R) : Term A E S :=
  let u := (t.hole.map σ.row).getD ⟨[], none, []⟩
  ⟨t.left.map σ.axis ++ u.left, u.hole, u.right ++ t.right.map σ.axis⟩

/-- Reconstruct every old variable from its image. -/
def Sub.pull (σ : Sub A D R E S) (g : Val A E S) : Val A D R :=
  ⟨g.axis ∘ σ.dim, fun x => (σ.row x).eval g⟩

private theorem axis_sub (σ : Sub A D R E S) (g : Val A E S) :
    g.axis ∘ σ.axis = (σ.pull g).axis := by
  funext d
  cases d <;> rfl

theorem eval_sub (σ : Sub A D R E S) (g : Val A E S) (t : Term A D R) :
    (t.sub σ).eval g = t.eval (σ.pull g) := by
  obtain ⟨l, _ | x, r⟩ := t <;>
    simp [Term.sub, Term.eval, List.map_map, axis_sub, List.append_assoc] <;>
    simp [Sub.pull, Term.eval, List.append_assoc]

inductive Constraint (A D R : Type) where
  | same (x y : Dim A D)
  | below (x y : Dim A D)
  | flat (t u : Term A D R)
  | fits (t u : Term A D R)
  | marked (t u : Term A D R)

def Constraint.holds (g : Val A D R) : Constraint A D R → Prop
  | .same x y => g.axis x = g.axis y
  | .below x y => g.axis y = none ∨ g.axis x = g.axis y
  | .flat t u => (t.eval g).flat = (u.eval g).flat
  | .fits t u => Caps.fits (t.eval g).flat (u.eval g).left (u.eval g).right
  | .marked t u => t.eval g = u.eval g

def Constraint.sub (σ : Sub A D R E S) : Constraint A D R → Constraint A E S
  | .same x y => .same (σ.axis x) (σ.axis y)
  | .below x y => .below (σ.axis x) (σ.axis y)
  | .flat t u => .flat (t.sub σ) (u.sub σ)
  | .fits t u => .fits (t.sub σ) (u.sub σ)
  | .marked t u => .marked (t.sub σ) (u.sub σ)

abbrev Store (A D R : Type) := List (Constraint A D R)

def Models (g : Val A D R) (cs : Store A D R) := ∀ c ∈ cs, c.holds g

theorem models_sub (σ : Sub A D R E S) (g : Val A E S) (cs : Store A D R) :
    Models g (cs.map (Constraint.sub σ)) ↔ Models (σ.pull g) cs := by
  simp only [Models, List.forall_mem_map]
  apply forall_congr'
  intro c
  have ax (d : Dim A D) : g.axis (σ.axis d) = (σ.pull g).axis d := congrFun (axis_sub σ g) d
  cases c <;> simp only [Constraint.sub, Constraint.holds, ax, eval_sub]

@[simp] theorem models_cons (g : Val A D R) (c : Constraint A D R) (cs : Store A D R) :
    Models g (c :: cs) ↔ c.holds g ∧ Models g cs := List.forall_mem_cons

section Bind

variable [DecidableEq R]

def bind (x : R) (t : Term A D R) : Sub A D R D R :=
  ⟨Sum.inl, fun y => if y = x then t else Term.var y⟩

/-- A recorded marked binding licenses simultaneous replacement everywhere,
including operand positions of dormant constraints. -/
theorem normalize (g : Val A D R) (x : R) (t : Term A D R) (cs : Store A D R) :
    Models g (.marked (.var x) t :: cs.map (Constraint.sub (bind x t))) ↔
    Models g (.marked (.var x) t :: cs) := by
  rw [models_cons, models_cons, models_sub]
  apply and_congr_right
  intro h
  have eq : g.row x = t.eval g := by simpa [Constraint.holds] using h
  have fixed : (bind x t).pull g = g := by
    suffices (fun y => ((bind x t).row y).eval g) = g.row by
      unfold Sub.pull
      rw [this]
      rfl
    funext y
    by_cases e : y = x <;> simp [bind, e, eq]
  rw [fixed]

/-- Taking a flat equation as a binding is exact on the branch agreeing
with the chosen marker. The right side may itself still be open. -/
theorem bind_iff (g : Val A D R) (x : R) (t : Term A D R) (cs : Store A D R) :
    Models g (.marked (.var x) t :: cs.map (Constraint.sub (bind x t))) ↔
    Models g (.flat (.var x) t :: cs) ∧ (g.row x).left.length = (t.eval g).left.length := by
  rw [normalize, models_cons, models_cons]
  simp only [Constraint.holds, eval_var, marked_iff]
  exact and_assoc.trans ((and_congr_right fun _ => and_comm).trans and_assoc.symm)

end Bind

private def lit (l r : List Nat) : Term Nat Unit Unit :=
  ⟨l.map (fun n => .inr (some n)), none, r.map (fun n => .inr (some n))⟩

/-- A flat binding equation would admit the trailing placement after
replacing the operand with the leading one. That same valuation violates
the source comparison. -/
theorem flat_unsound :
    let g : Val Nat Unit Unit := ⟨fun _ => none, fun _ => ⟨[], [some 2]⟩⟩
    let e : Constraint Nat Unit Unit := .flat (.var ()) (lit [2] [])
    let cs : Store Nat Unit Unit := [.fits (lit [2,9] []) (.var ())]
    Models g (e :: cs.map (Constraint.sub (bind () (lit [2] [])))) ∧ ¬ Models g (e :: cs) := by
  simp [Models, Constraint.sub, Constraint.holds, bind, Term.sub, lit, Term.var,
    Term.eval, Sub.axis, Val.axis, Sum.elim, Row.flat, Caps.fits, Caps.checks]

section Match

/-- Splitting a closed word against a hole leaves three equations.
The side equations must still be checked. -/
private theorem match_flat (l m r w : Word A) :
    l ++ m ++ r = w ↔
    l.length + r.length ≤ w.length ∧
    l = w.take l.length ∧
    m = (w.drop l.length).take (w.length - (l.length + r.length)) ∧
    r = (w.drop l.length).drop (w.length - (l.length + r.length)) := by
  constructor
  · rintro rfl
    have len : (l ++ m ++ r).length - (l.length + r.length) = m.length := by
      simp only [List.length_append]
      omega
    rw [len, List.append_assoc, List.take_left, List.drop_left, List.take_left, List.drop_left]
    simp only [List.length_append, and_true]
    omega
  · rintro ⟨_, hl, hm, hr⟩
    rw [List.append_assoc, hr, hm, List.take_append_drop]
    exact (congrArg (· ++ w.drop l.length) hl).trans (List.take_append_drop _ _)

variable [DecidableEq R]

/-- Match l⟨x⟩r against c◇d. On rank failure return none. Otherwise
inherit the old split clamped to the captured block. A flat equation
between closed words here denotes the whole list of side equalities. -/
def matchClosed (x : R) (l r c d : List (Dim A D)) (cs : Store A D R) :
    Option (Store A D R) :=
  let w := c ++ d
  if l.length + r.length ≤ w.length then
    let n := w.length - (l.length + r.length)
    let middle := (w.drop l.length).take n
    let i := c.length - l.length
    let t : Term A D R := ⟨middle.take i, none, middle.drop i⟩
    some (.flat ⟨l, none, []⟩ ⟨w.take l.length, none, []⟩ ::
      .flat ⟨r, none, []⟩ ⟨(w.drop l.length).drop n, none, []⟩ ::
      .marked (.var x) t :: cs.map (Constraint.sub (bind x t)))
  else none

/-- On the inherited branch RE-open-closed is exact, including when the
old marker lies outside either end of the capture. -/
theorem inherit_iff (g : Val A D R) (x : R) (l r c d : List (Dim A D)) (cs : Store A D R) :
    (∃ out, matchClosed x l r c d cs = some out ∧ Models g out) ↔
    Models g (.flat ⟨l, some x, r⟩ ⟨c, none, d⟩ :: cs) ∧
    (g.row x).left.length = min (c.length - l.length)
      ((c ++ d).length - (l.length + r.length)) := by
  have eq := match_flat (l.map g.axis) (g.row x).flat (r.map g.axis) ((c ++ d).map g.axis)
  simp only [List.length_map, List.length_append, List.map_append, Row.flat, List.append_assoc] at eq
  unfold matchClosed
  dsimp only
  split
  · rename_i ok
    simp only [List.length_append] at ok
    simp [-models_cons, -List.drop_drop]
    rw [models_cons, models_cons, bind_iff]
    simp only [models_cons, Constraint.holds, Term.eval, Term.var, Row.flat, Option.map_some,
      Option.map_none, Option.getD_none, Option.getD_some, List.map_nil, List.append_nil,
      List.nil_append, List.map_take, List.map_drop, List.length_take, List.length_drop,
      List.length_map, List.length_append, List.map_append, List.take_append_drop,
      List.append_assoc, eq, ok]
    rw [Nat.min_eq_left (show c.length + d.length - (l.length + r.length) ≤
      c.length + d.length - l.length by omega)]
    simp only [true_and, and_assoc, and_left_comm, and_comm]
  · rename_i bad
    simp only [List.length_append] at bad
    simp [Constraint.holds, Term.eval, Row.flat, List.append_assoc, eq, bad]

end Match

#print axioms eval_sub
#print axioms models_sub
#print axioms normalize
#print axioms bind_iff
#print axioms flat_unsound
#print axioms inherit_iff

end Shape.Binding
