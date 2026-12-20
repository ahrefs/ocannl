import Shape.Caps

/-!
# Source equality and solver binding

Each row term has at most one hole. A source equation compares flattened
words. A solver binding determines both flanks, because a subsequent use
can insert axes at the marker. We model simultaneous substitution, a
bare row binding, matching against a closed term and fresh template growth.
The store includes every remaining constraint, including dormant work.
A finite trace projects once after all its choices share the same witnesses.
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
  simp only [List.length_map, List.length_append, List.map_append, Row.flat,
    List.append_assoc] at eq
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

section Growth

/-- Expose p fresh axes at the left and q at the right. The fresh
dimension names are disjoint. The new middle row has name none. -/
abbrev More (D : Type) (p q : Nat) := D ⊕ Fin p ⊕ Fin q

def weaken (p q : Nat) : Sub A D R (More D p q) (Option R) :=
  ⟨fun d => .inl (.inl d), fun x => .var (some x)⟩

def template (p q : Nat) : Term A (More D p q) (Option R) :=
  ⟨List.ofFn (fun i : Fin p => .inl (.inr (.inl i))), some none,
    List.ofFn (fun j : Fin q => .inl (.inr (.inr j)))⟩

private theorem decompose (u : Row A) (p q : Nat) :
    (∃ (l : Fin p → Option A) (r : Fin q → Option A) (m : Row A),
      u = ⟨List.ofFn l ++ m.left, m.right ++ List.ofFn r⟩) ↔
    p ≤ u.left.length ∧ q ≤ u.right.length := by
  constructor
  · rintro ⟨l, r, m, rfl⟩
    simp
  · rintro ⟨hl, hr⟩
    have rep (s : Word A) (k : Nat) (len : s.length = k) :
        ∃ f : Fin k → Option A, List.ofFn f = s := by
      subst k
      exact ⟨fun i => s[i.val], List.ofFn_getElem⟩
    let k := u.right.length - q
    obtain ⟨l, h⟩ := rep (u.left.take p) p (by simp [hl])
    obtain ⟨r, e⟩ := rep (u.right.drop k) q (by simp [k]; omega)
    refine ⟨l, r, ⟨u.left.drop p, u.right.take k⟩, ?_⟩
    simp [h, e]

private theorem eval_template {p q : Nat} (h : Val A (More D p q) (Option R)) :
    (template p q).eval h =
    ⟨List.ofFn (fun i : Fin p => h.dim (.inr (.inl i))) ++ (h.row none).left,
      (h.row none).right ++ List.ofFn (fun j : Fin q => h.dim (.inr (.inr j)))⟩ := by
  simp only [Term.eval, template, List.map_ofFn]
  rfl

variable [DecidableEq R]

/-- Add a marked binding, keeping the original comparison in cs along
with all other constraints, substituted through this same template. -/
def grow (x : R) (p q : Nat) (cs : Store A D R) : Store A (More D p q) (Option R) :=
  .marked (.var (some x)) (template p q) ::
    (cs.map (Constraint.sub (weaken p q))).map (Constraint.sub (bind (some x) (template p q)))

def Extends (g : Val A D R) (x : R) (p q : Nat) (cs : Store A D R) :=
  ∃ h, (weaken p q).pull h = g ∧ Models h (grow x p q cs)

/-- The same fresh witnesses must work throughout the new store. Exactly
the valuations whose flanks cover the chosen split have an extension. -/
theorem grow_iff (g : Val A D R) (x : R) (p q : Nat) (cs : Store A D R) :
    Extends g x p q cs ↔
    Models g cs ∧ p ≤ (g.row x).left.length ∧ q ≤ (g.row x).right.length := by
  unfold Extends grow
  simp only [normalize]
  simp only [models_cons, Constraint.holds, eval_var, models_sub, eval_template]
  rw [← decompose]
  constructor
  · rintro ⟨h, rfl, eq, ok⟩
    refine ⟨ok, fun i => h.dim (.inr (.inl i)), fun j => h.dim (.inr (.inr j)), h.row none, ?_⟩
    simp only [Sub.pull, weaken, eval_var]
    exact eq
  · rintro ⟨ok, l, r, m, eq⟩
    let h : Val A (More D p q) (Option R) :=
      ⟨Sum.elim g.dim (Sum.elim l r), fun y => (y.map g.row).getD m⟩
    have fixed : (weaken p q).pull h = g := by
      simp only [Sub.pull, weaken, eval_var]
      rfl
    exact ⟨h, fixed, eq, fixed.symm ▸ ok⟩

/-- Searching all splits of a deficit k is exact on solutions whose rank
covers k. A fixed split need not be. -/
theorem splits (g : Val A D R) (x : R) (k : Nat) (cs : Store A D R) :
    (∃ p q, p + q = k ∧ Extends g x p q cs) ↔
    Models g cs ∧ k ≤ (g.row x).flat.length := by
  simp only [grow_iff, Row.flat, List.length_append]
  constructor
  · rintro ⟨p, q, rfl, ok, hl, hr⟩
    exact ⟨ok, Nat.add_le_add hl hr⟩
  · rintro ⟨ok, len⟩
    refine ⟨min k (g.row x).left.length, k - (g.row x).left.length, ?_, ok, ?_, ?_⟩ <;> omega

/-- In the deficit rule, the syntactic shortfall is already a lower bound
on the hole's rank in any solution of the original comparison. -/
theorem deficit (g : Val A D R) (x : R) (l r : List (Dim A D)) (u : Term A D R)
    (cs : Store A D R) :
    let input := Constraint.fits ⟨l, some x, r⟩ u :: cs
    let k := u.left.length + u.right.length - (l.length + r.length)
    (∃ p q, p + q = k ∧ Extends g x p q input) ↔ Models g input := by
  dsimp only
  rw [splits]
  refine ⟨And.left, fun h => ⟨h, ?_⟩⟩
  have rank := ((models_cons _ _ _).mp h).1
  simp only [Constraint.holds, Caps.fits] at rank
  have bound := rank.1
  simp [Term.eval, Row.flat] at bound ⊢
  omega

end Growth

/-- Only trailing exposure can work for this pair. A prefix would force
the first axis to be exactly two and simultaneously accept nine. -/
theorem fixed_split_loses :
    let cs : Store Nat Unit Unit :=
      [.fits (.var ()) (lit [2] []), .fits (lit [9,2] []) (.var ())]
    (∃ g, Extends g () 0 1 cs) ∧ ¬ ∃ g, Extends g () 1 0 cs := by
  dsimp only
  constructor
  · refine ⟨⟨fun _ => none, fun _ => ⟨[], [some 2]⟩⟩, ?_⟩
    simp [grow_iff, Models, Constraint.holds, lit, Term.var, Term.eval, Val.axis,
      Sum.elim, Row.flat, Caps.fits, Caps.checks]
  · rintro ⟨g, h⟩
    obtain ⟨ok, hl, _⟩ := (grow_iff _ _ _ _ _).mp h
    obtain ⟨one, rest⟩ := (models_cons _ _ _).mp ok
    have two := ((models_cons _ _ _).mp rest).1
    cases e : (g.row ()).left with
    | nil => simp [e] at hl
    | cons d ds =>
      simp [Constraint.holds, lit, Term.eval, Term.var, Val.axis, Sum.elim, Row.flat,
        Caps.fits, Caps.checks, e] at one two
      grind

#print axioms grow_iff
#print axioms splits
#print axioms deficit
#print axioms fixed_split_loses

/-! ## From chosen steps to a projected trace

The stores index each step. A permutation can select a constraint from
any position. The rules describe successful transitions, without a
selection strategy or a requirement to keep taking steps. -/

inductive Step (A : Type) : {D R E S : Type} → Store A D R → Store A E S → Type 1 where
  | reorder {D R : Type} {cs ds : Store A D R} (perm : cs.Perm ds) : Step A cs ds
  | pin {D R : Type} [DecidableEq R] (x : R) (t : Term A D R) (cs : Store A D R) :
      Step A (.flat (.var x) t :: cs)
        (.marked (.var x) t :: cs.map (Constraint.sub (bind x t)))
  | capture {D R : Type} [DecidableEq R] (x : R) (l r c d : List (Dim A D))
      (cs ds : Store A D R) (ok : matchClosed x l r c d cs = some ds) :
      Step A (.flat ⟨l, some x, r⟩ ⟨c, none, d⟩ :: cs) ds
  | expose {D R : Type} [DecidableEq R] (x : R) (l r : List (Dim A D))
      (u : Term A D R) (cs : Store A D R) (p q : Nat)
      (short : 0 < p + q)
      (split : p + q = u.left.length + u.right.length - (l.length + r.length)) :
      Step A (.fits ⟨l, some x, r⟩ u :: cs)
        (grow x p q (.fits ⟨l, some x, r⟩ u :: cs))

variable {cs : Store A D R} {ds : Store A E S}

def Step.project (s : Step A cs ds) : Val A E S → Val A D R := by
  cases s with
  | reorder => exact id
  | pin => exact id
  | capture => exact id
  | expose _ _ _ _ _ p q => exact (weaken p q).pull

/-- The event tests the particular fresh values, before hiding them.
No clause refers to satisfaction of the source or target store. -/
def Step.event (s : Step A cs ds) : Val A E S → Prop := by
  cases s with
  | reorder => exact fun _ => True
  | pin x t => exact fun g => (g.row x).left.length = (t.eval g).left.length
  | capture x l r c d =>
    exact fun g =>
      (g.row x).left.length = min (c.length - l.length)
        ((c ++ d).length - (l.length + r.length))
  | expose x _ _ _ _ p q => exact fun h => h.row (some x) = (template p q).eval h

theorem Step.transfer (s : Step A cs ds) (h : Val A E S) :
    Models h ds ↔ Models (s.project h) cs ∧ s.event h := by
  cases s with
  | reorder perm => simp [Step.event, Step.project, Models, perm.mem_iff]
  | pin x t cs => exact bind_iff h x t cs
  | capture x l r c d cs ds ok =>
    simpa [Step.project, Step.event, ok, -models_cons] using inherit_iff h x l r c d cs
  | expose x l r u cs p q short split =>
    unfold grow
    rw [normalize, models_cons, models_sub, and_comm]
    simp only [Constraint.holds, eval_var, Step.project, Step.event]

inductive Trace (A : Type) : {D R E S : Type} → Store A D R → Store A E S → Type 1 where
  | done {D R : Type} (cs : Store A D R) : Trace A cs cs
  | next {D R E S F T : Type} {cs : Store A D R} {ds : Store A E S} {es : Store A F T}
      (s : Step A cs ds) (rest : Trace A ds es) : Trace A cs es

def Trace.project {D R E S : Type} {cs : Store A D R} {ds : Store A E S}
    (t : Trace A cs ds) : Val A E S → Val A D R :=
  match t with
  | .done _ => id
  | .next s rest => s.project ∘ rest.project

def Trace.events {D R E S : Type} {cs : Store A D R} {ds : Store A E S}
    (t : Trace A cs ds) : Val A E S → Prop :=
  match t with
  | .done _ => fun _ => True
  | .next s rest => fun h => s.event (rest.project h) ∧ rest.events h

theorem Trace.transfer (t : Trace A cs ds) (h : Val A E S) :
    Models h ds ↔ Models (t.project h) cs ∧ t.events h := by
  induction t with
  | done => simp [Trace.project, Trace.events]
  | next s rest ih =>
    rw [ih, s.transfer, and_assoc]
    rfl

/-- An initial valuation survives exactly when it satisfies the input and
there is one joint extension witnessing every recorded event. Projecting
each event independently could let two later steps disagree about the
same fresh name. -/
theorem Trace.project_iff (t : Trace A cs ds) (g : Val A D R) :
    (∃ h, t.project h = g ∧ Models h ds) ↔
    Models g cs ∧ ∃ h, t.project h = g ∧ t.events h := by
  simp only [t.transfer]
  constructor
  · rintro ⟨h, rfl, ok, events⟩
    exact ⟨ok, h, rfl, events⟩
  · rintro ⟨ok, h, rfl, events⟩
    exact ⟨h, rfl, ok, events⟩

/-- Refuting every branch decides the original input only with coverage
of the complete traces, including any choices before the last split.
Different branches can introduce different auxiliary names. -/
theorem Trace.refute {I : Type} {E' S' : I → Type}
    {final : (i : I) → Store A (E' i) (S' i)}
    (tr : (i : I) → Trace A cs (final i))
    (cover : ∀ g, Models g cs → ∃ i h, (tr i).project h = g ∧ (tr i).events h)
    (failed : ∀ i h, ¬ Models h (final i)) :
    ¬ ∃ g, Models g cs := by
  rintro ⟨g, ok⟩
  obtain ⟨i, h, proj, events⟩ := cover g ok
  exact failed i h ((tr i).transfer h |>.mpr ⟨proj.symm ▸ ok, events⟩)

#print axioms Trace.refute
#print axioms Step.transfer
#print axioms Trace.transfer
#print axioms Trace.project_iff

end Shape.Binding
