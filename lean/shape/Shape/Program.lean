import Shape.Identity
import Shape.Contraction

/-!
# Shared row programs, from symbolic constraints to execution

A program binds row literals or identity permutations, then contracts
those operands against a list of consumers. Each consumer denotes a
separate contraction at a fixed outer position. References count back
from the newest binding. A named width has one meaning across the
whole program, but projection labels belong to just one contraction.

Two routes interpret the original syntax. Global inference works before
widths are known, clamping splits and collecting equations from every
use. The direct semantics instantiates the source first, splices the
actual captured flanks and filters Cartesian address pairs.
-/
namespace Shape.Surface.Program

inductive Dim
  | constant (d : Width)
  | var (x : Nat)

abbrev Subst := Nat → Width

def value (σ : Subst) : Dim → Width
  | .constant d => d
  | .var x => σ x

abbrev Pat := List (Option Dim)

def ground (σ : Subst) (ds : Pat) : Pattern := ds.map (Option.map (value σ))

structure Template where
  left : Pat
  right : Pat

def Template.flat (p : Template) := p.left ++ p.right

def instantiate (σ : Subst) (p : Template) : Row :=
  ⟨ground σ p.left, ground σ p.right⟩

/-- Each identity repeats a single named ellipsis with fresh distinct
explicit names on the two sides, as in Shape.Identity. -/
inductive Binding
  | literal (ds : Pat)
  | identity (source before after : Nat)

structure Use where
  source : Nat
  consumer : List Dim

structure Program where
  definitions : List Binding
  uses : List Use

/-- Infer a symbolic marked row, without any width substitution. -/
def infer (env : List Template) : Binding → Option Template
  | .literal ds => some ⟨[], ds⟩
  | .identity src a b => do
    let p ← env[src]?
    let n := p.flat.length
    if a + b ≤ n then
      let k := min (max a p.left.length) (n - b)
      some ⟨p.flat.take k, p.flat.drop k⟩
    else none

/-- Original definitions, newest first. Each can see only older bindings. -/
def templates : List Binding → Option (List Template)
  | [] => some []
  | d :: ds => do
    let env ← templates ds
    let r ← infer env d
    some (r :: env)

/-- Reconstruct using the original identity declaration and actual closed
rows. This time the permutation is computed by removing explicit axes and
splicing the captured row, without consulting the inferred template. -/
def rebuild (σ : Subst) (env : List Row) : Binding → Option Row
  | .literal ds => some ⟨[], ground σ ds⟩
  | .identity src a b => do
    let p ← env[src]?
    permute p a b

def replay (σ : Subst) : List Binding → Option (List Row)
  | [] => some []
  | d :: ds => do
    let env ← replay σ ds
    let r ← rebuild σ env d
    some (r :: env)

theorem infer_rebuild (σ : Subst) (env : List Template) (d : Binding) :
    (infer env d).map (instantiate σ) = rebuild σ (env.map (instantiate σ)) d := by
  cases d with
  | literal => rfl
  | identity src a b =>
    simp only [infer, rebuild, List.getElem?_map]
    cases env[src]? with
    | none => rfl
    | some p =>
      have flat : (instantiate σ p).flat = ground σ p.flat := by
        simp [instantiate, Row.flat, ground, Template.flat]
      simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, permute_eq, flat]
      simp only [ground, List.length_map, instantiate, place]
      split <;> simp [instantiate, ground, List.map_take, List.map_drop]

theorem replay_eq (σ : Subst) (ds : List Binding) :
    replay σ ds = (templates ds).map (List.map (instantiate σ)) := by
  induction ds with
  | nil => rfl
  | cons d ds ih =>
    rw [templates, replay, ih]
    cases templates ds with
    | none => rfl
    | some env =>
      simp only [Option.map_some, Option.bind_eq_bind, Option.bind_some, ← infer_rebuild]
      cases infer env d <;> rfl

abbrev Equations := List (Dim × Dim)

/-- Expanded broadcast tops impose no width equation. Every exact
operand dimension equates to the corresponding consumer dimension. -/
def matchAxes : Pat → List Dim → Option Equations
  | [], [] => some []
  | none :: xs, _ :: ys => matchAxes xs ys
  | some x :: xs, y :: ys => (matchAxes xs ys).map ((x, y) :: ·)
  | _, _ => none

def constraints (p : Template) (c : List Dim) : Option Equations :=
  if p.flat.length ≤ c.length then
    matchAxes (p.left ++ List.replicate (c.length - p.flat.length) none ++ p.right) c
  else none

def gather (env : List Template) : List Use → Option Equations
  | [] => some []
  | u :: us => do
    let p ← env[u.source]?
    let here ← constraints p u.consumer
    let rest ← gather env us
    some (here ++ rest)

def holds (σ : Subst) (es : Equations) : Bool :=
  es.all fun (x,y) => decide (value σ x = value σ y)

/-- Total substitution supplied by a solver. Closing checks every shared
constraint, records the marked operand rows and discards local witnesses. -/
def close (σ : Subst) (pr : Program) : Option (List Row) := do
  let env ← templates pr.definitions
  let es ← gather env pr.uses
  if holds σ es then some (env.map (instantiate σ)) else none

private theorem matchAxes_iff (σ : Subst) (xs : Pat) (ys : List Dim) :
    (matchAxes xs ys).any (holds σ) = fits (ground σ xs) (ys.map (value σ)) := by
  induction xs generalizing ys with
  | nil => cases ys <;> rfl
  | cons d xs ih =>
    cases ys with
    | nil => cases d <;> rfl
    | cons y ys =>
      cases d with
      | none => exact ih ys
      | some x =>
        simp only [matchAxes, ground, List.map_cons, Option.map_some, fits]
        rw [← show (matchAxes xs ys).any (holds σ) =
          fits (xs.map (Option.map (value σ))) (ys.map (value σ)) from ih ys]
        cases matchAxes xs ys <;> simp [holds]

theorem constraints_iff (σ : Subst) (p : Template) (c : List Dim) :
    (constraints p c).any (holds σ) = accepts (instantiate σ p) (c.map (value σ)) := by
  have len : (instantiate σ p).flat.length = p.flat.length := by
    simp [Row.flat, Template.flat, instantiate, ground]
  simp only [constraints, accepts, len, List.length_map]
  split
  · next h =>
    rw [matchAxes_iff]
    simp [h, ground, Row.expand, instantiate]
  · next h => simp [h]


def valid (σ : Subst) (env : List Row) (u : Use) : Bool :=
  env[u.source]?.any fun p => accepts p (u.consumer.map (value σ))

theorem gather_eq (σ : Subst) (env : List Template) (us : List Use) :
    (gather env us).any (holds σ) = us.all (valid σ (env.map (instantiate σ))) := by
  induction us with
  | nil => rfl
  | cons u us ih =>
    simp only [gather, valid, List.getElem?_map, List.all_cons]
    cases env[u.source]? with
    | none => rfl
    | some p =>
      simp only [Option.map_some, Option.any_some, Option.bind_eq_bind, Option.bind_some]
      rw [← constraints_iff, ← ih]
      cases constraints p u.consumer <;> cases gather env us <;> simp [holds]

/-- Exactly the stores obtained by re-reading the original definitions and
passing all the original consumer checks. No hypothesis on how σ was found. -/
theorem close_iff (σ : Subst) (pr : Program) (env : List Row) :
    close σ pr = some env ↔
      replay σ pr.definitions = some env ∧ pr.uses.all (valid σ env) := by
  rw [close, replay_eq]
  cases templates pr.definitions with
  | none => simp
  | some ts =>
    simp only [Option.bind_eq_bind, Option.bind_some, Option.map_some, Option.some.injEq]
    by_cases h : ts.map (instantiate σ) = env
    · subst env
      rw [← gather_eq]
      cases gather ts pr.uses <;> simp
    · cases gather ts pr.uses <;> simp [h]

/-- Each plan is local. No environment of chosen loop indices survives
between two operations, even when both uses name the same binding. -/
structure Plan where
  consumer : Literal
  operand : Row

open Shape.Projection

def plan (σ : Subst) (env : List Row) (u : Use) : Option Plan := do
  let p ← env[u.source]?
  let c := u.consumer.map (value σ)
  if Contraction.check p c then some ⟨c, p⟩ else none

def compile (σ : Subst) (pr : Program) : Option (List Plan) := do
  let env ← close σ pr
  pr.uses.mapM (plan σ env)

def Plan.execute {S : Type} (t : Plan) (step : S → List Nat → S) (s : S) : S :=
  run (sizes t.consumer) empty step s (slots t.operand t.consumer)

/-- Direct interpretation of one use. The surface fit test operates on
the expanded pattern. The full independent read pairs drive the fold. -/
def directUse {S : Type} (σ : Subst) (env : List Row)
    (step : S → List Nat → S) (s : S) (u : Use) : Option S := do
  let p ← env[u.source]?
  let c := u.consumer.map (value σ)
  if accepts p c then some ((Contraction.table p c).foldl step s) else none

def interpret {S : Type} (σ : Subst) (pr : Program) (step : S → List Nat → S)
    (s : S) : Option (List S) := do
  let env ← replay σ pr.definitions
  pr.uses.mapM (directUse σ env step s)

private theorem success (σ : Subst) (env : List Row) (us : List Use) :
    (us.mapM (plan σ env)).isSome = us.all (valid σ env) := by
  induction us with
  | nil => rfl
  | cons u us ih =>
    rw [List.mapM_cons, List.all_cons, ← ih]
    generalize us.mapM (plan σ env) = rest
    unfold valid plan
    cases env[u.source]? with
    | none => rfl
    | some p =>
      simp only [Option.any_some, Option.bind_eq_bind, Option.bind_some, Contraction.check_eq]
      cases accepts p (u.consumer.map (value σ)) <;> cases rest <;> rfl

/-- A successful global check guarantees local reconstruction, with no
second feasibility hypothesis and with one plan per use. -/
theorem reconstruct (σ : Subst) (pr : Program) (env : List Row)
    (h : close σ pr = some env) :
    ∃ ts, compile σ pr = some ts ∧ ts.length = pr.uses.length := by
  have ok := ((close_iff σ pr env).mp h).2
  rw [← success] at ok
  obtain ⟨ts, ht⟩ := Option.isSome_iff_exists.mp ok
  refine ⟨ts, by simp [compile, h, ht], ?_⟩
  generalize pr.uses = us at *
  clear ok
  induction us generalizing ts with
  | nil => simp_all
  | cons u us ih =>
    rw [List.mapM_cons] at ht
    cases hp : plan σ env u <;> cases hj : us.mapM (plan σ env) <;> simp_all
    subst ts
    simp [ih]

private theorem compile_eq (σ : Subst) (pr : Program) :
    compile σ pr = (replay σ pr.definitions).bind
      (fun env => pr.uses.mapM (plan σ env)) := by
  unfold compile
  cases h : close σ pr with
  | some env => rw [((close_iff _ _ _).mp h).1]; rfl
  | none =>
    cases hr : replay σ pr.definitions with
    | none => rfl
    | some env =>
      have no : ¬pr.uses.all (valid σ env) := by
        intro ok
        have := (close_iff σ pr env).mpr ⟨hr, ok⟩
        simp [h] at this
      rw [← success] at no
      simpa using (Option.not_isSome_iff_eq_none.mp no).symm

private theorem local_eq {S : Type} (σ : Subst) (env : List Row)
    (step : S → List Nat → S) (s : S) (u : Use) :
    (plan σ env u).map (fun t => t.execute step s) = directUse σ env step s u := by
  unfold plan directUse
  cases env[u.source]? with
  | none => rfl
  | some p =>
    simp only [Option.bind_eq_bind, Option.bind_some, Contraction.check_eq]
    split
    · next h => simp [Plan.execute, Contraction.stream _ _ h]
    · rfl

/-- End-to-end equality, including failure, for arbitrary initial states
and arbitrary order-sensitive reductions at each consumer. -/
theorem execution {S : Type} (σ : Subst) (pr : Program)
    (step : S → List Nat → S) (s : S) :
    (compile σ pr).map (List.map fun t => t.execute step s) = interpret σ pr step s := by
  rw [compile_eq, interpret]
  cases replay σ pr.definitions with
  | none => rfl
  | some env =>
    simp only [Option.bind_eq_bind, Option.bind_some]
    induction pr.uses with
    | nil => rfl
    | cons u us ih =>
      rw [List.mapM_cons, List.mapM_cons, ← local_eq, ← ih]
      cases plan σ env u <;> cases us.mapM (plan σ env) <;> rfl

#print axioms replay_eq
#print axioms close_iff
#print axioms reconstruct
#print axioms execution

end Shape.Surface.Program
