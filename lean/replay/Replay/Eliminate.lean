import Std

/-! Existential projection of finite systems of dimension equalities. -/

namespace Replay

/-- Ports survive tracing. Private variables belong to one invocation. -/
inductive Var
  | arg (i : Nat)
  | result (i : Nat)
  | param (i : Nat)
  | capture (i : Nat)
  | tmp (i : Nat)
  deriving DecidableEq, Repr

inductive Atom
  | var (x : Var)
  | dim (size : Nat)
  deriving DecidableEq, Repr

abbrev System := List (Atom × Atom)
abbrev Env := Var → Nat

def value (ρ : Env) : Atom → Nat
  | .var x => ρ x
  | .dim n => n

def Solves (ρ : Env) (cs : System) : Prop :=
  ∀ e ∈ cs, value ρ e.1 = value ρ e.2

@[simp] theorem solves_cons (ρ : Env) (a b : Atom) (cs : System) :
    Solves ρ ((a,b) :: cs) ↔ value ρ a = value ρ b ∧ Solves ρ cs := by
  simp [Solves]

@[simp] theorem solves_append (ρ : Env) (as bs : System) :
    Solves ρ (as ++ bs) ↔ Solves ρ as ∧ Solves ρ bs := by
  simp [Solves, or_imp, forall_and]

def replace (x : Var) (a : Atom) : Atom → Atom
  | .var y => if y = x then a else .var y
  | .dim n => .dim n

def substSystem (x : Var) (a : Atom) (cs : System) : System :=
  cs.map fun (b, c) => (replace x a b, replace x a c)

def patch (ρ : Env) (x : Var) (a : Atom) : Env :=
  fun y => if y = x then value ρ a else ρ y

theorem value_replace (ρ : Env) (x : Var) (a b : Atom) :
    value ρ (replace x a b) = value (patch ρ x a) b := by
  cases b with
  | dim => rfl
  | var y => by_cases h : y = x <;> simp [value, replace, patch, h]

theorem solves_subst (ρ : Env) (x : Var) (a : Atom) (cs : System) :
    Solves ρ (substSystem x a cs) ↔ Solves (patch ρ x a) cs := by
  induction cs with
  | nil => simp [Solves, substSystem]
  | cons e cs ih =>
    obtain ⟨b,c⟩ := e
    change Solves ρ ((replace x a b, replace x a c) :: substSystem x a cs) ↔ _
    rw [solves_cons, solves_cons, ih, value_replace, value_replace]

def pivot (hide : Var → Bool) : Atom → Option Var
  | .var x => if hide x then some x else none
  | .dim _ => none

/-- Substitute the first available hidden side throughout the tail.
    Keeping a rigid equation is safe because later substitutions cannot affect it. -/
def project (hide : Var → Bool) : System → System
  | [] => []
  | (a,b) :: cs =>
    match pivot hide a, pivot hide b with
    | some x, _ => project hide (substSystem x b cs)
    | none, some x => project hide (substSystem x a cs)
    | none, none => (a,b) :: project hide cs
termination_by cs => cs.length
decreasing_by all_goals simp [substSystem]

/-- Hidden variables in the supplied environment may be reassigned freely. -/
def Extends (hide : Var → Bool) (ρ : Env) (cs : System) : Prop :=
  ∃ τ, (∀ y, hide y = false → τ y = ρ y) ∧ Solves τ cs

theorem pivot_some {hide : Var → Bool} {a : Atom} {x : Var}
    (h : pivot hide a = some x) : a = .var x ∧ hide x = true := by
  cases a with
  | dim => contradiction
  | var y => cases e : hide y <;> simp_all [pivot]

theorem rigid {hide : Var → Bool} {a : Atom} {ρ τ : Env}
    (h : pivot hide a = none) (agree : ∀ y, hide y = false → τ y = ρ y) :
    value τ a = value ρ a := by
  cases a with
  | dim => rfl
  | var x => apply agree; simpa [pivot] using h

theorem extends_subst {hide : Var → Bool} {ρ : Env} {x : Var} (hx : hide x = true)
    (a : Atom) (cs : System) :
    Extends hide ρ (substSystem x a cs) ↔ Extends hide ρ ((.var x,a) :: cs) := by
  constructor
  · rintro ⟨τ, agree, sat⟩
    refine ⟨patch τ x a, ?_, (solves_cons ..).mpr ⟨?_, (solves_subst ..).mp sat⟩⟩
    · intro y hy
      have ne : y ≠ x := by rintro rfl; simp_all
      simp [patch, ne, agree y hy]
    · cases a with
      | dim => simp [value, patch]
      | var y => by_cases h : y = x <;> simp [value, patch, h]
  · rintro ⟨τ, agree, sat⟩
    obtain ⟨eqn, tail⟩ := (solves_cons ..).mp sat
    change τ x = value τ a at eqn
    have fixed : patch τ x a = τ := by
      funext y
      by_cases h : y = x <;> simp [patch, h, eqn]
    exact ⟨τ, agree, (solves_subst ..).mpr (by rw [fixed]; exact tail)⟩

theorem project_correct (hide : Var → Bool) (ρ : Env) (cs : System) :
    Solves ρ (project hide cs) ↔ Extends hide ρ cs := by
  fun_induction project hide cs with
  | case1 => simp [Solves, Extends]; exact ⟨ρ, by simp⟩
  | case2 a b cs x h ih =>
    obtain ⟨rfl, hx⟩ := pivot_some h
    exact ih.trans (extends_subst hx b cs)
  | case3 a b cs x h _ ih =>
    obtain ⟨rfl, hx⟩ := pivot_some h
    rw [ih, extends_subst hx]
    simp only [Extends, solves_cons, eq_comm (a := value _ (.var x))]
  | case4 a b cs ha hb ih =>
    rw [solves_cons, ih]
    constructor
    · rintro ⟨eqn, τ, agree, sat⟩
      exact ⟨τ, agree, (solves_cons ..).mpr ⟨by rwa [rigid ha agree, rigid hb agree], sat⟩⟩
    · rintro ⟨τ, agree, sat⟩
      obtain ⟨eqn, tail⟩ := (solves_cons ..).mp sat
      rw [rigid ha agree, rigid hb agree] at eqn
      exact ⟨eqn, τ, agree, tail⟩

def temporary : Var → Bool
  | .tmp _ => true
  | _ => false

def trace (cs : System) := project temporary cs

/-- Decide consistency by eliminating every variable. The remaining tests
    are independent of the environment, so evaluating at zero suffices. -/
def consistent (cs : System) : Bool :=
  (project (fun _ => true) cs).all fun (a,b) =>
    decide (value (fun _ => 0) a = value (fun _ => 0) b)

theorem consistent_iff (cs : System) : consistent cs = true ↔ ∃ ρ, Solves ρ cs := by
  have h := project_correct (fun _ => true) (fun _ => 0) cs
  simpa [consistent, Solves, Extends] using h

namespace Examples

/-- A temporary introduced during solving connects two later ports. -/
def chain : System :=
  [(.var (.tmp 0), .var (.arg 0)), (.var (.result 0), .var (.tmp 0)),
   (.var (.tmp 0), .var (.capture 0))]

example : trace chain =
    [(.var (.result 0), .var (.arg 0)), (.var (.arg 0), .var (.capture 0))] := by decide +kernel

example : consistent (chain ++ [(.var (.arg 0), .dim 3),
    (.var (.capture 0), .dim 5)]) = false := by decide +kernel

end Examples

#print axioms project_correct
#print axioms consistent_iff

end Replay
