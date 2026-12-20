import Shape.Program

/-!
# Principal closing for shared positive widths

Inference leaves equations between constants and variables. Process them
from the tail. The result maps each name to a constant or an unbound
representative. A ground solution must be fixed by this map, and applying
it to *any* ground assignment gives a solution. Choosing one for every
remaining representative therefore realizes the pointwise least closing.
-/
namespace Shape.Surface.Program

abbrev Names := Nat → Dim

def replace (θ : Names) : Dim → Dim
  | .constant d => .constant d
  | .var x => θ x

def realize (θ : Names) (σ : Subst) : Subst := fun x => value σ (θ x)

private theorem realize_id (σ : Subst) : realize Dim.var σ = σ := rfl

private theorem replace_eq (θ : Names) (σ : Subst) (d : Dim) :
    value σ (replace θ d) = value (realize θ σ) d := by cases d <;> rfl

private def bindOne (x : Nat) (d : Dim) : Names :=
  fun y => if x = y then d else .var y

private def equate : Dim → Dim → Option Names
  | .constant u, .constant v => if u = v then some Dim.var else none
  | .var x, d => some (bindOne x d)
  | d, .var x => some (bindOne x d)

/-- Sound for every instance, and fixes every existing solution. -/
def Principal (P : Subst → Prop) : Option Names → Prop
  | none => ∀ σ, ¬ P σ
  | some θ => (∀ σ, P (realize θ σ)) ∧ (∀ σ, P σ → realize θ σ = σ)

private theorem single (x : Nat) (d : Dim) :
    Principal (fun σ => σ x = value σ d) (some (bindOne x d)) := by
  constructor
  · intro σ
    cases d with
    | constant v => simp [realize, bindOne, value]
    | var y =>
      by_cases h : x = y <;> simp [realize, bindOne, value, h]
  · intro σ h
    funext y
    by_cases he : x = y
    · subst y
      simp [realize, bindOne, h]
    · simp [realize, bindOne, he, value]

private theorem equate_spec (a b : Dim) :
    Principal (fun σ => value σ a = value σ b) (equate a b) := by
  cases a with
  | var x => exact single x b
  | constant u =>
    cases b with
    | var x =>
      simpa only [value, equate, eq_comm (a := u)] using single x (.constant u)
    | constant v =>
      by_cases h : u = v <;> simp [equate, h, Principal, realize_id, value]

def unify : Equations → Option Names
  | [] => some Dim.var
  | (a,b) :: rest => do
    let θ ← unify rest
    let φ ← equate (replace θ a) (replace θ b)
    return fun x => replace φ (θ x)

private theorem holds_cons (σ : Subst) (a b : Dim) (es : Equations) :
    holds σ ((a,b) :: es) ↔ value σ a = value σ b ∧ holds σ es := by
  simp [holds]

theorem principal (es : Equations) :
    Principal (fun σ => holds σ es) (unify es) := by
  induction es with
  | nil => simp [unify, Principal, realize_id, holds]
  | cons ab es ih =>
    obtain ⟨a,b⟩ := ab
    rw [unify]
    cases h : unify es with
    | none =>
      rw [h] at ih
      exact fun σ hs => ih σ ((holds_cons ..).mp hs).2
    | some θ =>
      rw [h] at ih
      obtain ⟨sound, fixes⟩ := ih
      have step := equate_spec (replace θ a) (replace θ b)
      simp only [replace_eq] at step
      simp only [Option.bind_eq_bind, Option.bind_some]
      cases h' : equate (replace θ a) (replace θ b) with
      | none =>
        rw [h'] at step
        intro σ hs
        obtain ⟨he, hr⟩ := (holds_cons ..).mp hs
        apply step σ
        rwa [fixes σ hr]
      | some φ =>
        rw [h'] at step
        obtain ⟨next, stay⟩ := step
        have comp (σ : Subst) :
            realize (fun x => replace φ (θ x)) σ = realize θ (realize φ σ) :=
          funext fun x => replace_eq φ σ (θ x)
        constructor
        · intro σ
          rw [comp, holds_cons]
          exact ⟨next σ, sound _⟩
        · intro σ hs
          obtain ⟨he, hr⟩ := (holds_cons ..).mp hs
          rw [comp, stay σ (by simpa only [fixes σ hr] using he), fixes σ hr]

/-- Reject malformed declarations or inconsistent widths. -/
def solve (pr : Program) : Option Names := do
  let env ← templates pr.definitions
  let es ← gather env pr.uses
  unify es

theorem solve_spec (pr : Program) :
    Principal (fun σ => (close σ pr).isSome) (solve pr) := by
  unfold close solve
  cases h : templates pr.definitions with
  | none => simp [Principal]
  | some env =>
    simp only [Option.bind_eq_bind, Option.bind_some]
    cases g : gather env pr.uses with
    | none => simp [Principal]
    | some es =>
      simp only [Option.bind_some]
      have same : (fun σ => (if holds σ es then some (env.map (instantiate σ)) else none).isSome = true)
          = (fun σ => holds σ es = true) := by
        funext σ
        cases holds σ es <;> simp
      rw [same]
      exact principal es

def least (θ : Names) : Subst := realize θ (fun _ => ⟨1, by decide⟩)

theorem least_spec (pr : Program) {θ : Names} (h : solve pr = some θ) :
    (close (least θ) pr).isSome ∧
      ∀ σ, (close σ pr).isSome → ∀ x, (least θ x).val ≤ (σ x).val := by
  have hs := solve_spec pr
  rw [h] at hs
  obtain ⟨ok, fixes⟩ := hs
  refine ⟨ok _, fun σ hv x => ?_⟩
  rw [← fixes σ hv]
  unfold least realize
  cases θ x with
  | constant d => exact Nat.le_refl _
  | var y => exact (σ y).property

/-- Start with a source program only. Each plan carries just a closed
consumer and a marked operand, with no symbolic environment at runtime. -/
def prepare (pr : Program) : Option (List Plan) := do
  let θ ← solve pr
  compile (least θ) pr

theorem prepare_spec (pr : Program) :
    match solve pr with
    | none => prepare pr = none ∧ ∀ σ, close σ pr = none
    | some θ => ∃ ts, prepare pr = some ts ∧ ts.length = pr.uses.length ∧
        ∀ (S : Type) (step : S → List Nat → S) (s : S),
          interpret (least θ) pr step s = some (ts.map fun t => t.execute step s) := by
  cases h : solve pr with
  | none =>
    have hs := solve_spec pr
    rw [h] at hs
    refine ⟨by simp [prepare, h], fun σ => ?_⟩
    simpa using hs σ
  | some θ =>
    obtain ⟨env, he⟩ := Option.isSome_iff_exists.mp (least_spec pr h).1
    obtain ⟨ts, ht, len⟩ := reconstruct _ _ _ he
    refine ⟨ts, by simp [prepare, h, ht], len, fun S step s => ?_⟩
    rw [← execution, ht]
    rfl

/-- Reordering uses can change which variable represents a class, but
cannot change any width chosen by the least closing. -/
theorem order_independent {p q : Program}
    (defs : p.definitions = q.definitions) (uses : p.uses.Perm q.uses) :
    (solve p).map least = (solve q).map least := by
  have agree (σ : Subst) (env : List Row) : close σ p = some env ↔ close σ q = some env := by
    rw [close_iff, close_iff, defs]
    simp only [List.all_eq_true]
    constructor
    · exact fun ⟨eq, h⟩ => ⟨eq, fun u hu => h u (uses.mem_iff.mpr hu)⟩
    · exact fun ⟨eq, h⟩ => ⟨eq, fun u hu => h u (uses.mem_iff.mp hu)⟩
  have ok (σ : Subst) : (close σ p).isSome ↔ (close σ q).isSome := by
    simp only [Option.isSome_iff_exists, agree]
  have sp := solve_spec p
  have sq := solve_spec q
  cases hp : solve p <;> cases hq : solve q
  · rfl
  · rw [hp] at sp
    exact False.elim (sp _ ((ok _).mpr (least_spec q hq).1))
  · rw [hq] at sq
    exact False.elim (sq _ ((ok _).mp (least_spec p hp).1))
  · simp only [Option.map_some, Option.some.injEq]
    funext x
    exact Subtype.ext (Nat.le_antisymm
      ((least_spec p hp).2 _ ((ok _).mpr (least_spec q hq).1) x)
      ((least_spec q hq).2 _ ((ok _).mp (least_spec p hp).1) x))

/-- A single identity on [x, y] commits to the middle split. The first
consumer identifies x with z. The second pins z through that shared x.
The middle axis is free and defaults to one. -/
private def shared (last : Width) : Program :=
  ⟨[.identity 0 1 1, .literal [some (.var 0), some (.var 1)]],
    [⟨0, [.var 2, .var 3, .constant ⟨5, by decide⟩]⟩,
     ⟨0, [.constant ⟨3, by decide⟩, .constant last]⟩]⟩

example : (solve (shared ⟨5, by decide⟩)).map
    (fun θ => (List.range 4).map (fun x => (least θ x).val)) = some [3,5,3,1] := by decide
example : (prepare (shared ⟨9, by decide⟩)).isSome = false := by decide
example : (prepare (shared ⟨5, by decide⟩)).map List.length = some 2 := by decide

#print axioms order_independent
#print axioms principal
#print axioms solve_spec
#print axioms least_spec
#print axioms prepare_spec

end Shape.Surface.Program
