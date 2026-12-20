import Shape.Solve
import Shape.Values

/-!
# Numerical execution of a bundle of projection plans

A literal gets its own data by declaration position, counted from the
oldest binding. Each contraction has independent weights. The generated
code follows an identity chain to one original input. The reference
semantics instead passes arrays through the binding environment.
-/
namespace Shape.Surface.Program
open Values (Data term)

/-- Syntactic routing, independent of the width substitution. Unbound
indices are immaterial since the shape phase rejects them. -/
def origin : List Binding → Nat → Nat
  | [], _ => 0
  | .literal _ :: ds, 0 => ds.length
  | .identity i _ _ :: ds, 0 => origin ds i
  | _ :: ds, i+1 => origin ds i

/-- Direct environment semantics. An identity binds the value of its source. -/
def arrays (inputs : Nat → Data) : List Binding → Nat → Data
  | [] => fun _ => inputs 0
  | d :: ds =>
    let prev := arrays inputs ds
    let v := match d with
      | .literal _ => inputs ds.length
      | .identity i _ _ => prev i
    fun i => Nat.casesOn i v prev

theorem routes (inputs : Nat → Data) (ds : List Binding) (i : Nat) :
    arrays inputs ds i = inputs (origin ds i) := by
  induction ds generalizing i with
  | nil => rfl
  | cons d ds ih =>
    cases i with
    | zero => cases d with
      | literal => rfl
      | identity => exact ih _
    | succ n => cases d <;> exact ih n

structure Kernel where
  source : Nat
  loop : Plan

/-- Preserve the use order and the literal source, even when several
operands share identical shapes and hence identical iteration spaces. -/
def attach (ds : List Binding) (us : List Use) (ts : List Plan) : List Kernel :=
  us.zipWith (fun u t => ⟨origin ds u.source, t⟩) ts

def evaluate (inputs weights : Nat → Data) (j : Nat) : List Kernel → List Int
  | [] => []
  | k :: ks =>
    let step := fun a e => a + term k.loop.consumer (weights j) (inputs k.source) e
    k.loop.execute step 0 :: evaluate inputs weights (j+1) ks

def reference (σ : Subst) (env : List Row) (xs weights : Nat → Data)
    (j : Nat) : List Use → Option (List Int)
  | [] => some []
  | u :: us => do
    let c := u.consumer.map (value σ)
    let step := fun a e => a + term c (weights j) (xs u.source) e
    let v ← directUse σ env step 0 u
    return v :: (← reference σ env xs weights (j+1) us)

def sourceValues (σ : Subst) (pr : Program) (inputs weights : Nat → Data) :=
  (replay σ pr.definitions).bind fun env =>
    reference σ env (arrays inputs pr.definitions) weights 0 pr.uses

private theorem each (σ : Subst) (env : List Row) (ds : List Binding)
    (inputs weights : Nat → Data) (j : Nat) (u : Use) :
    (plan σ env u).map (fun t => t.execute
        (fun a e => a + term t.consumer (weights j) (inputs (origin ds u.source)) e) 0) =
      directUse σ env (fun a e => a + term (u.consumer.map (value σ))
        (weights j) (arrays inputs ds u.source) e) 0 u := by
  rw [routes]
  unfold plan directUse
  cases env[u.source]? with
  | none => rfl
  | some p =>
    simp only [Option.bind_eq_bind, Option.bind_some, Contraction.check_eq]
    split
    · next h => simp [Plan.execute, Contraction.stream _ _ h]
    · rfl

theorem numerical (σ : Subst) (pr : Program) (inputs weights : Nat → Data) :
    (compile σ pr).map (fun ts =>
      evaluate inputs weights 0 (attach pr.definitions pr.uses ts)) =
    sourceValues σ pr inputs weights := by
  rw [compile_eq, sourceValues]
  cases replay σ pr.definitions with
  | none => rfl
  | some env =>
    simp only [Option.bind_some]
    generalize 0 = j
    induction pr.uses generalizing j with
    | nil => rfl
    | cons u us ih =>
      rw [List.mapM_cons, reference, ← each, ← ih (j+1)]
      cases plan σ env u <;> cases us.mapM (plan σ env) <;> rfl

def kernels (pr : Program) : Option (List Kernel) :=
  (prepare pr).map (attach pr.definitions pr.uses)

/-- No witness or projection maps are needed from the caller. -/
theorem end_to_end (pr : Program) (inputs weights : Nat → Data) :
    match solve pr with
    | none => kernels pr = none ∧ ∀ σ, sourceValues σ pr inputs weights = none
    | some θ => ∃ ks, kernels pr = some ks ∧ ks.length = pr.uses.length ∧
        sourceValues (least θ) pr inputs weights = some (evaluate inputs weights 0 ks) := by
  have h := prepare_spec pr
  cases he : solve pr with
  | none =>
    rw [he] at h
    refine ⟨by simp [kernels, h.1], fun σ => ?_⟩
    rw [← numerical, compile, h.2]
    rfl
  | some θ =>
    rw [he] at h
    obtain ⟨ts, ht, len, _⟩ := h
    refine ⟨attach pr.definitions pr.uses ts, by simp [kernels, ht],
      by simp [attach, len], ?_⟩
    simp only [prepare, he, Option.bind_eq_bind, Option.bind_some] at ht
    rw [← numerical, ht]
    rfl

private def twice : Program :=
  ⟨[.identity 1 0 0, .literal [], .literal []],
    [⟨0, []⟩, ⟨1, []⟩, ⟨2, []⟩]⟩

-- Equal shapes, two distinct inputs, a repeated input and independent weights.
#guard (kernels twice).map (evaluate (fun i _ => i + (2 : Int))
  (fun j _ => j + (1 : Int)) 0) == some [2,6,6]

#print axioms routes
#print axioms numerical
#print axioms end_to_end
end Shape.Surface.Program
