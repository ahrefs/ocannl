import Shape.SymbolicSearch
import Shape.Compact

/-!
# Symbolic search from parsed operation graphs

Use the visible rank budget and inferred local label budget, or derive
all bounds from synchronized groups. Both routes generate one store
and retain one assignment for the whole graph.
-/
namespace Shape.Symbolic
open Binding Generation SmallModel
variable {A D R : Type} [DecidableEq A] [DecidableEq D] [DecidableEq R]

def infer (s : Layout A D R) (n : R → Nat) (ops : List Op) :=
  solveWith (Sum.elim n (fun _ => GraphDecision.localBudget s n ops)) (generate s 0 ops)

theorem infer_iff (s : Layout A D R) (n : R → Nat) (ops : List Op) :
    (infer s n ops).isSome = true ↔
      ∃ g, acceptsGraph (read s g) ops ∧ ∀ x, (g.row x).flat.length ≤ n x := by
  unfold infer
  rw [agrees]
  exact GraphDecision.infer_iff s n ops

theorem infer_sound {s : Layout A D R} {n : R → Nat} {ops : List Op} {v : Answer A D R}
    (h : infer s n ops = some v) :
    acceptsGraph (read s (external.pull v)) ops ∧
      ∀ x, ((external.pull v).row x).flat.length ≤ n x := by
  obtain ⟨ok,lim⟩ := sound h
  refine ⟨Generation.sound s 0 v ops ok, fun x => ?_⟩
  simpa [Sub.pull, external] using lim (.inl x)

def groups (s : Layout A D R) (ops : List Op) (group : Names R → List (Names R))
    (F K : Nat) :=
  let cs := generate s 0 ops
  let count := (Decision.alphabet cs).length
  solveWith (fun x => bound F K (group x).length count) cs

theorem groups_iff (s : Layout A D R) (ops : List Op) {F K : Nat}
    (group : Names R → List (Names R)) (cover : ∀ x, x ∈ group x)
    (linked : ∀ c ∈ generate s 0 ops, Components.Linked group c)
    (pos : 0 < F) (ok : ∀ c ∈ generate s 0 ops, Within F c)
    (paths : ∀ x y z, y ∈ group x → z ∈ group x → ∃ n ≤ K, Path (generate s 0 ops) y z n) :
    (groups s ops group F K).isSome = true ↔ ∃ g, acceptsGraph (read s g) ops := by
  unfold groups
  dsimp only
  rw [agrees]
  exact Compact.groups_iff s ops group cover linked pos ok paths

theorem groups_sound {s : Layout A D R} {ops : List Op} {v : Answer A D R}
    {group : Names R → List (Names R)} {F K : Nat}
    (h : groups s ops group F K = some v) :
    acceptsGraph (read s (external.pull v)) ops :=
  Generation.sound s 0 v ops (sound h).1

#print axioms infer_iff
#print axioms infer_sound
#print axioms groups_iff
#print axioms groups_sound

section
open Generation.Example

-- The identity fixes the flat output at rank two. Each consumer works
-- separately, with a different placement of that very same output.
private def result (ops : List Op) : Option Nat := do
  let v ← infer graph (fun _ => 2) ops
  guard (Decision.replay v (generate graph 0 ops))
  return (v.row (.inl ())).left.length

#guard result [identity,first] == some 1
#guard result [identity,second] == some 0
#guard !(infer graph (fun _ => 2) [identity,first,second]).isSome

theorem shared_rejects (n : Unit → Nat) : (infer graph n [identity,first,second]).isSome = false := by
  cases e : infer graph n [identity,first,second] with
  | none => rfl
  | some v => exact absurd ⟨v,(sound e).1⟩ incompatible
#print axioms shared_rejects
end

namespace Pair

/-- Each point operation compares equal-rank rows with the same hole.
Their last axes force the same named scalar to two supplied atoms. -/
def layout (a b : Nat) : Layout Nat Unit Bool
  | 0, .output => ⟨[],some false,[.inl ()]⟩
  | 1, .output => ⟨[],some false,[.inr (some a)]⟩
  | 2, .output => ⟨[],some true,[.inl ()]⟩
  | 3, .output => ⟨[],some true,[.inr (some b)]⟩
  | _, _ => ⟨[],none,[]⟩

def ops : List Op := [.point 0 [1], .point 2 [3]]
def singleton (x : Names Bool) := [x]

theorem pair_iff (a b : Nat) :
    (groups (layout a b) ops singleton 1 0).isSome = true ↔
      ∃ g, acceptsGraph (read (layout a b) g) ops := by
  apply groups_iff _ _ _ (by simp [singleton]) _ (by decide)
  · simp [generate, ops, emit, ports, layout, Term.sub, external, Within, width, Term.var]
  · intro x y z hy hz
    simp [singleton] at hy hz
    subst y z
    exact ⟨0,Nat.le_refl _,Path.refl _⟩
  · simp [generate, ops, emit, ports, layout, Term.sub, external, Components.Linked,
      Decision.holes, Term.var]

#guard !(groups (layout 2 3) ops singleton 1 0).isSome
#guard match groups (layout 2 2) ops singleton 1 0 with
  | none => false
  | some v => v.dim (.inl ()) == some 2 && Decision.replay v (generate (layout 2 2) 0 ops)

#print axioms pair_iff
end Pair
end Shape.Symbolic
