import Shape.SymbolicGraph
import Shape.Bridges

/-!
# One-way trees from operation graphs

Restrict the generated names to actual occurrences before asking for a
tree certificate. Only rank and marker placements need to be enumerated.
An incorrect certificate cannot make a successful search unsound.
-/
namespace Shape.Symbolic
open Binding Generation
variable {A D R : Type} [DecidableEq A] [DecidableEq D] [DecidableEq R]

def treeSearch (F : Nat) (cs : Store A D R)
    (tree : Bridges.Tree.Layout {r // r ∈ Compact.support cs}) : Option (Val A D R) :=
  let d := Compact.restrict cs
  let rs := (Compact.support cs).attach
  (solveWith (fun y => Bridges.Tree.bound F rs.length (Decision.alphabet d).length
    (tree.depth y)) d).map (Compact.index cs).pull

theorem tree_sound {F : Nat} {cs : Store A D R} {tree} {v : Val A D R}
    (h : treeSearch F cs tree = some v) : Models v cs := by
  obtain ⟨g,hg,rfl⟩ := Option.map_eq_some_iff.mp h
  exact (models_sub (Compact.index cs) g cs).mp (sound hg).1

theorem tree_iff {F : Nat} {cs : Store A D R} {tree}
    (ok : Bridges.Tree.Valid F tree (Compact.restrict cs)) :
    (treeSearch F cs tree).isSome = true ↔ ∃ g, Models g cs := by
  unfold treeSearch
  dsimp only
  rw [Option.isSome_map, agrees]
  exact (Bridges.Tree.solve_iff ok (Compact.support cs).attach (by simp)).trans
    (Compact.restrict_iff cs)

theorem tree_graph_iff (s : Layout A D R) (ops : List Op) {F : Nat} {tree}
    (ok : Bridges.Tree.Valid F tree (Compact.restrict (generate s 0 ops))) :
    (treeSearch F (generate s 0 ops) tree).isSome = true ↔
      ∃ g, acceptsGraph (read s g) ops := by
  rw [tree_iff ok]
  constructor
  · rintro ⟨h,sat⟩
    exact ⟨_, Generation.sound s 0 h ops sat⟩
  · rintro ⟨g,hg⟩
    obtain ⟨h,_,sat⟩ := (generate_iff s 0 g ops).mpr hg
    exact ⟨h,sat⟩

#print axioms tree_sound
#print axioms tree_iff
#print axioms tree_graph_iff
end Shape.Symbolic
