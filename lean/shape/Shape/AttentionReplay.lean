import Shape.AttentionRank

/-!
# Rank separation on the generated store

Give each inferred port a distinct variable, allocate labels by operation
occurrence, and append three exact scalar pins. Replaying the resulting
83 constraints realizes exactly the solutions of the attention graph.
-/

namespace Shape.Attention

open Binding Generation Port

abbrev Hole := Vertex × Port
abbrev Closing := Answer Atom Empty Hole

private def literal (r : Row Atom) : Term Atom Empty Hole :=
  ⟨r.left.map Sum.inr, none, r.right.map Sum.inr⟩

/-- Only the two inputs, scalar and parameter batches are known.
All other rows, including the final residual, are inferred. -/
def layout (k : Nat) : Layout Atom Empty Hole := fun v p =>
  if v = x then literal (tensor ⟨X k, []⟩ [] [d 8] p)
  else if v = source then literal (tensor ⟨S k, []⟩ [] [d 8] p)
  else if v = scalar then literal (tensor ⟨[], []⟩ [] [none] p)
  else if v ∈ [wq, wk, wv, wo] ∧ p = batch then literal ⟨[], []⟩
  else Term.var (v, p)

/-- Operations 3 and 11 are scores and context (numbering from zero).
Use the same names that `Generation.template` introduces. -/
def store (k : Nat) : Code Atom Empty Hole :=
  .same (.inl (.inr (3, 2))) (.inr (d 2)) ::
  .same (.inl (.inr (3, 3))) (.inr (d 4)) ::
  .same (.inl (.inr (11, 3))) (.inr (d 3)) ::
  generate (layout k) 0 graph

theorem count (k : Nat) : (store k).length = 83 := by rfl

def visible (k : Nat) (g : Closing) : Assignment :=
  read (layout k) (external.pull g)

def Replayed (k : Nat) (t : Assignment) : Prop :=
  ∃ g, visible k g = t ∧ Decision.replay g (store k) = true

private theorem evalLiteral (r : Row Atom) (g : Val Atom Empty Hole) :
    (literal r).eval g = r := by
  simp [literal, Term.eval, Val.axis, List.map_map, Function.comp_def, Sum.elim]

variable {k : Nat} {t : Assignment}

private theorem readable (decl : Declared k t) :
    ∃ g, read (layout k) g = t := by
  refine ⟨⟨Empty.elim, fun h => t h.1 h.2⟩, ?_⟩
  funext v p
  unfold Generation.read layout
  split
  · rename_i h
    rw [evalLiteral, h, decl.first]
  split
  · rename_i h
    rw [evalLiteral, h, decl.second]
  split
  · rename_i h
    rw [evalLiteral, h, decl.constant]
  split
  · rename_i h
    rw [evalLiteral, h.2, decl.parameters v h.1]
  · rw [eval_var]

private theorem occurrence {s : Layout Atom Empty Hole} {g : Closing}
    {op : Op} {j i : Nat} {ops : List Op}
    (found : ops[j]? = some op) (ok : Models g (generate s i ops)) :
    valid (read s (external.pull g)) (labels g (i+j)) op := by
  induction ops generalizing j i with
  | nil => simp at found
  | cons a ops ih =>
    obtain ⟨first, rest⟩ := (generated_cons ..).mp ok
    cases j with
    | zero => simp at found; subst op; exact first
    | succ j =>
      rw [show i + (j+1) = (i+1) + j by omega]
      exact ih (by simpa using found) rest

private theorem pins (g : Closing) (ok : Models g (generate (layout k) 0 graph)) :
    Models g (store k) ↔ Declared k (visible k g) := by
  have score := occurrence (op := scoreOp) (j := 3) rfl ok
  have ctx := occurrence (op := contextOp) (j := 11) rfl ok
  have q : [(labels g 3).dim 2, (labels g 3).dim 3] = (visible k g query output).flat :=
    score.2 (query, hd 0) (by simp) output
  have v : [(labels g 11).dim 2, (labels g 11).dim 3] = (visible k g value output).flat :=
    ctx.2 (value, hd 1) (by simp) output
  simp only [store, models_cons, ok, and_true]
  change ((labels g 3).dim 2 = d 2 ∧ (labels g 3).dim 3 = d 4 ∧
    (labels g 11).dim 3 = d 3) ↔ _
  constructor
  · rintro ⟨h, a, b⟩
    refine ⟨?_, ?_, ?_, ?_, by rw [← q, h, a], ⟨_, by rw [← v, b]⟩⟩
    · funext p
      exact evalLiteral _ _
    · funext p
      exact evalLiteral _ _
    · funext p
      exact evalLiteral _ _
    · intro w hw
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hw
      rcases hw with rfl | rfl | rfl | rfl <;>
        simp [visible, Generation.read, layout, evalLiteral, wq, wk, wv, wo, x, source, scalar]
  · intro h
    obtain ⟨e, eq⟩ := h.valueAxes
    have qeq := q.trans h.queryAxes
    have veq := v.trans eq
    simp only [List.cons.injEq, and_true] at qeq veq
    exact ⟨qeq.1, qeq.2, veq.2⟩

theorem replayed_iff (k : Nat) (t : Assignment) : Replayed k t ↔ Solution k t := by
  constructor
  · rintro ⟨g, rfl, check⟩
    have model := (Decision.replay_iff ..).mp check
    have ops : Models g (generate (layout k) 0 graph) := by
      simp only [store, models_cons] at model
      exact model.2.2.2
    exact ⟨(pins g ops).mp model, sound _ _ _ _ ops⟩
  · rintro ⟨decl, ok⟩
    obtain ⟨a, rfl⟩ := readable decl
    obtain ⟨g, eq, ops⟩ := (generate_iff ..).mpr ok
    subst a
    exact ⟨g, rfl, (Decision.replay_iff ..).mpr ((pins g ops).mpr decl)⟩

theorem replaySeparation (n : Nat) (hn : 2 ≤ n) :
    Minimum (Replayed (n - 2)) (n + 1) ∧
    Minimum (fun t => Replayed (n - 2) t ∧ Endpoints t) (2 * n + 1) := by
  have eq : Replayed (n - 2) = Solution (n - 2) :=
    funext fun t => propext (replayed_iff _ t)
  rw [eq]
  exact separation n hn

#print axioms replayed_iff
#print axioms replaySeparation

end Shape.Attention
