import Shape.Scalar
import Shape.Decision

/-!
# Deciding marked stores by searching only ranks and marker positions

Fix both flank lengths once per row name. Expand each hole to the same
scalar slots at all its occurrences, preserving its split. Compile the
five source constraints to rank guards and scalar inequalities, then
let Shape.Scalar find a greatest witness for this placement.
-/
namespace Shape.Symbolic
open Binding Scalar
variable {A D R X : Type}

structure Batch (A X : Type) where
  valid : Bool
  edges : List (Edge A X)

def Batch.ok (b : Batch A X) (v : X → Option A) := b.valid = true ∧ Sat b.edges v

private def both (b c : Batch A X) : Batch A X := ⟨b.valid && c.valid, b.edges ++ c.edges⟩

private theorem both_iff (b c : Batch A X) (v : X → Option A) :
    (both b c).ok v ↔ b.ok v ∧ c.ok v := by
  simp only [Batch.ok, both, Sat, Bool.and_eq_true, List.forall_mem_append, and_assoc, and_left_comm]

private def eqDim (x y : Dim A X) : Batch A X := ⟨true, [(x,y),(y,x)]⟩

private theorem eqDim_iff (x y : Dim A X) (v : X → Option A) :
    (eqDim x y).ok v ↔ read v x = read v y := by
  simp only [Batch.ok, eqDim, Sat, List.forall_mem_cons, List.not_mem_nil, Holds,
    true_and, false_implies, implies_true, and_true]
  constructor
  · rintro ⟨h,k⟩
    rcases h with h | h
    · rcases k with k | k
      · exact k.trans h.symm
      · exact k.symm
    · exact h
  · intro e
    exact ⟨.inr e, .inr e.symm⟩

private def eqWord : List (Dim A X) → List (Dim A X) → Batch A X
  | [], [] => ⟨true, []⟩
  | x :: xs, y :: ys => both (eqDim x y) (eqWord xs ys)
  | _, _ => ⟨false, []⟩

private theorem eqWord_iff (xs ys : List (Dim A X)) (v : X → Option A) :
    (eqWord xs ys).ok v ↔ xs.map (read v) = ys.map (read v) := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp [eqWord, Batch.ok, Sat]
  | cons x xs ih =>
    cases ys with
    | nil => simp [eqWord, Batch.ok]
    | cons => simp [eqWord, both_iff, eqDim_iff, ih]

private def flank : List (Dim A X) → List (Dim A X) → Batch A X
  | _, [] => ⟨true, []⟩
  | [], _ :: _ => ⟨false, []⟩
  | x :: xs, y :: ys => both ⟨true, [(x,y)]⟩ (flank xs ys)

private theorem flank_iff (xs ys : List (Dim A X)) (v : X → Option A) :
    (flank xs ys).ok v ↔ Caps.checks (xs.map (read v)) (ys.map (read v)) := by
  induction ys generalizing xs with
  | nil => simp [flank, Batch.ok, Sat, Caps.checks]
  | cons y ys ih =>
    cases xs with
    | nil => simp [flank, Batch.ok, Caps.checks]
    | cons =>
      rw [flank, both_iff, ih]
      simp [Batch.ok, Sat, Holds, Caps.checks]

private def word (t : Term A X Empty) := t.left ++ t.right

private def compile : Constraint A X Empty → Batch A X
  | .same x y => eqDim x y
  | .below x y => ⟨true, [(x,y)]⟩
  | .flat t u => eqWord (word t) (word u)
  | .marked t u => both (eqWord t.left u.left) (eqWord t.right u.right)
  | .fits t u =>
    both ⟨decide (u.left.length + u.right.length ≤ (word t).length), []⟩
      (both (flank (word t) u.left) (flank (word t).reverse u.right.reverse))

private def valuation (v : X → Option A) : Val A X Empty := ⟨v, Empty.elim⟩

private theorem closed (t : Term A X Empty) (v : X → Option A) :
    t.eval (valuation v) = ⟨t.left.map (read v), t.right.map (read v)⟩ := by
  have e : t.hole = none := by cases t.hole with
    | none => rfl
    | some x => exact x.elim
  simp [Term.eval, e, Scalar.read, Val.axis, valuation]

private theorem compile_iff (c : Constraint A X Empty) (v : X → Option A) :
    (compile c).ok v ↔ c.holds (valuation v) := by
  cases c with
  | same x y => exact eqDim_iff x y v
  | below x y =>
    simp [compile, Constraint.holds, Batch.ok, Sat, Holds, Scalar.read, valuation, Val.axis]
  | flat => simp [compile, Constraint.holds, eqWord_iff, closed, word, Row.flat]
  | marked => simp [compile, Constraint.holds, both_iff, eqWord_iff, closed]
  | fits =>
    rw [compile, both_iff, both_iff, flank_iff, flank_iff, Constraint.holds, closed, closed,
      Caps.fits_iff]
    simp [Batch.ok, Sat, word, Row.flat, ← List.map_reverse]

private def batch : Store A X Empty → Batch A X
  | [] => ⟨true, []⟩
  | c :: cs => both (compile c) (batch cs)

private theorem batch_iff (cs : Store A X Empty) (v : X → Option A) :
    (batch cs).ok v ↔ Models (valuation v) cs := by
  induction cs with
  | nil => simp [batch, Batch.ok, Models, Sat]
  | cons c cs ih => rw [batch, both_iff, compile_iff, ih, models_cons]

abbrev Slot (D R : Type) := D ⊕ (R × Bool × Nat)
abbrev Split (R : Type) := R → Nat × Nat

private def slots (r : R) (side : Bool) (n : Nat) : List (Dim A (Slot D R)) :=
  (List.range n).map fun i => .inl (.inr (r,side,i))

private def expand (p : Split R) : Sub A D R (Slot D R) Empty :=
  ⟨fun d => .inl (.inl d), fun r => ⟨slots r false (p r).1, none, slots r true (p r).2⟩⟩

def lower (p : Split R) (cs : Store A D R) := batch (cs.map (Constraint.sub (expand p)))

def decode (p : Split R) (v : Slot D R → Option A) : Val A D R :=
  (expand p).pull (valuation v)

theorem decode_row {p q : Split R} {r : R} (v : Slot D R → Option A) (e : p r = q r) :
    (decode p v).row r = (decode q v).row r := by
  simp only [decode, Sub.pull, expand, e]

theorem lower_iff (p : Split R) (cs : Store A D R) (v : Slot D R → Option A) :
    (lower p cs).ok v ↔ Models (decode p v) cs :=
  (batch_iff _ _).trans (models_sub _ _ _)

def placement (g : Val A D R) : Split R :=
  fun r => ((g.row r).left.length, (g.row r).right.length)

theorem placement_decode (p : Split R) (v : Slot D R → Option A) :
    placement (decode p v) = p := by
  funext r
  simp [placement, decode, Sub.pull, expand, Term.eval, slots]

def encode (g : Val A D R) : Slot D R → Option A
  | .inl d => g.dim d
  | .inr (r,false,i) => (g.row r).left[i]?.join
  | .inr (r,true,i) => (g.row r).right[i]?.join

private theorem reassemble (xs : List (Option A)) :
    (List.range xs.length).map (fun i => xs[i]?.join) = xs := by
  apply List.ext_getElem (by simp)
  intro i _ hi
  simp [List.getElem?_eq_getElem hi]

theorem decode_encode (g : Val A D R) : decode (placement g) (encode g) = g := by
  have rows : (decode (placement g) (encode g)).row = g.row := by
    funext r
    simp [decode, Sub.pull, expand, slots, Term.eval, List.map_map, Function.comp_def,
      Val.axis, valuation, encode, placement, reassemble]
  exact congrArg (Val.mk g.dim) rows

private theorem encode_decode (p : Split R) (v : Slot D R → Option A) (x : Slot D R) :
    encode (decode p v) x = none ∨ encode (decode p v) x = v x := by
  have outside {i n : Nat} (h : ¬ i < n) : (List.range n)[i]? = none :=
    List.getElem?_eq_none (by simp; omega)
  rcases x with d | ⟨r,(_|_),i⟩
  · exact .inr rfl
  · by_cases h : i < (p r).1
    · right
      simp [encode, decode, Sub.pull, expand, slots, Term.eval, Val.axis, valuation, h]
    · left
      simp [encode, decode, Sub.pull, expand, slots, Term.eval, outside h]
  · by_cases h : i < (p r).2
    · right
      simp [encode, decode, Sub.pull, expand, slots, Term.eval, Val.axis, valuation, h]
    · left
      simp [encode, decode, Sub.pull, expand, slots, Term.eval, outside h]

variable [DecidableEq A] [DecidableEq D] [DecidableEq R]

def branch (p : Split R) (cs : Store A D R) : Option (Val A D R) :=
  let b := lower p cs
  if b.valid then (greatest b.edges).map (decode p) else none

/-- Greatest at this placement, comparing the original dimensions and
each position of each flank. Unused slot indices encode to top. -/
theorem branch_spec {p : Split R} {cs : Store A D R} {g : Val A D R}
    (h : branch p cs = some g) :
    Models g cs ∧ placement g = p ∧
    ∀ w, Models w cs → placement w = p → ∀ x, encode g x = none ∨ encode w x = encode g x := by
  unfold branch at h
  dsimp only at h
  split at h
  · rename_i valid
    obtain ⟨v,hv,rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨sat,upper⟩ := greatest_spec hv
    refine ⟨(lower_iff _ _ _).mp ⟨valid,sat⟩, placement_decode _ _, ?_⟩
    rintro w hw rfl x
    have ok := (lower_iff (placement w) cs (encode w)).mpr (by rw [decode_encode]; exact hw)
    rcases encode_decode (placement w) v x with e | e
    · exact .inl e
    · rw [e]; exact upper _ ok.2 x
  · contradiction

theorem branch_iff (p : Split R) (cs : Store A D R) :
    (branch p cs).isSome = true ↔ ∃ g, Models g cs ∧ placement g = p := by
  constructor
  · intro h
    obtain ⟨g,hg⟩ := Option.isSome_iff_exists.mp h
    exact ⟨g,(branch_spec hg).1,(branch_spec hg).2.1⟩
  · rintro ⟨g,hg,rfl⟩
    have ok := (lower_iff (placement g) cs (encode g)).mpr (by rw [decode_encode]; exact hg)
    simp only [branch, ok.1, ↓reduceIte, Option.isSome_map, greatest_iff]
    exact ⟨_,ok.2⟩

#print axioms lower_iff
#print axioms branch_spec
#print axioms branch_iff
end Shape.Symbolic
