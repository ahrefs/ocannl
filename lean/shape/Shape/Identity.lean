import Shape.Surface

/-!
# The marker inherited by an identity permute

A spec repeats the same row on the two sides. The row has one named
ellipsis and pairwise distinct, fresh names for the explicit axes.
Only the counts of names before and after the ellipsis matter here.
-/
namespace Shape.Surface

def place (xs : Pattern) (i : Nat) : Row := ⟨xs.take i, xs.drop i⟩

@[simp] theorem place_flat (xs : Pattern) (i : Nat) : (place xs i).flat = xs :=
  List.take_append_drop _ _

/-- Match the outer axes against a closed input. The ellipsis inherits
the unconsumed part of each flank. An explicit name that runs out of
axes on its own side spills over to the opposite side. Substitute the
residual back between the same explicit names in the result. -/
def reassemble (p : Row) (a b : Nat) : Row :=
  let leftOverlap := min a p.left.length
  let rightOverlap := min b p.right.length
  let left := p.left.drop leftOverlap
  let right := p.right.drop (a - leftOverlap)
  ⟨p.flat.take a ++ left.take (left.length - (b - rightOverlap)),
    right.take (right.length - rightOverlap) ++ p.flat.drop (p.flat.length - b)⟩

def permute (p : Row) (a b : Nat) : Option Row :=
  if a + b ≤ p.flat.length then some (reassemble p a b) else none

/-- Even with spill in either direction, substitution preserves flat
content and clamps the inherited marker to the residual interval. -/
theorem reassemble_eq (p : Row) (a b : Nat) (ok : a + b ≤ p.flat.length) :
    reassemble p a b =
      place p.flat (min (max a p.left.length) (p.flat.length - b)) := by
  let k := min (max a p.left.length) (p.flat.length - b)
  have len : p.flat.length = p.left.length + p.right.length := List.length_append
  have h : a ≤ k := by unfold k; omega
  have t : k ≤ p.flat.length - b := Nat.min_le_right _ _
  unfold reassemble place
  simp only [Row.mk.injEq, List.length_drop]
  constructor
  · change _ = p.flat.take k
    have eq : k = a + (k - a) := by omega
    rw [eq, List.take_add]
    by_cases ha : a ≤ p.left.length
    · rw [Nat.min_eq_left ha]
      have rem : k - a ≤ (p.left.drop a).length := by
        rw [List.length_drop]; unfold k; omega
      have amount : p.left.length - a - (b - min b p.right.length) = k - a := by
        unfold k; omega
      rw [amount, Row.flat, List.drop_append_of_le_length ha, List.take_append_of_le_length rem]
    · have amount : p.left.length - min a p.left.length = 0 := by omega
      rw [amount, show k - a = 0 by unfold k; omega]
      simp
  · change _ = p.flat.drop k
    have split : p.flat.drop k =
        (p.flat.drop k).take (p.flat.length - b - k) ++ p.flat.drop (p.flat.length - b) := by
      have eq := List.take_append_drop (p.flat.length - b - k) (p.flat.drop k)
      rw [List.drop_drop, Nat.add_sub_of_le t] at eq
      exact eq.symm
    rw [split]
    by_cases hk : p.left.length ≤ k
    · have drop : p.flat.drop k = p.right.drop (a - min a p.left.length) := by
        rw [Row.flat, List.drop_append, List.drop_eq_nil_of_le hk, List.nil_append]
        congr 1
        unfold k; omega
      rw [drop]
      congr 2
      unfold k; omega
    · have amount : p.right.length - (a - min a p.left.length) - min b p.right.length = 0 := by
        unfold k at hk; omega
      rw [amount, show p.flat.length - b - k = 0 by unfold k at *; omega]
      simp

theorem permute_eq (p : Row) (a b : Nat) :
    permute p a b = if a + b ≤ p.flat.length then
        some (place p.flat (min (max a p.left.length) (p.flat.length - b)))
      else none := by
  unfold permute
  split
  · rw [reassemble_eq _ _ _ ‹_›]
  · rfl

/-- Writing one distinct explicit name per axis and placing an empty
ellipsis between the two lists makes every particular split expressible. -/
theorem declare_split (p : Row) :
    permute ⟨[], p.flat⟩ p.left.length p.right.length = some p := by
  rw [permute_eq]
  cases p with
  | mk l r => simp [Row.flat, place]

/-- With ordinary left-marked input, the solver selects the first
possible split, just after the leading explicit names. -/
theorem from_literal (l x r : Pattern) :
    permute ⟨[], l ++ x ++ r⟩ l.length r.length = some ⟨l, x ++ r⟩ := by
  rw [permute_eq]
  simp [Row.flat, place]
  rw [Nat.min_eq_left (by omega)]
  simp

/-- Now fix the declaration, rather than varying it. The two explicit
flanks are fixed by their names, while flat equality permits any split
inside the captured block. -/
def FlatModel (l x r : Pattern) (q : Row) : Prop :=
  ∃ u v : Pattern, x = u ++ v ∧ q = ⟨l ++ u, v ++ r⟩

/-- Every flat solution gives the deterministic verdict in every
composition exactly when the entire capture consists of broadcast tops.
In particular, an empty capture discharges the policy choice. -/
theorem policy_independent (l x r : Pattern) (p : Row)
    (chosen : permute ⟨[], l ++ x ++ r⟩ l.length r.length = some p) :
    (∀ q, FlatModel l x r q → Equivalent p q) ↔ ∀ a ∈ x, a = none := by
  rw [from_literal, Option.some.injEq] at chosen
  subst p
  constructor
  · intro h
    have last : FlatModel l x r ⟨l ++ x, r⟩ := ⟨x, [], by simp⟩
    exact (shift_iff _ _ _).mp ((observable_iff _ _).mp (h _ last))
  · rintro h _ ⟨u, v, rfl, rfl⟩
    rw [List.append_assoc u v r, observable_iff, shift_iff]
    exact fun a ha => h a (List.mem_append_left _ ha)

private def threeFive : Pattern := [some three, some ⟨5, by decide⟩]
private def internal : Literal := [three, ⟨9, by decide⟩, ⟨5, by decide⟩]
private def literal : Row := ⟨[], threeFive⟩

-- "..r.. => ..r.." and "i,..r..,j => i,..r..,j" have the same flat
-- identity. Only the second places the inserted axis between i and j.
#guard (permute literal 0 0).map (accepts · internal) == some false
#guard (permute literal 1 1).map (accepts · internal) == some true
#guard permute literal 2 1 == none
example : FlatModel [] threeFive [] (place threeFive 1) :=
  ⟨[some three], [some ⟨5, by decide⟩], rfl, rfl⟩

#print axioms permute_eq
#print axioms declare_split
#print axioms policy_independent

end Shape.Surface
