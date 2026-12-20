import Shape.Surface
import Shape.Projection

/-!
# From a composition probe to operation-local iteration

The probe labels every consumer axis by position. An exact operand axis
reads at the aligned label. A broadcast top reads zero and an implicit
axis adds no operand coordinate. This models the contracted rows, with
one result scalar per outer index.
-/
namespace Shape.Surface
open Shape.Projection Axis

def sizes : Literal → Sizes
  | [], _ => 0
  | d :: _, 0 => d.val
  | _ :: ds, i+1 => sizes ds i

def width : Option Width → Nat
  | some d => d.val
  | none => 1

def axes : Pattern → Nat → List Axis
  | [], _ => []
  | some _ :: xs, i => label i :: axes xs (i + 1)
  | none :: xs, i => pin 1 0 :: axes xs (i + 1)

@[simp] theorem axes_length (xs : Pattern) (i : Nat) :
    (axes xs i).length = xs.length := by
  induction xs generalizing i with
  | nil => rfl
  | cons x xs ih => cases x <;> simp [axes, ih]

theorem axes_append (xs ys : Pattern) (i : Nat) :
    axes (xs ++ ys) i = axes xs i ++ axes ys (i + xs.length) := by
  induction xs generalizing i with
  | nil => simp [axes]
  | cons x xs ih =>
    have h : i + 1 + xs.length = i + (xs.length + 1) := by omega
    cases x <;> simp [axes, ih, h]

private theorem extent_iff (xs : Pattern) (c : Literal) (len : c.length = xs.length)
    (s : Sizes) (i : Nat) (hs : ∀ j, s (i + j) = sizes c j) :
    fits xs c ↔ (axes xs i).map (extent s) = xs.map width := by
  induction xs generalizing c i with
  | nil => simp_all [axes, fits]
  | cons x xs ih =>
    cases c with
    | nil => simp at len
    | cons d c =>
      have head : s i = d.val := by simpa [sizes] using hs 0
      have tail (j : Nat) : s (i + 1 + j) = sizes c j := by
        rw [show i + 1 + j = i + (j + 1) by omega, hs, sizes]
      have next := ih c (Nat.succ.inj len) _ tail
      cases x with
      | none => simp [axes, extent, fits, width, next]
      | some e => simp [axes, extent, fits, width, next, head, Subtype.ext_iff, eq_comm (a := e.val)]

def aligned (p : Row) (k : Nat) : List Axis :=
  axes p.left 0 ++ axes p.right (p.left.length + k)

private theorem append_iff {α : Type} {l r u v : List α} (len : l.length = u.length) :
    (l ++ r = u ++ v) ↔ (l = u ∧ r = v) :=
  ⟨fun h => List.append_inj h len, fun ⟨hl, hr⟩ => by rw [hl, hr]⟩

private theorem gap_extent (k : Nat) (s : Sizes) (i : Nat) :
    (axes (List.replicate k none) i).map (extent s) =
      (List.replicate k none).map width := by
  induction k generalizing i with
  | zero => rfl
  | succ k ih => simp [List.replicate_succ, axes, extent, width, ih]

/-- A rank check plus exact extent equality for the *projected* operand
is necessary and sufficient for surface acceptance. -/
theorem accepts_iff_aligned (p : Row) (c : Literal) :
    accepts p c ↔ p.flat.length ≤ c.length ∧
      (aligned p (c.length - p.flat.length)).map (extent (sizes c)) = p.flat.map width := by
  rw [accepts, Bool.and_eq_true, decide_eq_true_eq]
  by_cases h : p.flat.length ≤ c.length
  · rw [extent_iff _ c (by rw [Row.expand_length]; omega) (sizes c) 0 (by simp)]
    have len : ((axes p.left 0).map (extent (sizes c))).length = (p.left.map width).length := by
      simp
    simp only [Row.expand, aligned, axes_append, Row.flat, List.length_append,
      List.length_replicate, Nat.zero_add, List.map_append, List.append_assoc, gap_extent,
      append_iff len, List.append_cancel_left_eq]
  · simp [h]

private theorem axes_top (x : Pattern) (h : ∀ a ∈ x, a = none) (i j : Nat) :
    axes x i = axes x j := by
  induction x generalizing i j with
  | nil => rfl
  | cons a x ih =>
    have eq := h a (by simp)
    subst a
    rw [axes, axes, ih (fun a ha => h a (by simp [ha])) (i+1) (j+1)]

private theorem shift_aligned (l x r : Pattern) (k : Nat)
    (h : (Row.mk l (x ++ r)).signature = (Row.mk (l ++ x) r).signature) :
    aligned ⟨l, x ++ r⟩ k = aligned ⟨l ++ x, r⟩ k := by
  simp only [aligned, axes_append, Nat.zero_add, List.length_append, List.append_assoc]
  rw [axes_top x ((shift_iff _ _ _).mp h) _ l.length,
      show l.length + k + x.length = l.length + x.length + k by omega]

theorem aligned_eq {p q : Row} (h : Equivalent p q) (k : Nat) :
    aligned p k = aligned q k := by
  have eq := (observable_iff _ _).mp h
  obtain ⟨l, r⟩ := p
  obtain ⟨u, v⟩ := q
  have flat : l ++ r = u ++ v := congrArg Prod.fst eq
  rcases List.append_eq_append_iff.mp flat with ⟨x, rfl, rfl⟩ | ⟨x, rfl, rfl⟩
  · exact shift_aligned _ _ _ k eq
  · exact (shift_aligned _ _ _ k eq.symm).symm

/-- Each contraction event carries the consumer address followed by
the complete operand address. Failure is separate from zero events. -/
def slots (p : Row) (c : Literal) : List Axis :=
  (List.range c.length).map label ++ aligned p (c.length - p.flat.length)

def events (p : Row) (c : Literal) : Option (List (List Nat)) :=
  if accepts p c then some (generate (sizes c) empty (slots p c)) else none

/-- The finite shape test also decides agreement of all ordered
contraction traces. Even the explicit singleton coordinates agree. -/
theorem events_iff (p q : Row) :
    (∀ c, events p c = events q c) ↔ (passes p q && passes q p) := by
  rw [eight_probes]
  constructor
  · intro h c
    have hh := congrArg Option.isSome (h c)
    cases hp : accepts p c <;> cases hq : accepts q c <;> simp_all [events]
  · intro h c
    have flat : p.flat = q.flat := congrArg Prod.fst ((observable_iff _ _).mp h)
    simp only [events, slots, h c, flat, aligned_eq h]

/-- Contract against the first output row of a row-major range matrix,
with the row-major operand [3,5], on consumer input [3,3,5]. -/
private def dot (total : Nat) : List Nat → Nat
  | [i,j,k,u,v] => total + ((i * 3 + j) * 5 + k) * (u * 5 + v)
  | _ => total

private def repeated : Literal := [three, three, ⟨5, by decide⟩]
private def start : Row := ⟨[], [some three, some ⟨5, by decide⟩]⟩
private def middle : Row := ⟨[some three], [some ⟨5, by decide⟩]⟩

-- Both shapes fit. Dropping the marker silently changes which of
-- the two size-three axes indexes the same operand.
#guard accepts start repeated && accepts middle repeated
#guard run (sizes repeated) empty dot 0 (slots start repeated) == 7770
#guard run (sizes repeated) empty dot 0 (slots middle repeated) == 9270

#print axioms accepts_iff_aligned
#print axioms events_iff

end Shape.Surface
