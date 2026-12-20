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

/-- Assign coordinates only within the consumer's literal domain. -/
def InBounds (c : Literal) (v : Nat → Nat) : Prop :=
  ∀ i, i < c.length → v i < sizes c i

theorem sizes_pos (c : Literal) (i : Nat) : 0 < sizes c i ↔ i < c.length := by
  induction c generalizing i with
  | nil => simp [sizes]
  | cons d c ih =>
    cases i with
    | zero => simp [sizes, d.property]
    | succ i => simp [sizes, ih]

def read (p : Row) (c : Literal) (v : Nat → Nat) : List Nat :=
  (aligned p (c.length - p.flat.length)).map (eval v)

private theorem axes_bound (x : Pattern) (i j : Nat) (h : label j ∈ axes x i) :
    j < i + x.length := by
  induction x generalizing i with
  | nil => contradiction
  | cons d x ih =>
    cases d <;> simp [axes] at h
    · have := ih (i+1) h
      simp; omega
    · rcases h with h | h
      · simp; omega
      · have := ih (i+1) h
        simp; omega

/-- Every such address pair actually occurs in the generated loop nest. -/
theorem read_generated (p : Row) (c : Literal) (ok : accepts p c)
    (v : Nat → Nat) (hv : InBounds c v) :
    (List.range c.length).map v ++ read p c v ∈ generate (sizes c) empty (slots p c) := by
  apply (mem_generate ..).mpr
  refine ⟨v, ?_, by simp [slots, read, Function.comp_def, eval]⟩
  rintro (⟨k⟩ | ⟨n, i⟩) ha
  · apply hv
    have len := ((accepts_iff_aligned p c).mp ok).1
    simp [slots, aligned, Row.flat] at ha len
    rcases ha with h | h | h
    · exact h
    · have := axes_bound _ _ _ h
      omega
    · have := axes_bound _ _ _ h
      omega
  · exact i.isLt

theorem event_iff (p : Row) (c : Literal) (ok : accepts p c) (e : List Nat) :
    e ∈ generate (sizes c) empty (slots p c) ↔
      ∃ v, InBounds c v ∧ e = (List.range c.length).map v ++ read p c v := by
  constructor
  · intro h
    obtain ⟨v, hv, rfl⟩ := (mem_generate ..).mp h
    refine ⟨v, ?_, by simp [slots, read, Function.comp_def, eval]⟩
    intro i hi
    exact hv (label i) (by simp [slots, hi])
  · rintro ⟨v, hv, rfl⟩
    exact read_generated p c ok v hv

private theorem cross (x : Pattern) (c : Literal) (i j : Nat) (ne : i ≠ j)
    (hi : (axes x i).map (extent (sizes c)) = x.map width)
    (hj : (axes x j).map (extent (sizes c)) = x.map width) :
    (∀ v, InBounds c v → (axes x i).map (eval v) = (axes x j).map (eval v)) ↔
      ∀ d ∈ x, width d = 1 := by
  induction x generalizing i j with
  | nil => simp [axes]
  | cons d x ih =>
    have next : i + 1 ≠ j + 1 := by omega
    cases d with
    | none =>
      simp only [axes, List.map_cons, List.cons.injEq, true_and, extent, width] at hi hj ⊢
      simpa [width] using ih _ _ next hi hj
    | some d =>
      simp only [axes, List.map_cons, List.cons.injEq, extent, width, eval] at hi hj ⊢
      have tail := ih _ _ next hi.2 hj.2
      constructor
      · intro h
        have hd : d.val = 1 := by
          apply Classical.byContradiction
          intro hn
          let w : Nat → Nat := fun k => if k = i then 1 else 0
          have hw : InBounds c w := by
            intro k hk
            unfold w
            split
            · subst k
              rw [hi.1]
              have := d.property
              omega
            · exact (sizes_pos c k).mpr hk
          have impossible := (h w hw).1
          simp [w, Ne.symm ne] at impossible
        rintro a (ha : a ∈ some d :: x)
        rcases List.mem_cons.mp ha with rfl | ha
        · exact hd
        · exact (tail.mp fun v hv => (h v hv).2) a ha
      · intro h v hv
        refine ⟨?_, tail.mpr (fun a ha => h a (by simp [ha])) v hv⟩
        have one : d.val = 1 := h _ List.mem_cons_self
        have zero (k : Nat) (hk : sizes c k = d.val) : v k = 0 := by
          have bound := hv k ((sizes_pos c k).mp (by rw [hk]; exact d.property))
          omega
        rw [zero _ hi.1, zero _ hj.1]

/-- Once a *particular* wider literal is known to fit both placements,
the two reads agree at every coordinate exactly when all crossed axes
have width one, including exact singletons of the default basis. -/
theorem fixed_consumer (l x r : Pattern) (c : Literal)
    (wider : (l ++ x ++ r).length < c.length)
    (hp : accepts ⟨l, x ++ r⟩ c) (hq : accepts ⟨l ++ x, r⟩ c) :
    (∀ v, InBounds c v → read ⟨l, x ++ r⟩ c v = read ⟨l ++ x, r⟩ c v) ↔
      ∀ d ∈ x, width d = 1 := by
  let k := c.length - (l ++ (x ++ r)).length
  have ne : l.length + k ≠ l.length := by
    unfold k
    rw [List.append_assoc] at wider
    omega
  have mp := ((accepts_iff_aligned _ _).mp hp).2
  have mq := ((accepts_iff_aligned _ _).mp hq).2
  have mid : l.length + k + x.length = l.length + x.length + k := by omega
  simp only [read, aligned, Row.flat, axes_append, Nat.zero_add, List.append_assoc, List.map_append,
    List.length_append (as := l) (bs := x)] at mp mq ⊢
  have ml := (append_iff (by simp)).mp mp
  have mr := (append_iff (by simp)).mp mq
  have left := ((append_iff (by simp)).mp ml.2).1
  have right := ((append_iff (by simp)).mp mr.2).1
  unfold k at mid
  simp only [List.append_cancel_left_eq, mid, List.append_cancel_right_eq]
  exact cross x c _ _ ne left right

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

-- Crossing a default singleton cannot change its coordinate for a fixed
-- consumer admitting both placements, but can change acceptance.
private def one : Width := ⟨1, by decide⟩
private def before : Row := ⟨[], [some one]⟩
private def after : Row := ⟨[some one], []⟩
#guard events before [one, one] == some [[0,0,0]]
#guard events after [one, one] == events before [one, one]
#guard events before [one, two] == none
#guard events after [one, two] == some [[0,0,0], [0,1,0]]

#print axioms accepts_iff_aligned
#print axioms events_iff
#print axioms event_iff
#print axioms fixed_consumer

end Shape.Surface
