import Shape.Alignment

/-!
# Direct semantics of a contracted pair of rows

For one outer position, enumerate all pairs of addresses in the two physical
arrays. Keep exactly the pairs agreeing at the explicit flanks of the operand.
An exact axis compares coordinates. A broadcast top requires operand index
zero. The consumer can have extra coordinates between the flanks.

The reference evaluator below uses only rows, extents and coordinates. In
particular it takes no class names, projection equations or iteration order
from the loop generator. It is intentionally inefficient.
-/
namespace Shape.Surface.Contraction

/-- Cartesian product in lexicographic order. The empty shape has one address. -/
def box : List Nat → List (List Nat)
  | [] => [[]]
  | n :: ns => (List.range n).flatMap fun i => (box ns).map (i :: ·)

/-- Read an exact flank consecutively, replacing wildcard coordinates by zero. -/
def flank (v : Nat → Nat) : Pattern → Nat → List Nat
  | [], _ => []
  | some _ :: ds, i => v i :: flank v ds (i + 1)
  | none :: ds, i => 0 :: flank v ds (i + 1)

def pair (p : Row) (c : Literal) (v : Nat → Nat) : List Nat :=
  (List.range c.length).map v ++
    (flank v p.left 0 ++ flank v p.right (c.length - p.right.length))

def matchesPair (p : Row) (c : Literal) (xs : List Nat) : Bool :=
  decide (pair p c (fun i => xs[i]?.getD 0) = xs)

def domain (p : Row) (c : Literal) : List Nat :=
  c.map Subtype.val ++ p.flat.map width

def table (p : Row) (c : Literal) : List (List Nat) :=
  (box (domain p c)).filter (matchesPair p c)

open Shape.Projection Axis

private theorem flank_eq (v : Nat → Nat) (ds : Pattern) (i : Nat) :
    (axes ds i).map (eval v) = flank v ds i := by
  induction ds generalizing i with
  | nil => rfl
  | cons d ds ih => cases d <;> simp [axes, eval, ih, flank]

private theorem slots_eq (p : Row) (c : Literal) (ok : p.flat.length ≤ c.length)
    (v : Nat → Nat) : (slots p c).map (eval v) = pair p c v := by
  unfold Row.flat at ok
  rw [List.length_append] at ok
  simp only [slots, aligned, Row.flat, List.length_append, List.map_append, flank_eq,
    List.map_map, Function.comp_def, eval, pair,
    show p.left.length + (c.length - (p.left.length + p.right.length)) =
      c.length - p.right.length by omega]

private theorem flank_congr (xs : Pattern) (i n : Nat) (len : i + xs.length ≤ n)
    {u v : Nat → Nat} (h : ∀ j, j < n → u j = v j) :
    flank u xs i = flank v xs i := by
  induction xs generalizing i with
  | nil => rfl
  | cons d xs ih =>
    rw [List.length_cons] at len
    have tail := ih (i + 1) (by omega)
    cases d <;> simp [flank, tail, h i (by omega)]

private theorem matches_iff (p : Row) (c : Literal) (ok : p.flat.length ≤ c.length)
    (xs : List Nat) :
    matchesPair p c xs ↔ realizes empty (slots p c) xs := by
  simp only [matchesPair, decide_eq_true_eq, realizes, slots_eq p c ok]
  constructor
  · exact fun h => ⟨_, by simp [empty], h⟩
  · rintro ⟨v, _, rfl⟩
    let u : Nat → Nat := fun i => (pair p c v)[i]?.getD 0
    have agree (i : Nat) (hi : i < c.length) : u i = v i := by
      unfold u pair
      rw [List.getElem?_append_left (by simpa using hi), List.getElem?_map,
        List.getElem?_range hi]
      rfl
    have h : (List.range c.length).map u = (List.range c.length).map v :=
      List.map_congr_left fun i hi => agree i (List.mem_range.mp hi)
    simp only [Row.flat, List.length_append] at ok
    change pair p c u = pair p c v
    rw [pair, pair, h, flank_congr p.left 0 _ (by omega) agree,
      flank_congr p.right (c.length - p.right.length) _ (by omega) agree]

private theorem consumer_extents (c : Literal) :
    (List.range c.length).map (sizes c) = c.map Subtype.val := by
  induction c with
  | nil => rfl
  | cons d c ih =>
    simp [List.range_succ_eq_map, List.map_map, Function.comp_def, sizes, ih]

private theorem box_eq (s : Sizes) (as : List Axis) :
    addresses s as = box (as.map (extent s)) := by
  induction as with
  | nil => rfl
  | cons a as ih => simp [addresses, box, ih]

/-- The local reconstruction checks the extent of every physical operand
axis. In particular exact singleton axes need to match the consumer. -/
def check (p : Row) (c : Literal) : Bool :=
  decide (p.flat.length ≤ c.length) &&
    decide ((aligned p (c.length - p.flat.length)).map (extent (sizes c)) = p.flat.map width)

theorem check_eq (p : Row) (c : Literal) : check p c = accepts p c := by
  rw [Bool.eq_iff_iff, accepts_iff_aligned]
  simp [check]

theorem extents (p : Row) (c : Literal) (ok : accepts p c) :
    (slots p c).map (extent (sizes c)) = domain p c := by
  simp only [slots, List.map_append, ((accepts_iff_aligned _ _).mp ok).2, domain,
    List.map_map, Function.comp_def, extent, consumer_extents]

/-- Re-derive all local classes and pins. The direct domain uses independent
physical extents. Equality includes the order and multiplicity of all pairs. -/
theorem ordered (p : Row) (c : Literal) (ok : accepts p c) :
    generate (sizes c) empty (slots p c) = table p c := by
  classical
  rw [generate_correct, direct, box_eq, extents p c ok, table]
  apply List.filter_congr
  intro xs _
  rw [Bool.eq_iff_iff, decide_eq_true_eq, matches_iff p c ((accepts_iff_aligned p c).mp ok).1]

def within : List Nat → List Nat → Prop
  | [], [] => True
  | i :: xs, n :: ns => i < n ∧ within xs ns
  | _, _ => False

/-- One bound per physical coordinate, with no truncation of either list. -/
theorem bounded (p : Row) (c : Literal) (ok : accepts p c) (xs : List Nat)
    (h : xs ∈ generate (sizes c) empty (slots p c)) :
    within xs (domain p c) := by
  rw [ordered p c ok, table, List.mem_filter] at h
  have hb := h.1
  clear h
  generalize domain p c = ns at *
  induction ns generalizing xs with
  | nil =>
    simp [box] at hb
    subst xs
    exact True.intro
  | cons n ns ih =>
    simp only [box, List.mem_flatMap, List.mem_range, List.mem_map] at hb
    obtain ⟨i, hi, ys, hy, rfl⟩ := hb
    exact ⟨hi, ih ys hy⟩

theorem stream {S : Type} (p : Row) (c : Literal) (ok : accepts p c)
    (step : S → List Nat → S) (s : S) :
    run (sizes c) empty step s (slots p c) = (table p c).foldl step s := by
  rw [run_correct, ← generate_correct, ordered p c ok]

#print axioms ordered
#print axioms bounded
#print axioms stream

end Shape.Surface.Contraction
