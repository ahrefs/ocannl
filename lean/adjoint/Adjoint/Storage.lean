import Std

/-!
# Sharing cells between iterations of a backward pass

A mask or other intermediate supplies one value per event. A layout stores
one value per cell. A dependency key records everything about an event that
can affect its value, for fixed inputs. For example, a window gate may read
both the input at the current position and the maximum for the current window.

The finite checker below takes the events, dependency key and candidate
layouts as inputs. It does not inspect the tensor data. Its completeness is
relative to *arbitrary* functions of the supplied key. Discovering that key
in the compiler, emitting race-free writes, and selecting layouts by speed
instead of cell count are separate problems.
-/

namespace Adjoint.Storage

variable {I K V : Type}

/-- Slots may be arbitrary outside the active events. This permits an
empty allocation even when the ambient event type is inhabited. -/
structure Layout (I : Type) where
  cells : Nat
  slot : I → Nat

def InBounds (events : List I) (p : Layout I) : Prop :=
  ∀ i ∈ events, p.slot i < p.cells

/-- Equality of slots forces equality of the observed values. -/
def Respects (events : List I) (p : Layout I) (value : I → V) : Prop :=
  ∀ i ∈ events, ∀ j ∈ events, p.slot i = p.slot j → value i = value j

/-- A bounded array represents the value by one direct read per event. -/
def Stores (events : List I) (p : Layout I) (value : I → V) : Prop :=
  ∃ data : Fin p.cells → V, ∀ i ∈ events,
    ∃ h : p.slot i < p.cells, data ⟨p.slot i, h⟩ = value i

/-- Reference store. First event at a slot wins. Unused cells get a default. -/
def materialize [Inhabited V] (events : List I) (p : Layout I) (value : I → V)
    (a : Fin p.cells) : V :=
  match events with
  | [] => default
  | i :: rest => if p.slot i = a.val then value i else materialize rest p value a

theorem materialize_read [Inhabited V] {events : List I} {p : Layout I} {value : I → V}
    (same : Respects events p value)
    (i : I) (hi : i ∈ events) (h : p.slot i < p.cells) :
    materialize events p value ⟨p.slot i, h⟩ = value i := by
  induction events with
  | nil => simp at hi
  | cons j rest ih =>
    simp only [materialize]
    split
    · next eq => exact same j (by simp) i hi eq
    · next ne =>
      apply ih (fun a ha b hb => same a (by simp [ha]) b (by simp [hb]))
      rcases List.mem_cons.mp hi with rfl | hrest
      · exact False.elim (ne rfl)
      · exact hrest

/-- Value-specific criterion. No dependency approximation is involved. -/
theorem store_iff [Inhabited V] {events : List I} {p : Layout I} {value : I → V} :
    Stores events p value ↔ InBounds events p ∧ Respects events p value := by
  constructor
  · rintro ⟨data, h⟩
    constructor
    · intro i hi
      obtain ⟨bi, _⟩ := h i hi
      exact bi
    · intro i hi j hj he
      obtain ⟨bi, vi⟩ := h i hi
      obtain ⟨bj, vj⟩ := h j hj
      rw [← vi, ← vj]
      exact congrArg data (Fin.ext he)
  · rintro ⟨bounds, same⟩
    exact ⟨materialize events p value,
      fun i hi => ⟨bounds i hi, materialize_read same i hi _⟩⟩

/-- Every function of the key can be represented, with a fresh store for
each function. An inhabited value type lets us fill unused slots. -/
def Universal (events : List I) (key : I → K) (p : Layout I) : Prop :=
  ∀ (V : Type) [Inhabited V] (f : K → V), Stores events p (f ∘ key)

/-- Quadratic reference decision procedure for a finite event domain. -/
def supports [DecidableEq K] (events : List I) (key : I → K) (p : Layout I) : Bool :=
  events.all fun i =>
    decide (p.slot i < p.cells) &&
    events.all fun j => decide (p.slot i = p.slot j → key i = key j)

theorem supports_iff [DecidableEq K] {events : List I} {key : I → K} {p : Layout I} :
    supports events key p = true ↔ Universal events key p := by
  simp only [supports, List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · intro h V inst f
    apply store_iff.mpr
    exact ⟨fun i hi => (h i hi).1,
      fun i hi j hj he => congrArg f ((h i hi).2 j hj he)⟩
  · intro h i hi
    -- A single bit, testing equality to this key, separates any bad pair.
    obtain ⟨bounds, same⟩ := store_iff.mp (h Bool (fun k => decide (key i = k)))
    refine ⟨bounds i hi, ?_⟩
    intro j hj he
    simpa using (same i hi j hj he).symm

/-- Pick the smallest certified allocation, keeping the first in a tie. -/
def choose [DecidableEq K] (events : List I) (key : I → K) :
    List (Layout I) → Option (Layout I)
  | [] => none
  | p :: ps =>
    let best := choose events key ps
    if supports events key p then
      match best with
      | none => some p
      | some q => if p.cells ≤ q.cells then some p else some q
    else best

/-- The optimization domain is the supplied layouts and the objective is
allocated cell count. Unused slots count toward the allocation. -/
def Best (events : List I) (key : I → K) (ps : List (Layout I)) :
    Option (Layout I) → Prop
  | none => ∀ p ∈ ps, ¬ Universal events key p
  | some p => p ∈ ps ∧ Universal events key p ∧
    ∀ q ∈ ps, Universal events key q → p.cells ≤ q.cells

theorem choose_spec [DecidableEq K] (events : List I) (key : I → K) (ps : List (Layout I)) :
    Best events key ps (choose events key ps) := by
  induction ps with
  | nil => simp [choose, Best]
  | cons p ps ih =>
    simp only [choose]
    cases hb : choose events key ps with
    | none =>
      rw [hb] at ih
      simp only [Best] at ih
      split
      · next ok =>
        refine ⟨by simp, supports_iff.mp ok, ?_⟩
        intro q hq h
        rcases List.mem_cons.mp hq with rfl | mem
        · exact Nat.le_refl _
        · exact False.elim (ih q mem h)
      · next no =>
        intro q hq h
        rcases List.mem_cons.mp hq with rfl | mem
        · exact no (supports_iff.mpr h)
        · exact ih q mem h
    | some b =>
      rw [hb] at ih
      obtain ⟨member, safe, minimal⟩ := ih
      split
      · next ok =>
        simp only
        split
        · next le =>
          refine ⟨by simp, supports_iff.mp ok, ?_⟩
          intro q hq h
          rcases List.mem_cons.mp hq with rfl | mem
          · exact Nat.le_refl _
          · exact Nat.le_trans le (minimal q mem h)
        · next gt =>
          refine ⟨by simp [member], safe, ?_⟩
          intro q hq h
          rcases List.mem_cons.mp hq with rfl | mem
          · exact Nat.le_of_not_ge gt
          · exact minimal q mem h
      · next no =>
        refine ⟨by simp [member], safe, ?_⟩
        intro q hq h
        rcases List.mem_cons.mp hq with rfl | mem
        · exact False.elim (no (supports_iff.mpr h))
        · exact minimal q mem h

/-!
## The optimum without layout restrictions

A dense enumeration of the observed keys gives a reference layout. Its
index lookup can be expensive. The candidate selector above lets a caller
restrict admissible address arithmetic, e.g. to existing tensor slots.
-/

section
variable [DecidableEq K]

/-- Distinct active keys in the order of their last occurrences. -/
def keys (key : I → K) : List I → List K
  | [] => []
  | i :: rest =>
    let ks := keys key rest
    if key i ∈ ks then ks else key i :: ks

theorem keys_nodup (key : I → K) (events : List I) : (keys key events).Nodup := by
  induction events with
  | nil => simp [keys]
  | cons i rest ih =>
    simp only [keys]
    split
    · exact ih
    · next h => exact List.nodup_cons.mpr ⟨h, ih⟩

theorem mem_keys {k : K} {key : I → K} {events : List I} :
    k ∈ keys key events ↔ ∃ i ∈ events, key i = k := by
  rw [← List.mem_map]
  induction events with
  | nil => simp [keys]
  | cons i rest ih =>
    simp only [keys, List.map_cons, List.mem_cons, ← ih]
    split
    · next h =>
      constructor
      · exact Or.inr
      · rintro (rfl | mem) <;> assumption
    · simp

def packed (events : List I) (key : I → K) : Layout I :=
  let ks := keys key events
  ⟨ks.length, fun i => ks.idxOf (key i)⟩

theorem packed_safe (events : List I) (key : I → K) :
    Universal events key (packed events key) := by
  intro V inst f
  refine ⟨fun a => f ((keys key events)[a.val]'a.isLt), ?_⟩
  intro i hi
  have mem : key i ∈ keys key events := mem_keys.mpr ⟨i, hi, rfl⟩
  refine ⟨List.idxOf_lt_length_of_mem mem, ?_⟩
  simp [packed]

/-- A layout supporting every function of the key must even be able
to store the keys themselves. Each distinct key then needs a cell. -/
theorem packed_minimal {events : List I} {key : I → K} {p : Layout I}
    (h : Universal events key p) : (packed events key).cells ≤ p.cells := by
  cases events with
  | nil => simp [packed, keys]
  | cons i rest =>
    letI : Inhabited K := ⟨key i⟩
    obtain ⟨data, read⟩ := h K id
    have sub : keys key (i :: rest) ⊆ (List.finRange p.cells).map data := by
      intro k hk
      obtain ⟨j, hj, rfl⟩ := mem_keys.mp hk
      obtain ⟨b, eq⟩ := read j hj
      exact List.mem_map.mpr ⟨⟨p.slot j, b⟩, List.mem_finRange _, eq⟩
    simpa [packed] using (keys_nodup key (i :: rest)).length_le_of_subset sub

end

namespace Windows

/-- Two windows, each with two positions. The first coordinate is the
output index. The second is the position within that window. -/
abbrev Event := Fin 2 × Fin 2

def events : List Event := [(0,0), (0,1), (1,0), (1,1)]

def operand (stride : Nat) : Layout Event :=
  ⟨stride + 2, fun e => stride * e.1.val + e.2.val⟩

def product : Layout Event := ⟨4, fun e => 2 * e.1.val + e.2.val⟩
def output : Layout Event := ⟨2, fun e => e.1.val⟩

/-- For an overlapping max gate, read the input and its window maximum. -/
def key (e : Event) := ((operand 1).slot e, output.slot e)

-- The input [3,2,1] gives the shared middle cell opposite gates. Here
-- the failing function is an actual max gate, not an arbitrary mask.
def descending (i : Nat) := 3 - i
def peak (i : Nat) := if i = 1 then 2 else 1
def wins (input : Nat → Nat) (k : Nat × Nat) : Bool :=
  input k.1 == max (input k.2) (input (k.2 + 1))

theorem one_mask_per_input_fails :
    ¬ Stores events (operand 1) (wins descending ∘ key) := by
  intro h
  have bad := (store_iff.mp h).2 (0, 1) (by decide) (1, 0) (by decide) rfl
  exact absurd bad (by decide)

/-- The masks for [3,2,1] and [1,2,1] together separate all four
events. So even the family of actual max gates forces four cells for a
fixed direct layout. A scheme storing one winner index per window and
decoding it on read would be outside this model. -/
theorem max_gate_lower_bound {p : Layout Event}
    (allInputs : ∀ x : Nat → Nat, Stores events p (wins x ∘ key)) :
    4 ≤ p.cells := by
  have separates : ∀ i ∈ events, ∀ j ∈ events,
      wins descending (key i) = wins descending (key j) →
      wins peak (key i) = wins peak (key j) → key i = key j := by
    intro i hi j hj
    simp [events] at hi hj
    rcases hi with rfl | rfl | rfl | rfl <;> rcases hj with rfl | rfl | rfl | rfl <;> decide
  obtain ⟨bounds, d⟩ := store_iff.mp (allInputs descending)
  have m := (store_iff.mp (allInputs peak)).2
  have u : Universal events key p := by
    intro V inst f
    refine store_iff.mpr ⟨bounds, ?_⟩
    intro i hi j hj eq
    exact congrArg f (separates i hi j hj (d i hi j hj eq) (m i hi j hj eq))
  exact packed_minimal u

-- A flat input makes every test true. Testing only that data would
-- wrongly suggest that input storage always works for this key.
example : Stores events (operand 1) (fun _ => true) := by
  apply store_iff.mpr
  exact ⟨by simp [InBounds, events, operand], fun _ _ _ _ _ => rfl⟩

example : supports events key (operand 1) = false := by decide
example : supports events (fun e => ((operand 2).slot e, output.slot e))
    (operand 2) = true := by decide
example : supports events key product = true := by decide

-- A gate depending only on the input can be shared across windows.
example : supports events (operand 1).slot (operand 1) = true := by decide

def candidates := [product, output, operand 1]
def cellCount (dep : Event → K) [DecidableEq K] :=
  (choose events dep candidates).map Layout.cells

-- The same candidates yield three different safe minima.
example : cellCount key = some 4 := by decide
example : cellCount (operand 1).slot = some 3 := by decide
example : cellCount output.slot = some 2 := by decide
example : (choose events key [output, operand 1]).isNone = true := by decide

-- Unrestricted packing can do better when all events use one key.
example : (packed events (fun _ => ())).cells = 1 := by decide
example : (packed [] key).cells = 0 := by decide
-- Even a single-valued key cannot justify an out-of-range slot.
example : supports events (fun _ => ()) ⟨1, output.slot⟩ = false := by decide

end Windows

#print axioms store_iff
#print axioms supports_iff
#print axioms choose_spec
#print axioms packed_safe
#print axioms packed_minimal
#print axioms Windows.one_mask_per_input_fails
#print axioms Windows.max_gate_lower_bound

end Adjoint.Storage
