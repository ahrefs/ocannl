import Shape.Binding

/-!
# Backward saturation of scalar constraints

Start every dimension at the broadcast top. A violated edge always has
an exact right endpoint. Every solution must already agree on that atom,
so the left endpoint is forced too. A repair can change only an unassigned
variable and can happen at most once per left endpoint. This simple
implementation rescans the edge list and needs no finite atom alphabet.
-/
namespace Shape.Scalar
open Binding
variable {A X : Type}

abbrev Edge (A X : Type) := Dim A X × Dim A X

def read (v : X → Option A) : Dim A X → Option A := Sum.elim v id

def Holds (v : X → Option A) (e : Edge A X) :=
  read v e.2 = none ∨ read v e.1 = read v e.2

def Sat (es : List (Edge A X)) (v : X → Option A) := ∀ e ∈ es, Holds v e

def Upper (es : List (Edge A X)) (v : X → Option A) :=
  ∀ w, Sat es w → ∀ x, v x = none ∨ w x = v x

private theorem agree {es : List (Edge A X)} {v w : X → Option A}
    (h : Upper es v) (s : Sat es w) (y : Dim A X) (exactY : read v y ≠ none) :
    read w y = read v y := by
  cases y with
  | inr => rfl
  | inl x => exact (h w s x).resolve_left exactY

private theorem forced {es : List (Edge A X)} {v w : X → Option A}
    (h : Upper es v) (s : Sat es w) {x y : Dim A X}
    (mem : (x,y) ∈ es) (bad : ¬ Holds v (x,y)) :
    read w x = read v y := by
  have ne : read v y ≠ none := fun e => bad (.inl e)
  have hit := s _ mem
  change read w y = none ∨ read w x = read w y at hit
  rw [agree h s y ne] at hit
  exact hit.resolve_left ne

variable [DecidableEq X]

private def put (v : X → Option A) (x : X) (a : Option A) (z : X) :=
  if z = x then a else v z

private def pending (v : X → Option A) (e : Edge A X) : Bool := (read v e.1).isNone

private theorem decreases (es : List (Edge A X)) {v : X → Option A}
    {x : X} {y : Dim A X} (mem : (.inl x,y) ∈ es) (fresh : v x = none)
    (atom : read v y ≠ none) :
    (es.filter (pending (put v x (read v y)))).length < (es.filter (pending v)).length := by
  let p := pending (put v x (read v y))
  have sub : es.filter p = (es.filter (pending v)).filter p := by
    rw [List.filter_filter]
    apply List.filter_congr
    rintro ⟨z,b⟩ _
    cases z with
    | inr => simp [p, pending, read, Sum.elim]
    | inl a =>
      by_cases h : a = x <;> simp [p, pending, read, Sum.elim, put, h, fresh]
  rw [sub]
  apply List.length_filter_lt_length_iff_exists.mpr
  exact ⟨(.inl x,y), List.mem_filter.mpr ⟨mem, by simp [pending, read, Sum.elim, fresh]⟩,
    by simpa [p, pending, read, Sum.elim, put] using atom⟩

variable [DecidableEq A]

private def fails (v : X → Option A) (e : Edge A X) : Bool :=
  !(read v e.2 == none || read v e.1 == read v e.2)

omit [DecidableEq X] in
private theorem fails_iff (v : X → Option A) (e : Edge A X) :
    fails v e = true ↔ ¬ Holds v e := by cases h : read v e.2 <;> simp [fails, Holds, h]

private def loop (es : List (Edge A X)) : Nat → (X → Option A) → Option (X → Option A)
  | 0, _ => none
  | fuel+1, v =>
    match es.find? (fails v) with
    | none => some v
    | some (.inr _, _) => none
    | some (.inl x, y) =>
      if (v x).isNone then loop es fuel (put v x (read v y)) else none

private def Verdict (es : List (Edge A X)) : Option (X → Option A) → Prop
  | none => ¬ ∃ w, Sat es w
  | some v => Sat es v ∧ Upper es v

private theorem correct (es : List (Edge A X)) (fuel : Nat) (v : X → Option A)
    (enough : (es.filter (pending v)).length < fuel) (h : Upper es v) :
    Verdict es (loop es fuel v) := by
  induction fuel generalizing v with
  | zero => omega
  | succ fuel ih =>
    rw [loop]
    cases hit : es.find? (fails v) with
    | none =>
      refine ⟨?_, h⟩
      intro e mem
      have ok := List.find?_eq_none.mp hit e mem
      simpa [fails_iff] using ok
    | some e =>
      have mem := List.mem_of_find?_eq_some hit
      have bad := (fails_iff v e).mp (List.find?_some hit)
      obtain ⟨z,y⟩ := e
      cases z with
      | inr a =>
        rintro ⟨w,hw⟩
        exact bad (.inr (forced h hw mem bad))
      | inl x =>
        by_cases fresh : v x = none
        · simp only [fresh, Option.isNone_none, ↓reduceIte]
          apply ih
          · have lt := decreases es mem fresh (fun e => bad (.inl e))
            omega
          intro w hw i
          by_cases eq : i = x
          · subst i
            exact .inr (by simpa [put, read, Sum.elim] using forced h hw mem bad)
          · simpa [put, eq] using h w hw i
        · simp only [Option.isNone_iff_eq_none, fresh, ↓reduceIte]
          rintro ⟨w,hw⟩
          exact bad (.inr (((h w hw x).resolve_left fresh).symm.trans (forced h hw mem bad)))

def greatest (es : List (Edge A X)) := loop es (es.length + 1) (fun _ => none)

private theorem verdict (es : List (Edge A X)) : Verdict es (greatest es) :=
  correct es _ _ (Nat.lt_succ_of_le (List.length_filter_le _ _)) (fun _ _ _ => .inl rfl)

theorem greatest_spec {es : List (Edge A X)} {v : X → Option A}
    (h : greatest es = some v) : Sat es v ∧ Upper es v := by
  have k := verdict es
  rw [h] at k
  exact k

theorem greatest_iff (es : List (Edge A X)) :
    (greatest es).isSome = true ↔ ∃ v, Sat es v := by
  have k := verdict es
  cases e : greatest es with
  | none =>
    rw [e] at k
    exact ⟨by simp, fun h => absurd h k⟩
  | some v => exact ⟨fun _ => ⟨v, (greatest_spec e).1⟩, fun _ => rfl⟩

#print axioms greatest_spec
#print axioms greatest_iff
end Shape.Scalar
