import Std

/-!
# Local iteration after shape closing

A closed fragment of §7 of the OCANNL formal core report. An assignment lists
axis occurrences across its slots in a fixed order. A label names an iterated
class *within this operation*. All its occurrences have the same solved extent.
A pin models a fixed position, including a broadcast read at zero.

The direct semantics considers every tuple of in-bounds addresses at the
participating slots independently. It retains exactly those explained by one
valuation of the written labels. The loop generator instead ranges once per
label and reuses its index. Equality of event lists accounts for multiplicity
and order, including when distinct events write the same result cell.

The input already names the local classes. This does not check the OCaml
union-find, global shape inference, or how slots acquire their labels.
Affine indices, block operations and backend scheduling are out of scope.
-/

namespace Shape.Projection

inductive Axis where
  | label (name : Nat)
  | pin (size : Nat) (index : Fin size)

open Axis

/-- Extents are indexed by local label. Distinct labels can have equal sizes. -/
abbrev Sizes := Nat → Nat

def extent (size : Sizes) : Axis → Nat
  | label k => size k
  | pin n _ => n

def eval (v : Nat → Nat) : Axis → Nat
  | label k => v k
  | pin _ i => i.val

/-- Independent enumeration, even for two occurrences of the same label. -/
def addresses (size : Sizes) : List Axis → List (List Nat)
  | [] => [[]]
  | a :: as => (List.range (extent size a)).flatMap fun i =>
      (addresses size as).map (i :: ·)

/-- Indices chosen for earlier occurrences during this operation. -/
abbrev Env := Nat → Option Nat

def empty : Env := fun _ => none

def realizes (e : Env) (as : List Axis) (xs : List Nat) : Prop :=
  ∃ v : Nat → Nat, (∀ k i, e k = some i → v k = i) ∧ as.map (eval v) = xs

open Classical in
noncomputable def direct (size : Sizes) (as : List Axis) : List (List Nat) :=
  (addresses size as).filter fun xs => decide (realizes empty as xs)

def selected (e : Env) : Axis → Option Nat
  | label k => e k
  | pin _ i => some i.val

def bind (e : Env) (a : Axis) (i : Nat) : Env :=
  match a with
  | label k => fun j => if j = k then some i else e j
  | pin _ _ => e

/-- A fresh label runs one loop. A pin or a repeated occurrence uses a
single index. The bound check also covers arbitrary starting environments. -/
def choices (n : Nat) : Option Nat → List Nat
  | none => List.range n
  | some i => if i < n then [i] else []

def generate (size : Sizes) (e : Env) : List Axis → List (List Nat)
  | [] => [[]]
  | a :: as => (choices (extent size a) (selected e a)).flatMap fun i =>
      (generate size (bind e a i) as).map (i :: ·)

private def allows (s : Option Nat) (i : Nat) : Prop :=
  ∀ j, s = some j → i = j

private theorem realizes_cons (e : Env) (a : Axis) (i : Nat) (as : List Axis) (xs : List Nat) :
    realizes e (a :: as) (i :: xs) ↔
      allows (selected e a) i ∧ realizes (bind e a i) as xs := by
  simp only [realizes, List.map_cons, List.cons.injEq]
  cases a with
  | pin n x =>
    simp [allows, selected, bind, eval, eq_comm (a := x.val)]
    grind
  | label k =>
    simp only [eval, allows, selected, bind]
    constructor
    · rintro ⟨v, ok, rfl, eq⟩
      refine ⟨ok k, v, ?_, eq⟩
      intro j t h
      split at h
      · subst j
        exact Option.some.inj h
      · exact ok j t h
    · rintro ⟨allowed, v, ok, eq⟩
      have vk := ok k i (by simp)
      refine ⟨v, ?_, vk, eq⟩
      intro j t h
      by_cases jk : j = k
      · subst j
        exact vk.trans (allowed t h)
      · exact ok j t (by simpa [jk] using h)

section
open Classical

private theorem choices_filter (n : Nat) (s : Option Nat) :
    choices n s = (List.range n).filter (fun i => decide (allows s i)) := by
  cases s with
  | none =>
    exact (List.filter_eq_self.mpr (by simp [allows])).symm
  | some i =>
    simp only [choices, allows, Option.some.injEq, forall_eq']
    rw [List.filter_eq, List.count_range]
    split <;> rfl

private theorem prune (is : List Nat) (rows : List (List Nat)) (s : Option Nat)
    (p : List Nat → Prop) (q : Nat → List Nat → Prop)
    (hp : ∀ i xs, p (i :: xs) ↔ allows s i ∧ q i xs) :
    ((is.filter fun i => decide (allows s i)).flatMap fun i =>
      (rows.filter fun xs => decide (q i xs)).map (i :: ·)) =
    (is.flatMap fun i => rows.map (i :: ·)).filter (fun xs => decide (p xs)) := by
  induction is with
  | nil => simp
  | cons i is ih =>
    by_cases h : allows s i <;>
      simp [h, List.filter_map, Function.comp_def, hp, ih]

private theorem generate_eq (size : Sizes) (e : Env) (as : List Axis) :
    generate size e as =
      (addresses size as).filter (fun xs => decide (realizes e as xs)) := by
  induction as generalizing e with
  | nil =>
    have h : realizes e [] [] := by
      refine ⟨fun k => (e k).getD 0, ?_, rfl⟩
      intro k i hk
      simp [hk]
    simp [generate, addresses, h]
  | cons a as ih =>
    simp only [generate, addresses, choices_filter, ih]
    exact prune _ _ _ _ _ (fun i xs => realizes_cons e a i as xs)

end

theorem generate_correct (size : Sizes) (as : List Axis) :
    generate size empty as = direct size as :=
  generate_eq size empty as

private theorem addresses_nodup (size : Sizes) (as : List Axis) :
    (addresses size as).Nodup := by
  induction as with
  | nil => simp [addresses]
  | cons a as ih =>
    rw [addresses, List.nodup_iff_pairwise_ne, List.pairwise_flatMap]
    constructor
    · intro i _
      rw [List.pairwise_map]
      exact List.Pairwise.imp (fun ne eq => ne (List.cons.inj eq).2) ih
    · refine List.Pairwise.imp ?_ List.nodup_range
      intro i j ne x hx y hy
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hy
      exact fun eq => ne (List.cons.inj eq).1

private theorem mem_addresses (size : Sizes) (as : List Axis) (v : Nat → Nat) :
    as.map (eval v) ∈ addresses size as ↔ ∀ a ∈ as, eval v a < extent size a := by
  induction as with
  | nil => simp [addresses]
  | cons a as ih =>
    simp [addresses, List.mem_flatMap, List.mem_map, ih]

/-- A tuple is generated exactly if it has a common in-bounds valuation. -/
theorem mem_generate (size : Sizes) (as : List Axis) (xs : List Nat) :
    xs ∈ generate size empty as ↔
      ∃ v : Nat → Nat, (∀ a ∈ as, eval v a < extent size a) ∧ as.map (eval v) = xs := by
  classical
  rw [generate_correct, direct, List.mem_filter, decide_eq_true_eq]
  constructor
  · rintro ⟨mem, v, _, rfl⟩
    exact ⟨v, (mem_addresses size as v).mp mem, rfl⟩
  · rintro ⟨v, ok, rfl⟩
    exact ⟨(mem_addresses size as v).mpr ok, v, by simp [empty], rfl⟩

/-- Each legal tuple occurs exactly once. Distinct tuples may still
write the same output cell in a reduction. -/
theorem generate_once (size : Sizes) (as : List Axis) :
    (generate size empty as).Nodup := by
  rw [generate_correct, direct]
  exact (addresses_nodup size as).sublist List.filter_sublist

/-- Stream the loop nest without building the list of all events. The
step can read and write an arbitrary state, including accumulator cells. -/
def run {S : Type} (size : Sizes) (e : Env) (step : S → List Nat → S)
    (state : S) : List Axis → S
  | [] => step state []
  | a :: as => (choices (extent size a) (selected e a)).foldl
      (fun s i => run size (bind e a i) (fun t xs => step t (i :: xs)) s as) state

private theorem run_generate {S : Type} (size : Sizes) (e : Env) (step : S → List Nat → S)
    (state : S) (as : List Axis) :
    run size e step state as = (generate size e as).foldl step state := by
  induction as generalizing e step state with
  | nil => rfl
  | cons a as ih =>
    simp only [run, generate, List.foldl_flatMap, List.foldl_map, ih]

/-- In occurrence order, no algebraic laws on the accumulator are needed. -/
theorem run_correct {S : Type} (size : Sizes) (step : S → List Nat → S)
    (state : S) (as : List Axis) :
    run size empty step state as = (direct size as).foldl step state := by
  rw [run_generate, generate_correct]

private theorem output_of_map (lhs rhs : List Axis) (v : Nat → Nat) :
    ((lhs ++ rhs).map (eval v)).take lhs.length = lhs.map (eval v) := by
  rw [List.map_append]
  simpa only [List.length_map] using
    (List.take_left (l₁ := lhs.map (eval v)) (l₂ := rhs.map (eval v)))

/-- §7.6(i). In a nonempty product, the output address distinguishes
all generated tuples iff the output mentions every nonsingleton label.
List the output axes first, followed by all input slots concatenated. -/
theorem output_injective_iff (size : Sizes) (lhs rhs : List Axis)
    (positive : ∀ k, label k ∈ lhs ++ rhs → 0 < size k) :
    (∀ x ∈ generate size empty (lhs ++ rhs), ∀ y ∈ generate size empty (lhs ++ rhs),
      x.take lhs.length = y.take lhs.length → x = y) ↔
    (∀ k, label k ∈ lhs ++ rhs → 1 < size k → label k ∈ lhs) := by
  constructor
  · intro separates k mem large
    apply Classical.byContradiction
    intro hidden
    let u : Nat → Nat := fun _ => 0
    let v : Nat → Nat := fun j => if j = k then 1 else 0
    have x : (lhs ++ rhs).map (eval u) ∈ generate size empty (lhs ++ rhs) := by
      refine (mem_generate ..).mpr ⟨u, ?_, rfl⟩
      rintro (⟨j⟩ | ⟨n, i⟩) ha
      · exact positive j ha
      · exact i.isLt
    have y : (lhs ++ rhs).map (eval v) ∈ generate size empty (lhs ++ rhs) := by
      refine (mem_generate ..).mpr ⟨v, ?_, rfl⟩
      rintro (⟨j⟩ | ⟨n, i⟩) ha
      · by_cases h : j = k
        · simpa [eval, extent, v, h] using large
        · simpa [eval, extent, v, h] using positive j ha
      · exact i.isLt
    have same : (lhs.map (eval u)) = lhs.map (eval v) := by
      apply List.map_congr_left
      rintro (⟨j⟩ | ⟨n, i⟩) ha
      · have ne : j ≠ k := fun h => hidden (h ▸ ha)
        simp [eval, u, v, ne]
      · rfl
    have eq := separates _ x _ y (by rw [output_of_map, output_of_map, same])
    have bad := List.map_inj_left.mp eq (label k) mem
    simp [eval, u, v] at bad
  · intro visible x hx y hy same
    obtain ⟨u, hu, rfl⟩ := (mem_generate ..).mp hx
    obtain ⟨v, hv, rfl⟩ := (mem_generate ..).mp hy
    rw [output_of_map, output_of_map] at same
    apply List.map_congr_left
    rintro (⟨k⟩ | ⟨n, i⟩) ha
    · by_cases h : 1 < size k
      · exact List.map_inj_left.mp same _ (visible k ha h)
      · have h₁ : u k < size k := hu _ ha
        have h₂ : v k < size k := hv _ ha
        change u k = v k
        omega
    · rfl

/-- Every output axis of size greater than one must be a label that
does not occur on another output axis. Singleton axes impose no test. -/
def covers : Sizes → List Axis → Prop
  | _, [] => True
  | size, label k :: as => (1 < size k → label k ∉ as) ∧ covers size as
  | size, pin n _ :: as => n ≤ 1 ∧ covers size as

private theorem mem_addresses_cons (size : Sizes) (a : Axis) (as : List Axis) (xs : List Nat) :
    xs ∈ addresses size (a :: as) ↔
      ∃ i, i < extent size a ∧ ∃ ys ∈ addresses size as, i :: ys = xs := by
  simp [addresses, List.mem_flatMap, List.mem_map]

private theorem covers_iff (size : Sizes) (as : List Axis)
    (positive : ∀ k, label k ∈ as → 0 < size k) :
    covers size as ↔ ∀ xs ∈ addresses size as, ∃ v, as.map (eval v) = xs := by
  induction as with
  | nil => simp [covers, addresses]
  | cons a as ih =>
    have tail : ∀ k, label k ∈ as → 0 < size k :=
      fun k hk => positive k (List.mem_cons_of_mem a hk)
    have head : 0 < extent size a := by
      cases a with
      | label k => exact positive k (by simp)
      | pin _ i => exact Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt
    have zeros : as.map (eval (fun _ => 0)) ∈ addresses size as := by
      apply (mem_addresses ..).mpr
      rintro (⟨k⟩ | ⟨n, i⟩) ha
      · exact tail k ha
      · exact i.isLt
    constructor
    · intro ok xs hx
      obtain ⟨i, hi, ys, hy, rfl⟩ := (mem_addresses_cons ..).mp hx
      cases a with
      | label k =>
        obtain ⟨fresh, rest⟩ := ok
        obtain ⟨v, rfl⟩ := (ih tail).mp rest ys hy
        refine ⟨fun j => if j = k then i else v j, ?_⟩
        simp only [List.map_cons, List.cons.injEq, eval, ite_true]
        refine ⟨trivial, List.map_congr_left ?_⟩
        rintro (⟨j⟩ | ⟨n, x⟩) hj
        · by_cases h : j = k
          · subst j
            have h₁ : v k < size k := (mem_addresses ..).mp hy _ hj
            have h₂ : ¬ 1 < size k := fun large => fresh large hj
            change i < size k at hi
            simp only [eval, ite_true]
            omega
          · simp [eval, h]
        · rfl
      | pin n x =>
        obtain ⟨one, rest⟩ := ok
        obtain ⟨v, rfl⟩ := (ih tail).mp rest ys hy
        change i < n at hi
        exact ⟨v, congrArg (· :: as.map (eval v)) (show x.val = i by omega)⟩
    · intro full
      have rest : covers size as := by
        apply (ih tail).mpr
        intro ys hy
        obtain ⟨v, h⟩ := full _ ((mem_addresses_cons ..).mpr ⟨0, head, ys, hy, rfl⟩)
        exact ⟨v, (List.cons.inj h).2⟩
      have choose (i : Nat) (hi : i < extent size a) :=
        full _ ((mem_addresses_cons ..).mpr ⟨i, hi, _, zeros, rfl⟩)
      cases a with
      | label k =>
        refine ⟨?_, rest⟩
        intro large dup
        obtain ⟨v, h⟩ := choose 1 large
        have one : v k = 1 := (List.cons.inj h).1
        have zero : v k = 0 := List.map_inj_left.mp (List.cons.inj h).2 _ dup
        omega
      | pin n x =>
        refine ⟨?_, rest⟩
        apply Nat.le_of_not_gt
        intro large
        obtain ⟨_, h₀⟩ := choose 0 head
        obtain ⟨_, h₁⟩ := choose 1 large
        have zero : x.val = 0 := (List.cons.inj h₀).1
        have one : x.val = 1 := (List.cons.inj h₁).1
        omega

/-- §7.6(ii). Surjectivity onto output cells depends only on output
labels and pins when all occurring labels have positive size. -/
theorem output_surjective_iff (size : Sizes) (lhs rhs : List Axis)
    (positive : ∀ k, label k ∈ lhs ++ rhs → 0 < size k) :
    (∀ xs ∈ addresses size lhs,
      ∃ x ∈ generate size empty (lhs ++ rhs), x.take lhs.length = xs) ↔ covers size lhs := by
  classical
  rw [covers_iff size lhs (fun k h => positive k (List.mem_append_left rhs h))]
  constructor
  · intro full xs hx
    obtain ⟨x, mem, rfl⟩ := full xs hx
    obtain ⟨v, _, rfl⟩ := (mem_generate ..).mp mem
    exact ⟨v, (output_of_map ..).symm⟩
  · intro full xs hx
    obtain ⟨v, rfl⟩ := full xs hx
    let w := fun k => if label k ∈ lhs then v k else 0
    refine ⟨_, (mem_generate ..).mpr ⟨w, ?_, rfl⟩, ?_⟩
    · rintro (⟨k⟩ | ⟨n, i⟩) ha
      · change w k < size k
        unfold w
        split
        · next h => exact (mem_addresses ..).mp hx _ h
        · exact positive k ha
      · exact i.isLt
    · rw [output_of_map]
      apply List.map_congr_left
      rintro (⟨k⟩ | ⟨n, i⟩) ha
      · simp [eval, w, ha]
      · rfl

/- Executable controls. A single vector [2,3] fills both input slots.
Reducing its self outer product to a scalar gives 25. Mistakenly sharing
projection ids across the two occurrences (gh-ocannl-1476) gives 13. -/
private def selfProduct (total : Nat) : List Nat → Nat
  | [i, j] => total + (i + 2) * (j + 2)
  | _ => total

#guard run (fun _ => 2) empty selfProduct 0 [label 0, label 1] == 25
#guard run (fun _ => 2) empty selfProduct 0 [label 0, label 0] == 13

-- Output i, input i, singleton broadcast operand. Both iterations
-- of the larger class keep the broadcast read at zero.
#guard generate (fun _ => 2) empty [label 0, label 0, pin 1 0] == [[0, 0, 0], [1, 1, 0]]

-- With no labels, the empty product still emits one event. Pinning
-- an output of size two visits just one of its two cells.
#guard generate (fun _ => 2) empty [] == [[]]
#guard generate (fun _ => 2) empty [pin 2 1] == [[1]]

-- Why §7.6 needs the nonempty-product hypothesis. A scalar output has
-- one address, but an empty input-only factor leaves it untouched.
#guard addresses (fun _ => 0) [] == [[]]
#guard generate (fun _ => 0) empty [label 0] == []

#print axioms generate_correct
#print axioms generate_once
#print axioms mem_generate
#print axioms output_injective_iff
#print axioms output_surjective_iff
#print axioms run_correct

end Shape.Projection
