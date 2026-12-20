import Shape.Symbolic
import Shape.SmallModel

/-!
# Bounded and synchronized symbolic search

The traversal chooses a left and a right length for each distinct hole
in the store. At each leaf one scalar propagation replaces enumeration
of all ground words and all named dimension assignments.
-/
namespace Shape.Symbolic
open Binding
variable {A D R B : Type}

def choices (n : Nat) :=
  (List.range (n+1)).flatMap fun k =>
    (List.range (k+1)).map fun i => (i, k-i)

theorem choices_iff (n : Nat) (p : Nat × Nat) :
    p ∈ choices n ↔ p.1 + p.2 ≤ n := by
  obtain ⟨i,j⟩ := p
  simp only [choices, List.mem_flatMap, List.mem_range, List.mem_map, Prod.mk.injEq]
  constructor
  · rintro ⟨k,hk,_,hi,rfl,rfl⟩
    omega
  · intro h
    exact ⟨i+j,by omega,i,by omega,rfl,by omega⟩

theorem choices_length (n : Nat) :
    2 * (choices n).length = (n+1)*(n+2) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have step : (choices (n+1)).length = (choices n).length + (n+2) := by
      unfold choices
      rw [List.range_succ (n := n+1), List.flatMap_append]
      simp
    rw [step, Nat.mul_add, ih, show n+1+2 = n+2+1 by omega,
      Nat.add_mul (n+1) 1, Nat.mul_add (n+1) (n+2) 1, Nat.mul_one, Nat.one_mul]
    omega

/-- Keep the triangular list as a specification. Search ranks, then
positions, stopping as soon as the continuation returns a witness. -/
private def scan (i : Nat) : Nat → (Nat → Option B) → Option B
  | 0, _ => none
  | n+1, k =>
    match k i with
    | none => scan (i+1) n k
    | some b => some b

private theorem scan_eq (i n : Nat) (k : Nat → Option B) :
    scan i n k = (List.range' i n).findSome? k := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    rw [scan, ih, List.range'_succ, List.findSome?_cons]
    cases k i <;> rfl

private def scanChoices (n : Nat) (k : Nat × Nat → Option B) :=
  scan 0 (n+1) fun m => scan 0 (m+1) fun i => k (i,m-i)

private theorem scanChoices_eq (n : Nat) (k : Nat × Nat → Option B) :
    scanChoices n k = (choices n).findSome? k := by
  simp only [scanChoices, scan_eq, ← List.range_eq_range', choices]
  generalize List.range (n+1) = ms
  induction ms with
  | nil => rfl
  | cons m ms ih =>
    rw [List.findSome?_cons, List.flatMap_cons, List.findSome?_append, List.findSome?_map,
      Function.comp_def, ih]
    cases (List.range (m+1)).findSome? (fun i => k (i,m-i)) <;> rfl

variable [DecidableEq R]

private def visit (n : R → Nat) : List R → (Split R → Option B) → Option B
  | [], k => k (fun _ => (0,0))
  | x :: xs, k =>
    scanChoices (n x) fun ij =>
      visit n xs fun p => k (fun r => if r = x then ij else p r)

private theorem visit_sound (n : R → Nat) (xs : List R)
    (k : Split R → Option B) {b : B} (h : visit n xs k = some b) :
    ∃ p, k p = some b ∧ ∀ r, (p r).1 + (p r).2 ≤ n r := by
  induction xs generalizing k with
  | nil => exact ⟨_,h,by simp⟩
  | cons x xs ih =>
    rw [visit, scanChoices_eq] at h
    obtain ⟨ij,hij,hit⟩ := List.exists_of_findSome?_eq_some h
    obtain ⟨p,hp,lim⟩ := ih _ hit
    refine ⟨_,hp,fun r => ?_⟩
    by_cases e : r = x
    · simpa [e] using (choices_iff _ _).mp hij
    · simpa [e] using lim r

private theorem visit_complete (n : R → Nat) (xs : List R)
    (p : Split R) (lim : ∀ r, (p r).1 + (p r).2 ≤ n r)
    (k : Split R → Option B)
    (ok : ∀ q : Split R, (∀ r ∈ xs, q r = p r) → (k q).isSome = true) :
    (visit n xs k).isSome = true := by
  induction xs generalizing k with
  | nil => exact ok _ (by simp)
  | cons x xs ih =>
    rw [visit, scanChoices_eq, List.isSome_findSome?, List.any_eq_true]
    refine ⟨p x,(choices_iff _ _).mpr (lim x),ih _ ?_⟩
    intro q agree
    apply ok
    intro r hr
    by_cases e : r = x
    · simp [e]
    · simp [e, agree r (by simpa [e] using hr)]

variable [DecidableEq A] [DecidableEq D]

def solveWith (n : R → Nat) (cs : Store A D R) :=
  visit n (cs.flatMap Decision.holes).eraseDups fun p => branch p cs

theorem sound {n : R → Nat} {cs : Store A D R} {v : Val A D R}
    (h : solveWith n cs = some v) :
    Models v cs ∧ ∀ r, (v.row r).flat.length ≤ n r := by
  obtain ⟨p,hp,lim⟩ := visit_sound n _ (fun p => branch p cs) h
  obtain ⟨sat,rfl,_⟩ := branch_spec hp
  exact ⟨sat,by simpa [placement, Row.flat] using lim⟩

theorem solveWith_iff (n : R → Nat) (cs : Store A D R) :
    (solveWith n cs).isSome = true ↔ ∃ g, Models g cs ∧ ∀ r, (g.row r).flat.length ≤ n r := by
  constructor
  · intro h
    obtain ⟨v,hv⟩ := Option.isSome_iff_exists.mp h
    exact ⟨v, sound hv⟩
  · rintro ⟨g,hg,lim⟩
    apply visit_complete n _ (placement g) (by simpa [placement, Row.flat] using lim)
    intro p agree
    rw [branch_iff]
    refine ⟨decode p (encode g),?_,placement_decode _ _⟩
    intro c hc
    apply (Decision.agree g (decode p (encode g)) c (fun _ _ => rfl) ?_).mpr (hg c hc)
    intro r hr
    have e := agree r (List.mem_eraseDups.mpr (List.mem_flatMap.mpr ⟨c,hc,hr⟩))
    rw [decode_row (encode g) e, decode_encode]

theorem agrees (n : R → Nat) (cs : Store A D R) :
    (solveWith n cs).isSome = (Decision.solveWith n cs).isSome := by
  exact Bool.eq_iff_iff.mpr ((solveWith_iff n cs).trans (Decision.solveWith_iff n cs).symm)

open SmallModel

theorem unbounded_iff {cs : Store A D R} {F K : Nat}
    (rs : List R) (all : ∀ r, r ∈ rs) (pos : 0 < F)
    (ok : ∀ c ∈ cs, Within F c) (paths : ∀ x y, ∃ n ≤ K, Path cs x y n) :
    (solveWith (fun _ => bound F K rs.length (Decision.alphabet cs).length) cs).isSome = true ↔
      ∃ v, Models v cs :=
  (solveWith_iff _ cs).trans (small_model_path rs all pos ok paths).symm

#print axioms choices_length
#print axioms sound
#print axioms solveWith_iff
#print axioms agrees
#print axioms unbounded_iff

namespace Maxima

private def store : Store Nat Bool Unit :=
  [.flat (.var ()) ⟨[],none,[.inr (some 3)]⟩,
   .fits ⟨[.inl false,.inl true],none,[]⟩ (.var ())]

private def pair (g : Val Nat Bool Unit) := (g.dim false, g.dim true)

/-- Equal ranks permit incomparable maxima. Their only common scalar
upper bound, the pair of tops, cannot satisfy either possible split. -/
theorem incomparable :
    (branch (fun _ => (1,0)) store).map pair = some (some 3,none) ∧
    (branch (fun _ => (0,1)) store).map pair = some (none,some 3) ∧
    ¬ ∃ g, Models g store ∧ pair g = (none,none) := by
  refine ⟨by decide, by decide, ?_⟩
  rintro ⟨g,h,eq⟩
  have pin : (g.row ()).flat = [some 3] := by
    simpa [Constraint.holds, Term.eval, Term.var, Row.flat, Val.axis] using
      ((models_cons ..).mp h).1
  have fit : Caps.fits [none,none] (g.row ()).left (g.row ()).right := by
    have ds := Prod.mk.inj eq
    simpa [Constraint.holds, Term.eval, Term.var, Val.axis, Row.flat, ds.1, ds.2] using
      ((models_cons ..).mp ((models_cons ..).mp h).2).1
  generalize g.row () = u at pin fit
  obtain ⟨l,r⟩ := u
  cases l
  · simp [Row.flat] at pin
    simp [pin, Caps.fits_iff, Caps.checks] at fit
  · simp [Row.flat] at pin
    simp [pin.1, Caps.fits_iff, Caps.checks] at fit

#print axioms incomparable
end Maxima

namespace Rotation

private def a : Dim Nat Empty := .inr (some 3)
private def b : Dim Nat Empty := .inr (some 5)
private def x : Term Nat Empty Unit := .var ()

def rotate : Constraint Nat Empty Unit :=
  .flat ⟨[],some (),[b,a]⟩ ⟨[a,b],some (),[]⟩
def rankTwo : Constraint Nat Empty Unit :=
  .fits x ⟨[.inr none],none,[.inr none]⟩
def base := [rotate,rankTwo]

def after : Constraint Nat Empty Unit := .fits ⟨[],some (),[b]⟩ x
def before : Constraint Nat Empty Unit := .fits ⟨[b],some (),[]⟩ x
def joint := base ++ [after,before]

theorem joint_iff :
    (solveWith (fun _ => 23) joint).isSome = true ↔ ∃ g, Models g joint := by
  have ok : ∀ c ∈ joint, Within 2 c := by
    simp [joint, base, rotate, rankTwo, after, before, x, Term.var, Within, width]
  have cut : bound 2 0 [()].length (Decision.alphabet joint).length = 23 := by decide
  rw [← cut]
  exact unbounded_iff [()] (by simp) (by decide) ok (fun _ _ => ⟨0, by decide, .refl _⟩)

private theorem empty_flank (l r : Caps.Word Nat)
    (rot : (l ++ r) ++ [some 5,some 3] = [some 3,some 5] ++ (l ++ r))
    (shift : Caps.checks (some 5 :: (l ++ r)) l) : l = [] := by
  cases l with
  | nil => rfl
  | cons x xs =>
    have e : x = some 3 := (List.cons.inj rot).1
    simp [Caps.checks, e] at shift

/-- The rotation forces any nonempty word to begin and end with 3.
Each shift then excludes a nonempty flank. The empty word would
require [5,3] = [3,5]. The rank guard forces the positive controls
to have rank at least three. -/
theorem joint_conflict : ¬ ∃ g, Models g joint := by
  rintro ⟨g,h⟩
  simp only [joint, base, rotate, rankTwo, List.cons_append, List.nil_append,
    models_cons, after, before, Constraint.holds, x, eval_var, Caps.fits_iff] at h
  obtain ⟨eqn,_,⟨_,_,suf⟩,⟨_,pre,_⟩,_⟩ := h
  have rot : (g.row ()).flat ++ [some 5,some 3] = [some 3,some 5] ++ (g.row ()).flat := by
    simpa [Term.eval, Val.axis, Row.flat, a, b] using eqn
  have l : (g.row ()).left = [] := by
    apply empty_flank _ (g.row ()).right rot
    simpa [Term.eval, Val.axis, Row.flat, b] using pre
  have r : (g.row ()).right.reverse = [] := by
    apply empty_flank _ (g.row ()).left.reverse
    · simpa [Row.flat] using (congrArg List.reverse rot).symm
    · simpa [Term.eval, Val.axis, Row.flat, b] using suf
  simp at r
  simp [Row.flat, l, r] at rot

/-- Deleting the rotation or either shift admits a ground solution. -/
theorem deletions :
    let g := fun l r => (⟨Empty.elim, fun _ => ⟨l,r⟩⟩ : Val Nat Empty Unit)
    let w := [some 3,some 5,some 3]
    Models (g [some 5] [some 5]) [rankTwo,after,before] ∧
    Models (g w []) (base ++ [after]) ∧
    Models (g [] w) (base ++ [before]) := by
  simp only [← Decision.replay_iff]
  decide

theorem joint_result : (solveWith (fun _ => 23) joint).isSome = false := by
  cases h : (solveWith (fun _ => 23) joint).isSome with
  | false => rfl
  | true => exact absurd (joint_iff.mp h) joint_conflict

-- A large bound on the immediate reflexive case exercises early exit.
#guard (solveWith (fun _ => 1000000) [Constraint.flat x x]).isSome
#guard (choices 23).length == 300
#guard !(solveWith (fun _ => 23) joint).isSome
#guard (solveWith (fun _ => 2) [rankTwo,after,before]).isSome
#guard !(solveWith (fun _ => 2) (base ++ [after])).isSome
#guard !(solveWith (fun _ => 2) (base ++ [before])).isSome
#guard match solveWith (fun _ => 23) (base ++ [after]) with
  | some g => Decision.replay g (base ++ [after]) &&
      (g.row ()).left == [some 3, some 5, some 3] && (g.row ()).right.isEmpty
  | none => false
#guard match solveWith (fun _ => 23) (base ++ [before]) with
  | some g => Decision.replay g (base ++ [before]) &&
      (g.row ()).right == [some 3, some 5, some 3] && (g.row ()).left.isEmpty
  | none => false

#print axioms joint_iff
#print axioms joint_conflict
#print axioms deletions
#print axioms joint_result
end Rotation
end Shape.Symbolic
