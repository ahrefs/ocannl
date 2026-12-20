import Shape.Binding

/-!
# A finite decision procedure for marked stores

Enumerate one valuation for the whole store. Only the *ranks* need a bound.
Any exact atom absent from the syntax can be sent to top everywhere, even
inside a repeated row. The reduction preserves both flank lengths. It is
for existence, not a description of every solution on an infinite alphabet.
-/
namespace Shape.Decision
open Binding
variable {A D R : Type}

private def constants : Dim A D → List (Option A)
  | .inl _ => []
  | .inr a => [a]

private def literals (t : Term A D R) :=
  (t.left ++ t.right).flatMap constants

private def atoms : Constraint A D R → List (Option A)
  | .same x y | .below x y => constants x ++ constants y
  | .flat t u | .fits t u | .marked t u => literals t ++ literals u

def Supported (xs : List (Option A)) (g : Val A D R) : Prop :=
  (∀ d, g.dim d ∈ xs) ∧ ∀ r, ∀ a ∈ (g.row r).flat, a ∈ xs

private def act (f : Option A → Option A) (w : Row A) : Row A :=
  ⟨w.left.map f, w.right.map f⟩

private def rename (f : Option A → Option A) (g : Val A D R) : Val A D R :=
  ⟨f ∘ g.dim, act f ∘ g.row⟩

private theorem mapChecks (f : Option A → Option A) (top : f none = none)
    (x y : Caps.Word A) (h : Caps.checks x y) :
    Caps.checks (x.map f) (y.map f) := by
  induction y generalizing x with
  | nil => simp [Caps.checks]
  | cons b bs ih =>
    cases x with
    | nil => simp [Caps.checks] at h
    | cons a as =>
      rw [Caps.checks] at h
      simp only [List.map_cons, Caps.checks]
      refine ⟨?_, ih as h.2⟩
      rcases h.1 with rfl | rfl
      · exact .inl top
      · exact .inr rfl

private theorem mapFits (f : Option A → Option A) (top : f none = none)
    (x l r : Caps.Word A) (h : Caps.fits x l r) :
    Caps.fits (x.map f) (l.map f) (r.map f) := by
  rw [Caps.fits_iff] at h ⊢
  simp only [List.length_map, ← List.map_reverse]
  exact ⟨h.1, mapChecks f top _ _ h.2.1, mapChecks f top _ _ h.2.2⟩

private theorem axisRename (f : Option A → Option A) (g : Val A D R) (d : Dim A D)
    (fix : ∀ a ∈ constants d, f a = a) : (rename f g).axis d = f (g.axis d) := by
  cases d with
  | inl => rfl
  | inr a => exact (fix a (by simp [constants])).symm

private theorem termRename (f : Option A → Option A) (g : Val A D R) (t : Term A D R)
    (fix : ∀ a ∈ literals t, f a = a) : t.eval (rename f g) = act f (t.eval g) := by
  have both (ds : List (Dim A D)) (sub : ∀ d ∈ ds, d ∈ t.left ++ t.right) :
      ds.map (rename f g).axis = (ds.map g.axis).map f := by
    rw [List.map_map]
    exact List.map_congr_left fun d hd => axisRename f g d fun a ha =>
      fix a (List.mem_flatMap.mpr ⟨d, sub d hd, ha⟩)
  have l := both t.left fun _ h => List.mem_append_left _ h
  have r := both t.right fun _ h => List.mem_append_right _ h
  unfold Term.eval
  rw [l, r]
  cases t.hole <;> simp [rename, act]

private theorem preserve (f : Option A → Option A) (top : f none = none) (g : Val A D R)
    (c : Constraint A D R) (fix : ∀ a ∈ atoms c, f a = a) (h : c.holds g) :
    c.holds (rename f g) := by
  cases c <;> rw [Constraint.holds] at h ⊢ <;> simp only [atoms, List.forall_mem_append] at fix
  · rw [axisRename f g _ fix.1, axisRename f g _ fix.2, h]
  · rw [axisRename f g _ fix.1, axisRename f g _ fix.2]
    rcases h with h | h
    · exact .inl (by rw [h, top])
    · exact .inr (congrArg f h)
  · rw [termRename f g _ fix.1, termRename f g _ fix.2]
    simpa [act, Row.flat] using congrArg (List.map f) h
  · rw [termRename f g _ fix.1, termRename f g _ fix.2]
    simpa [act, Row.flat] using mapFits f top _ _ _ h
  · rw [termRename f g _ fix.1, termRename f g _ fix.2, h]

variable [DecidableEq A]

def alphabet (cs : Store A D R) := (none :: cs.flatMap atoms).eraseDups

theorem reduce {cs : Store A D R} {g : Val A D R} (h : Models g cs) :
    ∃ v, Models v cs ∧ Supported (alphabet cs) v ∧
      ∀ r, (v.row r).flat.length = (g.row r).flat.length := by
  let f := fun a => if a ∈ alphabet cs then a else none
  have hits (a) : f a ∈ alphabet cs := by
    unfold f
    split
    · assumption
    · simp [alphabet]
  refine ⟨rename f g, ?_, ⟨fun d => hits _, ?_⟩, ?_⟩
  · intro c hc
    apply preserve f (by simp [f]) g c _ (h c hc)
    intro a ha
    have ha' : a ∈ cs.flatMap atoms := List.mem_flatMap.mpr ⟨c, hc, ha⟩
    exact ite_eq_left (by simpa only [alphabet, List.mem_eraseDups, List.mem_cons] using (Or.inr ha' : a = none ∨ a ∈ cs.flatMap atoms))
  · intro r a ha
    change a ∈ (act f (g.row r)).flat at ha
    simp only [act, Row.flat, ← List.map_append] at ha
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp ha
    apply hits
  · intro r
    simp [rename, act, Row.flat]

#print axioms reduce


private def prefixOK : Caps.Word A → Caps.Word A → Bool
  | _, [] => true
  | [], _ :: _ => false
  | a :: xs, b :: ys => (b == none || a == b) && prefixOK xs ys

private theorem prefix_iff (x y : Caps.Word A) :
    prefixOK x y = true ↔ Caps.checks x y := by
  induction y generalizing x with
  | nil => simp [prefixOK, Caps.checks]
  | cons b bs ih => cases x <;> simp [prefixOK, Caps.checks, ih]

private def test (g : Val A D R) : Constraint A D R → Bool
  | .same x y => g.axis x == g.axis y
  | .below x y => g.axis y == none || g.axis x == g.axis y
  | .flat t u => (t.eval g).flat == (u.eval g).flat
  | .marked t u =>
    (t.eval g).flat == (u.eval g).flat && (t.eval g).left.length == (u.eval g).left.length
  | .fits t u =>
    let c := (t.eval g).flat
    let w := u.eval g
    decide (w.left.length + w.right.length ≤ c.length) &&
      (prefixOK c w.left && prefixOK c.reverse w.right.reverse)

def replay (g : Val A D R) (cs : Store A D R) := cs.all (test g)

theorem replay_iff (g : Val A D R) (cs : Store A D R) : replay g cs = true ↔ Models g cs := by
  unfold replay Models
  rw [List.all_eq_true]
  apply forall_congr'
  intro c
  apply forall_congr'
  intro _
  cases c <;> simp [test, Constraint.holds, Caps.fits_iff, prefix_iff, marked_iff]

#print axioms replay_iff
end Shape.Decision
