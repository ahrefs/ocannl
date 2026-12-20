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
section
omit [DecidableEq A]

/- A store can mention only finitely many names even when fresh names
come from Nat. Read the syntax rather than requiring a finite name type. -/
private def dimNames : Dim A D → List D
  | .inl d => [d]
  | .inr _ => []

private def axes (t : Term A D R) := (t.left ++ t.right).flatMap dimNames

def dims : Constraint A D R → List D
  | .same x y | .below x y => dimNames x ++ dimNames y
  | .flat t u | .fits t u | .marked t u => axes t ++ axes u

def holes : Constraint A D R → List R
  | .same .. | .below .. => []
  | .flat t u | .fits t u | .marked t u => t.hole.toList ++ u.hole.toList

private theorem axisAgree (g v : Val A D R) (x : Dim A D)
    (h : ∀ d ∈ dimNames x, v.dim d = g.dim d) : v.axis x = g.axis x := by
  cases x with
  | inl d => exact h d (by simp [dimNames])
  | inr => rfl

private theorem termAgree (g v : Val A D R) (t : Term A D R)
    (hd : ∀ d ∈ axes t, v.dim d = g.dim d)
    (hr : ∀ r ∈ t.hole.toList, v.row r = g.row r) :
    t.eval v = t.eval g := by
  have both (ds : List (Dim A D)) (sub : ∀ d ∈ ds, d ∈ t.left ++ t.right) :
      ds.map v.axis = ds.map g.axis :=
    List.map_congr_left fun d h => axisAgree g v d fun a ha =>
      hd a (List.mem_flatMap.mpr ⟨d, sub d h, ha⟩)
  have hole : t.hole.map v.row = t.hole.map g.row := by
    cases e : t.hole with
    | none => rfl
    | some r => rw [Option.map_some, Option.map_some, hr r (by simp [e])]
  unfold Term.eval
  rw [hole, both t.left (fun _ h => List.mem_append_left _ h),
    both t.right (fun _ h => List.mem_append_right _ h)]

theorem agree (g v : Val A D R) (c : Constraint A D R)
    (hd : ∀ d ∈ dims c, v.dim d = g.dim d)
    (hr : ∀ r ∈ holes c, v.row r = g.row r) :
    c.holds v ↔ c.holds g := by
  cases c <;> simp only [Constraint.holds, dims, holes, List.forall_mem_append] at *
  · rw [axisAgree g v _ hd.1, axisAgree g v _ hd.2]
  · rw [axisAgree g v _ hd.1, axisAgree g v _ hd.2]
  all_goals rw [termAgree g v _ hd.1 hr.1, termAgree g v _ hd.2 hr.2]

private def words (xs : List (Option A)) : Nat → List (Caps.Word A)
  | 0 => [[]]
  | n + 1 => xs.flatMap fun x => (words xs n).map (x :: ·)

private theorem words_iff (xs : List (Option A)) (n : Nat) (w : Caps.Word A) :
    w ∈ words xs n ↔ w.length = n ∧ ∀ a ∈ w, a ∈ xs := by
  induction n generalizing w with
  | zero => cases w <;> simp [words]
  | succ n ih =>
    cases w with
    | nil => simp [words]
    | cons x w => simp [words, ih, and_assoc, and_left_comm, and_comm]

private def rows (xs : List (Option A)) (n : Nat) : List (Row A) :=
  (List.range (n+1)).flatMap fun i =>
    (List.range (n-i+1)).flatMap fun j =>
      (words xs i).flatMap fun l => (words xs j).map (fun r => ⟨l,r⟩)

private theorem rows_iff (xs : List (Option A)) (n : Nat) (w : Row A) :
    w ∈ rows xs n ↔ w.flat.length ≤ n ∧ ∀ a ∈ w.flat, a ∈ xs := by
  obtain ⟨l,r⟩ := w
  simp only [rows, List.mem_flatMap, List.mem_range, List.mem_map, Row.mk.injEq,
    words_iff, Row.flat, List.length_append, List.forall_mem_append]
  constructor
  · rintro ⟨i, hi, j, hj, _, ⟨hl, hxs⟩, _, ⟨hr, hys⟩, rfl, rfl⟩
    exact ⟨by omega, hxs, hys⟩
  · rintro ⟨h, hl, hr⟩
    exact ⟨l.length, by omega, r.length, by omega, l, ⟨rfl, hl⟩, r, ⟨rfl, hr⟩, rfl, rfl⟩

private def assign {X Y : Type} [DecidableEq X] (ys : X → List Y) (fallback : Y) :
    List X → List (X → Y)
  | [] => [fun _ => fallback]
  | x :: xs => (ys x).flatMap fun y =>
    (assign ys fallback xs).map fun f z => if z = x then y else f z

private theorem assign_complete {X Y : Type} [DecidableEq X] (ys : X → List Y) (fallback : Y)
    (xs : List X) (g : X → Y) (h : ∀ x, g x ∈ ys x) :
    ∃ f ∈ assign ys fallback xs, ∀ x ∈ xs, f x = g x := by
  induction xs with
  | nil => exact ⟨_, List.mem_singleton_self _, by simp⟩
  | cons x xs ih =>
    obtain ⟨f, hf, eq⟩ := ih
    refine ⟨_, List.mem_flatMap.mpr ⟨g x, h x, List.mem_map.mpr ⟨f, hf, rfl⟩⟩, ?_⟩
    intro z hz
    by_cases e : z = x
    · simp [e]
    · simp [e, eq z (by simpa [e] using hz)]

private theorem assign_sound {X Y : Type} [DecidableEq X] (ys : X → List Y) (fallback : Y)
    (xs : List X) (h : ∀ x, fallback ∈ ys x) (f : X → Y) (hf : f ∈ assign ys fallback xs) :
    ∀ x, f x ∈ ys x := by
  induction xs generalizing f with
  | nil =>
    simp only [assign, List.mem_singleton] at hf
    exact hf.symm ▸ h
  | cons x xs ih =>
    obtain ⟨y, hy, g, hg, rfl⟩ := by
      simpa only [assign, List.mem_flatMap, List.mem_map] using hf
    intro z
    change (if z = x then y else g z) ∈ ys z
    split
    · subst z; exact hy
    · exact ih g hg z


end

variable [DecidableEq D] [DecidableEq R]

private def candidates (n : R → Nat) (cs : Store A D R) : List (Val A D R) :=
  let xs := alphabet cs
  let ds := assign (fun _ => xs) none (cs.flatMap dims).eraseDups
  let rs := assign (fun r => rows xs (n r)) ⟨[],[]⟩ (cs.flatMap holes).eraseDups
  ds.flatMap fun d => rs.map (Val.mk d)

/- The lists above specify an order, not a data structure to build at
runtime. Each traversal receives a continuation returning none to ask for
another candidate, or some witness to stop all enclosing traversals. -/
section
omit [DecidableEq A] [DecidableEq D] [DecidableEq R]
variable {X Y B : Type}

private theorem findFlat (xs : List X) (f : X → List Y) (k : Y → Option B) :
    (xs.flatMap f).findSome? k = xs.findSome? fun x => (f x).findSome? k := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.flatMap_cons, List.findSome?_append, ih, List.findSome?_cons]
    cases (f x).findSome? k <;> rfl

private def visitRange (i : Nat) : Nat → (Nat → Option B) → Option B
  | 0, _ => none
  | n + 1, k =>
    match k i with
    | some b => some b
    | none => visitRange (i+1) n k

private theorem range_eq (n : Nat) (k : Nat → Option B) :
    visitRange 0 n k = (List.range n).findSome? k := by
  rw [List.range_eq_range']
  suffices ∀ i, visitRange i n k = (List.range' i n).findSome? k from this 0
  induction n with
  | zero => intro i; rfl
  | succ n ih =>
    intro i
    rw [visitRange, ih, List.range'_succ, List.findSome?_cons]
    cases k i <;> rfl

private def visitWords (xs : Caps.Word A) : Nat → (Caps.Word A → Option B) → Option B
  | 0, k => k []
  | n + 1, k => xs.findSome? fun a => visitWords xs n fun w => k (a :: w)

private theorem words_eq (xs : Caps.Word A) (n : Nat) (k : Caps.Word A → Option B) :
    visitWords xs n k = (words xs n).findSome? k := by
  induction n generalizing k with
  | zero => simp [visitWords, words]
  | succ n ih =>
    simp only [visitWords, ih, words, findFlat, List.findSome?_map, Function.comp_def]

private def visitRows (xs : Caps.Word A) (n : Nat) (k : Row A → Option B) : Option B :=
  visitRange 0 (n+1) fun i =>
    visitRange 0 (n-i+1) fun j =>
      visitWords xs i fun l => visitWords xs j fun r => k ⟨l,r⟩

private theorem rows_eq (xs : Caps.Word A) (n : Nat) (k : Row A → Option B) :
    visitRows xs n k = (rows xs n).findSome? k := by
  simp only [visitRows, range_eq, words_eq, rows, findFlat, List.findSome?_map, Function.comp_def]

private def visitAssign [DecidableEq X] (visit : X → (Y → Option B) → Option B)
    (fallback : Y) : List X → ((X → Y) → Option B) → Option B
  | [], k => k fun _ => fallback
  | x :: xs, k => visit x fun y =>
    visitAssign visit fallback xs fun f => k fun z => if z = x then y else f z

private theorem assign_eq [DecidableEq X] (visit : X → (Y → Option B) → Option B)
    (ys : X → List Y) (correct : ∀ x k, visit x k = (ys x).findSome? k)
    (fallback : Y) (xs : List X) (k : (X → Y) → Option B) :
    visitAssign visit fallback xs k = (assign ys fallback xs).findSome? k := by
  induction xs generalizing k with
  | nil => simp [visitAssign, assign]
  | cons x xs ih =>
    simp only [visitAssign, correct, ih, assign, findFlat, List.findSome?_map, Function.comp_def]

private theorem first (xs : List B) (p : B → Bool) :
    (xs.findSome? fun v => if p v then some v else none) = xs.find? p := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.findSome?_cons, List.find?_cons, ih]
    cases p x <;> rfl

end

/-- Depth-first search stops at the first successful replay. No list of
all rows, word choices, rank choices or assignments is allocated. -/
def solveWith (n : R → Nat) (cs : Store A D R) : Option (Val A D R) :=
  let xs := alphabet cs
  visitAssign (fun _ k => xs.findSome? k) none (cs.flatMap dims).eraseDups fun d =>
    visitAssign (fun r => visitRows xs (n r)) ⟨[],[]⟩ (cs.flatMap holes).eraseDups fun r =>
      let v := Val.mk d r
      if replay v cs then some v else none

private theorem solveWith_eq (n : R → Nat) (cs : Store A D R) :
    solveWith n cs = (candidates n cs).find? fun v => replay v cs := by
  unfold solveWith candidates
  dsimp only
  rw [← first, assign_eq _ (fun _ => alphabet cs) (fun _ _ => rfl), findFlat]
  congr 1
  funext d
  rw [assign_eq _ (fun r => rows (alphabet cs) (n r)) (fun _ _ => rows_eq _ _ _),
    List.findSome?_map]
  rfl

private theorem bounded (n : R → Nat) (cs : Store A D R) (v : Val A D R)
    (hv : v ∈ candidates n cs) : ∀ r, (v.row r).flat.length ≤ n r := by
  obtain ⟨_, _, f, hf, rfl⟩ := by
    simpa only [candidates, List.mem_flatMap, List.mem_map] using hv
  intro r
  have base (x : R) : (⟨[], []⟩ : Row A) ∈ rows (alphabet cs) (n x) := by simp [rows_iff, Row.flat]
  exact ((rows_iff _ _ _).mp (assign_sound _ _ _ base f hf r)).1

theorem sound {n : R → Nat} {cs : Store A D R} {v : Val A D R} (h : solveWith n cs = some v) :
    Models v cs ∧ ∀ r, (v.row r).flat.length ≤ n r := by
  rw [solveWith_eq] at h
  exact ⟨(replay_iff v cs).mp (List.find?_some (p := fun u => replay u cs) h), bounded n cs v (List.mem_of_find?_eq_some h)⟩

theorem solveWith_iff (n : R → Nat) (cs : Store A D R) :
    (solveWith n cs).isSome = true ↔ ∃ g, Models g cs ∧ ∀ r, (g.row r).flat.length ≤ n r := by
  rw [solveWith_eq, List.find?_isSome]
  constructor
  · rintro ⟨v,hv,h⟩
    exact ⟨v, (replay_iff v cs).mp h, bounded n cs v hv⟩
  · rintro ⟨g, hg, hn⟩
    obtain ⟨v,hv,⟨hd,hr⟩,len⟩ := reduce hg
    have hw (r) : v.row r ∈ rows (alphabet cs) (n r) :=
      (rows_iff _ _ _).mpr ⟨by rw [len]; exact hn r, hr r⟩
    obtain ⟨d,hd',deq⟩ := assign_complete (fun _ => alphabet cs) none (cs.flatMap dims).eraseDups _ hd
    obtain ⟨r,hr',req⟩ := assign_complete (fun r => rows (alphabet cs) (n r)) ⟨[], []⟩ (cs.flatMap holes).eraseDups _ hw
    refine ⟨⟨d,r⟩, List.mem_flatMap.mpr ⟨d, hd', List.mem_map.mpr ⟨r, hr', rfl⟩⟩, ?_⟩
    rw [replay_iff]
    intro c hc
    apply (agree v ⟨d,r⟩ c ?_ ?_).mpr (hv c hc)
    · exact fun x hx => deq x (List.mem_eraseDups.mpr (List.mem_flatMap.mpr ⟨c,hc,hx⟩))
    · exact fun x hx => req x (List.mem_eraseDups.mpr (List.mem_flatMap.mpr ⟨c,hc,hx⟩))


def solve (n : Nat) (cs : Store A D R) := solveWith (fun _ => n) cs

theorem solve_iff (n : Nat) (cs : Store A D R) :
    (solve n cs).isSome = true ↔ ∃ g, Models g cs ∧ ∀ r, (g.row r).flat.length ≤ n :=
  solveWith_iff _ cs

#print axioms solveWith_iff

-- One flat pin. Both markers are tried, but only the trailing split
-- of the shared operand can satisfy the positive control.
private def late (last : Nat) : Store Nat Empty Nat :=
  let v := Term.var 37
  let word := fun xs => (⟨[], none, xs.map fun x => .inr (some x)⟩ : Term Nat Empty Nat)
  [.fits (word [2,3,last]) v, .fits (word [2,3]) v, .flat v (word [3])]

example : (solve 1 (late 9)).isSome = false := by decide
example : (solve 1 (late 3)).isSome = true := by decide
example : (solve 0 (late 3)).isSome = false := by decide

#print axioms sound
#print axioms solve_iff

end Shape.Decision
