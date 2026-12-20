import Shape.Surface

/-!
# Intersecting ground result bounds on a marked operand

An atom can include a basis and an exact width, including width one.
Only `none` denotes broadcast top. We keep two views of the surviving
positions, both indexed from the outside in. A later operand decides
which part of each view it needs. All results must have ground ranks
and dimensions here. No rule chooses how to close an operand.
-/

namespace Shape.Caps

abbrev Word (α : Type) := List (Option α)

variable {α : Type}

/-- Compare as far as the supplied operand flank reaches. -/
def checks : Word α → Word α → Prop
  | _, [] => True
  | [], _ :: _ => False
  | x :: xs, y :: ys => (y = none ∨ x = y) ∧ checks xs ys

/-- The full comparison expands the operand at its marker to exactly
the result rank. Its result argument is already flat. -/
def fits (c l r : Word α) : Prop :=
  l.length + r.length ≤ c.length ∧
    checks c (l ++ List.replicate (c.length - (l.length + r.length)) none ++ r)

private theorem checks_append (c l r : Word α) :
    checks c (l ++ r) ↔ checks c l ∧ checks (c.drop l.length) r := by
  induction l generalizing c with
  | nil => simp [checks]
  | cons x l ih =>
    cases c with
    | nil => simp [checks]
    | cons y c => simp [checks, ih, and_assoc]

private theorem checks_take (c l : Word α) : checks (c.take l.length) l ↔ checks c l := by
  induction l generalizing c with
  | nil => simp [checks]
  | cons x l ih => cases c <;> simp [checks, ih]

private theorem checks_reverse (c l : Word α) (h : c.length = l.length) :
    checks c.reverse l.reverse ↔ checks c l := by
  induction l generalizing c with
  | nil => simp [checks]
  | cons x l ih =>
    cases c with
    | nil => simp at h
    | cons y c =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      have cut : checks (c.reverse ++ [y]) l.reverse ↔ checks c l := by
        rw [← checks_take, List.length_reverse, ← h, ← List.length_reverse (as := c),
          List.take_left, ih c h]
      simp [List.reverse_cons, checks_append, cut, ← h, checks, and_comm]

private theorem checks_gap (c : Word α) (n : Nat) (h : n ≤ c.length) :
    checks c (List.replicate n none) := by
  induction n generalizing c with
  | zero => simp [checks]
  | succ n ih =>
    cases c with
    | nil => simp at h
    | cons x c =>
      simp only [List.length_cons, Nat.succ_le_succ_iff] at h
      simp [List.replicate_succ, checks, ih c h]

/-- An inserted gap imposes no obligations. The explicit flanks
compare from opposite ends, subject to a shared rank budget. -/
theorem fits_iff (c l r : Word α) :
    fits c l r ↔ l.length + r.length ≤ c.length ∧ checks c l ∧ checks c.reverse r.reverse := by
  unfold fits
  apply and_congr_right
  intro len
  have gap := checks_gap (c.drop l.length) (c.length - (l.length + r.length))
    (by simp; omega)
  have e : l.length + (c.length - (l.length + r.length)) = c.length - r.length := by omega
  simp only [List.append_assoc, checks_append, gap, true_and, List.length_replicate,
    List.drop_drop, e]
  rw [← checks_reverse (c.drop (c.length - r.length)) r (by simp; omega),
    List.reverse_drop, show c.length - (c.length - r.length) = r.length by omega,
    ← List.length_reverse (as := r), checks_take]

private theorem checks_refl (xs : Word α) : checks xs xs := by
  induction xs <;> simp_all [checks]

private theorem checks_antisymm {xs ys : Word α} (h : checks xs ys) (k : checks ys xs) :
    xs = ys := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all [checks]
  | cons x xs ih =>
    cases ys with
    | nil => simp [checks] at k
    | cons y ys =>
      obtain ⟨a, b⟩ := h
      obtain ⟨u, v⟩ := k
      have : x = y := by
        rcases a with rfl | eq
        · exact u.elim id Eq.symm
        · exact eq
      rw [this, ih b v]

/-- The two views share their length, the maximum admissible rank.
The right view stores the last dimension first. -/
@[ext] structure Summary (α : Type) where
  front : Word α
  back : Word α
  balanced : front.length = back.length

def Summary.admits (s : Summary α) (l r : Word α) : Prop :=
  l.length + r.length ≤ s.front.length ∧ checks s.front l ∧ checks s.back r.reverse

def single (c : Word α) : Summary α := ⟨c, c.reverse, by simp⟩

theorem single_iff (c l r : Word α) : (single c).admits l r ↔ fits c l r :=
  (fits_iff c l r).symm

/-- Test each view at full length on its own side of the marker.
These tests suffice even for summaries that were never produced by a merge. -/
theorem canonical (s t : Summary α) :
    (∀ l r, s.admits l r ↔ t.admits l r) ↔ s = t := by
  constructor
  · intro h
    have front (p : Summary α) : p.admits p.front [] :=
      ⟨Nat.le_refl _, checks_refl _, by simp [checks]⟩
    have back (p : Summary α) : p.admits [] p.back.reverse := by
      simp [Summary.admits, p.balanced, checks, checks_refl]
    apply Summary.ext
    · exact checks_antisymm ((h _ _).mpr (front t)).2.1 ((h _ _).mp (front s)).2.1
    · apply checks_antisymm
      · simpa using ((h _ _).mpr (back t)).2.2
      · simpa using ((h _ _).mp (back s)).2.2
  · rintro rfl l r
    exact Iff.rfl

/-- A single flat result works at every operand placement precisely
when the two views agree after reversing one of them. -/
theorem representable (s : Summary α) :
    (∃ c, ∀ l r, s.admits l r ↔ fits c l r) ↔ s.front.reverse = s.back := by
  simp only [← single_iff, canonical]
  constructor
  · rintro ⟨c, rfl⟩
    rfl
  · intro h
    exact ⟨s.front, Summary.ext rfl h.symm⟩

section Merge

variable [DecidableEq α]

def join (x y : Option α) := if x = y then x else none

private theorem join_iff (x y z : Option α) :
    (z = none ∨ join x y = z) ↔ (z = none ∨ x = z) ∧ (z = none ∨ y = z) := by
  unfold join
  split <;> grind

private theorem zip_iff (xs ys zs : Word α) :
    checks (xs.zipWith join ys) zs ↔ checks xs zs ∧ checks ys zs := by
  induction zs generalizing xs ys with
  | nil => simp [checks]
  | cons z zs ih =>
    cases xs <;> cases ys <;> simp [checks, join_iff, ih]
    grind

/-- Each zip truncates to the lesser rank before any operand is chosen. -/
def merge (s t : Summary α) : Summary α where
  front := s.front.zipWith join t.front
  back := s.back.zipWith join t.back
  balanced := by simp [s.balanced, t.balanced]

theorem merge_iff (s t : Summary α) (l r : Word α) :
    (merge s t).admits l r ↔ s.admits l r ∧ t.admits l r := by
  simp only [Summary.admits, merge, List.length_zipWith, Nat.le_min, zip_iff]
  grind

theorem merge_assoc (s t u : Summary α) :
    merge (merge s t) u = merge s (merge t u) := by
  apply (canonical _ _).mp
  simp [merge_iff, and_assoc]

theorem merge_comm (s t : Summary α) : merge s t = merge t s := by
  apply (canonical _ _).mp
  simp [merge_iff, and_comm]

theorem merge_self (s : Summary α) : merge s s = s := by
  apply (canonical _ _).mp
  simp [merge_iff]

/-- Separate the first result so the list of bounds cannot be empty. -/
def summarize (first : Word α) (rest : List (Word α)) : Summary α :=
  rest.foldr (fun c s => merge (single c) s) (single first)

/-- The comparison at *any* later binding is equivalent to replaying
all original cap comparisons, including both rank and dimension checks. -/
theorem summarize_iff (first : Word α) (rest : List (Word α)) (l r : Word α) :
    (summarize first rest).admits l r ↔ ∀ c ∈ first :: rest, fits c l r := by
  induction rest with
  | nil => simp [summarize, single_iff]
  | cons c cs ih =>
    change (merge (single c) (summarize first cs)).admits l r ↔ _
    rw [merge_iff, single_iff, ih]
    simp [and_left_comm]

theorem one_cap_iff (first : Word α) (rest : List (Word α)) :
    (∃ d, ∀ l r, (∀ c ∈ first :: rest, fits c l r) ↔ fits d l r) ↔
    (summarize first rest).front.reverse = (summarize first rest).back := by
  simp only [← summarize_iff, representable]

/-- The stored rank is exactly the minimum of the original ranks. -/
theorem rank_iff (first : Word α) (rest : List (Word α)) (n : Nat) :
    n ≤ (summarize first rest).front.length ↔ ∀ c ∈ first :: rest, n ≤ c.length := by
  induction rest with
  | nil => simp [summarize, single]
  | cons c cs ih =>
    change n ≤ (c.zipWith join (summarize first cs).front).length ↔ _
    simp [List.length_zipWith, Nat.le_min, ih, and_left_comm]

/-- Every nonempty family contains a result that realizes the rank bound. -/
theorem shortest (first : Word α) (rest : List (Word α)) :
    ∃ c ∈ first :: rest, c.length = (summarize first rest).front.length := by
  induction rest with
  | nil => exact ⟨first, by simp, rfl⟩
  | cons c cs ih =>
    obtain ⟨d, mem, len⟩ := ih
    change ∃ d ∈ first :: c :: cs, d.length = (c.zipWith join (summarize first cs).front).length
    simp only [List.length_zipWith, ← len]
    rcases Nat.le_total c.length d.length with le | le
    · exact ⟨c, by simp, (Nat.min_eq_left le).symm⟩
    · exact ⟨d, by simp at mem ⊢; grind, (Nat.min_eq_right le).symm⟩

omit [DecidableEq α] in
private theorem checks_extra {l front : Word α} (back : Word α) (h : l.length ≤ front.length) :
    checks (front ++ back) l ↔ checks front l := by
  rw [← checks_take, List.take_append_of_le_length h, checks_take]

/-- If one cap is impossible, two always suffice. Keep any shortest
result for the shared rank bound. Concatenate the two views in a
second result so that neither one has to overlap the other. -/
theorem two_caps (first : Word α) (rest : List (Word α)) :
    let s := summarize first rest
    ∃ c ∈ first :: rest, c.length = s.front.length ∧
      ∀ l r, (∀ d ∈ first :: rest, fits d l r) ↔
        fits c l r ∧ fits (s.front ++ s.back.reverse) l r := by
  intro s
  obtain ⟨c, mem, len⟩ := shortest first rest
  change c.length = s.front.length at len
  refine ⟨c, mem, len, fun l r => ?_⟩
  have aux (budget : l.length + r.length ≤ s.front.length) :
      fits (s.front ++ s.back.reverse) l r ↔ s.admits l r := by
    have bound : r.reverse.length ≤ s.back.length := by
      rw [List.length_reverse, ← s.balanced]
      omega
    rw [fits_iff, List.reverse_append, List.reverse_reverse,
      checks_extra _ (Nat.le_trans (Nat.le_add_right _ _) budget), checks_extra _ bound]
    simp [Summary.admits, budget, Nat.le_add_right_of_le budget]
  constructor
  · intro ok
    have a := (summarize_iff _ _ _ _).mpr ok
    exact ⟨ok c mem, (aux a.1).mpr a⟩
  · rintro ⟨fc, fs⟩
    have b := fc.1
    rw [len] at b
    exact (summarize_iff _ _ _ _).mp ((aux b).mp fs)

end Merge

private theorem exact_prefix (a : α) (n : Nat) (c : Word α)
    (h : checks c (List.replicate n (some a))) :
    ∃ t, c = List.replicate n (some a) ++ t := by
  induction n generalizing c with
  | zero => exact ⟨c, rfl⟩
  | succ n ih =>
    cases c with
    | nil => simp [List.replicate_succ, checks] at h
    | cons x c =>
      simp only [List.replicate_succ, checks, reduceCtorEq, false_or] at h
      obtain ⟨t, eq⟩ := ih c h.2
      exact ⟨t, by rw [eq, h.1, List.replicate_succ]; rfl⟩

/-- Below rank 2m, the m-th position from the right must still
be among the first m positions. Here m = n + 1. -/
private theorem overlap (a : α) (n : Nat) (c : Word α)
    (front : fits c (List.replicate (n + 1) (some a)) []) (short : c.length < 2 * (n + 1)) :
    fits c [] (some a :: List.replicate n none) := by
  obtain ⟨t, rfl⟩ := exact_prefix a _ _ ((fits_iff _ _ _).mp front).2.1
  simp only [List.length_append, List.length_replicate] at short
  rw [fits_iff]
  refine ⟨by simp, by simp [checks], ?_⟩
  rw [List.reverse_append, List.reverse_cons, List.reverse_replicate, List.reverse_replicate,
    checks_append, List.length_replicate, List.drop_append, List.drop_eq_nil_of_le (by simp; omega),
    List.nil_append, List.drop_replicate, List.length_reverse]
  refine ⟨checks_gap _ _ (by simp; omega), ?_⟩
  rw [show n + 1 - (n - t.length) = t.length + 1 by omega, List.replicate_succ]
  simp [checks]

/-- The 2m rank bound in `two_caps` is sharp even if more caps are
allowed. The original results are m copies of a, and those same m
copies followed by b and another m−1 copies of a. The former permits
a at offset m−1 from the right. The latter forbids it. -/
theorem rank_sharp (a b : α) (neq : a ≠ b) (n : Nat) (ds : List (Word α)) :
    let p := List.replicate (n + 1) (some a)
    let q := p ++ (some b :: List.replicate n (some a))
    (∀ l r, (∀ c ∈ ds, fits c l r) ↔ fits p l r ∧ fits q l r) →
      ∃ c ∈ ds, 2 * (n + 1) ≤ c.length := by
  intro p q same
  have leading : ∀ c ∈ ds, fits c p [] := by
    apply (same p []).mpr
    rw [fits_iff, fits_iff, show q = p ++ _ from rfl, checks_extra _ (Nat.le_refl _)]
    simp [checks_refl, checks]
  have negative : ¬ fits q [] (some a :: List.replicate n none) := by
    intro h
    have check := ((fits_iff _ _ _).mp h).2.2
    rw [show q = p ++ _ from rfl, List.reverse_append,
      List.reverse_cons, List.reverse_cons, List.reverse_replicate, List.reverse_replicate,
      List.reverse_replicate, checks_append, List.length_replicate, List.append_assoc,
      List.drop_append, List.length_replicate] at check
    simp [checks, Ne.symm neq] at check
  apply Classical.byContradiction
  intro h
  apply negative
  refine ((same [] _).mp ?_).2
  intro c mem
  exact overlap a n c (leading c mem) (Nat.lt_of_not_ge fun ge => h ⟨c, mem, ge⟩)

private theorem literal_checks (c : Surface.Literal) (p : Surface.Pattern)
    (h : c.length = p.length) :
    checks (c.map some) p ↔ Surface.fits p c := by
  induction p generalizing c with
  | nil => cases c <;> simp_all [Surface.fits, checks]
  | cons x p ih =>
    cases c with
    | nil => simp at h
    | cons y c =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      cases x <;> simp [Surface.fits, checks, ih c h]
      exact fun _ => eq_comm

/-- Specialization to A1's positive literal consumers, which cannot
themselves have top axes. Operand axes can still be broadcast tops. -/
theorem surface_iff (p : Surface.Row) (c : Surface.Literal) :
    fits (c.map some) p.left p.right ↔ Surface.accepts p c := by
  simp only [fits, List.length_map, Surface.accepts, Surface.Row.flat, List.length_append,
    Surface.Row.expand, Bool.and_eq_true, decide_eq_true_eq]
  apply and_congr_right
  intro h
  apply literal_checks
  simp
  omega

/-- Same leading splits can retain rank exactly yet disagree on a
trailing test. No ordinary cap reproduces the pair. -/
theorem lost_suffix :
    ¬ ∃ d, ∀ l r, (∀ c ∈ [[some 2, some 3, some 9], [some 2, some 3]], fits c l r) ↔
        fits (α := Nat) d l r := by
  rw [one_cap_iff]
  change ¬ [some 3, some 2] = ([none, none] : Word Nat)
  decide

example : fits [some 2, some 3] [] [some 3] ∧ ¬ fits [some 2, some 3, some 9] [] [some 3] := by
  simp [fits_iff, checks]

#print axioms fits_iff
#print axioms surface_iff
#print axioms canonical
#print axioms merge_iff
#print axioms merge_assoc
#print axioms merge_comm
#print axioms merge_self
#print axioms summarize_iff
#print axioms one_cap_iff
#print axioms rank_iff
#print axioms two_caps
#print axioms rank_sharp
#print axioms lost_suffix

end Shape.Caps
