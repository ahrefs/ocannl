import Shape.Binding

/-!
# Forwarding marked row comparisons

An edge reads the result flat and the operand at its marker. Dropping a
middle node can therefore change which positions meet. We characterize
the direct shortcut for *all* incoming words, including broadcast tops.
We then eliminate a hidden row with multiple incident comparisons and
characterize exact path lengths by deletion of contiguous blocks. With
one hidden row per axis of rank deficit the relation stabilizes to
subsequence followed by weakening. This threshold is sharp.
-/

namespace Shape.Forwarding

open Caps (Word checks fits fits_iff)
open Binding (Row)

variable {A : Type}

def accepts (c : Word A) (w : Row A) : Prop := fits c w.left w.right

private theorem both (c : Word A) (w : Row A) :
    accepts c w ↔ w.flat.length ≤ c.length ∧ checks c w.left ∧ checks c.reverse w.right.reverse := by
  simp [accepts, fits_iff, Binding.Row.flat]

private theorem split (xs ys zs : Word A) :
    checks xs (ys ++ zs) ↔ checks xs ys ∧ checks (xs.drop ys.length) zs := by
  induction ys generalizing xs with
  | nil => simp [checks]
  | cons y ys ih => cases xs <;> simp [checks, ih, and_assoc]

private theorem restrict (xs ys : Word A) (n : Nat) (h : ys.length ≤ n) :
    checks (xs.take n) ys ↔ checks xs ys := by
  induction ys generalizing xs n with
  | nil => simp [checks]
  | cons y ys ih =>
    cases n with
    | zero => simp at h
    | succ n =>
      simp only [List.length_cons, Nat.succ_le_succ_iff] at h
      cases xs <;> simp [checks, ih _ _ h]

private theorem self (xs : Word A) : checks xs xs := by
  induction xs <;> simp_all [checks]

private theorem extend (xs ys zs : Word A) (h : checks xs ys) :
    checks (xs ++ zs) ys := by
  induction ys generalizing xs with
  | nil => simp [checks]
  | cons y ys ih =>
    cases xs with
    | nil => simp [checks] at h
    | cons x xs => exact ⟨h.1, ih xs h.2⟩

private theorem gap (w : Row A) (g : Word A) : accepts (w.left ++ g ++ w.right) w := by
  rw [both]
  refine ⟨by simp [Binding.Row.flat], ?_, ?_⟩
  · rw [List.append_assoc]
    exact extend _ _ _ (self _)
  · rw [List.reverse_append]
    exact extend _ _ _ (self _)

private theorem refl (w : Row A) : accepts w.flat w := by
  simpa [Binding.Row.flat] using gap w []

/-- One consumer that tests every potentially exposed position.
The top gap has enough room for a full-rank operand on either side. -/
def probe (e : Row A) : Word A := e.left ++ List.replicate e.flat.length none ++ e.right

/-- A forward edge is licensed when every result accepting the middle
row also accepts the proposed operand. -/
def sound (e w : Row A) : Prop := ∀ c, accepts c e → accepts c w

private theorem pad (u v c : Word A) (n : Nat)
    (hc : checks c u) (hp : checks (u ++ List.replicate n none) v)
    (len : v.length ≤ c.length) : checks c v := by
  induction v generalizing u c n with
  | nil => simp [checks]
  | cons y ys ih =>
    cases c with
    | nil => simp at len
    | cons x xs =>
      simp only [List.length_cons, Nat.succ_le_succ_iff] at len
      cases u with
      | nil =>
        cases n with
        | zero => simp [checks] at hp
        | succ n =>
          simp only [List.nil_append, List.replicate_succ, checks] at hp
          exact ⟨.inl (hp.1.elim id Eq.symm), ih [] xs n (by simp [checks]) hp.2 len⟩
      | cons a u =>
        refine ⟨?_, ih u xs n hc.2 hp.2 len⟩
        rcases hp.1 with h | h
        · exact .inl h
        · rw [← h]
          exact hc.1

private theorem probe_iff (e w : Row A) (len : w.flat.length ≤ e.flat.length) :
    accepts (probe e) w ↔
      checks (e.left ++ List.replicate e.flat.length none) w.left ∧
      checks (e.right.reverse ++ List.replicate e.flat.length none) w.right.reverse := by
  rw [both, and_iff_right (by simp [probe]; omega)]
  unfold probe
  rw [List.reverse_append, List.reverse_append, List.reverse_replicate, ← List.append_assoc]
  apply and_congr
  · rw [← restrict _ _ (e.left ++ List.replicate e.flat.length (none : Option A)).length
      (by simp [Binding.Row.flat] at len ⊢; omega), List.take_left]
  · rw [← restrict _ _ (e.right.reverse ++ List.replicate e.flat.length (none : Option A)).length
      (by simp [Binding.Row.flat] at len ⊢; omega), List.take_left]

/-- Forwarding is valid exactly when rank is respected and one
padded consumer accepts the operand. The second premise can distinguish
two markers on the very same flat word. -/
theorem sound_iff (e w : Row A) :
    sound e w ↔ w.flat.length ≤ e.flat.length ∧ accepts (probe e) w := by
  constructor
  · intro h
    exact ⟨((both _ _).mp (h _ (refl _))).1, h _ (gap _ _)⟩
  rintro ⟨len, hp⟩ c hc
  obtain ⟨le, front, back⟩ := (both _ _).mp hc
  obtain ⟨p, q⟩ := (probe_iff e w len).mp hp
  rw [both]
  refine ⟨Nat.le_trans len le, pad _ _ _ _ front p ?_, pad _ _ _ _ back q ?_⟩ <;>
    simp [Binding.Row.flat] at len le ⊢ <;> omega

private theorem overflow (u v z : Word A) (n : Nat)
    (hn : v.length ≤ n) (hz : checks (u ++ z) v) :
    checks (u ++ List.replicate n none) v ↔ ∀ a ∈ v.drop u.length, a = none := by
  induction v generalizing u n z with
  | nil => simp [checks]
  | cons y ys ih =>
    cases u with
    | nil =>
      cases z with
      | nil => simp [checks] at hz
      | cons x xs =>
        cases n with
        | zero => simp at hn
        | succ n =>
          simp only [List.length_cons, Nat.succ_le_succ_iff] at hn
          have h := ih [] xs n hn hz.2
          simp only [List.nil_append, List.length_nil, List.drop_zero] at h
          rw [List.length_nil, List.drop_zero, List.forall_mem_cons]
          simp [List.replicate_succ, checks, h, eq_comm]
    | cons x xs =>
      simp only [List.cons_append, checks] at hz ⊢
      simp only [hz.1, true_and, List.length_cons, List.drop_succ_cons]
      exact ih xs z n (by simp at hn; omega) hz.2

/-- When the second edge is already present, every explicit axis that
crosses the middle marker must be top. The condition includes no
restriction on the basis or width of an exact atom. -/
theorem crossing_iff (e w : Row A) (ok : accepts e.flat w) :
    sound e w ↔ (∀ a ∈ w.left.drop e.left.length, a = none) ∧
      ∀ a ∈ w.right.reverse.drop e.right.length, a = none := by
  obtain ⟨len, front, back⟩ := (both _ _).mp ok
  have l : w.left.length ≤ e.flat.length := by simp [Binding.Row.flat] at len ⊢; omega
  have r : w.right.reverse.length ≤ e.flat.length := by simp [Binding.Row.flat] at len ⊢; omega
  rw [sound_iff, and_iff_right len, probe_iff e w len]
  simp only [Binding.Row.flat, List.reverse_append] at back
  rw [overflow _ _ _ _ l (show checks (e.left ++ e.right) w.left from front),
    overflow _ _ _ _ r back, List.length_reverse]

/-- Equal rank makes explicit comparisons pointwise, irrespective of
the placement of the operand marker. -/
private theorem same_rank (c : Word A) (w : Row A) (h : c.length = w.flat.length) :
    accepts c w ↔ checks c w.flat := by
  simp [accepts, fits, h, Binding.Row.flat]

private theorem antisymm (xs ys : Word A) (h : checks xs ys) (k : checks ys xs) :
    xs = ys := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all [checks]
  | cons x xs ih =>
    cases ys with
    | nil => simp [checks] at k
    | cons y ys =>
      have a := h.1
      have b := k.1
      rw [ih ys h.2 k.2]
      grind

/-- Mutual comparison is a certificate of flat equality only.
The marker can still be observed by an outer comparison. -/
theorem mutual_iff (e w : Row A) :
    accepts e.flat w ∧ accepts w.flat e ↔ e.flat = w.flat := by
  constructor
  · rintro ⟨h, k⟩
    have eq := Nat.le_antisymm ((both _ _).mp k).1 ((both _ _).mp h).1
    exact antisymm _ _ ((same_rank _ _ eq).mp h) ((same_rank _ _ eq.symm).mp k)
  · intro h
    exact ⟨h.symm ▸ refl w, h ▸ refl e⟩

/-- For a marker shift over a block, both rows have the same incoming
contexts exactly when all moved axes are broadcast tops. -/
theorem shift_iff (l g r : Word A) :
    (∀ c, accepts c ⟨l ++ g, r⟩ ↔ accepts c ⟨l, g ++ r⟩) ↔
      ∀ a ∈ g, a = none := by
  let e : Row A := ⟨l ++ g, r⟩
  let w : Row A := ⟨l, g ++ r⟩
  obtain ⟨h, k⟩ := (mutual_iff e w).mpr (by simp [e, w, Binding.Row.flat])
  have bothWays : (∀ c, accepts c e ↔ accepts c w) ↔ sound e w ∧ sound w e :=
    ⟨fun h => ⟨fun c => (h c).mp, fun c => (h c).mpr⟩,
      fun h c => ⟨h.1 c, h.2 c⟩⟩
  change (∀ c, accepts c e ↔ accepts c w) ↔ _
  rw [bothWays, crossing_iff e w h, crossing_iff w e k]
  simp [e, w, List.drop_eq_nil_of_le]

example : accepts [some 2, some 9] ⟨[some 2], []⟩ ∧
    accepts [some 2] ⟨[], [some 2]⟩ ∧ ¬ accepts [some 2, some 9] ⟨[], [some 2]⟩ := by
  simp [accepts, fits_iff, checks]

#print axioms sound_iff
#print axioms crossing_iff
#print axioms mutual_iff
#print axioms shift_iff

section Elimination

open Caps (Summary summarize)

private theorem checks_trans {x y z : Word A} (h : checks x y) (g : checks y z) :
    checks x z := by
  induction z generalizing x y with
  | nil => simp [checks]
  | cons a z ih =>
    cases y with
    | nil => simp [checks] at g
    | cons b y =>
      cases x with
      | nil => simp [checks] at h
      | cons d x =>
        refine ⟨?_, ih h.2 g.2⟩
        rcases g.1 with ha | ha
        · exact .inl ha
        · rw [← ha]
          exact h.1

private theorem strengthen {x y : Word A} {w : Row A}
    (len : x.length = y.length) (h : checks x y) (g : accepts y w) : accepts x w := by
  unfold accepts fits at *
  rw [len]
  exact ⟨g.1, checks_trans h g.2⟩

private theorem check_reverse {x y : Word A} (len : x.length = y.length) (h : checks x y) :
    checks x.reverse y.reverse := by
  induction y generalizing x with
  | nil => simp [checks]
  | cons b y ih =>
    cases x with
    | nil => simp [checks] at h
    | cons a x =>
      simp only [List.length_cons, Nat.succ.injEq] at len
      rw [List.reverse_cons, List.reverse_cons, split]
      refine ⟨extend _ _ _ (ih len h.2), ?_⟩
      rw [List.length_reverse, ← len, ← List.length_reverse (as := x), List.drop_left]
      exact ⟨h.1, by simp [checks]⟩

private theorem check_take (x : Word A) (n : Nat) : checks x (x.take n) := by
  rw [← restrict _ _ n (by simp; omega)]
  exact self _

/-- The most informative middle row at this split. The front and back
views have already joined all incoming bounds, independently. -/
def candidate (s : Summary A) (k m : Nat) : Row A :=
  ⟨s.front.take k, (s.back.take m).reverse⟩

private theorem principal (s : Summary A) (e : Row A) (h : s.admits e.left e.right) :
    checks (candidate s e.left.length e.right.length).flat e.flat := by
  obtain ⟨len, l, r⟩ := h
  simp only [candidate, Binding.Row.flat, split]
  refine ⟨extend _ _ _ ((restrict _ _ _ (Nat.le_refl _)).mpr l), ?_⟩
  rw [List.drop_left' (by simp; omega)]
  have hrev := check_reverse (x := s.back.take e.right.length) (y := e.right.reverse)
    (by simp [← s.balanced]; omega)
    ((restrict _ _ _ (by simp)).mpr r)
  simpa using hrev

/-- Project a free row with a fixed marker and rank. One common
candidate suffices even for an arbitrary family of outgoing edges. -/
theorem fixed_split (s : Summary A) (out : List (Row A)) (k m : Nat) :
    (∃ e : Row A, e.left.length = k ∧ e.right.length = m ∧
      s.admits e.left e.right ∧ ∀ w ∈ out, accepts e.flat w) ↔
    k + m ≤ s.front.length ∧ ∀ w ∈ out, accepts (candidate s k m).flat w := by
  constructor
  · rintro ⟨e, rfl, rfl, ok, edges⟩
    have len := ok.1
    refine ⟨len, fun w hw => strengthen ?_ (principal s e ok) (edges w hw)⟩
    simp [Binding.Row.flat, candidate, ← s.balanced]
    omega
  · rintro ⟨len, edges⟩
    refine ⟨candidate s k m, ?_, ?_, ?_, edges⟩
    · simp [candidate]; omega
    · simp [candidate, ← s.balanced]; omega
    · simp only [candidate, Caps.Summary.admits, List.reverse_reverse, List.length_take,
        List.length_reverse]
      exact ⟨by omega, check_take _ _, check_take _ _⟩

/-- Simultaneously eliminate all uses of a bare intermediate between a
nonempty finite family of ground results and finitely many operands.
Enumerate one pair of lengths for all edges. -/
theorem project [DecidableEq A] (c : Word A) (cs : List (Word A)) (out : List (Row A)) :
    (∃ e : Row A, (∀ x ∈ c :: cs, accepts x e) ∧ ∀ w ∈ out, accepts e.flat w) ↔
    ∃ k m, (∀ x ∈ c :: cs, k + m ≤ x.length) ∧
      ∀ w ∈ out, accepts (candidate (summarize c cs) k m).flat w := by
  simp only [← Caps.rank_iff, ← fixed_split]
  constructor
  · rintro ⟨e, incoming, outgoing⟩
    exact ⟨_, _, e, rfl, rfl, (Caps.summarize_iff _ _ _ _).mpr incoming, outgoing⟩
  · rintro ⟨_, _, e, _, _, incoming, outgoing⟩
    exact ⟨e, (Caps.summarize_iff _ _ _ _).mp incoming, outgoing⟩

#print axioms fixed_split
#print axioms project

/-- A single trailing demand can force a middle of rank one less
than the input, with no rank bound as a function of the output alone.
The last atom of every nonempty suffix is b. Only the prefix ending
at a witnesses the outgoing comparison. -/
theorem forced_rank (a b : A) (ne : b ≠ a) (n k m : Nat) :
    let c := List.replicate n (some b) ++ [some a, some b]
    (∃ e : Row A, e.left.length = k ∧ e.right.length = m ∧
        accepts c e ∧ accepts e.flat ⟨[], [some a]⟩) ↔
      k = n + 1 ∧ m = 0 := by
  intro c
  have cut := fixed_split (Caps.single c) [⟨[], [some a]⟩] k m
  simp only [Caps.single_iff, List.forall_mem_singleton] at cut
  unfold accepts
  unfold accepts at cut
  rw [cut]
  simp only [candidate, Caps.single, Binding.Row.flat, c, List.length_append, List.length_cons,
    List.length_nil, List.length_replicate, fits_iff, List.reverse_append, List.reverse_reverse,
    List.reverse_replicate]
  cases m with
  | succ m =>
    simp [checks, ne]
  | zero =>
    by_cases h : k ≤ n
    · rw [List.take_append_of_le_length (by simp [h]), List.take_replicate, Nat.min_eq_left h, List.reverse_replicate]
      cases k with
      | zero => simp
      | succ k => simp [List.replicate_succ, checks, ne]; omega
    · have g : n + 1 ≤ k := by omega
      by_cases he : k = n + 1
      · subst k
        simp [List.take_append, checks]
      · rw [List.take_of_length_le (by simp; omega)]
        simp [checks, ne, he]
#print axioms forced_rank

end Elimination
section Paths

/-- `Path n c w` has n hidden marked rows and n+1 comparisons.
The first result is read flat. The final operand's marker is fixed.
Each hidden row has its own marker and no external constraints. -/
inductive Path : Nat → Word A → Row A → Prop
  | last {c w} (h : accepts c w) : Path 0 c w
  | via {n c e w} (h : accepts c e) (t : Path n e.flat w) : Path (n+1) c w

/-- Each step deletes a contiguous block at an arbitrary position.
The block can be empty. -/
inductive Cuts : Nat → Word A → Word A → Prop
  | done (c : Word A) : Cuts 0 c c
  | cut {n p g s d} (t : Cuts n (p ++ s) d) : Cuts (n+1) (p ++ g ++ s) d

/-- Postpone pointwise weakening. Retain exactly the unpadded positions
and regard the result as a stronger intermediate than the supplied one. -/
private theorem remove (c : Word A) (w : Row A) (h : accepts c w) :
    ∃ p g s : Word A, c = p ++ g ++ s ∧
      (p ++ s).length = w.flat.length ∧ checks (p ++ s) w.flat := by
  let i := w.left.length
  let j := c.length - w.right.length
  have hw := ((both _ _).mp h).1
  simp only [Binding.Row.flat, List.length_append] at hw
  refine ⟨c.take i, (c.drop i).take (j - i), c.drop j, ?_, ?_, ?_⟩
  · have rem : c.drop j = (c.drop i).drop (j - i) := by
      rw [List.drop_drop, show i + (j - i) = j by unfold i j; omega]
    rw [rem, List.append_assoc, List.take_append_drop, List.take_append_drop]
  · simp [i, j, Binding.Row.flat]
    omega
  · have hz := principal (Caps.single c) w ((Caps.single_iff _ _ _).mpr h)
    simpa [candidate, Caps.single, Binding.Row.flat, List.reverse_take, i, j] using hz

private theorem Path.stronger {n} {c d : Word A} {w : Row A}
    (h : Path n d w) (len : c.length = d.length) (hw : checks c d) : Path n c w := by
  cases h with
  | last x => exact .last (strengthen len hw x)
  | via x t => exact .via (strengthen len hw x) t

/-- At a fixed distance the shortcut consists of one arbitrary cut
per hidden row, then one comparison using the endpoint marker. -/
theorem normal (n : Nat) (c : Word A) (w : Row A) :
    Path n c w ↔ ∃ d, Cuts n c d ∧ accepts d w := by
  constructor
  · intro h
    induction n generalizing c with
    | zero =>
      cases h with
      | last h => exact ⟨_, .done _, h⟩
    | succ n ih =>
      cases h with
      | @via _ _ e _ h t =>
        obtain ⟨p, g, s, rfl, len, hw⟩ := remove c e h
        obtain ⟨d, cuts, ok⟩ := ih _ (t.stronger len hw)
        exact ⟨d, .cut cuts, ok⟩
  · rintro ⟨d, cuts, ok⟩
    induction cuts with
    | done => exact .last ok
    | @cut n p g s d _ ih =>
      exact .via (e := ⟨p, s⟩) (gap _ g) (ih ok)

private theorem Cuts.sub {n} {c d : Word A} (h : Cuts n c d) : d.Sublist c := by
  induction h with
  | done => exact List.Sublist.refl _
  | @cut n p g s d _ ih =>
    exact ih.trans ((List.sublist_append_left p g).append_right s)

private theorem Cuts.cons {n} {c d : Word A} (h : Cuts n c d) (a : Option A) :
    Cuts n (a :: c) (a :: d) := by
  induction h with
  | done => exact .done _
  | @cut n p g s d _ ih => exact .cut (p := a :: p) ih

private theorem deletions {c d : Word A} (h : d.Sublist c) :
    Cuts (c.length - d.length) c d := by
  induction h with
  | slnil => exact .done _
  | @cons c d a h ih =>
    have len := h.length_le
    rw [List.length_cons, show d.length + 1 - c.length = d.length - c.length + 1 by omega]
    exact .cut (p := []) (g := [a]) (s := d) ih
  | cons_cons a h ih =>
    simp only [List.length_cons, Nat.add_sub_add_right]
    exact ih.cons a

/-- A subsequence of the flat result, with each selected axis
either copied or weakened to top. -/
def subsequence (c d : Word A) : Prop :=
  ∃ z : Word A, z.Sublist c ∧ z.length = d.length ∧ checks z d

theorem Path.subsequence {n} {c : Word A} {w : Row A} (h : Path n c w) :
    subsequence c w.flat := by
  obtain ⟨d, cuts, ok⟩ := (normal n c w).mp h
  obtain ⟨p, g, s, rfl, eq, hz⟩ := remove d w ok
  exact ⟨p ++ s, ((List.sublist_append_left p g).append_right s).trans cuts.sub, eq, hz⟩

theorem realize (c : Word A) (w : Row A) (h : subsequence c w.flat) :
    Path (c.length - w.flat.length) c w := by
  obtain ⟨z, hz, len, ok⟩ := h
  rw [normal, ← len]
  exact ⟨z, deletions hz, (same_rank _ _ len).mpr ok⟩

theorem closure (c : Word A) (w : Row A) :
    (∃ n, Path n c w) ↔ subsequence c w.flat :=
  ⟨fun ⟨_, h⟩ => h.subsequence, fun h => ⟨_, realize c w h⟩⟩

private theorem Path.pad {m n} {c : Word A} {w : Row A}
    (h : Path m c w) (lo : m ≤ n) : Path n c w := by
  induction lo with
  | refl => exact h
  | step _ ih =>
    exact .via (e := ⟨[], c⟩) (refl _) ih

/-- With at least the rank deficit in free intermediates, the
subsequence criterion is exact even at a fixed path length. -/
theorem saturated (n : Nat) (c : Word A) (w : Row A) (lo : c.length - w.flat.length ≤ n) :
    Path n c w ↔ subsequence c w.flat :=
  ⟨Path.subsequence, fun h => (realize _ _ h).pad lo⟩

#print axioms normal
#print axioms realize
#print axioms closure
#print axioms saturated
end Paths
section Tightness

/-- n separated tops, each followed by the same exact atom. -/
def separated (a : A) : Nat → Word A
  | 0 => []
  | n+1 => none :: some a :: separated a n

private def exacts (c : Word A) := (c.filter Option.isSome).length

private theorem exacts_add (x y : Word A) : exacts (x ++ y) = exacts x + exacts y := by
  simp [exacts]

/-- Count runs of tops immediately before an exact atom. A trailing
run does not count. The flag says that the preceding position was top. -/
private def runs : Bool → Word A → Nat
  | _, [] => 0
  | _, none :: xs => runs true xs
  | prev, some _ :: xs => prev.toNat + runs false xs

private theorem empty_runs (c : Word A) (h : exacts c = 0) (b : Bool) : runs b c = 0 := by
  induction c generalizing b with
  | nil => rfl
  | cons x xs ih =>
    cases x with
    | none => exact ih (by simpa [exacts] using h) true
    | some a => simp [exacts] at h

private theorem erase (p g s : Word A) (h : exacts g = 0) (b : Bool) :
    runs b (p ++ g ++ s) ≤ runs b (p ++ s) + 1 := by
  induction p generalizing b with
  | nil =>
    simp only [List.nil_append]
    suffices ∃ t, runs b (g ++ s) = runs t s by
      obtain ⟨t, eq⟩ := this
      rw [eq]
      cases s with
      | nil => simp [runs]
      | cons x xs =>
        cases x <;> cases b <;> cases t <;> simp [runs] <;> omega
    induction g generalizing b with
    | nil => exact ⟨b, rfl⟩
    | cons x xs ih =>
      cases x with
      | none => exact ih (by simpa [exacts] using h) true
      | some a => simp [exacts] at h
  | cons x xs ih =>
    cases x with
    | none => exact ih true
    | some a =>
      simp only [List.cons_append, runs]
      have := ih false
      omega

private theorem count_cuts {n} {c d : Word A} (h : Cuts n c d) :
    exacts d ≤ exacts c ∧ (exacts d = exacts c → runs false c ≤ runs false d + n) := by
  induction h with
  | done => simp
  | @cut n p g s d rest ih =>
    simp only [exacts_add] at ih ⊢
    refine ⟨by omega, fun he => ?_⟩
    have h1 := erase p g s (by omega) false
    have h2 := ih.2 (by omega)
    omega

private theorem last_runs {a : A} {n} {d : Word A}
    (h : checks d (List.replicate n (some a))) :
    n ≤ exacts d ∧ (n = exacts d → runs false d = 0) := by
  induction n generalizing d with
  | zero => exact ⟨Nat.zero_le _, fun h => empty_runs _ h.symm _⟩
  | succ n ih =>
    rw [List.replicate_succ] at h
    cases d with
    | nil => simp [checks] at h
    | cons x xs =>
      have hx : x = some a := h.1.resolve_left (by simp)
      have l := ih h.2
      subst x
      simp [exacts, runs] at l ⊢
      exact l

/-- Saturation cannot happen earlier uniformly. Every exact atom is needed
by the endpoint. Thus no cut may delete one, so a cut removes at most
one run of tops. The final comparison only permits a trailing gap. -/
theorem distance_sharp (a : A) (n m : Nat) :
    Path m (separated a n) ⟨List.replicate n (some a), []⟩ ↔ n ≤ m := by
  have ha : exacts (separated a n) = n := by
    induction n <;> simp_all [separated, exacts]
  have hr : runs false (separated a n) = n := by
    clear ha; induction n <;> simp_all [separated, runs, Nat.add_comm]
  constructor
  · intro h
    obtain ⟨d, cuts, ok⟩ := (normal _ _ _).mp h
    have h1 := count_cuts cuts
    have h2 := last_runs ((both _ _).mp ok).2.1
    have := h1.2 (by omega)
    have := h2.2 (by omega)
    omega
  · intro h
    have hl : (separated a n).length = n + n := by
      clear ha hr h
      induction n with
      | zero => rfl
      | succ n ih => simp [separated, ih]; omega
    apply (saturated _ _ _ (by simp [Binding.Row.flat, hl]; omega)).mpr
    rw [Binding.Row.flat, List.append_nil]
    refine ⟨_, ?_, rfl, self _⟩
    clear h ha hr hl
    induction n with
    | zero => exact List.Sublist.refl []
    | succ n ih =>
      rw [List.replicate_succ, separated]
      exact .cons _ (.cons_cons _ ih)
#print axioms distance_sharp

end Tightness
end Shape.Forwarding
