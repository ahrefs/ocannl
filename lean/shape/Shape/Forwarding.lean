import Shape.Binding

/-!
# Forwarding marked row comparisons

An edge reads the result flat and the operand at its marker. Dropping a
middle node can therefore change which positions meet. We characterize
the direct shortcut for *all* incoming words, including broadcast tops.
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

end Shape.Forwarding
