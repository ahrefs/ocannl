import Shape.Placement

/-!
# What an ordinary composition can tell about a marker

The consumer supplies a closed input row of positive, default-basis dimensions.
The operand supplies its output row. Explicit axes may also be
`1_(bcast_if_1)`, the sole broadcast top. In particular a default-basis
singleton is still exact. Other rows and constraints are assumed independent.
-/

namespace Shape.Surface

abbrev Width := { n : Nat // 0 < n }
abbrev Literal := List Width
/-- `none` stands for the broadcast top, including implicit insertions. -/
abbrev Pattern := List (Option Width)

structure Row where
  left : Pattern
  right : Pattern
deriving DecidableEq, Repr

def Row.flat (p : Row) : Pattern := p.left ++ p.right

def Row.expand (p : Row) (extra : Nat) : Pattern :=
  p.left ++ List.replicate extra none ++ p.right

@[simp] theorem Row.expand_zero (p : Row) : p.expand 0 = p.flat := by
  simp [expand, flat]

@[simp] theorem Row.expand_length (p : Row) (k : Nat) :
    (p.expand k).length = p.flat.length + k := by
  simp [expand, flat]; omega

def fits : Pattern → Literal → Bool
  | [], [] => true
  | none :: xs, _ :: ys => fits xs ys
  | some d :: xs, e :: ys => decide (d = e) && fits xs ys
  | _, _ => false

/-- The result row of the inequality is rigid. Insert missing axes in
the operand only, and reject shorter consumers. -/
def accepts (p : Row) (c : Literal) : Bool :=
  decide (p.flat.length ≤ c.length) && fits (p.expand (c.length - p.flat.length)) c

def fill (x : Width) (xs : Pattern) : Literal := xs.map (·.getD x)

@[simp] theorem fill_length (x : Width) (xs : Pattern) : (fill x xs).length = xs.length := by
  simp [fill]

private theorem fits_fill (x : Width) (xs : Pattern) : fits xs (fill x xs) := by
  induction xs with
  | nil => rfl
  | cons d xs ih => cases d <;> simp_all [fill, fits]

theorem accepts_fill (p : Row) (k : Nat) (x : Width) :
    accepts p (fill x (p.expand k)) := by
  simp [accepts, fits_fill]

def two : Width := ⟨2, by decide⟩
def three : Width := ⟨3, by decide⟩

/-- Trying both fills detects a required width at any wildcard. Trying
them in both directions recovers the whole pattern. -/
private theorem recover (p q : Pattern)
    (a : fits q (fill two p)) (b : fits q (fill three p))
    (c : fits p (fill two q)) (d : fits p (fill three q)) : p = q := by
  induction p generalizing q with
  | nil => cases q with
    | nil => rfl
    | cons y q => cases y <;> simp [fill, fits] at a
  | cons x p ih =>
    cases q with
    | nil => cases x <;> simp [fill, fits] at c
    | cons y q =>
      have neq : two ≠ three := by decide
      cases x <;> cases y <;> simp [fits, fill, Option.getD] at a b c d
      · exact congrArg (none :: ·) (ih _ a b c d)
      · exact (neq (a.1.symm.trans b.1)).elim
      · exact (neq (c.1.symm.trans d.1)).elim
      · rw [c.1, ih _ a.2 b.2 c.2 d.2]

/-- A pair of patterns, both measurable by literal consumers. -/
def Row.signature (p : Row) : Pattern × Pattern := (p.flat, p.expand 1)

/-- Four ordinary input rows accepted by `p`. -/
def probes (p : Row) : List Literal :=
  [fill two p.flat, fill three p.flat, fill two (p.expand 1), fill three (p.expand 1)]

def passes (p q : Row) : Bool := (probes p).all (accepts q)

private theorem probes_ok (p : Row) : passes p p := by
  simp [passes, probes, accepts, fits_fill]

private theorem rank_le {p q : Row} (h : passes p q) :
    q.flat.length ≤ p.flat.length := by
  have a : accepts q (fill two p.flat) :=
    List.all_eq_true.mp h _ (by simp [probes])
  simp [accepts] at a
  exact a.1

theorem signature_of_passes {p q : Row} (h : passes p q) (g : passes q p) :
    p.signature = q.signature := by
  have len := Nat.le_antisymm (rank_le g) (rank_le h)
  simp [passes, probes, accepts, len] at h g
  exact Prod.ext (recover _ _ h.1 h.2.1 g.1 g.2.1)
    (recover _ _ h.2.2.1 h.2.2.2 g.2.2.1 g.2.2.2)

/-- Crossing a block is invisible at one extra axis exactly when that
block consists entirely of broadcast tops. -/
private theorem commute_iff (xs : Pattern) :
    none :: xs = xs ++ [none] ↔ ∀ x ∈ xs, x = none := by
  induction xs with
  | nil => simp
  | cons y xs ih =>
    cases y <;> simp [ih]

private theorem slide {xs : Pattern} (h : ∀ x ∈ xs, x = none) (k : Nat) :
    List.replicate k none ++ xs = xs ++ List.replicate k none := by
  induction k with
  | zero => simp
  | succ k ih =>
    calc
      _ = none :: (xs ++ List.replicate k none) := by rw [List.replicate_succ, List.cons_append, ih]
      _ = (xs ++ [none]) ++ List.replicate k none := by
        rw [← (commute_iff xs).mpr h, List.cons_append]
      _ = _ := by rw [List.append_assoc, List.replicate_succ]; rfl

theorem shift_iff (l x r : Pattern) :
    (Row.mk l (x ++ r)).signature = (Row.mk (l ++ x) r).signature ↔
      ∀ a ∈ x, a = none := by
  rw [← commute_iff]
  simp only [Row.signature, Row.flat, Row.expand, Prod.mk.injEq, List.replicate_succ,
    List.replicate_zero, List.append_assoc, true_and, List.append_cancel_left_eq]
  rw [← List.append_assoc, ← List.append_assoc x]
  exact ⟨List.append_cancel_right, fun h => congrArg (· ++ r) h⟩

private theorem shift_expand (l x r : Pattern) (k : Nat)
    (h : (Row.mk l (x ++ r)).signature = (Row.mk (l ++ x) r).signature) :
    (Row.mk l (x ++ r)).expand k = (Row.mk (l ++ x) r).expand k := by
  have eq := slide ((shift_iff _ _ _).mp h) k
  simp only [Row.expand, List.append_assoc]
  rw [← List.append_assoc (List.replicate k none), eq, List.append_assoc]

theorem expand_eq {p q : Row} (h : p.signature = q.signature) (k : Nat) :
    p.expand k = q.expand k := by
  obtain ⟨l, r⟩ := p
  obtain ⟨u, v⟩ := q
  have flat : l ++ r = u ++ v := congrArg Prod.fst h
  rcases List.append_eq_append_iff.mp flat with ⟨x, rfl, rfl⟩ | ⟨x, rfl, rfl⟩
  · exact shift_expand _ _ _ k h
  · exact (shift_expand _ _ _ k h.symm).symm

def Equivalent (p q : Row) : Prop :=
  ∀ c : Literal, accepts p c ↔ accepts q c

private theorem both_pass {p q : Row} (h : Equivalent p q) : passes p q ∧ passes q p :=
  ⟨List.all_eq_true.mpr fun c hc => (h c).mp (List.all_eq_true.mp (probes_ok p) c hc),
    List.all_eq_true.mpr fun c hc => (h c).mpr (List.all_eq_true.mp (probes_ok q) c hc)⟩

theorem observable_iff (p q : Row) :
    Equivalent p q ↔ p.signature = q.signature := by
  constructor
  · exact fun h => signature_of_passes (both_pass h).1 (both_pass h).2
  · intro h c
    have flat : p.flat = q.flat := congrArg Prod.fst h
    simp only [accepts, flat, expand_eq h]

/-- At most eight calls, all at one of the two operands' ranks or one
axis higher. No bound on the consumer ranks being characterized. -/
theorem eight_probes (p q : Row) :
    (passes p q && passes q p) ↔ Equivalent p q := by
  rw [Bool.and_eq_true]
  exact ⟨fun h => (observable_iff p q).mpr (signature_of_passes h.1 h.2), both_pass⟩

private theorem fits_exact (xs c : Literal) :
    fits (xs.map some) c ↔ c.map Subtype.val = xs.map Subtype.val := by
  induction xs generalizing c with
  | nil => cases c <;> simp [fits]
  | cons d xs ih =>
    cases c with
    | nil => simp [fits]
    | cons e c => simp [fits, ih, Subtype.ext_iff, eq_comm (a := d.val)]

private theorem fits_insert (l r c : Literal) (k : Nat) :
    fits (l.map some ++ List.replicate k none ++ r.map some) c ↔
      ∃ gap : List Nat, gap.length = k ∧
        c.map Subtype.val = l.map Subtype.val ++ gap ++ r.map Subtype.val := by
  induction l generalizing c with
  | nil =>
    simp only [List.map_nil, List.nil_append]
    induction k generalizing c with
    | zero => simp [fits_exact]
    | succ k ih =>
      rw [List.replicate_succ, List.cons_append]
      constructor
      · intro h
        cases c with
        | nil => contradiction
        | cons e c =>
          obtain ⟨gap, hg, eq⟩ := (ih c).mp h
          exact ⟨e.val :: gap, by simp [hg], by simp [eq]⟩
      · rintro ⟨_ | ⟨d, gap⟩, hg, eq⟩
        · contradiction
        · cases c with
          | nil => contradiction
          | cons e c =>
            exact (ih c).mpr ⟨gap, Nat.succ.inj hg, (List.cons.inj eq).2⟩
  | cons d l ih =>
    cases c with
    | nil => simp [fits]
    | cons e c =>
      simp only [List.map_cons, List.cons_append, fits, Bool.and_eq_true, decide_eq_true_eq,
        List.cons.injEq, ih, Subtype.ext_iff]
      exact ⟨fun ⟨h, g, len, eq⟩ => ⟨g, len, h.symm, eq⟩,
        fun ⟨g, len, h, eq⟩ => ⟨h.symm, g, len, eq⟩⟩

/-- Agreement with the original exact-axis calculus on the shared fragment. -/
theorem accepts_exact (l r c : Literal) :
    accepts ⟨l.map some, r.map some⟩ c ↔
      Placement.accepts (l.map Subtype.val) (r.map Subtype.val) (c.map Subtype.val) := by
  simp only [accepts, Bool.and_eq_true, decide_eq_true_eq, Row.flat, Row.expand,
    fits_insert, Placement.accepts_iff, List.length_append, List.length_map]
  constructor
  · exact fun ⟨_, gap, _, eq⟩ => ⟨gap, eq⟩
  · rintro ⟨gap, eq⟩
    have len := congrArg List.length eq
    simp only [List.length_append, List.length_map] at len
    exact ⟨by omega, gap, by omega, eq⟩

section
private def one : Width := ⟨1, by decide⟩
private def five : Width := ⟨5, by decide⟩
private def nine : Width := ⟨9, by decide⟩

-- A default singleton can be distinguished. An explicit broadcast top
-- in the same position cannot, even with unboundedly large consumers.
#guard accepts ⟨[some three, some one], [some five]⟩ [three, one, nine, five]
#guard !accepts ⟨[some three], [some one, some five]⟩ [three, one, nine, five]
example : Equivalent ⟨[some three], [none, some five]⟩
    ⟨[some three, none], [some five]⟩ := (observable_iff _ _).mpr (by decide)
end

#print axioms observable_iff
#print axioms shift_iff
#print axioms eight_probes
#print axioms accepts_exact

end Shape.Surface
