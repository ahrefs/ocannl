import Shape.Values

/-!
# A constant number of scalar probes for one gap

Fix the consumer and a reference placement. A position k of a physical
operand can read only from k, from k + gap, or at zero. Alternate colours
along each chain of positions separated by the gap. Then one bit identifies
the source of every nonconstant coordinate. A complementary bit separates
constant coordinates when the operand extents are unknown.
-/

namespace Shape.Surface.Stripe
open Shape.Projection Axis Values

/-- For gap zero no shift is possible. Lean defines division by zero
to be zero, so the first stripe is constant zero in that case. -/
def stripe (c : Literal) (g b i : Nat) : Nat :=
  if 1 < sizes c i then (i / g + b) % 2 else 0

theorem valid (c : Literal) (g b : Nat) : InBounds c (stripe c g b) := by
  intro i hi
  have := (sizes_pos c i).mpr hi
  unfold stripe
  split <;> omega

private theorem choices (ds : Pattern) (i k : Nat) (h : k < (axes ds i).length) :
    (axes ds i)[k] = pin 1 0 ∨ (axes ds i)[k] = label (i + k) := by
  induction ds generalizing i k with
  | nil => simp at h
  | cons d ds ih =>
    cases d <;> cases k with
    | zero => simp [axes]
    | succ k =>
      simp only [axes, List.getElem_cons_succ]
      rw [show i + (k + 1) = i + 1 + k by omega]
      apply ih

private theorem two_sources (p : Row) (g k : Nat) (h : k < (aligned p g).length) :
    (aligned p g)[k] = pin 1 0 ∨
    ∃ i, (k = i ∨ k + g = i) ∧ (aligned p g)[k] = label i := by
  unfold aligned at h ⊢
  by_cases left : k < (axes p.left 0).length
  · rw [List.getElem_append_left left]
    rcases choices p.left 0 k left with pin | lab
    · exact .inl pin
    · exact .inr ⟨0 + k, .inl (by omega), lab⟩
  · rw [List.getElem_append_right (Nat.le_of_not_lt left)]
    simp only [List.length_append, axes_length] at h left
    rcases choices p.right (p.left.length + g) (k - (axes p.left 0).length)
      (by simp; omega) with pin | lab
    · exact .inl pin
    · exact .inr ⟨_, .inr (by rw [axes_length]; omega), lab⟩

private inductive Source (c : Literal) (g k : Nat) (a : Axis) : Prop where
  | fixed (width : extent (sizes c) a = 1) (zero : ∀ v, InBounds c v → eval v a = 0)
  | variableAt (i : Nat) (atPos : k = i ∨ k + g = i) (wide : 1 < sizes c i) (copy : a = label i)

private theorem source (p : Row) (c : Literal) (g : Nat) (gap : g = c.length - p.flat.length)
    (ok : accepts p c) (k : Nat) (h : k < (aligned p g).length) :
    Source c g k (aligned p g)[k] := by
  rcases two_sources p g k h with pin | ⟨i, pos, lab⟩
  · rw [pin]
    exact .fixed rfl fun _ _ => rfl
  rw [lab]
  by_cases wide : 1 < sizes c i
  · exact .variableAt i pos wide rfl
  have exts := ((accepts_iff_aligned p c).mp ok).2
  rw [← gap] at exts
  have mem := List.mem_map_of_mem (f := extent (sizes c)) (List.getElem_mem h)
  rw [lab, exts] at mem
  obtain ⟨d, _, hd⟩ := List.mem_map.mp mem
  have positive : 0 < sizes c i := by
    change width d = sizes c i at hd
    rw [← hd]
    cases d with
    | none => exact Nat.zero_lt_one
    | some x => exact x.property
  refine .fixed (show sizes c i = 1 by omega) ?_
  intro v hv
  have := hv i ((sizes_pos c i).mp positive)
  change v i = 0
  omega

private theorem recover {c : Literal} {g k : Nat} {a b : Axis}
    (sa : Source c g k a) (sb : Source c g k b)
    (first : eval (stripe c g 0) a = eval (stripe c g 0) b)
    (extra : extent (sizes c) a = extent (sizes c) b ∨
      eval (stripe c g 1) a = eval (stripe c g 1) b)
    (v : Nat → Nat) (hv : InBounds c v) : eval v a = eval v b := by
  cases sa with
  | fixed wa za =>
    cases sb with
    | fixed wb zb => rw [za v hv, zb v hv]
    | variableAt i pos wide eq =>
      subst b
      rw [za _ (valid _ _ _)] at first
      rcases extra with sizesEq | second
      · rw [wa] at sizesEq
        change 1 = sizes c i at sizesEq
        omega
      · rw [za _ (valid _ _ _)] at second
        simp only [eval, stripe, ite_eq_left wide] at first second
        omega
  | variableAt i pos wide eq =>
    subst a
    cases sb with
    | fixed wb zb =>
      rw [zb _ (valid _ _ _)] at first
      rcases extra with sizesEq | second
      · rw [wb] at sizesEq
        change sizes c i = 1 at sizesEq
        omega
      · rw [zb _ (valid _ _ _)] at second
        simp only [eval, stripe, ite_eq_left wide] at first second
        omega
    | variableAt j pos' wide' eq' =>
      subst b
      simp only [eval, stripe, ite_eq_left wide, ite_eq_left wide'] at first
      have same : i = j := by
        by_cases h : 0 < g
        · have shift := Nat.add_div_right k h
          rcases pos with rfl | rfl <;> rcases pos' with rfl | rfl <;> omega
        · omega
      rw [same]

private theorem map_at {α β : Type} {xs ys : List α} {f : α → β}
    (h : xs.map f = ys.map f) {k : Nat} (hx : k < xs.length) (hy : k < ys.length) :
    f xs[k] = f ys[k] := by
  have eq := List.getElem_of_eq h (i := k) (by simpa using hx)
  simpa only [List.getElem_map] using eq

/-- One query against q. The address of the one in each input is determined
entirely by p, the reference, and c, the consumer. -/
def test (p q : Row) (c : Literal) (b : Nat) : Bool :=
  let u := stripe c (c.length - p.flat.length) b
  decide (value q c (delta ((List.range c.length).map u)) (delta (read p c u)) = 1)

private theorem test_iff (p q : Row) (c : Literal) (hq : accepts q c) (b : Nat) :
    test p q c b ↔
    read p c (stripe c (c.length - p.flat.length) b) =
    read q c (stripe c (c.length - p.flat.length) b) := by
  simp only [test, decide_eq_true_eq, query q c hq _ (valid _ _ _)]
  split
  · rename_i h; simp [h]
  · rename_i h; simp [Ne.symm h]

private theorem sufficient (p q : Row) (c : Literal) (hp : accepts p c) (hq : accepts q c)
    (first : test p q c 0) (extra : p.flat.map width = q.flat.map width ∨ test p q c 1) :
    ∀ w x, value p c w x = value q c w x := by
  rw [test_iff p q c hq] at first
  rw [test_iff p q c hq] at extra
  rw [value_iff _ _ _ hp hq]
  have len : p.flat.length = q.flat.length := by
    simpa [read, aligned, Row.flat] using congrArg List.length first
  have ex := ((accepts_iff_aligned p c).mp hp).2
  have ey := ((accepts_iff_aligned q c).mp hq).2
  unfold read at first extra ⊢
  rw [← ex, ← ey] at extra
  rw [← len] at ey first extra ⊢
  intro v hv
  apply List.ext_getElem (by simpa only [List.length_map] using congrArg List.length first)
  intro i hi hj
  rw [List.getElem_map, List.getElem_map]
  simp only [List.length_map] at hi hj
  refine recover (source p c _ rfl hp i hi) (source q c _ (by rw [len]) hq i hj)
    (map_at first hi hj) ?_ v hv
  exact extra.imp (fun eq => map_at eq hi hj) (fun eq => map_at eq hi hj)

/-- Known common physical shape. A single binary scalar test decides
agreement on *every* choice of the two integer arrays. -/
theorem one_probe (p q : Row) (c : Literal) (hp : accepts p c) (hq : accepts q c)
    (shape : p.flat.map width = q.flat.map width) :
    test p q c 0 ↔ ∀ w x, value p c w x = value q c w x := by
  refine ⟨fun h => sufficient p q c hp hq h (.inl shape), ?_⟩
  intro h
  rw [test_iff p q c hq]
  exact (value_iff _ _ _ hp hq).mp h _ (valid _ _ _)

/-- Even if the operand shapes differ, two scalar tests decide agreement
on all data, restricting each total address map to its own physical box. -/
theorem two_probes (p q : Row) (c : Literal) (hp : accepts p c) (hq : accepts q c) :
    (test p q c 0 && test p q c 1) ↔ ∀ w x, value p c w x = value q c w x := by
  rw [Bool.and_eq_true]
  refine ⟨fun ⟨h, h'⟩ => sufficient p q c hp hq h (.inr h'), ?_⟩
  intro h
  rw [test_iff p q c hq, test_iff p q c hq]
  exact ⟨(value_iff _ _ _ hp hq).mp h _ (valid _ _ _), (value_iff _ _ _ hp hq).mp h _ (valid _ _ _)⟩

private def triple : Literal := [two, two, two]
private def reference : Row := ⟨[some two, none], []⟩
private def constants : Row := ⟨[none, none], []⟩
private def copies : Row := ⟨[some two, some two], []⟩
private def shifted : Row := ⟨[], [some two, none]⟩

/-- Two probes are sharp for a fixed reference when the candidate is
unknown and its physical widths may differ. At one chosen consumer
address, even observing *which operand cell* is read cannot suffice.
The candidate can match that read (hence all one-hot operand queries)
and still disagree elsewhere. This is a lower bound only for single
consumer spikes, not for arbitrary weighted sums. -/
theorem one_can_miss :
    ∃ (p : Row) (c : Literal), accepts p c ∧
      ∀ v, InBounds c v →
        ∃ q : Row, accepts q c ∧ p.flat.length = q.flat.length ∧
          read p c v = read q c v ∧
          (∀ b, value p c (delta ((List.range c.length).map v)) (delta b) =
                value q c (delta ((List.range c.length).map v)) (delta b)) ∧
          ¬ (∀ w x, value p c w x = value q c w x) := by
  have hp : accepts reference triple := by decide
  refine ⟨reference, triple, hp, ?_⟩
  intro v hv
  suffices ∃ q : Row, accepts q triple ∧ reference.flat.length = q.flat.length ∧
      read reference triple v = read q triple v ∧
      ¬ (test reference q triple 0 && test reference q triple 1) by
    obtain ⟨q, hq, len, atV, fails⟩ := this
    refine ⟨q, hq, len, atV, ?_, fun eq => fails ((two_probes _ _ _ hp hq).mpr eq)⟩
    intro b
    rw [query _ _ hp _ hv, query _ _ hq _ hv, atV]
  by_cases x : v 0 = 0
  · refine ⟨constants, by decide, rfl, ?_, by decide⟩
    change [v 0, 0] = [0, 0]
    rw [x]
  by_cases y : v 1 = 0
  · refine ⟨copies, by decide, rfl, ?_, by decide⟩
    change [v 0, 0] = [v 0, v 1]
    rw [y]
  · refine ⟨shifted, by decide, rfl, ?_, by decide⟩
    have hx : v 0 < 2 := hv 0 (by decide)
    have hy : v 1 < 2 := hv 1 (by decide)
    change [v 0, 0] = [v 1, 0]
    rw [show v 0 = v 1 by omega]

-- The first stripe separates the equal-shape pair. The other pair
-- agrees on the first stripe only. A scalar operand needs no special case.
#guard !test reference shifted triple 0
#guard test reference constants triple 0 && !test reference constants triple 1
#guard test ⟨[], []⟩ ⟨[], []⟩ [] 0

#print axioms one_can_miss
#print axioms one_probe
#print axioms two_probes

end Shape.Surface.Stripe
