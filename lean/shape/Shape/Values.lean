import Shape.Contraction

/-!
# Observing placement through scalar values

Use two independent arrays, one on each side of a contraction, with exact
integer accumulation. Only physical addresses are read. A mismatch in an
operand read can be observed at the scalar output by lighting up one entry
of each input. No observation of traces or internal loop indices is needed.
-/

namespace Shape.Surface.Values
open Shape.Projection Axis

/-- A total presentation of a finite array. Values outside the shape are
irrelevant by `Contraction.bounded` on every accepted contraction. -/
abbrev Data := List Nat → Int

def term (c : Literal) (w x : Data) (e : List Nat) : Int :=
  w (e.take c.length) * x (e.drop c.length)

/-- One output scalar. Use on accepted inputs only, as in `observe`. -/
def value (p : Row) (c : Literal) (w x : Data) : Int :=
  run (sizes c) empty (fun acc e => acc + term c w x e) 0 (slots p c)

theorem value_eq (p : Row) (c : Literal) (w x : Data) :
    value p c w x = ((generate (sizes c) empty (slots p c)).map (term c w x)).sum := by
  rw [value, run_correct, generate_correct, List.sum_eq_foldl, List.foldl_map]

def delta (a : List Nat) : Data := fun i => if i = a then 1 else 0

private theorem impulses (c : Literal) (a b : List Nat) (len : a.length = c.length)
    (es : List (List Nat)) (nd : es.Nodup) :
    (es.map (term c (delta a) (delta b))).sum = if a ++ b ∈ es then 1 else 0 := by
  have single (e : List Nat) :
      term c (delta a) (delta b) e = if e = a ++ b then 1 else 0 := by
    by_cases h : e = a ++ b
    · subst e
      simp [term, delta, List.take_left' len, List.drop_left' len]
    rw [ite_eq_right h, term, delta, delta]
    split
    · rename_i ha
      split
      · rename_i hb
        exact absurd (by rw [← ha, ← hb, List.take_append_drop]) h
      · rfl
    · simp
  induction es with
  | nil => simp
  | cons e es ih =>
    obtain ⟨no, nd'⟩ := List.nodup_cons.mp nd
    rw [List.map_cons, List.sum_cons, single, ih nd']
    by_cases h : e = a ++ b
    · subst e
      simp [no]
    · simp [h, Ne.symm h]

private theorem read_congr (p : Row) (c : Literal) (hp : accepts p c)
    {u v : Nat → Nat} (h : (List.range c.length).map u = (List.range c.length).map v) :
    read p c u = read p c v := by
  unfold read
  apply List.map_congr_left
  rintro (⟨j⟩ | ⟨_, _⟩) hj
  · have hm := List.mem_map_of_mem (f := extent (sizes c)) hj
    rw [((accepts_iff_aligned p c).mp hp).2] at hm
    obtain ⟨d, _, hd⟩ := List.mem_map.mp hm
    have pos : 0 < sizes c j := by
      change width d = sizes c j at hd
      rw [← hd]
      cases d with
      | none => exact Nat.zero_lt_one
      | some x => exact x.property
    exact List.map_inj_left.mp h j (List.mem_range.mpr ((sizes_pos c j).mp pos))
  · rfl

/-- With one-hot consumer data, any operand cell can be queried for
equality to the cell read at the chosen consumer address. -/
theorem query (p : Row) (c : Literal) (hp : accepts p c)
    (v : Nat → Nat) (hv : InBounds c v) (b : List Nat) :
    value p c (delta ((List.range c.length).map v)) (delta b) =
      if read p c v = b then 1 else 0 := by
  rw [value_eq, impulses _ _ _ (by simp) _ (generate_once ..)]
  refine ite_congr (propext ?_) (fun _ => rfl) (fun _ => rfl)
  rw [event_iff p c hp]
  constructor
  · rintro ⟨u, _, h⟩
    obtain ⟨left, right⟩ := List.append_inj h (by simp)
    exact (read_congr p c hp left).trans right.symm
  · intro h
    exact ⟨v, hv, by rw [h]⟩

/-- Restrict these arrays to the respective physical domains. If the
operands have equal shapes, exactly the same pair of one-hot arrays
distinguishes the two contractions. -/
theorem separate {p q : Row} {c : Literal} (hp : accepts p c) (hq : accepts q c)
    {v : Nat → Nat} (hv : InBounds c v) (diff : read p c v ≠ read q c v) :
    ∃ a b, value p c (delta a) (delta b) = 1 ∧ value q c (delta a) (delta b) = 0 := by
  refine ⟨(List.range c.length).map v, read p c v, ?_, ?_⟩
  · rw [query p c hp v hv, ite_eq_left rfl]
  · rw [query q c hq v hv, ite_eq_right diff.symm]

/-- Equality of all numerical answers recovers the entire read function. -/
theorem value_iff (p q : Row) (c : Literal) (hp : accepts p c) (hq : accepts q c) :
    (∀ w x, value p c w x = value q c w x) ↔
    (∀ v, InBounds c v → read p c v = read q c v) := by
  constructor
  · intro h v hv
    apply Classical.byContradiction
    intro diff
    obtain ⟨a, b, one, zero⟩ := separate hp hq hv diff
    rw [h, zero] at one
    contradiction
  · intro h w x
    have perm : (generate (sizes c) empty (slots p c)).Perm
        (generate (sizes c) empty (slots q c)) := by
      apply (List.perm_ext_iff_of_nodup (generate_once ..) (generate_once ..)).mpr
      intro e
      rw [event_iff p c hp, event_iff q c hq]
      exact exists_congr fun v => and_congr_right fun hv => by rw [h v hv]
    rw [value, value, run_correct, run_correct, ← generate_correct, ← generate_correct]
    exact perm.foldl_eq' (fun _ _ _ _ _ => by omega) _

/-! ## Logarithmically many binary tests at a fixed consumer

Give every non-singleton consumer axis a distinct positive code and
reserve zero for forced coordinates. Read one bit position of every
code simultaneously. The codes are symbolic. Only their individual
bits are used as physical coordinates. -/

def code (c : Literal) (i : Nat) : Nat :=
  if 1 < sizes c i then i + 1 else 0

def bit (j k : Nat) : Nat := (k.testBit j).toNat

def sample (c : Literal) (j : Nat) := bit j ∘ code c

private theorem code_le (c : Literal) (i : Nat) : code c i ≤ c.length := by
  unfold code
  split
  · rename_i h
    exact (sizes_pos c i).mp (by omega)
  · omega

private theorem sample_ok (c : Literal) (j : Nat) : InBounds c (sample c j) := by
  intro i hi
  have pos := (sizes_pos c i).mpr hi
  unfold sample
  rw [Function.comp_apply, code]
  split
  · exact Nat.lt_of_lt_of_le (Bool.toNat_lt _) (by omega)
  · simpa [bit] using pos

private theorem axes_map (ds : Pattern) (i : Nat) (f v : Nat → Nat) (hf : f 0 = 0) :
    (axes ds i).map (eval (f ∘ v)) = ((axes ds i).map (eval v)).map f := by
  induction ds generalizing i with
  | nil => rfl
  | cons d ds ih => cases d <;> simp [axes, eval, hf, ih]

private theorem read_map (p : Row) (c : Literal) (f v : Nat → Nat) (hf : f 0 = 0) :
    read p c (f ∘ v) = (read p c v).map f := by
  simp only [read, aligned, List.map_append, axes_map _ _ f v hf]

private theorem codes_le (p : Row) (c : Literal) :
    ∀ a ∈ read p c (code c), a ≤ c.length := by
  let clip (x : Nat) := min x c.length
  have eq : clip ∘ code c = code c := funext fun i => Nat.min_eq_left (code_le c i)
  have h := read_map p c clip (code c) (by simp [clip])
  rw [eq] at h
  intro a ha
  rw [h] at ha
  obtain ⟨x, _, rfl⟩ := List.mem_map.mp ha
  exact Nat.min_le_right _ _

private theorem recover_codes {n : Nat} (xs ys : List Nat)
    (hx : ∀ x ∈ xs, x ≤ n) (hy : ∀ y ∈ ys, y ≤ n)
    (eq : ∀ j < n.log2 + 1, xs.map (bit j) = ys.map (bit j)) : xs = ys := by
  have first := eq 0 (by omega)
  induction xs generalizing ys with
  | nil => simpa using first.symm
  | cons x xs ih =>
    cases ys with
    | nil => simp at first
    | cons y ys =>
      simp only [List.forall_mem_cons] at hx hy
      simp only [List.map_cons, List.cons.injEq] at eq
      rw [List.cons.injEq]
      refine ⟨Nat.eq_of_testBit_eq ?_, ih _ hx.2 hy.2 (fun j hj => (eq j hj).2) (eq 0 (by omega)).2⟩
      intro j
      by_cases hj : j < n.log2 + 1
      · have same := (eq j hj).1
        unfold bit at same
        cases h₁ : x.testBit j <;> cases h₂ : y.testBit j <;> simp_all
      · have high := Nat.lt_of_lt_of_le (Nat.lt_log2_self (n := n))
          (Nat.pow_le_pow_right (by decide) (Nat.le_of_not_lt hj))
        rw [Nat.testBit_lt_two_pow (Nat.lt_of_le_of_lt hx.1 high),
            Nat.testBit_lt_two_pow (Nat.lt_of_le_of_lt hy.1 high)]

private theorem decode (p : Row) (c : Literal) (hp : accepts p c) (v : Nat → Nat)
    (hv : InBounds c v) :
    read p c v = (read p c (code c)).map (fun k => if k = 0 then 0 else v (k - 1)) := by
  rw [← read_map _ _ _ _ (by simp)]
  apply read_congr p c hp
  apply List.map_congr_left
  intro i hi
  have h := hv i (List.mem_range.mp hi)
  simp only [Function.comp_apply, code]
  split
  · simp
  · simp; omega

/-- For each bit-plane, put a single one at its consumer address and
another at the corresponding operand address under p. Check that q
delivers one at the scalar output. -/
def tests (p q : Row) (c : Literal) : Bool :=
  (List.range (c.length.log2 + 1)).all fun j =>
    let v := sample c j
    decide (value q c (delta ((List.range c.length).map v)) (delta (read p c v)) = 1)

/-- At rank n, floor(log₂ n) + 1 scalar tests suffice for all data
(one test at rank zero). This bounds the number of test cases,
not the number of operations performed by each contraction. -/
theorem tests_iff (p q : Row) (c : Literal) (hp : accepts p c) (hq : accepts q c) :
    tests p q c ↔ ∀ w x, value p c w x = value q c w x := by
  rw [value_iff _ _ _ hp hq, tests, List.all_eq_true]
  simp only [List.mem_range, decide_eq_true_eq, query q c hq _ (sample_ok c _)]
  constructor
  · intro h v hv
    have codes : read q c (code c) = read p c (code c) := by
      apply recover_codes _ _ (codes_le q c) (codes_le p c)
      intro j hj
      have eq := h j hj
      split at eq
      · rename_i h'
        simpa only [sample, read_map _ _ _ _ (show bit j 0 = 0 by simp [bit])] using h'
      · contradiction
    rw [decode p c hp v hv, decode q c hq v hv, codes]
  · intro h j _
    rw [h _ (sample_ok c j), ite_eq_left rfl]

/-- A larger literal already accepted in both placements yields equal
values on all data exactly when each crossed axis has width one. -/
theorem fixed (l x r : Pattern) (c : Literal)
    (wider : (l ++ x ++ r).length < c.length)
    (hp : accepts ⟨l, x ++ r⟩ c) (hq : accepts ⟨l ++ x, r⟩ c) :
    (∀ w z, value ⟨l, x ++ r⟩ c w z = value ⟨l ++ x, r⟩ c w z) ↔
    ∀ d ∈ x, width d = 1 :=
  (value_iff _ _ c hp hq).trans (fixed_consumer l x r c wider hp hq)

/-- Rejection is an observable outcome, distinct from scalar zero. -/
def observe (p : Row) (c : Literal) (w x : Data) : Option Int :=
  if accepts p c then some (value p c w x) else none

theorem all_consumers (p q : Row) :
    (∀ c w x, observe p c w x = observe q c w x) ↔ (passes p q && passes q p) := by
  constructor
  · intro h
    apply (eight_probes p q).mpr
    intro c
    have hh := h c (fun _ => 0) (fun _ => 0)
    cases hp : accepts p c <;> cases hq : accepts q c <;> simp_all [observe]
  · intro h c w x
    have events_eq := (events_iff p q).mpr h c
    unfold observe
    simp only [value_eq]
    simpa only [events, apply_ite (Option.map _), Option.map_none, Option.map_some] using
      congrArg (Option.map fun es => (es.map (term c w x)).sum) events_eq

-- Width two moves from the third to the first consumer coordinate.
-- Position codes 3 and 1 agree on their low bit. The next bit is essential.
private def early : Row := ⟨[], [some two]⟩
private def late : Row := ⟨[some two], []⟩
private def triple : Literal := [two, two, two]
#guard accepts early triple && accepts late triple
#guard read early triple (sample triple 0) == read late triple (sample triple 0)
#guard !tests early late triple
#guard tests early late [two]

-- A singleton can move between two singleton coordinates without
-- changing the scalar, although another consumer can distinguish it.
private def unitAxis : Width := ⟨1, by decide⟩
private def before : Row := ⟨[], [some unitAxis]⟩
private def after : Row := ⟨[some unitAxis], []⟩
#guard accepts before [unitAxis, unitAxis] && accepts after [unitAxis, unitAxis]
#guard tests before after [unitAxis, unitAxis]
#guard !(passes before after && passes after before)
#guard tests ⟨[], []⟩ ⟨[], []⟩ []

#print axioms query
#print axioms separate
#print axioms value_iff
#print axioms tests_iff
#print axioms fixed
#print axioms all_consumers

end Shape.Surface.Values
