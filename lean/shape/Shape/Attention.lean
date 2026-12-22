import Shape.Contiguous

/-!
# A shared one-block attention graph

This is the hand translation in `docs/research/a0_coverage.py` with
`layers=1, full=True, prefix_batch=True` and a separate value source.
Every intermediate tensor supplies one marked row per port. Specs
read the flat words of these same rows. Only declared rows receive
a fixed split. Operation-local labels can be chosen independently.
-/

namespace Shape.Attention

open Binding Generation Port

abbrev Atom := { n : Nat // 0 < n } × String
abbrev Axes := Caps.Word Atom
abbrev Tensor := Port → Row Atom
abbrev Assignment := Ground Atom

def d (n : Nat) (pos : 0 < n := by decide) : Option Atom := some (⟨n, pos⟩, "default")

/-- Parameterize n ≥ 2 by n = k + 2. -/
def X (k : Nat) : Axes := d 2 :: List.replicate (k+1) (d 3)
def S (k : Nat) : Axes := d 2 :: d 5 :: List.replicate (k+1) (d 3)

def tensor (b : Row Atom) (i o : Axes) : Tensor
  | batch => b
  | input => ⟨[], i⟩
  | output => ⟨[], o⟩

/- Names in the operation list and in the constructive assignment below. -/
abbrev x : Vertex := 0
abbrev source : Vertex := 1
abbrev scalar : Vertex := 2
abbrev wq : Vertex := 3
abbrev wk : Vertex := 4
abbrev wv : Vertex := 5
abbrev wo : Vertex := 6
abbrev query : Vertex := 7
abbrev key : Vertex := 8
abbrev value : Vertex := 9
abbrev scores : Vertex := 10
abbrev scale : Vertex := 11
abbrev scaled : Vertex := 12
abbrev maxima : Vertex := 13
abbrev centered : Vertex := 14
abbrev exponential : Vertex := 15
abbrev total : Vertex := 16
abbrev weights : Vertex := 17
abbrev context : Vertex := 18
abbrev projected : Vertex := 19
abbrev residual : Vertex := 20

attribute [match_pattern] x source scalar wq wk wv wo query key value scores scale scaled
  maxima centered exponential total weights context projected residual

/- Slots use axes 0,1,2,3 for s,t,h,d (or s,t,h,e) and row labels
0,1 for batch and the implicit input. The reduction instead uses two
distinct input labels t and zero and passes batch and output through. -/
def hd (j : Nat) : Slot
  | batch => ⟨[], some 0, [j]⟩
  | input => ⟨[], some 1, []⟩
  | output => ⟨[], none, [2, 3]⟩

def th : Slot
  | batch => ⟨[], some 0, [0]⟩
  | input => ⟨[], none, [1]⟩
  | output => ⟨[], none, [2]⟩

def reduced (j : Nat) : Slot
  | batch => ⟨[], some 0, []⟩
  | input => ⟨[], none, [j]⟩
  | output => ⟨[], some 1, []⟩

def scoreOp := Op.spec scores th [(query, hd 0), (key, hd 1)]
def contextOp := Op.spec context (hd 0) [(weights, th), (value, hd 1)]

def graph : List Op :=
  [.compose query wq x, .compose key wk x, .compose value wv source,
   scoreOp, .point scale [scalar], .point scaled [scores, scale],
   .spec maxima (reduced 1) [(scaled, reduced 0)], .point centered [scaled, maxima],
   .point exponential [centered], .spec total (reduced 1) [(exponential, reduced 0)],
   .point weights [exponential, total], contextOp, .compose projected wo context,
   .point residual [x, projected]]

/-- The score h,d and context e pins can be read directly from the
participating Q and V output words, by their exact spec equalities.
In particular the context head is still a fresh label. -/
structure Declared (k : Nat) (t : Assignment) : Prop where
  first : t x = tensor ⟨X k, []⟩ [] [d 8]
  second : t source = tensor ⟨S k, []⟩ [] [d 8]
  constant : t scalar = tensor ⟨[], []⟩ [] [none]
  parameters : ∀ w ∈ [wq, wk, wv, wo], t w batch = ⟨[], []⟩
  queryAxes : (t query output).flat = [d 2, d 4]
  valueAxes : ∃ h, (t value output).flat = [h, d 3]

def Solution (k : Nat) (t : Assignment) : Prop :=
  Declared k t ∧ acceptsGraph t graph

def Endpoints (t : Assignment) : Prop := ∀ v p, Contiguous.Endpoint (t v p)

def rank (t : Assignment) := (t weights batch).flat.length

/-- Equivalently, hold the shared tensor assignment fixed and replay
the generated constraints with a single family of local labels. -/
theorem solution_iff (k : Nat) (t : Assignment) :
    Solution k t ↔ Declared k t ∧
      ∃ f, Decision.replay (pack (A := Atom) (D := Empty) (R := Empty)
        ⟨Empty.elim, Empty.elim⟩ f) (generate (freeze t) 0 graph) = true := by
  rw [replay_iff, read_freeze]
  rfl

/-! ## Lower bounds on arbitrary solutions -/

variable {k : Nat} {t : Assignment}

/-- The last labels of the value and weight batches need not agree. -/
private theorem contextWords (ok : Solution k t) :
    ∃ (p rest : Axes) (s u : Option Atom),
      (t weights batch).flat = p ++ [s] ∧ p ++ [u] = S k ++ rest := by
  obtain ⟨_, comp⟩ := ok.2 (.compose value wv source) (by simp [graph])
  have src := comp.2.2.1
  rw [ok.1.second] at src
  obtain ⟨rest, eq⟩ := Contiguous.literal (x := S k) (by simp [S, d]) src
  obtain ⟨ℓ, spec⟩ := ok.2 contextOp (by simp [graph])
  have w := spec.2 (weights, th) (by simp) batch
  have v := spec.2 (value, hd 1) (by simp) batch
  exact ⟨(ℓ.row 0).flat, rest, ℓ.dim 0, ℓ.dim 1, w.symm, v.trans eq⟩

/-- The literal source and the context spec suffice, without any
alignment restriction on inferred tensors. -/
theorem lower (ok : Solution k t) : k + 2 + 1 ≤ rank t := by
  obtain ⟨p, rest, s, u, w, v⟩ := contextWords ok
  have lens := congrArg List.length v
  simp [S] at lens
  simp [rank, w]
  omega

private theorem queryBlock (ok : Solution k t) (ends : Endpoints t) :
    X k <:+: (t weights batch).flat := by
  have exactX : none ∉ X k := by simp [X, d]
  obtain ⟨_, comp⟩ := ok.2 (.compose query wq x) (by simp [graph])
  have src := comp.2.2.1
  rw [ok.1.first] at src
  obtain ⟨rest, eq⟩ := Contiguous.literal exactX src
  obtain ⟨_, spec⟩ := ok.2 scoreOp (by simp [graph])
  have fromQuery := (spec.1 batch).trans (spec.2 (query, hd 0) (by simp) batch)
  have block : X k <:+: (t scores batch).flat := ⟨[], rest, (fromQuery.trans eq).symm⟩
  obtain ⟨_, a⟩ := ok.2 (.point scaled [scores, scale]) (by simp [graph])
  obtain ⟨_, b⟩ := ok.2 (.point centered [scaled, maxima]) (by simp [graph])
  obtain ⟨_, c⟩ := ok.2 (.point exponential [centered]) (by simp [graph])
  obtain ⟨_, e⟩ := ok.2 (.point weights [exponential, total]) (by simp [graph])
  have step {i j : Vertex} (h : X k <:+: (t i batch).flat)
      (edge : accepts (t j batch) (t i batch)) :=
    Contiguous.survives exactX h (ends i batch) edge
  have ha := step block (j := scaled) (a scores (by simp) batch)
  have hb := step ha (j := centered) (b scaled (by simp) batch)
  have hc := step hb (j := exponential) (c centered (by simp) batch)
  exact step hc (j := weights) (e exponential (by simp) batch)

/-- Skip every position of the forced prefix. Its only 2 is followed
by 5. This also applies when the final sequence coordinate is free. -/
private theorem skipSource {m : Nat} {tail : Axes}
    (h : X k <:+: d 2 :: d 5 :: (List.replicate m (d 3) ++ tail)) :
    X k <:+: tail := by
  have skip {a : Option Atom} {as : Axes} (diff : d 2 ≠ a)
      (block : X k <:+: a :: as) : X k <:+: as := by
    obtain ⟨_ | ⟨_, front⟩, back, eq⟩ := block
    · simp [X, diff] at eq
    · exact ⟨front, back, (List.cons.inj eq).2⟩
  have block : X k <:+: d 5 :: (List.replicate m (d 3) ++ tail) := by
    obtain ⟨_ | ⟨_, front⟩, back, eq⟩ := h
    · simp [X, List.replicate_succ, show d 3 ≠ d 5 by decide] at eq
    · exact ⟨front, back, (List.cons.inj eq).2⟩
  clear h
  have threes := skip (by decide) block
  clear block
  induction m with
  | zero => exact threes
  | succ m ih =>
    rw [List.replicate_succ, List.cons_append] at threes
    exact ih (skip (by decide) threes)

private theorem samePrefix {a b : Option Atom} {l r : Axes}
    (h : l ++ [a] = r ++ [b]) : l = r :=
  ((List.append_eq_append_iff_of_size_eq_right (ys := [a]) (zs := [b]) rfl).mp h).1

/-- A nonempty extension fixes all of S inside the weights. With no
extension, only a single free coordinate remains after the fixed part.
No equality between the final sequence labels is needed. -/
theorem endpointLower (ok : Solution k t) (ends : Endpoints t) :
    2 * (k + 2) + 1 ≤ rank t := by
  obtain ⟨p, rest, s, u, w, v⟩ := contextWords ok
  have block := queryBlock ok ends
  rw [w] at block
  rcases List.eq_nil_or_concat rest with rfl | ⟨r, last, rfl⟩
  · rw [List.append_nil, S, List.replicate_succ', ← List.cons_append, ← List.cons_append] at v
    have eq := samePrefix v
    rw [eq, List.cons_append, List.cons_append] at block
    have len := (skipSource block).length_le
    simp [X] at len
  · rw [List.concat_eq_append, ← List.append_assoc] at v
    have eq := samePrefix v
    rw [eq, List.append_assoc, S, List.cons_append, List.cons_append] at block
    have len := (skipSource block).length_le
    simp [X] at len
    simp [rank, w, eq, S]
    omega

#print axioms solution_iff
#print axioms lower
#print axioms endpointLower

end Shape.Attention
