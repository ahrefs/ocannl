import Shape.Decision

/-!
# From shared tensor graphs to core constraints

A vertex names three symbolic rows. The direct semantics checks a *single*
ground assignment for the graph, with separate existential label dictionaries
for each operation. Compilation produces one flat list of constraints in the
language of `Shape.Binding`. Operation occurrences, not textual names or
vertex identifiers, determine the scope of labels. The fragment begins
after parsing and before solving. It excludes capture and arithmetic.
-/

namespace Shape.Generation

open Binding

/- Use exact positive (width, basis) atoms for A. Only none broadcasts. -/
variable {A D R : Type}

inductive Port | batch | input | output
  deriving DecidableEq

open Port

abbrev Vertex := Nat
abbrev Layout (A D R : Type) := Vertex → Port → Term A D R
abbrev Ground (A : Type) := Vertex → Port → Row A

def read (s : Layout A D R) (g : Val A D R) : Ground A :=
  fun x k => (s x k).eval g

/-- One parsed spec row. A repeated number in the same sort denotes
the same label throughout this operation, even across different ports. -/
structure Pattern where
  before : List Nat
  gap : Option Nat
  after : List Nat

abbrev Slot := Port → Pattern

inductive Op
  | point (c : Vertex) (args : List Vertex)
  | transpose (c a : Vertex)
  | compose (c a b : Vertex)
  | spec (c : Vertex) (lhs : Slot) (args : List (Vertex × Slot))

/-! ## Direct semantics -/

/-- Exact lengths and one-way agreement, as opposed to prefix checking. -/
def pair : Caps.Word A → Caps.Word A → Prop
  | [], [] => True
  | x :: xs, y :: ys => (y = none ∨ x = y) ∧ pair xs ys
  | _, _ => False

/-- The operand may insert an arbitrary block at its own gap. -/
def accepts (result operand : Row A) : Prop :=
  ∃ n, pair result.flat (operand.left ++ List.replicate n none ++ operand.right)

abbrev Labels (A : Type) := Val A Nat Nat

/-- Exact matching uses only the *word* of a row label. -/
def word (ℓ : Labels A) (p : Pattern) : Caps.Word A :=
  p.before.map ℓ.dim ++ ((p.gap.map (fun x => (ℓ.row x).flat)).getD []) ++
    p.after.map ℓ.dim

def valid (t : Ground A) (ℓ : Labels A) : Op → Prop
  | .point c args => ∀ x ∈ args, ∀ k, accepts (t c k) (t x k)
  | .transpose c a => accepts (t c batch) (t a batch) ∧ accepts (t c input) (t a output) ∧
      accepts (t c output) (t a input)
  | .compose c a b =>
      accepts (t a input) (t b output) ∧ accepts (t c batch) (t a batch) ∧
      accepts (t c batch) (t b batch) ∧ accepts (t c input) (t b input) ∧
      accepts (t c output) (t a output)
  | .spec c lhs args =>
      (∀ k, (t c k).flat = word ℓ (lhs k)) ∧
      ∀ x ∈ args, ∀ k, word ℓ (x.2 k) = (t x.1 k).flat

def acceptsGraph (t : Ground A) (ops : List Op) : Prop :=
  ∀ op ∈ ops, ∃ ℓ, valid t ℓ op

private theorem pair_iff (xs ys : Caps.Word A) :
    pair xs ys ↔ xs.length = ys.length ∧ Caps.checks xs ys := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp [pair, Caps.checks]
  | cons x xs ih =>
    cases ys <;> simp [pair, Caps.checks, ih, and_left_comm]

theorem accepts_iff (c a : Row A) :
    accepts c a ↔ Caps.fits c.flat a.left a.right := by
  simp only [accepts, pair_iff, List.length_append, List.length_replicate, Caps.fits]
  constructor
  · rintro ⟨n, len, ok⟩
    refine ⟨by omega, ?_⟩
    rwa [show c.flat.length - (a.left.length + a.right.length) = n by omega]
  · rintro ⟨len, ok⟩
    exact ⟨c.flat.length - (a.left.length + a.right.length), by omega, ok⟩

/-! ## Compilation into the same store used by the solver trace theorem -/

abbrev Names (X : Type) := X ⊕ (Nat × Nat)
abbrev Code (A D R : Type) := Store A (Names D) (Names R)
abbrev Answer (A D R : Type) := Val A (Names D) (Names R)

def external : Sub A D R (Names D) (Names R) :=
  ⟨fun d => .inl (.inl d), fun r => .var (.inl r)⟩

def template (i : Nat) (p : Pattern) : Term A (Names D) (Names R) :=
  let label := fun x => Sum.inl (Sum.inr (i, x))
  ⟨p.before.map label, p.gap.map (fun x => .inr (i, x)), p.after.map label⟩

def ports := [batch, input, output]

def emit (s : Layout A D R) (i : Nat) (op : Op) : Code A D R :=
  let t := fun x k => (s x k).sub external
  match op with
  | .point c args =>
      args.flatMap fun x => ports.map fun k => .fits (t c k) (t x k)
  | .transpose c a =>
      [.fits (t c batch) (t a batch), .fits (t c input) (t a output), .fits (t c output) (t a input)]
  | .compose c a b =>
      [.fits (t a input) (t b output), .fits (t c batch) (t a batch), .fits (t c batch) (t b batch),
       .fits (t c input) (t b input), .fits (t c output) (t a output)]
  | .spec c lhs args =>
      (ports.map fun k => .flat (t c k) (template i (lhs k))) ++
      args.flatMap fun x => ports.map fun k => .flat (template i (x.2 k)) (t x.1 k)

def generate (s : Layout A D R) : Nat → List Op → Code A D R
  | _, [] => []
  | i, op :: ops => emit s i op ++ generate s (i+1) ops

def labels (g : Answer A D R) (i : Nat) : Labels A :=
  ⟨fun x => g.dim (.inr (i,x)), fun x => g.row (.inr (i,x))⟩

def pack (g : Val A D R) (f : Nat → Labels A) : Answer A D R :=
  ⟨Sum.elim g.dim fun p => (f p.1).dim p.2, Sum.elim g.row fun p => (f p.1).row p.2⟩

@[simp] theorem pull_pack (g : Val A D R) (f : Nat → Labels A) :
    external.pull (pack g f) = g := by
  simp [Sub.pull, external, pack, Val.axis, Sum.elim, Function.comp_def]

@[simp] theorem labels_pack (g : Val A D R) (f : Nat → Labels A) (i : Nat) :
    labels (pack g f) i = f i := rfl

theorem eval_template (g : Answer A D R) (i : Nat) (p : Pattern) :
    ((template i p).eval g).flat = word (labels g i) p := by
  obtain ⟨l, _ | x, r⟩ := p <;>
    simp [template, Term.eval, word, labels, Val.axis, Sum.elim, Row.flat, List.map_map,
      Function.comp_def, List.append_assoc]

private theorem each (P : Port → Prop) : (∀ k ∈ ports, P k) ↔ ∀ k, P k := by
  exact ⟨fun h k => h k (by cases k <;> simp [ports]), fun h k _ => h k⟩

theorem emit_iff (s : Layout A D R) (i : Nat) (g : Answer A D R) (op : Op) :
    Models g (emit s i op) ↔ valid (read s (external.pull g)) (labels g i) op := by
  cases op <;>
    simp only [emit, Models, List.forall_mem_map, List.forall_mem_flatMap, List.forall_mem_append,
      each, Constraint.holds, eval_sub, eval_template, valid, read, accepts_iff] <;> simp [eval_sub]

/-- A single substitution for every visible name, and independent
local dictionaries at consecutive occurrences. -/
theorem generated_cons (s : Layout A D R) (i : Nat) (g : Answer A D R)
    (op : Op) (ops : List Op) :
    Models g (generate s i (op :: ops)) ↔
    valid (read s (external.pull g)) (labels g i) op ∧ Models g (generate s (i+1) ops) := by
  rw [generate, ← emit_iff]
  exact List.forall_mem_append

theorem sound (s : Layout A D R) (i : Nat) (g : Answer A D R) (ops : List Op)
    (ok : Models g (generate s i ops)) : acceptsGraph (read s (external.pull g)) ops := by
  induction ops generalizing i with
  | nil => simp [acceptsGraph]
  | cons op ops ih =>
    obtain ⟨h, tail⟩ := (generated_cons ..).mp ok
    exact List.forall_mem_cons.mpr ⟨⟨labels g i, h⟩, ih (i+1) tail⟩

private theorem fresh (s : Layout A D R) (i : Nat) (g : Val A D R) (ops : List Op)
    {f f' : Nat → Labels A} (agree : ∀ j, i ≤ j → f j = f' j)
    (ok : Models (pack g f) (generate s i ops)) : Models (pack g f') (generate s i ops) := by
  induction ops generalizing i with
  | nil => simp [generate, Models]
  | cons op ops ih =>
    simp only [generated_cons, labels_pack, pull_pack, agree i (Nat.le_refl i)] at ok ⊢
    exact ⟨ok.1, ih (i+1) (fun j h => agree j (by omega)) ok.2⟩

/-- Construct an extension by assigning the head's labels after solving
the tail. Freshness makes that update invisible to the tail. -/
theorem complete (s : Layout A D R) (i : Nat) (g : Val A D R) (ops : List Op)
    (ok : acceptsGraph (read s g) ops) :
    ∃ f, Models (pack g f) (generate s i ops) := by
  induction ops generalizing i with
  | nil =>
    exact ⟨fun _ => ⟨fun _ => none, fun _ => ⟨[], []⟩⟩, by simp [generate, Models]⟩
  | cons op ops ih =>
    obtain ⟨⟨ℓ, here⟩, tail⟩ := List.forall_mem_cons.mp ok
    obtain ⟨f, rest⟩ := ih (i+1) tail
    refine ⟨fun j => if j = i then ℓ else f j, (generated_cons ..).mpr ⟨?_, ?_⟩⟩
    · simpa only [pull_pack, labels_pack, ↓reduceIte] using here
    · exact fresh s (i+1) g ops (fun j h => by simp [show j ≠ i by omega]) rest

/-- Exact solution projection for every visible valuation, including
the marked shapes of intermediate tensors shared by several clients. -/
theorem generate_iff (s : Layout A D R) (i : Nat) (g : Val A D R) (ops : List Op) :
    (∃ h, external.pull h = g ∧ Models h (generate s i ops)) ↔ acceptsGraph (read s g) ops := by
  constructor
  · rintro ⟨h, rfl, ok⟩
    exact sound s i h ops ok
  · intro ok
    obtain ⟨f, hf⟩ := complete s i g ops ok
    exact ⟨pack g f, pull_pack g f, hf⟩

#print axioms generate_iff

/-! ## Re-elaboration against one closed graph -/

/-- Grounding preserves both flanks of a shared tensor, even when
the next checker only asks for their concatenation. -/
def freeze (t : Ground A) : Layout A Empty Empty :=
  fun x k => ⟨(t x k).left.map Sum.inr, none, (t x k).right.map Sum.inr⟩

@[simp] theorem read_freeze (t : Ground A) (g : Val A Empty Empty) :
    read (freeze t) g = t := by
  funext x k
  simp [read, freeze, Term.eval, Val.axis, List.map_map, Function.comp_def, Sum.elim]

/-- Regenerating independent shape checks for each operation against
one closed graph permits exactly the jointly accepted shapes. No
agreement between different operations' freshly minted labels is needed. -/
theorem regenerate_iff (t : Ground A) (ops : List Op) (j : Nat) :
    (∀ op ∈ ops, ∃ h, Models h (emit (freeze t) j op)) ↔ acceptsGraph t ops := by
  simp only [emit_iff, read_freeze]
  constructor
  · intro ok op mem
    obtain ⟨h, ho⟩ := ok op mem
    exact ⟨labels h j, ho⟩
  · intro ok op mem
    obtain ⟨ℓ, ho⟩ := ok op mem
    exact ⟨pack ⟨Empty.elim, Empty.elim⟩ (fun _ => ℓ), ho⟩

/-- The fresh local checks reconstruct *one* model of the global
store, provided all use the very same visible valuation. -/
theorem local_iff_global (s : Layout A D R) (i j : Nat) (g : Val A D R) (ops : List Op) :
    (∀ op ∈ ops, ∃ h, Models h (emit (freeze (read s g)) j op)) ↔
    ∃ h, external.pull h = g ∧ Models h (generate s i ops) :=
  (regenerate_iff _ _ j).trans (generate_iff ..).symm

/-- Given a satisfying closing of a final store in the modeled trace,
its projection justifies every individual compiler re-read. -/
theorem trace_regenerate {E S : Type} (s : Layout A D R) (i j : Nat) (ops : List Op)
    {residual : Store A E S} (t : Trace A (generate s i ops) residual)
    (g : Val A E S) (ok : Models g residual) :
    ∀ op ∈ ops, ∃ h, Models h (emit (freeze (read s (external.pull (t.project g)))) j op) :=
  (local_iff_global s i j _ ops).mpr ⟨t.project g, rfl, ((t.transfer g).mp ok).1⟩

#print axioms local_iff_global
#print axioms trace_regenerate


/-- A checker for untrusted closing certificates. Supplying actual closed
tensor shapes is sufficient provided the per-occurrence labels are
recoverable. Replay tests the entire original store. -/
theorem replay_iff [DecidableEq A] (s : Layout A D R) (i : Nat) (g : Val A D R) (ops : List Op) :
    (∃ f, Decision.replay (pack g f) (generate s i ops) = true) ↔ acceptsGraph (read s g) ops := by
  simp only [Decision.replay_iff]
  constructor
  · rintro ⟨f, ok⟩
    exact (generate_iff ..).mp ⟨pack g f, pull_pack g f, ok⟩
  · exact complete s i g ops

#print axioms replay_iff

/-! ## A shared identity and two incompatible consumers -/

namespace Example

/-- Two exact bases suffice to exhibit the basis check. -/
abbrev Atom := Nat × Bool

def d (n : Nat) : Option Atom := some (n, false)

def literal (xs : Caps.Word Atom) : Term Atom Empty Unit :=
  ⟨[], none, xs.map Sum.inr⟩

/-- 0 is x, 1 is y, 2 and 3 are the weights W and V. The two
composition results 4 and 5 have output [2]. Only y.O is unknown. -/
def graph : Layout Atom Empty Unit
  | 0, .output => literal [d 3, d 5]
  | 1, .output => .var ()
  | 2, .input => literal [d 3, d 9, d 5]
  | 3, .input => literal [d 9, d 3, d 5]
  | _, .output => literal [d 2]
  | _, _ => literal []

def whole : Slot
  | .output => ⟨[], some 0, []⟩
  | .batch => ⟨[], some 1, []⟩
  | .input => ⟨[], some 2, []⟩

def identity := Op.spec 1 whole [(0, whole)]
def first := Op.compose 4 2 1
def second := Op.compose 5 3 1

def chosen (u : Row Atom) : Val Atom Empty Unit := ⟨Empty.elim, fun _ => u⟩

def middle : Row Atom := ⟨[d 3], [d 5]⟩
def left : Row Atom := ⟨[], [d 3, d 5]⟩

def witness (_ : Nat) : Labels Atom :=
  ⟨fun _ => none, fun x => if x = 0 then left else ⟨[], []⟩⟩

/-- The very same label dictionary works for both placements. Flattening
the source and result of the identity does not force a split of y. -/
theorem placements :
    Decision.replay (pack (chosen middle) witness) (generate graph 0 [identity, first]) = true ∧
    Decision.replay (pack (chosen left) witness) (generate graph 0 [identity, first]) = false ∧
    Decision.replay (pack (chosen left) witness) (generate graph 0 [identity, second]) = true := by
  decide

/-- Even though the two uses work separately, no choice of local
label dictionaries or common marked shape satisfies the combined graph. -/
theorem incompatible :
    ¬ ∃ h, Models h (generate graph 0 [identity, first, second]) := by
  rintro ⟨h, ok⟩
  have src := sound graph 0 h _ ok
  let g : Val Atom Empty Unit := external.pull h
  obtain ⟨ℓ, share⟩ := src identity (by simp)
  obtain ⟨_, use₁⟩ := src first (by simp)
  obtain ⟨_, use₂⟩ := src second (by simp)
  have same : (g.row ()).flat = [d 3, d 5] := by
    have e := (share.1 output).trans (share.2 (0, whole) (by simp) output)
    simpa [read, graph, literal, Term.eval, Row.flat, Val.axis, Sum.elim, Term.var] using e
  have a : Caps.fits [d 3, d 9, d 5] (g.row ()).left (g.row ()).right := by
    simpa [read, graph, literal, Row.flat, Val.axis, Sum.elim, Term.eval, Term.var]
      using (accepts_iff ..).mp use₁.1
  have b : Caps.fits [d 9, d 3, d 5] (g.row ()).left (g.row ()).right := by
    simpa [read, graph, literal, Row.flat, Val.axis, Sum.elim, Term.eval, Term.var]
      using (accepts_iff ..).mp use₂.1
  generalize g.row () = u at same a b
  obtain ⟨l, r⟩ := u
  cases l
  · simp [Row.flat] at same
    simp [same, Caps.fits, Caps.checks, d] at a
  · simp [Row.flat] at same
    simp [Caps.fits_iff, Caps.checks, same.1, d] at b

/-- In the "i,..r..,j" variant, matching fixes i and j while
the row label is empty. Choosing the output marker between i and j
is consistent with both the inherited policy and the consumer. -/
def between : Slot
  | .output => ⟨[0], some 0, [1]⟩
  | k => whole k

def named (_ : Nat) : Labels Atom :=
  ⟨fun k => if k = 0 then d 3 else d 5, fun _ => ⟨[], []⟩⟩

theorem namedIdentity :
    Decision.replay (pack (chosen middle) named)
      (generate graph 0 [.spec 1 between [(0, between)], first]) = true := by
  decide

def singles : Layout Atom Empty Unit
  | 0, .output => .var ()
  | 1, .output => literal [d 2]
  | _, _ => literal []

def pointTest (a : Option Atom) :=
  Decision.replay (pack (chosen ⟨[], [a]⟩) witness) (generate singles 0 [.point 1 [0]])

/-- The rank budget is one on both sides in all four calls. -/
theorem exactSingleton :
    pointTest none = true ∧ pointTest (d 1) = false ∧
    pointTest (d 2) = true ∧ pointTest (some (2, true)) = false := by
  decide

/-- The second identity repeats the spelling of every local label
but uses the word [2] instead of [3,5]. -/
theorem disjointScopes :
    let ops := [identity, Op.spec 5 whole [(4, whole)]]
    let localLabels : Labels Atom :=
      ⟨fun _ => none, fun x => if x = 0 then ⟨[], [d 2]⟩ else ⟨[], []⟩⟩
    let separate := fun i => if i = 0 then witness i else localLabels
    Decision.replay (pack (chosen middle) separate) (generate graph 0 ops) = true ∧
    Decision.replay (pack (chosen middle) witness) (generate graph 0 ops) = false := by
  decide

/-- The broadcast singleton is a valid operand at [2] above, but no
shared instantiation of "..r.. => ..r.." turns [top] into [2]. -/
theorem exactSpec :
    ¬ ∃ f, Decision.replay (pack (chosen ⟨[], [none]⟩) f)
      (generate singles 0 [identity]) = true := by
  rw [replay_iff]
  intro ok
  obtain ⟨ℓ, op⟩ := ok identity (by simp)
  have e := (op.1 output).trans (op.2 (0, whole) (by simp) output)
  simp [read, singles, literal, Term.eval, Row.flat, Val.axis, Sum.elim, Term.var, chosen, d] at e

#print axioms placements
#print axioms incompatible
#print axioms namedIdentity
#print axioms exactSingleton
#print axioms exactSpec
#print axioms disjointScopes

end Example
end Shape.Generation
