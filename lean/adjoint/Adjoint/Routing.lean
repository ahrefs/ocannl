import Std

/-!
# Bilinear contractions and their adjoints

Each event reads two operands and accumulates the weighted product at one
destination.  All three projections may be many-to-one.  Repeated events count
with multiplicity, and the weight can encode a mask fixed during differentiation.

We work over exact integers.  The derivative is the coefficient of a formal
first-order perturbation.  The results do not model rounding, differentiation
through a data-dependent choice of mask, or a particular parallel schedule.
-/

namespace Adjoint.Routing

variable {A B C I : Type}

/-- Sum over the given cells.  The address lists used as dot-product domains
in the adjoint theorem must cover the accesses and contain no duplicates. -/
def dot (cells : List A) (x y : A → Int) : Int :=
  match cells with
  | [] => 0
  | a :: rest => x a * y a + dot rest x y

def emit [DecidableEq A] (a : A) (v : Int) (tail : A → Int) : A → Int :=
  fun b => if b = a then v + tail b else tail b

private theorem dot_emit [DecidableEq A] (cells : List A) (a : A) (v : Int) (x y : A → Int)
    (nd : cells.Nodup) :
    dot cells (emit a v x) y = (if a ∈ cells then v * y a else 0) + dot cells x y := by
  induction cells with
  | nil => simp [dot]
  | cons b bs ih =>
    obtain ⟨fresh, rest⟩ := List.nodup_cons.mp nd
    simp only [dot, ih rest]
    by_cases h : b = a
    · subst b
      simp [emit, fresh, Int.add_mul, Int.add_assoc]
    · simp [List.mem_cons, emit, h, Ne.symm h]
      ac_rfl

/-- One contribution per occurrence, with zero at untouched addresses. -/
def scatter [DecidableEq A] (events : List I) (dst : I → A) (value : I → Int) : A → Int :=
  match events with
  | [] => fun _ => 0
  | i :: rest => emit (dst i) (value i) (scatter rest dst value)

/-- Changing how an intermediate is stored is sound if each event recovers
its assigned value.  The new store may differ outside the event domain. -/
theorem scatter_congr [DecidableEq A] (events : List I) (dst : I → A)
    {v v' : I → Int} (same : ∀ i ∈ events, v i = v' i) :
    scatter events dst v = scatter events dst v' := by
  induction events with
  | nil => rfl
  | cons i rest ih =>
    simp only [scatter, same i (by simp), ih (fun j hj => same j (List.mem_cons_of_mem i hj))]

private theorem dot_zero (cells : List A) (x : A → Int) :
    dot cells (fun _ => 0) x = 0 := by
  induction cells <;> simp_all [dot]

/-- Reindexing an inner product from destination cells back to events. -/
theorem dot_scatter [DecidableEq A] (cells : List A) (events : List I) (dst : I → A)
    (v : I → Int) (x : A → Int) (nd : cells.Nodup)
    (valid : ∀ i ∈ events, dst i ∈ cells) :
    dot cells (scatter events dst v) x = dot events v (fun i => x (dst i)) := by
  induction events with
  | nil => simp only [scatter, dot_zero, dot]
  | cons i rest ih =>
    have ok : ∀ j ∈ rest, dst j ∈ cells := fun j hj => valid j (List.mem_cons_of_mem i hj)
    simp only [scatter, dot_emit _ _ _ _ _ nd, ite_eq_left (valid i (by simp)), ih ok, dot]

/-- Exchanging the read and write projections transposes linear routing,
with the same weight at each event in both directions. -/
theorem reverse [DecidableEq A] [DecidableEq B]
    (xs : List A) (ys : List B) (events : List I) (src : I → A) (dst : I → B)
    (w : I → Int) (x : A → Int) (y : B → Int) (nx : xs.Nodup) (ny : ys.Nodup)
    (valid : ∀ i ∈ events, src i ∈ xs ∧ dst i ∈ ys) :
    dot ys (scatter events dst (fun i => w i * x (src i))) y =
      dot xs (scatter events src (fun i => w i * y (dst i))) x := by
  rw [dot_scatter _ _ _ _ _ ny (fun i hi => (valid i hi).2),
      dot_scatter _ _ _ _ _ nx (fun i hi => (valid i hi).1)]
  clear valid
  induction events with
  | nil => rfl
  | cons i rest ih =>
    simp only [dot, ih]
    ac_rfl

section Contraction

variable (events : List I) (p : I → A) (q : I → B) (r : I → C) (w : I → Int)
    (x : A → Int) (y : B → Int)

def contract [DecidableEq C] : C → Int :=
  scatter events r (fun i => w i * x (p i) * y (q i))

/-- Directional first-order term of the contraction. -/
def jvp [DecidableEq C] (dx : A → Int) (dy : B → Int) : C → Int :=
  scatter events r (fun i => w i * (dx (p i) * y (q i) + x (p i) * dy (q i)))

/-- The left pullback exchanges the output slot and left input slot. -/
def pullLeft [DecidableEq A] (z : C → Int) : A → Int :=
  contract events r q p w z y

/-- The right pullback exchanges the output slot and right input slot. -/
def pullRight [DecidableEq B] (z : C → Int) : B → Int :=
  contract events p r q w x z

/-- An alternative representation of event weights preserves both pullbacks
if it recovers each weight on the active domain. -/
theorem pull_congr [DecidableEq A] [DecidableEq B] (z : C → Int)
    {w' : I → Int} (same : ∀ i ∈ events, w i = w' i) :
    pullLeft events p q r w y z = pullLeft events p q r w' y z ∧
    pullRight events p q r w x z = pullRight events p q r w' x z := by
  constructor <;> apply scatter_congr <;> intro i hi <;> simp only [same i hi]

/-- Exact polynomial expansion, including the second-order remainder. -/
theorem linearization [DecidableEq C] (dx : A → Int) (dy : B → Int) (t : Int) (c : C) :
    contract events p q r w (fun a => x a + t * dx a) (fun b => y b + t * dy b) c =
      contract events p q r w x y c +
        t * jvp events p q r w x y dx dy c + t * t * contract events p q r w dx dy c := by
  unfold contract jvp
  induction events with
  | nil => simp [scatter]
  | cons i rest ih =>
    simp only [scatter, emit, ih]
    split
    · grind
    · rfl

/-- The dot product of the JVP with any output cotangent is the sum of
the two pairings with input tangents.  All tensor addresses are checked
against their own domains.  No injectivity assumption on p, q or r. -/
theorem adjoint [DecidableEq A] [DecidableEq B] [DecidableEq C]
    (dx : A → Int) (dy : B → Int) (z : C → Int)
    (xs : List A) (ys : List B) (zs : List C)
    (nx : xs.Nodup) (ny : ys.Nodup) (nz : zs.Nodup)
    (valid : ∀ i ∈ events, p i ∈ xs ∧ q i ∈ ys ∧ r i ∈ zs) :
    dot zs (jvp events p q r w x y dx dy) z =
      dot xs (pullLeft events p q r w y z) dx + dot ys (pullRight events p q r w x z) dy := by
  unfold jvp pullLeft pullRight contract
  rw [dot_scatter _ _ _ _ _ nz (fun i hi => (valid i hi).2.2),
      dot_scatter _ _ _ _ _ nx (fun i hi => (valid i hi).1),
      dot_scatter _ _ _ _ _ ny (fun i hi => (valid i hi).2.1)]
  clear valid
  induction events with
  | nil => rfl
  | cons i rest ih =>
    simp only [dot, ih]
    grind

end Contraction

namespace Examples

-- A width-two, stride-one window.  Each event pairs an output position
-- and a kernel position, so (0, 1) and (1, 0) both read input cell 1.
private abbrev Event := Nat × Nat
private def windows : List Event := [(0, 0), (0, 1), (1, 0), (1, 1)]
private def inputAt (i : Event) := i.1 + i.2
private def kernelAt (i : Event) := i.2
private def outputAt (i : Event) := i.1
private def xs : List Nat := [0, 1, 2]
private def ys : List Nat := [0, 1]
private def x (a : Nat) : Int := 3 - (a : Int)
private def y (b : Nat) : Int := if b = 0 then 5 else -2
private def z (c : Nat) : Int := if c = 0 then 7 else 11
private def one (_ : Event) : Int := 1

/-- The middle input cotangent sums -14 from one window and 55 from the
other.  The kernel cotangents must also accumulate across windows. -/
theorem overlap :
    ys.map (contract windows inputAt kernelAt outputAt one x y) = [11, 8] ∧
    xs.map (pullLeft windows inputAt kernelAt outputAt one y z) = [35, 41, -22] ∧
    ys.map (pullRight windows inputAt kernelAt outputAt one x z) = [43, 25] := by
  decide

/-- The two input perturbations interact.  At t = 2 the quadratic
contribution is [8, 44], so an affine approximation alone is insufficient. -/
theorem perturbation :
    let dx := fun a : Nat => if a = 0 then (2 : Int) else if a = 1 then 1 else 3
    let dy := fun b : Nat => if b = 0 then (-1 : Int) else 4
    ys.map (jvp windows inputAt kernelAt outputAt one x y dx dy) = [13, 1] ∧
    ys.map (contract windows inputAt kernelAt outputAt one
      (fun a => x a + 2 * dx a) (fun b => y b + 2 * dy b)) = [45, 54] := by
  decide

/-- Duplicating an event must change the forward and both reverse results.
A set of event points or an overwriting store would lose a contribution. -/
theorem repetition :
    let twice := (1, 0) :: windows
    ys.map (contract twice inputAt kernelAt outputAt one x y) = [11, 18] ∧
    xs.map (pullLeft twice inputAt kernelAt outputAt one y z) = [35, 96, -22] ∧
    ys.map (pullRight twice inputAt kernelAt outputAt one x z) = [65, 25] := by
  decide

private def wins (i : Event) : Int :=
  let start := outputAt i
  if x (inputAt i) = max (x start) (x (start + 1)) then 1 else 0

private def overwritten : Nat → Int :=
  windows.foldl (fun store i a => if a = inputAt i then wins i else store a) (fun _ => 0)

/-- With input [3, 2, 1] the first position wins in each window.  Freeze the
win mask during the pullback.  Overwriting masks per input in window order
leaves cell 1 marked as a winner in *both* windows. -/
theorem mask_overwrite :
    let back := fun w => xs.map (pullLeft windows inputAt kernelAt outputAt w (fun _ => 1) z)
    back wins = [7, 11, 0] ∧ back (overwritten ∘ inputAt) = [7, 18, 0] := by
  decide

end Examples

#print axioms scatter_congr
#print axioms dot_scatter
#print axioms reverse
#print axioms pull_congr
#print axioms linearization
#print axioms adjoint

end Adjoint.Routing
