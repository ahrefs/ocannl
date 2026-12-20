import Adjoint.TropicalAxes

/-!
# Winner bits when a common offset can introduce ties

At output (i,j) the score for tap k combines x(i,k) with y(addr j k).
The address map can repeat taps, identify columns, or alias just some
of their entries. Inputs x and y can be assigned independently.
-/

namespace Adjoint.Tropical.Rounded

/-- Compare the scores of two pairs, rival first. Ties must pass. -/
structure OrderTest (X Y : Type) where
  le : X → Y → X → Y → Bool
  refl : ∀ a b, le a b a b = true

/-- Three probe offsets. At the last one, both left values round
to the same score, strictly higher than any of the small sums. -/
inductive Offset where
  | zero | one | high
  deriving DecidableEq

def rank (a : Bool) : Offset → Nat
  | .zero => a.toNat
  | .one => a.toNat + 1
  | .high => 3

def probe : OrderTest Bool Offset :=
  ⟨fun a b c d => decide (rank a b ≤ rank c d), by simp⟩

/-- Only the order of these six scores matters to the lower bound.
The upper bound needs only reflexivity. -/
structure Witness {X Y : Type} (s : OrderTest X Y) where
  left : Bool → X
  right : Offset → Y
  agrees : ∀ a b c d, s.le (left a) (right b) (left c) (right d) = probe.le a b c d

structure Matrix (I J K B : Type) where
  rows : List I
  cols : List J
  taps : List K
  addr : J → K → B

namespace Matrix

variable {I J K B X Y : Type} (m : Matrix I J K B)

def assignment : Assignment (I × J × K) (I × K) B (I × J) :=
  ⟨m.rows.flatMap fun i => m.cols.flatMap fun j => m.taps.map fun k => (i,j,k),
    fun (i,_,k) => (i,k), fun (_,j,k) => m.addr j k, fun (i,j,_) => (i,j)⟩

theorem mem {i : I} {j : J} {k : K} :
    (i,j,k) ∈ m.assignment.events ↔ i ∈ m.rows ∧ j ∈ m.cols ∧ k ∈ m.taps :=
  (Axes.Grid.mk m.rows m.cols m.taps id).mem

def gate (s : OrderTest X Y) (x : I × K → X) (y : B → Y) : I × J × K → Bool
  | (i,j,k) => m.taps.all fun l =>
      s.le (x (i,l)) (y (m.addr j l)) (x (i,k)) (y (m.addr j k))

theorem gate_iff (s : OrderTest X Y) (x : I × K → X) (y : B → Y)
    {e : I × J × K} (h : e ∈ m.assignment.events) :
    m.gate s x y e = true ↔
      ∀ t ∈ m.assignment.events, m.assignment.output t = m.assignment.output e →
        s.le (x (m.assignment.left t)) (y (m.assignment.right t))
          (x (m.assignment.left e)) (y (m.assignment.right e)) = true := by
  obtain ⟨i,j,k⟩ := e
  obtain ⟨hi,hj,_⟩ := m.mem.mp h
  rw [gate, List.all_eq_true]
  constructor
  · rintro p ⟨a,b,l⟩ hl eq
    change (a,b) = (i,j) at eq
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
    exact p l (m.mem.mp hl).2.2
  · exact fun p l hl => p (i,j,l) (m.mem.mpr ⟨hi,hj,hl⟩) rfl

theorem gate_probe {s : OrderTest X Y} (w : Witness s)
    (x : I × K → Bool) (y : B → Offset) (e : I × J × K) :
    m.gate s (w.left ∘ x) (w.right ∘ y) e = m.gate probe x y e := by
  obtain ⟨i,j,k⟩ := e
  simp [gate, w.agrees]

private theorem wins (x : I × K → Bool) (y : B → Offset) (i : I) (j : J) (k : K) :
    m.gate probe x y (i,j,k) = true ↔ ∀ l ∈ m.taps,
      rank (x (i,l)) (y (m.addr j l)) ≤ rank (x (i,k)) (y (m.addr j k)) := by
  simp [gate, probe]

variable [DecidableEq K]

/-- The list is in tap order. Merely having the same set of
right addresses cannot identify the paired left scores. -/
def key : I × J × K → Option ((I × K) × List B)
  | (i,j,k) => if m.taps.all (fun l => decide (l = k)) then none
    else some ((i,k), m.taps.map (m.addr j))

theorem key_sound {e f : I × J × K} (h : e ∈ m.assignment.events)
    (hf : f ∈ m.assignment.events) (eq : m.key e = m.key f)
    (s : OrderTest X Y) (x : I × K → X) (y : B → Y) :
    m.gate s x y e = m.gate s x y f := by
  obtain ⟨i,j,k⟩ := e
  obtain ⟨a,b,c⟩ := f
  simp only [key, List.all_eq_true, decide_eq_true_eq] at eq
  split at eq
  · next one =>
    have same := one c (m.mem.mp hf).2.2
    subst c
    have all : ∀ u v, m.gate s x y (u,v,k) = true := by
      intro u v
      rw [gate, List.all_eq_true]
      intro l hl
      rw [one l hl, s.refl]
    rw [all, all]
  · split at eq
    · contradiction
    · obtain ⟨⟨rfl,rfl⟩, profile⟩ := Prod.mk.inj (Option.some.inj eq)
      have same := List.map_inj_left.mp profile
      rw [Bool.eq_iff_iff, gate, gate, List.all_eq_true, List.all_eq_true]
      constructor <;> intro ok l hl <;> specialize ok l hl <;>
        rw [same l hl, same k (m.mem.mp h).2.2] at * <;> assumption

/-- Depress the selected left address alone. Any different selection
wins with every right input zero. -/
private theorem recoverLeft [DecidableEq I] {i a : I} {j b : J} {k c : K}
    (same : ∀ x y, m.gate probe x y (i,j,k) = m.gate probe x y (a,b,c))
    (many : ¬∀ l ∈ m.taps, l = k) : (i,k) = (a,c) := by
  apply Decidable.byContradiction
  intro ne
  let x := fun p => decide (p ≠ (i,k))
  have ok : m.gate probe x (fun _ => .zero) (a,b,c) = true := by
    rw [m.wins]
    intro l _
    simp [rank, x, Ne.symm ne]
    cases decide (a = i) <;> cases decide (l = k) <;> decide
  rw [← same, m.wins] at ok
  apply many
  intro l hl
  apply Decidable.byContradiction
  intro diff
  simpa [x, rank, diff] using ok l hl

variable [DecidableEq B]

/-- Raise only the first selected offset. All taps at this address
tie, including the depressed selection. The second selection stays
below every distinct rival regardless of that rival's address. -/
private theorem recoverSelected {i : I} {j b : J} {k : K}
    (same : ∀ x y, m.gate probe x y (i,j,k) = m.gate probe x y (i,b,k))
    (many : ¬∀ l ∈ m.taps, l = k) : m.addr j k = m.addr b k := by
  apply Decidable.byContradiction
  intro ne
  let x := fun p : I × K => decide (p.2 ≠ k)
  let y := fun d => if d = m.addr j k then Offset.high else .zero
  have ok : m.gate probe x y (i,j,k) = true := by
    rw [m.wins]
    intro l _
    simp [x, y]
    split <;> cases decide (l = k) <;> decide
  rw [same, m.wins] at ok
  apply many
  intro l hl
  apply Decidable.byContradiction
  intro diff
  specialize ok l hl
  simp [x, y, diff, Ne.symm ne] at ok
  split at ok <;> contradiction

/-- A rival can be isolated from *other* rivals even if their right
addresses alias. Give only this tap and the selected tap a left one.
Boosting this rival's offset lets it alone reach two. -/
private theorem recoverRival {i : I} {j b : J} {k l : K}
    (same : ∀ x y, m.gate probe x y (i,j,k) = m.gate probe x y (i,b,k))
    (sel : m.addr j k = m.addr b k)
    (hl : l ∈ m.taps) (other : m.addr j l ≠ m.addr j k) :
    m.addr j l = m.addr b l := by
  apply Decidable.byContradiction
  intro ne
  let x := fun p : I × K => decide (p.2 = k ∨ p.2 = l)
  let y := fun d => if d = m.addr j l then Offset.one else .zero
  have ok : m.gate probe x y (i,b,k) = true := by
    rw [m.wins]
    intro u _
    by_cases h : u = k ∨ u = l
    · rcases h with rfl | rfl
      · exact Nat.le_refl _
      · simp [x, y, Ne.symm ne, ← sel, Ne.symm other]
    · have hk : u ≠ k := fun hu => h (.inl hu)
      have hl : u ≠ l := fun hu => h (.inr hu)
      simp [x, y, hk, hl, ← sel, Ne.symm other]
      split <;> decide
  rw [← same, m.wins] at ok
  specialize ok l hl
  simp [x, y, Ne.symm other] at ok
  contradiction

theorem recover [DecidableEq I] {e f : I × J × K} (hf : f ∈ m.assignment.events)
    (same : ∀ x y, m.gate probe x y e = m.gate probe x y f) : m.key e = m.key f := by
  obtain ⟨i,j,k⟩ := e
  obtain ⟨a,b,c⟩ := f
  simp only [key, List.all_eq_true, decide_eq_true_eq]
  by_cases one : ∀ l ∈ m.taps, l = k
  · rw [one c (m.mem.mp hf).2.2, ite_eq_left one, ite_eq_left one]
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (m.recoverLeft same one)
  simp only [one, ↓reduceIte, Option.some.injEq, Prod.mk.injEq, true_and, List.map_inj_left]
  intro l hl
  have sel := m.recoverSelected same one
  by_cases diff : m.addr j l = m.addr j k
  · by_cases diff' : m.addr b l = m.addr b k
    · exact diff.trans (sel.trans diff'.symm)
    · exact (m.recoverRival (fun x y => (same x y).symm) sel.symm hl diff').symm
  · exact m.recoverRival same sel hl diff

/-- A finite alphabet is complete even for partially overlapping
right profiles. No equality test on column indices is required. -/
theorem key_iff [DecidableEq I] {s : OrderTest X Y} (w : Witness s)
    {e f : I × J × K} (h : e ∈ m.assignment.events) (hf : f ∈ m.assignment.events) :
    m.key e = m.key f ↔ ∀ x y, m.gate s x y e = m.gate s x y f := by
  refine ⟨fun eq => m.key_sound h hf eq s, ?_⟩
  intro same
  apply m.recover hf
  intro x y
  rw [← m.gate_probe w, ← m.gate_probe w, same]

#print axioms gate_iff
#print axioms key_sound
#print axioms recover
#print axioms key_iff

end Matrix
end Adjoint.Tropical.Rounded
