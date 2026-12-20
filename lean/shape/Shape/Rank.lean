import Std

/-!
# When does growth force a rank-graph conflict?

Rank-only model of RI-deficit and the graph in §§4.3 and 5 of the formal core
report. Each chain has a current row variable (its head) and a height (axes
already exposed). A growth binds the old head to extra axes and a fresh head.
Its operand is the head of another chain, or its own old head.

The graph records edges from the old head to both the fresh head and the
operand, weighted by the growth. The *anchor* is a third edge, of weight zero,
from the fresh head to the operand as it was at growth time. It expresses the
equal-flank comparison immediately after growth. Postponing this comparison
until the operand has changed can lose the anchor.

The positive result concerns a fixed set of chains, as in a tail after all
aliases stabilize. The only steps counted are strict growths. Relating this
abstraction to the OCaml solver, in particular proving that its scheduling
preserves the needed anchors, is a separate obligation.
-/

namespace Shape.Rank

/-- Each step t < n grows just the source. The upper bound B is on the
signed flank difference before substitution. A growth can be larger than B.
For a fixed family of constraints h(i) ≥ h(j) + c, growing i to h(j) + c
meets this condition whenever c ≤ B, including negative offsets. -/
structure Trace (C : Type) (n B : Nat) where
  h : Nat → C → Nat
  src : Nat → C
  op : Nat → C
  grows : ∀ t, t < n → h t (src t) < h (t+1) (src t)
  bounded : ∀ t, t < n → h (t+1) (src t) ≤ h t (op t) + B
  stay : ∀ t, t < n → ∀ c, c ≠ src t → h (t+1) c = h t c

namespace Trace

variable {C : Type} {n B : Nat} (s : Trace C n B)

/-- p t c is the rank assigned to the head of chain c at time t.
A single potential describes the whole prefix. Repeated occurrences of
the same head must have equal rank. -/
structure Basic (p : Nat → C → Nat) : Prop where
  same : ∀ t, t < n → ∀ c, c ≠ s.src t → p (t+1) c = p t c
  bind : ∀ t, t < n →
    p t (s.src t) ≥ p (t+1) (s.src t) + (s.h (t+1) (s.src t) - s.h t (s.src t))
  deficit : ∀ t, t < n →
    p t (s.src t) ≥ p t (s.op t) + (s.h (t+1) (s.src t) - s.h t (s.src t))

/-- Exactly the additional constraint on the potential from each anchor. -/
def Anchors (p : Nat → C → Nat) : Prop :=
  ∀ t, t < n → p (t+1) (s.src t) ≥ p t (s.op t)

/-- Soundness of immediate anchoring. A rank solution R on the initial
chains must cover the initially exposed axes. At step t growing i from j,
the original inequality is R(i) ≥ R(j) + c, where the signed offset
c = h(t+1,i) − h(t,j). Moving h(t,j) to the left avoids truncating c.
Residual ranks then satisfy every weighted edge and every anchor. -/
theorem residual_model (R : C → Nat) (init : ∀ c, s.h 0 c ≤ R c)
    (model : ∀ t, t < n →
      R (s.src t) + s.h t (s.op t) ≥ R (s.op t) + s.h (t+1) (s.src t)) :
    let p := fun t c => R c - s.h t c
    s.Basic p ∧ s.Anchors p := by
  have covers (t : Nat) (lt : t ≤ n) (c : C) : s.h t c ≤ R c := by
    induction t generalizing c with
    | zero => exact init c
    | succ t ih =>
      by_cases eq : c = s.src t
      · subst c
        have := ih (by omega) (s.op t)
        have := model t lt
        omega
      · rw [s.stay t lt c eq]
        exact ih (by omega) _
  dsimp only
  constructor
  · constructor
    · intro t lt c ne
      rw [s.stay t lt c ne]
    · intro t lt
      have := covers (t+1) lt (s.src t)
      have := s.grows t lt
      omega
    · intro t lt
      have := covers t (by omega) (s.op t)
      have := model t lt
      have := s.grows t lt
      omega
  · intro t lt
    have := covers t (by omega) (s.op t)
    have := model t lt
    dsimp only
    omega

variable [DecidableEq C]

private def birth : Nat → C → Nat
  | 0, _ => 0
  | t+1, c => if c = s.src t then t+1 else birth t c

private theorem born (t : Nat) (c : C) : s.birth t c ≤ t := by
  induction t with
  | zero => exact Nat.le_refl _
  | succ t ih => simp only [birth]; split <;> omega

/-- Order live heads by rank, breaking ties by birth time. -/
private def earlier (p : Nat → C → Nat) (t : Nat) (a b : C) :=
  p t a < p t b ∨ (p t a = p t b ∧ s.birth t a < s.birth t b)

/-- Every raised head is supported by a smaller live head whose height
is at most B below it. This remains true even as that support grows,
because its rank then decreases strictly. -/
private theorem support {p : Nat → C → Nat} (basic : s.Basic p) (anchors : s.Anchors p)
    (t : Nat) (l : t ≤ n) (c : C) :
    s.h t c = s.h 0 c ∨ ∃ d, s.earlier p t d c ∧ s.h t c ≤ s.h t d + B := by
  induction t with
  | zero => exact Or.inl rfl
  | succ t ih =>
    have grow := s.grows t l
    have decrease : p (t+1) (s.src t) < p t (s.src t) := by
      have := basic.bind t l
      omega
    by_cases hc : c = s.src t
    · subst c
      have anc := anchors t l
      have bound := s.bounded t l
      have old := s.born t (s.op t)
      refine Or.inr ⟨s.op t, ?_⟩
      have ne : s.op t ≠ s.src t := by
        intro eq
        rw [eq] at anc
        omega
      simp only [earlier, birth, ne, ↓reduceIte, basic.same t l _ ne, s.stay t l _ ne]
      omega
    · rw [s.stay t l c hc]
      rcases ih (by omega) with h | ⟨d, before, bound⟩
      · exact Or.inl h
      refine Or.inr ⟨d, ?_⟩
      unfold earlier at before ⊢
      rw [basic.same t l _ hc]
      simp only [birth, hc, ↓reduceIte]
      by_cases hd : d = s.src t
      · subst d
        omega
      · rw [basic.same t l _ hd, s.stay t l _ hd]
        simp only [hd, ↓reduceIte]
        exact ⟨before, bound⟩

/-- A descending sequence of supporting heads cannot repeat any chain. -/
private theorem heightBound {p : Nat → C → Nat} (basic : s.Basic p) (anchors : s.Anchors p)
    {H : Nat} (init : ∀ c, s.h 0 c ≤ H) (k : Nat) (xs : List C) (len : xs.length = k)
    (c : C) (mem : c ∈ xs) (smaller : ∀ d, s.earlier p n d c → d ∈ xs) :
    s.h n c ≤ H + B * k := by
  induction k generalizing xs c with
  | zero => simp_all
  | succ k ih =>
    rcases s.support basic anchors n (Nat.le_refl _) c with unchanged | ⟨d, before, bound⟩
    · rw [unchanged]
      exact Nat.le_trans (init c) (Nat.le_add_right _ _)
    have sub : ∀ a, s.earlier p n a c → a ∈ xs.erase c := by
      intro a ha
      have ne : a ≠ c := by
        intro eq
        subst a
        simp [earlier] at ha
      exact (List.mem_erase_of_ne ne).mpr (smaller a ha)
    have shorter : (xs.erase c).length = k := by simp [List.length_erase_of_mem mem, len]
    have smallerD : ∀ a, s.earlier p n a d → a ∈ xs.erase c := by
      intro a ha
      apply sub
      unfold earlier at ha before ⊢
      omega
    have := ih (xs.erase c) shorter d (sub d before) smallerD
    rw [Nat.mul_succ]
    omega

private theorem sumStep (t : Nat) (lt : t < n) (xs : List C) :
    (xs.map (s.h t)).sum ≤ (xs.map (s.h (t+1))).sum ∧
    (s.src t ∈ xs → (xs.map (s.h t)).sum < (xs.map (s.h (t+1))).sum) := by
  induction xs with
  | nil => simp
  | cons c xs ih =>
    simp only [List.map_cons, List.sum_cons, List.mem_cons]
    have := s.grows t lt
    by_cases h : c = s.src t
    · subst c
      omega
    · rw [s.stay t lt c h]
      simp only [Ne.symm h, false_or]
      exact ⟨Nat.add_le_add_left ih.1 _, fun m => Nat.add_lt_add_left (ih.2 m) _⟩

omit [DecidableEq C] in
private theorem sumBound (f : C → Nat) (M : Nat) (le : ∀ c, f c ≤ M) (xs : List C) :
    (xs.map f).sum ≤ M * xs.length := by
  induction xs with
  | nil => simp
  | cons c xs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
    have := le c
    omega

/-- An anchored prefix on m chains with initial heights at most H has
at most (H + B*m)*m strict growths. This is uniform in the potential,
so even a new potential at each prefix cannot admit infinite growth.
No fairness hypothesis is needed. -/
theorem anchored_length {p : Nat → C → Nat} (basic : s.Basic p) (anchors : s.Anchors p)
    {H : Nat} (init : ∀ c, s.h 0 c ≤ H) (xs : List C) (cover : ∀ c, c ∈ xs) :
    n ≤ (H + B * xs.length) * xs.length := by
  have lower (t : Nat) (l : t ≤ n) : t ≤ (xs.map (s.h t)).sum := by
    induction t with
    | zero => omega
    | succ t ih =>
      have := (s.sumStep t l xs).2 (cover _)
      exact Nat.lt_of_le_of_lt (ih (by omega)) this
  apply Nat.le_trans (lower n (Nat.le_refl _))
  exact sumBound (s.h n) _ (fun c =>
    s.heightBound basic anchors init xs.length xs rfl c (cover c) (fun d _ => cover d)) xs

end Trace

/-!
## Delayed retry

Start with two constraints a ≥ b + 1 and b ≥ a + 1. Round-robin processing
grows one chain to the other chain's height plus one, then retries it only
after the other chain grows. This is fair, with exactly one intervening step.
At time t the chain to grow has height t - 1 (truncated) and the other has
height t. The graph receives both weighted edges but no equal-flank edge.
-/
namespace Delayed

theorem inconsistent : ¬ ∃ a b : Nat, a ≥ b + 1 ∧ b ≥ a + 1 := by
  rintro ⟨a,b,h,k⟩
  omega

def turn (t : Nat) : Bool := t % 2 == 1

theorem alternate (t : Nat) : turn (t+1) = !turn t := by
  unfold turn
  rw [Bool.eq_iff_iff]
  simp
  omega

def run (n : Nat) : Trace Bool n 1 where
  src := turn
  op := fun t => !turn t
  h := fun t c => if c = turn t then t - 1 else t
  grows := by
    intro t _
    simp only [alternate, ↓reduceIte, Bool.eq_not_self]
    omega
  bounded := by
    intro t _
    simp [alternate]
  stay := by
    intro t _ c ne
    have eq : c = !turn t := by cases c <;> cases e : turn t <;> simp_all
    simp [alternate, eq]

/-- Both original offsets are exactly +1 at each firing. -/
theorem exact_growth (n t : Nat) :
    (run n).h (t+1) (turn t) = (run n).h t (!turn t) + 1 := by
  simp [run, alternate]

/-- The delayed schedule admits a potential at any finite length.
Assign successively smaller ranks to heads in order of their creation. -/
theorem basic_prefix (n : Nat) : ∃ p, (run n).Basic p := by
  refine ⟨fun t c => 2 * (n + 1 - (if c = turn t then t else t+1)), ?_⟩
  constructor
  · intro t _ c ne
    change c ≠ turn t at ne
    have eq : c = !turn t := by cases c <;> cases e : turn t <;> simp_all
    simp [alternate, eq]
  · intro t lt
    simp [run, alternate]
    omega
  · intro t lt
    simp [run, alternate]
    omega

/-- Adding the very first anchor already blocks the second growth. -/
theorem first_anchor_blocks :
    ¬ ∃ p, (run 2).Basic p ∧ p 1 false ≥ p 0 true := by
  rintro ⟨p,basic,anchor⟩
  have same : p 1 true = p 0 true := basic.same 0 (by decide) true (by decide)
  have pos : p 1 true ≥ p 1 false + 2 := basic.deficit 1 (by decide)
  omega

end Delayed

#print axioms Trace.residual_model
#print axioms Trace.anchored_length
#print axioms Delayed.basic_prefix
#print axioms Delayed.first_anchor_blocks

end Shape.Rank
