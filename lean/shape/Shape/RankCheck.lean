import Std

/-!
# A least rank witness before processing deferred templates

An edge requires rank(dst) + left ≥ rank(src) + right. Keeping both flank
counts lets an inequality carry a negative offset. The extra vertex none
denotes a closed row and must finish at zero. This is a separate precheck,
independent of the incremental nonnegative graph in the OCaml solver.
-/

namespace Shape.Rank.Check

abbrev Vertex := Option Nat
abbrev Values := Vertex → Nat

structure Edge where
  dst : Vertex
  left : Nat
  src : Vertex
  right : Nat
  deriving Repr

def Edge.Holds (e : Edge) (r : Values) : Prop :=
  r e.src + e.right ≤ r e.dst + e.left

def Model (es : List Edge) (r : Values) : Prop :=
  r none = 0 ∧ ∀ e ∈ es, e.Holds r

private def demand (r : Values) (e : Edge) : Nat :=
  r e.src + e.right - e.left

private def largest (i : Vertex) : List (Vertex × Nat) → Nat
  | [] => 0
  | (j, x) :: tail => max (if i = j then x else 0) (largest i tail)

/-- Materialize each round's demands before looking up the next values. -/
def step (es : List Edge) (r : Values) : Values :=
  let ds := es.map fun e => (e.dst, demand r e)
  fun i => largest i ds

def round (es : List Edge) : Nat → Values
  | 0 => fun _ => 0
  | k + 1 => step es (round es k)

private theorem step_le {es : List Edge} {r : Values} {i : Vertex} {x : Nat} :
    step es r i ≤ x ↔ ∀ e ∈ es, e.dst = i → demand r e ≤ x := by
  induction es with
  | nil => simp [step, largest]
  | cons e es ih =>
    change max (if i = e.dst then demand r e else 0) (step es r i) ≤ x ↔ _
    rw [Nat.max_le, ih]
    by_cases h : i = e.dst
    · subst i; simp
    · simp [h, Ne.symm h]

private theorem lower {es : List Edge} (r : Values) {e : Edge} (h : e ∈ es) :
    demand r e ≤ step es r e.dst :=
  step_le.mp (Nat.le_refl _) e h rfl

private theorem mono {es : List Edge} {r s : Values} (h : ∀ i, r i ≤ s i) (i : Vertex) :
    step es r i ≤ step es s i := by
  apply step_le.mpr
  intro e mem eq
  subst i
  exact Nat.le_trans (Nat.sub_le_sub_right (Nat.add_le_add_right (h e.src) _) _) (lower s mem)

theorem growing (es : List Edge) (k : Nat) (i : Vertex) :
    round es k i ≤ round es (k+1) i := by
  induction k generalizing i with
  | zero => exact Nat.zero_le _
  | succ k ih => exact mono ih i

theorem least {es : List Edge} {r : Values} (ok : Model es r) (k : Nat) (i : Vertex) :
    round es k i ≤ r i := by
  induction k generalizing i with
  | zero => exact Nat.zero_le _
  | succ k ih =>
    apply step_le.mpr
    intro e mem eq
    subst i
    have edge := ok.2 e mem
    have b := ih e.src
    unfold Edge.Holds at edge
    unfold demand
    omega

private theorem responsible {es : List Edge} {k : Nat} {i : Vertex}
    (rise : round es k i < round es (k+1) i) :
    i ∈ (es.map Edge.dst).eraseDups ∧
    ∃ e ∈ es, e.dst = i ∧ round es (k+1) i ≤ demand (round es k) e := by
  have bad : ¬ step es (round es k) i ≤ round es (k+1) i - 1 := by
    change ¬ round es (k+1) i ≤ _
    omega
  rw [step_le] at bad
  simp only [Classical.not_forall, Nat.not_le] at bad
  obtain ⟨e, mem, eq, better⟩ := bad
  exact ⟨List.mem_eraseDups.mpr (List.mem_map.mpr ⟨e, mem, eq⟩), e, mem, eq, by omega⟩

/-- If a value rises in round k+1, follow responsible edges back through
k earlier rises. Every earlier vertex has no more remaining slack against
the witness r. This excludes i, which still had strictly more slack one
round ago. No enumeration of possible paths or ranking of names is needed. -/
private theorem chain {es : List Edge} {r : Values} (ok : Model es r)
    {k : Nat} {i : Vertex} (rise : round es k i < round es (k+1) i) :
    ∃ vs : List Vertex, vs.Nodup ∧ vs.length = k+1 ∧
      vs ⊆ (es.map Edge.dst).eraseDups ∧
      ∀ j ∈ vs, r j + round es (k+1) i ≤ r i + round es (k+1) j := by
  induction k generalizing i with
  | zero =>
    exact ⟨[i], by simp, rfl, List.cons_subset.mpr ⟨(responsible rise).1, List.nil_subset _⟩, by simp⟩
  | succ k ih =>
    obtain ⟨hit, e, mem, eq, best⟩ := responsible rise
    subst i
    have prev : demand (round es k) e ≤ round es (k+1) e.dst := lower _ mem
    have edge := ok.2 e mem
    unfold Edge.Holds at edge
    unfold demand at best prev
    have src : round es k e.src < round es (k+1) e.src := by omega
    obtain ⟨vs, nodup, len, sub, slack⟩ := ih src
    have fresh : e.dst ∉ vs := by
      intro m
      have := slack e.dst m
      omega
    refine ⟨e.dst :: vs, List.nodup_cons.mpr ⟨fresh, nodup⟩, by simp [len],
      List.cons_subset.mpr ⟨hit, sub⟩, ?_⟩
    intro j hj
    rcases List.mem_cons.mp hj with h | m
    · subst j; exact Nat.le_refl _
    · have := slack j m
      have := growing es (k+1) j
      omega

def rounds (es : List Edge) := (es.map Edge.dst).eraseDups.length

def candidate (es : List Edge) := round es (rounds es)

theorem complete {es : List Edge} {r : Values} (ok : Model es r) :
    Model es (candidate es) := by
  refine ⟨Nat.eq_zero_of_le_zero (Nat.le_trans (least ok (rounds es) none) (Nat.le_of_eq ok.1)), ?_⟩
  intro e mem
  have stable : step es (candidate es) e.dst ≤ candidate es e.dst := by
    apply Nat.le_of_not_gt
    intro rise
    obtain ⟨vs, nd, len, sub, _⟩ := chain ok (k := rounds es) rise
    have h : vs.length ≤ rounds es := nd.length_le_of_subset sub
    omega
  have bound := Nat.le_trans (lower (candidate es) mem) stable
  unfold demand at bound
  unfold Edge.Holds
  omega

def accepts (es : List Edge) : Bool :=
  let r := candidate es
  r none == 0 && es.all fun e => decide (r e.src + e.right ≤ r e.dst + e.left)

theorem accepts_iff (es : List Edge) : accepts es = true ↔ ∃ r, Model es r := by
  have h : accepts es = true ↔ Model es (candidate es) := by
    simp [accepts, Model, Edge.Holds, List.all_eq_true]
  exact h.trans ⟨fun ok => ⟨_, ok⟩, fun ⟨_, ok⟩ => complete ok⟩

/-- The size of the smallest witness is independent of the largest
variable identifier and of the relative positions of the two markers. -/
theorem bounded {es : List Edge} {B : Nat}
    (bound : ∀ e ∈ es, e.right ≤ e.left + B) (i : Vertex) :
    candidate es i ≤ rounds es * B := by
  suffices h : ∀ k i, round es k i ≤ k * B from h _ _
  intro k
  induction k with
  | zero => simp [round]
  | succ k ih =>
    intro j
    apply step_le.mpr
    intro e mem _
    have := ih e.src
    have := bound e mem
    rw [Nat.succ_mul]
    unfold demand
    omega

-- A closed row is a pinned zero, not an unconstrained graph vertex.
example : accepts [⟨some 0, 0, none, 3⟩, ⟨none, 2, some 0, 0⟩] = false := by decide
-- A negative offset can make a cycle feasible.
example : accepts [⟨some 0, 0, some 1, 1⟩, ⟨some 1, 1, some 0, 0⟩] = true := by decide

#print axioms bounded
#print axioms complete
#print axioms least
#print axioms accepts_iff

end Shape.Rank.Check
