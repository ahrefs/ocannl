import Shape.Worklist

/-!
# Incremental rank potentials for the production edge stream

The rank graph in `tensor/row.ml` uses integer potentials, with arrows from
result to operand. It admits an arbitrary interleaving of deficit, anchor,
alias and binding edges. We implement the maximum pending decrease algorithm
of `lower_rank_potentials`. The queue here scans all remaining targets
instead of keeping stale heap entries. Row ids and edge weights are natural
numbers. Potentials and decreases use unbounded integers.
-/

namespace Shape.Rank.Production
open Worklist

abbrev Potential := Nat → Int

def slack (p : Potential) (e : Edge) : Int := p e.src - p e.dst - e.weight

def Valid (p : Potential) (es : List Edge) : Prop :=
  ∀ e ∈ es, 0 ≤ slack p e

/-- Relax all edges from u to x, including parallel edges. -/
def relax (p d : Potential) (u x : Nat) : List Edge → Int
  | [] => d x
  | e :: es =>
    let prev := relax p d u x es
    if e.src = u ∧ e.dst = x then max prev (d u - slack p e) else prev

private theorem ge_old {p d : Potential} {u x : Nat} {es : List Edge} :
    d x ≤ relax p d u x es := by
  induction es with
  | nil => exact Int.le_refl _
  | cons e es ih => simp only [relax]; split <;> omega

private theorem ge_edge {p d : Potential} {e : Edge} {es : List Edge} (m : e ∈ es) :
    d e.src - slack p e ≤ relax p d e.src e.dst es := by
  induction es with
  | nil => contradiction
  | cons f es ih =>
    simp only [relax]
    rcases List.mem_cons.mp m with rfl | tail
    · simp; omega
    · specialize ih tail
      split <;> omega

private theorem relax_le {p d : Potential} {u x : Nat} {es : List Edge} {b : Int}
    (old : d x ≤ b)
    (cross : ∀ e ∈ es, e.src = u → e.dst = x → d u - slack p e ≤ b) :
    relax p d u x es ≤ b := by
  induction es with
  | nil => exact old
  | cons e es ih =>
    specialize ih (fun f m => cross f (by simp [m]))
    simp only [relax]
    split
    · next h => have := cross e (by simp) h.1 h.2; omega
    · exact ih

/-- Relative to the inserted edge's source, any solution must lower
each positively marked vertex at least as much as our tentative amount. -/
private structure Inv (es : List Edge) (a : Edge) (p d : Potential) (todo : List Nat) : Prop where
  nonneg : ∀ x, 0 ≤ d x
  need : -slack p a ≤ d a.dst
  source : a.src ∈ todo ∨ d a.src = 0
  paid : ∀ e ∈ es, e.src ∉ todo → d e.src - slack p e ≤ d e.dst
  above : ∀ e ∈ es, e.dst ∉ todo → ∀ u ∈ todo, d u ≤ d e.dst
  forced : ∀ q, Valid q (a :: es) → ∀ x, d x ≤ 0 ∨ d x ≤ q a.src - p a.src - (q x - p x)

variable {es : List Edge} {a : Edge} {p d : Potential} {todo : List Nat}

def seed (a : Edge) (p : Potential) (x : Nat) : Int :=
  if x = a.dst then max 0 (-slack p a) else 0

private theorem initial (ok : Valid p es) (a : Edge) :
    Inv es a p (seed a p) (a.dst :: es.map Edge.dst) := by
  constructor
  · intro x; simp only [seed]; split <;> omega
  · simp [seed]; omega
  · by_cases h : a.src = a.dst
    · simp [h]
    · exact Or.inr (by simp [seed, h])
  · intro e m notin
    have ne : e.src ≠ a.dst := by simp_all only [List.mem_cons, not_or]; exact notin.1
    have := ok e m
    simp only [seed, ite_eq_right ne]
    split <;> omega
  · intro e m notin
    exact (notin (by simp [List.mem_map_of_mem (f := Edge.dst) m])).elim
  · intro q good x
    have h := good a (by simp)
    simp only [seed]
    split
    · next eq => subst x; unfold slack at *; omega
    · omega

def remaining (todo : List Nat) (u : Nat) := todo.filter (· != u)

private theorem settler (ok : Valid p es) (I : Inv es a p d todo) {u : Nat}
    (mem : u ∈ todo) (peak : ∀ x ∈ todo, d x ≤ d u) (ne : u ≠ a.src) :
    Inv es a p (fun x => relax p d u x es) (remaining todo u) := by
  have dec : ∀ x ∈ todo, relax p d u x es ≤ d u := by
    intro x hx
    apply relax_le (peak x hx)
    intro e m _ _
    have := ok e m
    omega
  have fix : ∀ x, x ∉ todo → relax p d u x es ≤ d x := by
    intro x hx
    apply relax_le (Int.le_refl _)
    intro e m _ eq
    subst x
    have := ok e m
    have := I.above e m hx u mem
    omega
  constructor
  · intro x; exact Int.le_trans (I.nonneg x) ge_old
  · exact Int.le_trans I.need ge_old
  · by_cases h : a.src ∈ todo
    · left; simp [remaining, h, Ne.symm ne]
    · have hx := fix a.src h
      have src := I.source.resolve_left h
      have le : d a.src ≤ relax p d u a.src es := ge_old
      exact Or.inr (by omega)
  · intro e m out
    by_cases h : e.src = u
    · subst u
      have hi := dec e.src mem
      have low := ge_edge (p := p) (d := d) m
      omega
    · have hx : e.src ∉ todo := fun yes => out (by simp [remaining, yes, h])
      have hi := fix e.src hx
      have := I.paid e m hx
      exact Int.le_trans (by change relax p d u e.src es - slack p e ≤ d e.dst; omega) ge_old
  · intro e m out x hx
    have sub := (List.mem_filter.mp hx).1
    have le : d u ≤ d e.dst := by
      by_cases h : e.dst = u
      · simp [h]
      · exact I.above e m (fun yes => out (by simp [remaining, yes, h])) u mem
    exact Int.le_trans (dec x sub) (Int.le_trans le ge_old)
  · intro q good x
    have h : relax p d u x es ≤ max 0 (q a.src - p a.src - (q x - p x)) := by
      apply relax_le (by have := I.forced q good x; omega)
      intro e m src dst
      subst u x
      have := good e (by simp [m])
      have := I.forced q good e.src
      have := ok e m
      unfold slack at *
      omega
    omega

/-- The pending queue is represented extensionally. A zero maximum has
no live pending entry. Only a positive maximum reaches the source test. -/
def settle (es : List Edge) (a : Edge) (p d : Potential) (todo : List Nat) : Option Potential :=
  if h : todo = [] then some (fun x => p x - d x)
  else
    let u := todo.maxOn d h
    if d u ≤ 0 then some (fun x => p x - d x)
    else if u = a.src then none
    else settle es a p (fun x => relax p d u x es) (remaining todo u)
termination_by todo.length
decreasing_by
  exact List.length_filter_lt_length_iff_exists.mpr ⟨u, List.maxOn_mem, by simp [u]⟩

def Verdict (es : List Edge) : Option Potential → Prop
  | some q => Valid q es
  | none => ¬ ∃ q, Valid q es

/-- Among feasible decreases that keep the source fixed, the
algorithm changes each potential by the least possible amount. -/
structure Repair (es : List Edge) (a : Edge) (p r : Potential) : Prop where
  valid : Valid r (a :: es)
  lower : ∀ x, r x ≤ p x
  fixed : r a.src = p a.src
  greatest : ∀ q, Valid q (a :: es) → (∀ x, q x ≤ p x) → ∀ x, q x ≤ r x

def Answer (es : List Edge) (a : Edge) (p : Potential) : Option Potential → Prop
  | some r => Repair es a p r
  | none => ¬ ∃ q, Valid q (a :: es)

private theorem done (ok : Valid p es) (I : Inv es a p d todo)
    (zero : ∀ u ∈ todo, d u ≤ 0) :
    Repair es a p (fun x => p x - d x) := by
  have src : d a.src ≤ 0 := I.source.elim (zero a.src) (fun h => by omega)
  constructor
  · intro e m
    rcases List.mem_cons.mp m with rfl | tail
    · have src : d e.src ≤ 0 := I.source.elim (zero e.src) (fun h => by omega)
      have := I.need
      simp only [slack] at *
      omega
    · have h : d e.src - slack p e ≤ d e.dst := by
        by_cases hx : e.src ∈ todo
        · have := ok e tail
          have := zero e.src hx
          have := I.nonneg e.dst
          omega
        · exact I.paid e tail hx
      simp only [slack] at *
      omega
  · intro x
    have := I.nonneg x
    omega
  · have := I.nonneg a.src
    omega
  · intro q valid low x
    have := low a.src
    have := low x
    have := I.forced q valid x
    omega

private theorem exact_settle (ok : Valid p es) (I : Inv es a p d todo) :
    Answer es a p (settle es a p d todo) := by
  fun_induction settle es a p d todo with
  | case1 => exact done ok I (by simp_all)
  | case2 d todo h u stop =>
    exact done ok I (fun x hx => Int.le_trans (List.le_apply_maxOn_of_mem hx) stop)
  | case3 d todo h u pos eq =>
    rintro ⟨q, valid⟩
    have := I.forced q valid a.src
    rw [eq] at pos
    omega
  | case4 d todo h u pos ne ih =>
    exact ih (settler (u := u) ok I List.maxOn_mem (fun x hx => List.le_apply_maxOn_of_mem hx) ne)

def insert (es : List Edge) (a : Edge) (p : Potential) :=
  settle es a p (seed a p) (a.dst :: es.map Edge.dst)

/-- On any valid old potential, a successful insertion maintains
the graph invariant. Failure rules out *all* integer potentials. -/
theorem exact_insert (ok : Valid p es) (a : Edge) :
    Answer es a p (insert es a p) :=
  exact_settle ok (initial ok a)

/-- Newest edge first, so the tail is the graph just before insertion. -/
def replay : List Edge → Option Potential
  | [] => some (fun _ => 0)
  | a :: es => (replay es).bind (insert es a)

theorem exact_replay (es : List Edge) : Verdict es (replay es) := by
  induction es with
  | nil => exact fun _ m => nomatch m
  | cons a es ih =>
    rw [replay]
    cases h : replay es with
    | none =>
      rw [h] at ih
      rintro ⟨q, good⟩
      exact ih ⟨q, fun e m => good e (by simp [m])⟩
    | some p =>
      rw [h] at ih
      change Verdict (a :: es) (insert es a p)
      have answer := exact_insert (es := es) (p := p) ih a
      cases result : insert es a p with
      | none => rw [result] at answer; exact answer
      | some q => rw [result] at answer; exact (show Repair es a p q from answer).valid

private def floorAt (p : Potential) : List Edge → Int
  | [] => 0
  | e :: es => min (p e.dst) (floorAt p es)

private theorem lower (e : Edge) (m : e ∈ es) : floorAt p es ≤ p e.dst := by
  induction es with
  | nil => contradiction
  | cons f es ih =>
    simp only [floorAt]
    rcases List.mem_cons.mp m with rfl | tail
    · omega
    · specialize ih tail; omega

/-- Translate only the finite graph. Unrelated vertices may have
arbitrarily negative potentials and are clipped after translation. -/
theorem rank_iff (es : List Edge) :
    (replay es).isSome = true ↔ ∃ r, ∀ e ∈ es, Holds r e := by
  have cert := exact_replay es
  cases h : replay es with
  | none =>
    rw [h] at cert
    simp only [Option.isSome_none, Bool.false_eq_true, false_iff]
    rintro ⟨r, ok⟩
    apply cert
    refine ⟨fun v => (r v : Int), fun e m => ?_⟩
    have := ok e m
    simp only [slack, Holds] at *
    omega
  | some p =>
    rw [h] at cert
    change Valid p es at cert
    refine ⟨fun _ => ⟨fun x => (p x - floorAt p es).toNat, fun e m => ?_⟩, fun _ => rfl⟩
    have := lower (p := p) e m
    have := cert e m
    simp only [slack, Holds] at *
    omega

/-- Distinct inserted edges may carry a single obligation, e.g. an
anchor followed by an alias. A duplicate or zero self-edge requires
no additional graph allocation. -/
inductive Path (es : List Edge) : Nat → Nat → Nat → Prop where
  | stay (x) : Path es x x 0
  | take {e : Edge} {z k} (mem : e ∈ es) (rest : Path es e.dst z k) :
    Path es e.src z (e.weight + k)

theorem Path.valid {r : Nat → Nat} (ok : ∀ e ∈ es, Holds r e)
    {x y k : Nat} (h : Path es x y k) : r x ≥ r y + k := by
  induction h with
  | stay => simp
  | take m _ ih =>
    have := ok _ m
    unfold Holds at this
    omega

/-- Two obligations in the graph suffice. This does not require
immediate binding or simultaneous insertion of the three edges.
The deficit edge is implied by the other two. -/
theorem accepted_bound {C : Type} [DecidableEq C] {n B H : Nat} (s : Trace C n B)
    (ok : (replay es).isSome = true) (name : Nat → C → Nat)
    (same : ∀ t, t < n → ∀ c, c ≠ s.src t → name (t+1) c = name t c)
    (bind : ∀ t, t < n → Path es (name t (s.src t)) (name (t+1) (s.src t))
      (s.h (t+1) (s.src t) - s.h t (s.src t)))
    (anchor : ∀ t, t < n → Path es (name (t+1) (s.src t)) (name t (s.op t)) 0)
    (init : ∀ c, s.h 0 c ≤ H) (xs : List C) (cover : ∀ c, c ∈ xs) :
    n ≤ (H + B * xs.length) * xs.length := by
  obtain ⟨r, good⟩ := (rank_iff es).mp ok
  have anc : s.Anchors (fun t c => r (name t c)) :=
    fun t lt => Path.valid good (anchor t lt)
  refine s.anchored_length ⟨?_, ?_, ?_⟩ anc init xs cover
  · intro t lt c ne; rw [same t lt c ne]
  · exact fun t lt => Path.valid good (bind t lt)
  · intro t lt
    have := Path.valid good (bind t lt)
    have := Path.valid good (anchor t lt)
    omega

#print axioms exact_insert
#print axioms exact_replay
#print axioms rank_iff
#print axioms accepted_bound

end Shape.Rank.Production

namespace Shape.Rank.Production.Crossing
open Worklist

/-!
A Stage1 obstruction with *equalities only*. Write 2 for an ordinary
literal axis and 2^k for k copies. The active equation is
`2 x = y 2^(1+s)`, followed by `2 y = x 2^(1+t)`. When s > 0,
unification binds x to `fresh 2^s`, leaving `2 fresh = y 2` parked.
Substitution in the second equation increases t to t+s. Inspect that
equation next (a pending sibling, or the first equation of the next
pass). The ordinary dimensions all agree, so no dimension work is
needed for this rank projection.
-/

structure Pair where
  x : Nat
  y : Nat
  s : Nat
  t : Nat

def equations (z : Pair) (r : Nat → Nat) : Prop :=
  1 + r z.x = r z.y + (1 + z.s) ∧ 1 + r z.y = r z.x + (1 + z.t)

def dispatch (z : Pair) (fresh : Nat) : Option (Pair × Edge) :=
  if 0 < z.s then some (⟨z.y, fresh, z.t + z.s, 0⟩, ⟨z.x, fresh, z.s⟩)
  else none

/-- Under the actual suffix binding, each equation reduces to
the corresponding equation in the swapped pair. -/
theorem dispatched {z next : Pair} {fresh : Nat} {e : Edge}
    (step : dispatch z fresh = some (next, e)) (r : Nat → Nat)
    (bind : r z.x = r fresh + z.s) :
    (1 + r z.x = r z.y + (1 + z.s) ↔ 1 + r next.y = r next.x + (1 + next.t)) ∧
    (1 + r z.y = r z.x + (1 + z.t) ↔ 1 + r next.x = r next.y + (1 + next.s)) := by
  unfold dispatch at step
  split at step
  · cases step; simp only; omega
  · contradiction

def atStep (i : Nat) : Pair :=
  ⟨i, i+1, if i = 0 then 1 else 2, if i = 0 then 1 else 0⟩

def binding (i : Nat) : Edge := ⟨i, i+2, (atStep i).s⟩

theorem impossible (r : Nat → Nat) : ¬equations (atStep 0) r := by
  simp only [equations, atStep, ↓reduceIte]
  omega

theorem keeps_growing (i : Nat) :
    dispatch (atStep i) (i+2) = some (atStep (i+1), binding i) := by
  cases i <;> simp [dispatch, atStep, binding]

/-- The old guard accepts every finite prefix of the above growing run.
No *single* natural-valued potential needs to work for all prefixes. -/
theorem accepts_all (n : Nat) :
    (replay ((List.range n).reverse.map binding)).isSome = true := by
  apply (rank_iff _).mpr
  refine ⟨fun i => n+1-i, ?_⟩
  intro e m
  obtain ⟨i, mem, rfl⟩ := List.mem_map.mp m
  have := List.mem_range.mp (List.mem_reverse.mp mem)
  simp only [Holds, binding, atStep]
  split <;> omega

/-- A zero edge from the first fresh head to its opposite head
already precludes the very next deficit, even if its own binding
has yet to be dispatched. -/
theorem with_anchor :
    (replay [⟨1, 2, 2⟩, ⟨2, 1, 0⟩]).isSome ≠ true := by
  intro h
  obtain ⟨r, ok⟩ := (rank_iff _).mp h
  simp only [List.forall_mem_cons, Holds] at ok
  omega

#print axioms dispatched
#print axioms impossible
#print axioms keeps_growing
#print axioms accepts_all
#print axioms with_anchor

/-- Both orientations of the first balanced crossing, with the
bindings before and after it. Edges are newest first. -/
def four : List Edge := [⟨1, 3, 2⟩, ⟨1, 2, 0⟩, ⟨2, 1, 0⟩, ⟨0, 2, 1⟩]

theorem balanced_prefix : (replay four).isSome = true := by
  apply (rank_iff _).mpr
  let r : Nat → Nat := fun x => if x = 0 then 3 else if x = 3 then 0 else 2
  exact ⟨r, by simp [four, Holds, r]⟩

/-- The first edge of the second balanced crossing closes the cycle. -/
theorem balanced_refuses :
    (replay (⟨3, 2, 0⟩ :: four)).isSome ≠ true := by
  intro h
  obtain ⟨r, ok⟩ := (rank_iff _).mp h
  simp only [four, List.forall_mem_cons, Holds] at ok
  omega

/-- At s = t the two middle ranks coincide. The check is
independent of the eventual marker choices and does not itself
identify any axes. -/
theorem balanced_iff (left right n : Nat) :
    n + left = right + n ↔
      (left ≥ right + 0 ∧ right ≥ left + 0) := by
  omega

#print axioms balanced_prefix
#print axioms balanced_refuses
#print axioms balanced_iff

end Shape.Rank.Production.Crossing

namespace Shape.Rank.Production
open Worklist

/-- Deficits of a against b and c, both immediately anchored. Their
two distinct residuals are f and g. The old graph commits a to f and
leaves a shifted equality between f and g in the queue. Repeated
alignment edges have been omitted. Vertex order is a,b,c,f,g. -/
def siblings : List Edge :=
  [⟨0, 3, 1⟩, ⟨4, 2, 0⟩, ⟨0, 2, 1⟩, ⟨3, 1, 0⟩, ⟨0, 1, 1⟩]

/-- Even the completed persistent graph need not pay the weight of
every *request*. A potential with a = g = 1 and b = c = f = 0
violates the missing second binding. It need not satisfy the residual. -/
theorem sibling_missing :
    (replay siblings).isSome = true ∧ ¬Path siblings 0 4 1 := by
  let r := fun i : Nat => if i = 0 ∨ i = 4 then 1 else 0
  have ok : ∀ e ∈ siblings, Holds r e := by simp [siblings, Holds, r]
  refine ⟨(rank_iff siblings).mpr ⟨r, ok⟩, fun h => ?_⟩
  have := Path.valid ok h
  simp [r] at this

#print axioms sibling_missing

end Shape.Rank.Production
