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

private theorem done (ok : Valid p es) (I : Inv es a p d todo)
    (zero : ∀ u ∈ todo, d u ≤ 0) :
    Valid (fun x => p x - d x) (a :: es) := by
  intro e m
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

private theorem exact_settle (ok : Valid p es) (I : Inv es a p d todo) :
    Verdict (a :: es) (settle es a p d todo) := by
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
    Verdict (a :: es) (insert es a p) :=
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
      exact exact_insert ih a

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
