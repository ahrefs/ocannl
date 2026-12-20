import Shape.EqualityRun

/-!
# The target of a pending sibling

If a second request reaches dispatch after the parent has been bound,
its template may be substituted as well. A direct path to the template
id then asks for too much. Keep the binding edges to the current heads
and look for a path to the template's *new* representative.
-/

namespace Shape.Rank.Production.EqualityPass
open Worklist (Edge)

variable {n : Nat} {s t : State n} {e : Eqn n} {rest : List (Eqn n)}

private theorem single {es : List Edge} {a b k} (m : ⟨a,b,k⟩ ∈ es) : Path es a b k := by
  simpa using Path.take m (.stay b)

private theorem extend {es fs : List Edge} {a b c d f}
    (p : Path es a b d) (sub : es ⊆ fs) (q : Path fs b c f) : Path fs a c (d+f) := by
  induction p with
  | stay => simpa using q
  | take m _ ih => rw [Nat.add_assoc]; exact .take (sub m) (ih q)

/-- From either old head to the other side's post-dispatch representative.
The reverse direction matters when a different request grew the parent
before this one's equality got a turn. -/
def Bridges (s t : State n) (e : Eqn n) :=
  s.edges ⊆ t.edges ∧
  Path t.edges (s.name e.a.slot) (t.name e.b.slot) e.gap ∧
  Path t.edges (s.name e.b.slot) (t.name e.a.slot) e.flip.gap

theorem Bridges.flip (h : Bridges s t e.flip) : Bridges s t e := ⟨h.1, h.2.2, h.2.1⟩

theorem crossing_paths (a : e.asym) (rest : List (Eqn n)) (fresh : Nat) :
    Bridges s (s.cross e rest fresh) e := by
  have lt := a.2.2
  have ne := a.2.1
  simp only [Bridges, State.cross, Eqn.flip, Eqn.gap, Ne.symm ne, ↓reduceIte,
    Nat.sub_eq_zero_of_le (Nat.le_of_lt lt)]
  refine ⟨fun x m => by simp [m], ?_, single (by simp)⟩
  simpa [State.cross, Eqn.gap] using (Path.take (e := ⟨s.name e.a.slot, fresh, e.gap⟩)
    (es := (s.cross e rest fresh).edges) (by simp [State.cross])
    (single (a := fresh) (b := s.name e.b.slot) (k := 0) (by simp [State.cross])))

theorem binding_paths (short : e.a.width ≤ e.b.width) (nc : ¬ e.crossed)
    (rest : List (Eqn n)) : Bridges s (s.bind e rest) e := by
  obtain ⟨l,r⟩ := nested short nc
  have other : e.flip.gap = 0 := Nat.sub_eq_zero_of_le short
  have name : (s.bind e rest).name e.b.slot = s.name e.b.slot := by simp [State.bind]
  unfold Bridges
  rw [other, name]
  simp only [State.bind, size_of_binding l r, ↓reduceIte]
  exact ⟨fun x m => by simp [m], single (by simp), .stay _⟩

theorem park_paths (wait : e.waits) (rest : List (Eqn n)) :
    Bridges s (s.park e rest) e := by
  have h := wait.1
  simp only [Bridges, State.park, State.zeros, Eqn.flip, Eqn.gap, h, Nat.sub_self]
  split
  · rename_i same
    rw [same]
    exact ⟨fun _ m => m, .stay _, .stay _⟩
  exact ⟨fun _ m => by simp [m], single (by simp), single (by simp)⟩

/-- A pending (uninspected) side is rewritten through a path with
exactly the weight of the newly exposed flanks. -/
def Transport (s t : State n) (a b : Side n) :=
  ∃ k, b.width = a.width + k ∧ Path t.edges (s.name a.slot) (t.name b.slot) k

def Pending (s t : State n) (xs : List (Eqn n)) :=
  ∃ f : Eqn n → Eqn n, t.todo = xs.map f ∧
    ∀ j, Transport s t j.a (f j).a ∧ Transport s t j.b (f j).b

private theorem unmoved {xs : List (Eqn n)} (same : t.name = s.name) (todo : t.todo = xs) :
    Pending s t xs := by
  refine ⟨id, by simp [todo], fun j => ?_⟩
  unfold Transport
  rw [same]
  exact ⟨⟨0, rfl, .stay _⟩, ⟨0, rfl, .stay _⟩⟩

private theorem moved {xs : List (Eqn n)} (a : Slot n) (v : Side n)
    (todo : t.todo = xs.map (Eqn.subst a v))
    (same : ∀ c, c ≠ a → t.name c = s.name c)
    (edge : ⟨s.name a, t.name v.slot, v.width⟩ ∈ t.edges) : Pending s t xs := by
  have tr (b : Side n) : Transport s t b (Side.subst a v b) := by
    unfold Side.subst Transport
    split
    · rename_i eq
      rw [eq]
      refine ⟨v.width, ?_, single edge⟩
      simp only [Side.width]
      omega
    · rename_i ne
      rw [same b.slot ne]
      exact ⟨0, rfl, .stay _⟩
  exact ⟨_, todo, fun j => ⟨tr j.a, tr j.b⟩⟩

def Paid (s t : State n) (e : Eqn n) (xs : List (Eqn n)) :=
  Bridges s t e ∧ Pending s t xs ∧
  Path t.edges (s.name e.a.slot) (t.name e.a.slot) e.gap ∧
  Path t.edges (s.name e.b.slot) (t.name e.b.slot) e.flip.gap

private theorem paid_park (wait : e.waits) : Paid s (s.park e rest) e rest := by
  refine ⟨park_paths wait _, unmoved rfl rfl, ?_⟩
  simp only [State.park, Eqn.gap, Eqn.flip, wait.1, Nat.sub_self]
  exact ⟨.stay _, .stay _⟩

private theorem paid_cross (a : e.asym) (fresh : Nat) :
    Paid s (s.cross e rest fresh) e rest := by
  refine ⟨crossing_paths a _ _, ?_, ?_⟩
  · apply moved e.a.slot e.piece rfl
    · intro c ne
      simp [State.cross, ne]
    · unfold Eqn.piece
      split <;> simp [State.cross, Side.width]
  · simp only [State.cross, Eqn.flip, Ne.symm a.2.1, ↓reduceIte]
    have zero : e.a.width - e.b.width = 0 := Nat.sub_eq_zero_of_le (Nat.le_of_lt a.2.2)
    simp only [Eqn.gap, zero]
    exact ⟨single (by simp), .stay _⟩

private theorem paid_bind (short : e.a.width ≤ e.b.width) (nc : ¬ e.crossed) :
    Paid s (s.bind e rest) e rest := by
  obtain ⟨l,r⟩ := nested short nc
  refine ⟨binding_paths short nc _, ?_, ?_⟩
  · apply moved e.a.slot ⟨e.b.slot, e.b.left - e.a.left, e.b.right - e.a.right⟩ rfl
    · intro c ne
      simp [State.bind, ne]
    · simp [State.bind]
  · have zero : e.flip.gap = 0 := Nat.sub_eq_zero_of_le short
    simp only [zero, State.bind, size_of_binding l r, ↓reduceIte]
    refine ⟨single (by simp), ?_⟩
    simp
    exact .stay _

private def tickPaths (e : Eqn n) (xs : List (Eqn n)) : Tick s → Prop
  | .halt _ => True
  | .next t _ _ => Paid s t e xs

private theorem directed_paths (s : State n) (fresh : Nat) (e : Eqn n) (rest : List (Eqn n))
    (pick : s.todo = e :: rest ∨ (s.todo = e.flip :: rest ∧ e.a.width < e.b.width))
    (diff : e.a.slot ≠ e.b.slot) (short : e.a.width ≤ e.b.width) :
    tickPaths e rest (directed s fresh e rest pick diff short) := by
  unfold directed
  split
  · rename_i cross
    split
    · rename_i lt
      split
      · exact paid_cross ⟨cross,diff,lt⟩ _
      · trivial
    · rename_i ge
      split
      · apply paid_park
        unfold Eqn.waits
        unfold Eqn.crossed at cross
        omega
      · trivial
  · rename_i nc
    split
    · exact paid_bind short nc
    · trivial

theorem dispatch_paths {fresh next : Nat} {proof : Step s t}
    (pick : s.todo = e :: rest) (ok : dispatch s fresh = .next t next proof) :
    Paid s t e rest := by
  suffices tickPaths e rest (dispatch s fresh) by
    rw [ok] at this
    exact this
  unfold dispatch
  split
  · rename_i nil
    simp [pick] at nil
  · rename_i a xs h
    rw [pick] at h
    cases h
    split
    · rename_i same
      split
      · rename_i widths
        split
        · refine ⟨?_, unmoved rfl rfl, ?_⟩
          · simp only [Bridges, State.retire, Eqn.gap, Eqn.flip, same, widths, Nat.sub_self]
            exact ⟨fun _ m => m, .stay _, .stay _⟩
          · simp only [State.retire, Eqn.gap, Eqn.flip, widths, Nat.sub_self]
            exact ⟨.stay _, .stay _⟩
        · rename_i lead
          split
          · exact paid_park ⟨widths,lead⟩
          · trivial
      · trivial
    · rename_i diff
      split
      · apply directed_paths
      · rename_i long
        have back := directed_paths s fresh e.flip rest (.inr ⟨pick, Nat.lt_of_not_le long⟩)
          (Ne.symm diff) (Nat.le_of_not_le long)
        cases eq : directed s fresh e.flip rest (.inr ⟨pick, Nat.lt_of_not_le long⟩)
          (Ne.symm diff) (Nat.le_of_not_le long)
        · trivial
        · rw [eq] at back
          change Paid _ _ e.flip _ at back
          exact ⟨Bridges.flip back.1, back.2.1, back.2.2.2, back.2.2.1⟩

/-- The original parent x owed a binding to a template g of width k.
Before dispatch the substitutions from x and g exposed u and v axes,
respectively. Equal flanks common to the original request cancel in the
width identity. The path lands at the current representative of g and
also pays for any additional growth on g's side at dispatch. -/
theorem sibling_payment {fresh next : Nat} {proof : Step s t} {x k u v : Nat}
    (pick : s.todo = e :: rest) (ok : dispatch s fresh = .next t next proof)
    (binding : Path s.edges x (s.name e.a.slot) u)
    (widths : e.b.width + u = e.a.width + k + v) :
    Path t.edges x (t.name e.b.slot) (k + v + e.flip.gap) := by
  have b := (dispatch_paths pick ok).1
  have eq : k + v + e.flip.gap = u + e.gap := by
    simp only [Eqn.flip, Eqn.gap]
    omega
  rw [eq]
  exact extend binding b.1 b.2.1

/-- Count successful calls of the executable dispatcher. In a prefix shorter
than the input list no call can be a change of pass. -/
inductive Prefix : Nat → State n → Nat → State n → Prop
  | nil (s fresh) : Prefix 0 s fresh s
  | cons {i s v t fresh next} {pr : Step s v} :
      dispatch s fresh = .next v next pr → Prefix i v next t → Prefix (i+1) s fresh t

/-- Any initial equation whose turn is reached has a common target.
Each path accounts for the flanks accumulated through the whole prefix.
The total widths including those paths agree. -/
theorem common (front : List (Eqn n)) {fresh : Nat}
    (todo : s.todo = front ++ e :: rest) (run : Prefix (front.length+1) s fresh t) :
    s.edges ⊆ t.edges ∧
    ∃ z u v, Path t.edges (s.name e.a.slot) (t.name z) u ∧
      Path t.edges (s.name e.b.slot) (t.name z) v ∧
      e.a.width + u = e.b.width + v := by
  generalize size : front.length = m
  induction m generalizing s fresh e rest front with
  | zero =>
    have nil := List.eq_nil_of_length_eq_zero size
    subst front
    cases run with
    | cons tick tail =>
      cases tail
      have paid := dispatch_paths (rest := rest) (e := e) todo tick
      refine ⟨paid.1.1, e.b.slot, _, _, paid.1.2.1, paid.2.2.2, ?_⟩
      simp only [Eqn.gap, Eqn.flip]
      omega
  | succ m ih =>
    cases front with
    | nil => contradiction
    | cons j js =>
      cases run with
      | @cons _ _ v _ _ next _ tick tail =>
        have paid := dispatch_paths (rest := js ++ e :: rest) (e := j) todo tick
        obtain ⟨f, todo', advance⟩ := paid.2.1
        rw [List.map_append, List.map_cons] at todo'
        rw [List.length_cons, ← List.length_map (f := f) (as := js)] at tail
        obtain ⟨sub, z, a, b, left, right, eq⟩ := ih (js.map f) todo' tail (by simpa using size)
        obtain ⟨⟨p, hp, pl⟩, ⟨q, hq, pr⟩⟩ := advance e
        refine ⟨fun _ m => sub (paid.1.1 m), z, p+a, q+b,
          extend pl sub left, extend pr sub right, ?_⟩
        omega

/-- A request for k additional axes can wait behind arbitrary open
equations. After the successful prefix including its own dispatch,
the parent reaches a common representative with k more units than the
template does. No prior binding path or initial rank model is assumed. -/
theorem through_siblings (front : List (Eqn n)) {fresh k : Nat}
    (todo : s.todo = front ++ e :: rest) (gap : e.b.width = e.a.width + k)
    (run : Prefix (front.length+1) s fresh t) :
    ∃ z d, Path t.edges (s.name e.a.slot) (t.name z) (k+d) ∧
      Path t.edges (s.name e.b.slot) (t.name z) d := by
  obtain ⟨_, z, a, b, left, right, eq⟩ := common front todo run
  have width : a = k+b := by omega
  exact ⟨z, b, width ▸ left, right⟩

#print axioms common
#print axioms through_siblings
#print axioms dispatch_paths
#print axioms sibling_payment

-- x has already bound to two prefix letters followed by a. Now dispatch
-- x = g[2], which has become [2,2]a = g[2]. Give x,a,g the ids 0,1,2.
private def request : Eqn 2 := ⟨⟨1,2,0⟩, ⟨2,0,1⟩⟩
private def before : State 2 := ⟨Fin.val, [⟨0,1,2⟩], [], [request], none, false⟩
private def after := before.cross request.flip [] 3

#guard (solve (n := 2) [⟨⟨0,0,0⟩, ⟨1,2,0⟩⟩, ⟨⟨0,0,0⟩, ⟨2,0,1⟩⟩]).reason == .fixed

/-- Even the repaired guard can accept the whole dispatch with no paid
path to id 2. The substituted template now has id 3. -/
theorem stale_target :
    after.ready ∧ (∀ k, 0 < k → ¬Path after.edges 0 2 k) ∧ Path after.edges 0 3 2 := by
  let r := fun i : Nat => if i = 0 ∨ i = 2 then 2 else 0
  have paid : ∀ a ∈ after.edges, Worklist.Holds r a := by
    simp [after, before, State.cross, Eqn.gap, request, Eqn.flip, Side.width, Worklist.Holds, r]
  have ready : after.ready := (rank_iff _).mpr ⟨r, paid⟩
  have picked : Step before after := by
    apply Step.cross (e := request.flip) (.inr rfl)
    · unfold Eqn.asym Eqn.crossed
      decide
    · exact ready
  have ok : dispatch before 3 = .next after 4 picked := by
    change (if g : after.ready then Tick.next after 4 (Step.cross (e := request.flip)
      (.inr rfl) (by unfold Eqn.asym Eqn.crossed; decide) g) else Tick.halt .cycle) = _
    rw [dite_eq_left ready]
  refine ⟨ready, ?_, ?_⟩
  · intro k positive h
    have := Path.valid paid h
    simp [r] at this
    omega
  · exact sibling_payment (e := request) (rest := []) (k := 1) (u := 2) (v := 0)
      rfl ok (single (by simp [before, request])) rfl

#print axioms stale_target

end Shape.Rank.Production.EqualityPass
