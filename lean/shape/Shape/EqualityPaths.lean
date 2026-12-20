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

private def tickPaths (e : Eqn n) : Tick s → Prop
  | .halt _ => True
  | .next t _ _ => Bridges s t e

private theorem directed_paths (s : State n) (fresh : Nat) (e : Eqn n) (rest : List (Eqn n))
    (pick : s.todo = e :: rest ∨ (s.todo = e.flip :: rest ∧ e.a.width < e.b.width))
    (diff : e.a.slot ≠ e.b.slot) (short : e.a.width ≤ e.b.width) :
    tickPaths e (directed s fresh e rest pick diff short) := by
  unfold directed
  split
  · rename_i cross
    split
    · rename_i lt
      split
      · exact crossing_paths ⟨cross,diff,lt⟩ _ _
      · trivial
    · rename_i ge
      split
      · apply park_paths
        unfold Eqn.waits
        unfold Eqn.crossed at cross
        omega
      · trivial
  · rename_i nc
    split
    · exact binding_paths short nc _
    · trivial

theorem dispatch_paths {fresh next : Nat} {proof : Step s t}
    (pick : s.todo = e :: rest) (ok : dispatch s fresh = .next t next proof) :
    Bridges s t e := by
  suffices tickPaths e (dispatch s fresh) by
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
        · simp only [tickPaths, Bridges, State.retire, Eqn.gap, Eqn.flip, same, widths, Nat.sub_self]
          exact ⟨fun _ m => m, .stay _, .stay _⟩
        · rename_i lead
          split
          · exact park_paths ⟨widths,lead⟩ _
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
          exact Bridges.flip back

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
  have b := dispatch_paths pick ok
  have eq : k + v + e.flip.gap = u + e.gap := by
    simp only [Eqn.flip, Eqn.gap]
    omega
  rw [eq]
  exact extend binding b.1 b.2.1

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
