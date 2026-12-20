import Observations.Checker

namespace Observations

/-- Derive the intended source from the sequential reference, before any scheduling. -/
def sourceAt (trace : List Event) (r : Event) : Option Event :=
  observe (trace.takeWhile (· != r)) r.cell

/-- A report is an explicit readback. It must see the final reference writer,
and it must follow all stores to that cell in the candidate. -/
def validate (ref events : List Event) (hb : Order) (initial : Nat → Bool)
    (reports : List Event) : Bool :=
  decide (ref.Perm events) &&
  check events hb initial (sourceAt ref) &&
  reports.all fun r =>
    decide (r ∈ events) && !r.store &&
    decide (sourceAt ref r = observe ref r.cell) &&
    events.all (fun w => !writes r.cell w || hb w r)

variable {ref events reports trace : List Event} {hb : Order} {initial : Nat → Bool}
  {r : Event}

theorem sources (ok : validate ref events hb initial reports = true)
    (run : Legal events hb trace) (mem : r ∈ events) (read : r.store = false) :
    sourceAt trace r = sourceAt ref r := by
  simp only [validate, Bool.and_eq_true] at ok
  obtain ⟨past, future, rfl⟩ := List.mem_iff_append.mp (run.1.mem_iff.mp mem)
  have earlier : ∀ a ∈ past, (a != r) = true := by
    intro a ha
    exact bne_iff_ne.mpr ((List.pairwise_append.mp run.2).2.2 a ha r (by simp)).1
  simpa [sourceAt, List.takeWhile_append_of_pos earlier] using (sound ok.1.2 run read).1

theorem finalSources (ok : validate ref events hb initial reports = true)
    (run : Legal events hb trace) (mem : r ∈ reports) :
    observe trace r.cell = observe ref r.cell := by
  simp only [validate, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    Bool.not_eq_true'] at ok
  obtain ⟨⟨⟨inside, read⟩, eq⟩, last⟩ := ok.2 r mem
  obtain ⟨past, future, rfl⟩ := List.mem_iff_append.mp (run.1.mem_iff.mp inside)
  have tail : ((r :: future).reverse.find? (writes r.cell)) = none := by
    apply List.find?_eq_none.mpr
    intro w hw hit
    rcases List.mem_cons.mp (List.mem_reverse.mp hw) with h | later
    · subst w
      simp [writes, read] at hit
    · have after := (List.pairwise_cons.mp (List.pairwise_append.mp run.2).2.1).1 w later
      have ww : w ∈ events := run.1.mem_iff.mpr (by simp [later])
      simpa [hit, after.2] using last w ww
  unfold observe
  rw [List.reverse_append, List.find?_append, tail]
  exact (sound ok.1.2 run read).1.trans eq

/-- A shared interpretation assigns matching values to corresponding stores
and initial cells. It may be non-injective and may depend on the input. -/
theorem preserves {α : Type} (value : Nat → Option Event → α)
    (ok : validate ref events hb initial reports = true)
    (run : Legal events hb trace) :
    (∀ r ∈ events, r.store = false →
      value r.cell (sourceAt trace r) = value r.cell (sourceAt ref r)) ∧
    (∀ r ∈ reports, value r.cell (observe trace r.cell) = value r.cell (observe ref r.cell)) := by
  constructor
  · intro r h rd
    rw [sources ok run h rd]
  · intro r h
    rw [finalSources ok run h]

#print axioms sources
#print axioms finalSources
#print axioms preserves

end Observations
