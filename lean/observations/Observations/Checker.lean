import Std

/-! Finite traces of ordinary memory accesses in a single workgroup. -/

namespace Observations

/-- The tag distinguishes dynamic occurrences, even repeated stores of the same value. -/
structure Event where
  tag : Nat
  cell : Nat
  store : Bool
  deriving DecidableEq, Repr

abbrev Order := Event → Event → Bool
abbrev Source := Event → Option Event

def writes (cell : Nat) (e : Event) : Bool := e.store && e.cell == cell

/-- Last writer in the executed prefix. No dependency on the certificate or order. -/
def observe (past : List Event) (cell : Nat) : Option Event :=
  past.reverse.find? (writes cell)

/-- A topological listing has no duplicate events or edges running backwards. -/
abbrev forward (hb : Order) (a b : Event) : Prop := a ≠ b ∧ hb b a = false

def Legal (events : List Event) (hb : Order) (run : List Event) : Prop :=
  events.Perm run ∧ run.Pairwise (forward hb)

def conflict (a b : Event) : Bool :=
  a != b && a.cell == b.cell && (a.store || b.store)

def raceFree (events : List Event) (hb : Order) : Bool :=
  events.all fun a => events.all fun b => !conflict a b || hb a b || hb b a

def checkRead (events : List Event) (hb : Order) (initial : Nat → Bool)
    (r : Event) : Option Event → Bool
  | none => initial r.cell && events.all fun w => !writes r.cell w || hb r w
  | some s =>
    (decide (s ∈ events) && writes r.cell s && hb s r) &&
    events.all fun w => !writes r.cell w || w == s || hb w s || hb r w

/-- Supply events in any one legal order as an acyclicity witness. A later run
may reorder them freely subject to the declared edges. -/
def check (events : List Event) (hb : Order) (initial : Nat → Bool) (src : Source) : Bool :=
  decide (events.Pairwise (forward hb)) &&
  events.all (fun a => !hb a a) &&
  raceFree events hb &&
  events.all (fun r => r.store || checkRead events hb initial r (src r))

variable {events past future : List Event} {hb : Order} {initial : Nat → Bool}
  {src : Source} {r : Event}

/-- A successful certificate has at least one legal run. -/
theorem feasible (ok : check events hb initial src = true) : Legal events hb events := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok
  exact ⟨.refl _, ok.1.1.1⟩

theorem ordered (ok : check events hb initial src = true)
    {a b : Event} (ha : a ∈ events) (hb' : b ∈ events) (h : conflict a b = true) :
    hb a b = true ∨ hb b a = true := by
  simp only [check, Bool.and_eq_true, raceFree, List.all_eq_true] at ok
  simpa [h] using ok.1.2 a ha b hb'

/-- Every read, including a read reporting the final contents, sees its specified
source in every legal run. An initial read must also have declared coverage. -/
theorem sound (ok : check events hb initial src = true)
    (run : Legal events hb (past ++ r :: future)) (read : r.store = false) :
    observe past r.cell = src r ∧ (src r = none → initial r.cell = true) := by
  obtain ⟨perm, top⟩ := run
  have mem : r ∈ events := perm.mem_iff.mpr (by simp)
  simp only [check, Bool.and_eq_true, List.all_eq_true] at ok
  have cert := ok.2 r mem
  rw [read, Bool.false_or] at cert
  obtain ⟨left, right, across⟩ := List.pairwise_append.mp top
  have earlier (w : Event) (hw : w ∈ past) : w ∈ events ∧ hb r w = false :=
    ⟨perm.mem_iff.mpr (by simp [hw]), (across w hw r (by simp)).2⟩
  cases hs : src r with
  | none =>
    rw [hs] at cert
    simp only [checkRead, Bool.and_eq_true, List.all_eq_true] at cert
    refine ⟨List.find?_eq_none.mpr ?_, fun _ => cert.1⟩
    intro w hw hit
    obtain ⟨inside, noBack⟩ := earlier w (List.mem_reverse.mp hw)
    simpa [hit, noBack] using cert.2 w inside
  | some s =>
    rw [hs] at cert
    simp only [checkRead, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at cert
    obtain ⟨⟨⟨inside, hit⟩, edge⟩, others⟩ := cert
    have before : s ∈ past := by
      rcases List.mem_append.mp (perm.mem_iff.mp inside) with h | h
      · exact h
      rcases List.mem_cons.mp h with eq | later
      · subst s
        simp [writes, read] at hit
      · have back := (List.pairwise_cons.mp right).1 s later
        exact absurd edge (by simp [back.2])
    obtain ⟨pre, post, split⟩ := List.mem_iff_append.mp before
    subst past
    refine ⟨List.find?_eq_some_iff_append.mpr ⟨hit, post.reverse, pre.reverse,
      by simp, ?_⟩, by simp⟩
    intro w hw
    have hw' := List.mem_reverse.mp hw
    have front := (List.pairwise_cons.mp (List.pairwise_append.mp left).2.1).1 w hw'
    obtain ⟨win, noBack⟩ := earlier w (by simp [hw'])
    simpa [Ne.symm front.1, front.2, noBack] using others w win

#print axioms feasible
#print axioms ordered
#print axioms sound

end Observations
