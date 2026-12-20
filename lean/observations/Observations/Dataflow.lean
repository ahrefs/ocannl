import Observations.Reference

/-!
# From read sources to the values of computed stores

A read can feed a store which in turn supplies another read. Matching
all store values up front would assume part of what we want to prove.
We require the same deterministic computation on the same named inputs
at each store, and prove value agreement by induction in reference order.
-/

namespace Observations

abbrev Inputs := Event → List Event

/-- The caller supplies the ordered operands of each store, with duplicates.
Each must be earlier in the reference and ordered before the store in the
candidate. The remaining edges (loads from memory) are checked by validate. -/
def dataflow (ref : List Event) (hb : Order) (args : Inputs) : Bool :=
  ref.all fun e => !e.store || (args e).all fun a =>
    decide (a ∈ ref.takeWhile (· != e)) && hb a e

variable {α : Type} {ref events reports trace : List Event}
  {hb : Order} {initial : Nat → Bool} {args : Inputs}

/-- The dependencies also run forwards in every admitted execution.
In particular a read feeding a store to a different cell needs an order
edge even though these two events do not conflict in memory. -/
theorem available (ok : validate ref events hb initial reports = true)
    (deps : dataflow ref hb args = true) {past future : List Event} {e : Event}
    (run : Legal events hb (past ++ e :: future)) (store : e.store = true) :
    ∀ a ∈ args e, a ∈ past := by
  simp only [validate, Bool.and_eq_true, decide_eq_true_eq] at ok
  have perm := ok.1.1.trans run.1
  have prior := List.all_eq_true.mp deps e (perm.mem_iff.mpr (by simp))
  simp only [store, Bool.not_true, Bool.false_or, List.all_eq_true, Bool.and_eq_true,
    decide_eq_true_eq] at prior
  intro a member
  have edge := (prior a member).2
  have inside : a ∈ ref :=
    List.takeWhile_subset (· != e) (prior a member).1
  rcases List.mem_append.mp (perm.mem_iff.mp inside) with before | after
  · exact before
  rcases List.mem_cons.mp after with eq | later
  · subst a
    have valid := ok.1.2
    simp only [check, Bool.and_eq_true, List.all_eq_true] at valid
    have irr := valid.1.1.2 e (ok.1.1.mem_iff.mp inside)
    simp [edge] at irr
  · have back := (List.pairwise_cons.mp (List.pairwise_append.mp run.2).2.1).1 a later
    simp [back.2] at edge

/-- One value per dynamic occurrence. A read gets the last store to its
cell, or the initial value. Each store computes from its specified operands.
Constants and additional fixed inputs can be captured by compute. -/
def Evaluates (trace : List Event) (args : Inputs) (init : Nat → α)
    (compute : Event → List α → α) (v : Event → α) : Prop :=
  ∀ e ∈ trace, v e = if e.store then compute e ((args e).map v)
    else (sourceAt trace e).elim (init e.cell) v

theorem computedValues (ok : validate ref events hb initial reports = true)
    (deps : dataflow ref hb args = true) (run : Legal events hb trace)
    {init : Nat → α} {compute : Event → List α → α} {u v : Event → α}
    (original : Evaluates ref args init compute u)
    (candidate : Evaluates trace args init compute v) :
    ∀ e ∈ ref, v e = u e := by
  have verified := ok
  simp only [validate, Bool.and_eq_true, decide_eq_true_eq] at verified
  have perm := verified.1.1
  have unique : ref.Nodup :=
    perm.nodup_iff.mpr ((feasible verified.1.2).2.imp fun h => h.1)
  simp only [dataflow, List.all_eq_true] at deps
  suffices walk : ∀ (todo past : List Event), ref = past ++ todo →
      (∀ e ∈ past, v e = u e) → ∀ e ∈ todo, v e = u e from
    walk ref [] rfl (by simp)
  intro todo
  induction todo with
  | nil => simp
  | cons e rest ih =>
    intro past split agree
    have mem : e ∈ ref := by rw [split]; simp
    have earlier : ref.takeWhile (· != e) = past := by
      rw [split] at unique ⊢
      have prior : ∀ a ∈ past, (a != e) = true := fun a ha =>
        bne_iff_ne.mpr ((List.pairwise_append.mp unique).2.2 a ha e (by simp))
      simp [List.takeWhile_append_of_pos prior]
    have here : v e = u e := by
      rw [candidate e (run.1.mem_iff.mp (perm.mem_iff.mp mem)), original e mem]
      cases kind : e.store with
      | true =>
        have argsBefore := deps e mem
        simp only [kind, Bool.not_true, Bool.false_or, List.all_eq_true,
          Bool.and_eq_true, decide_eq_true_eq, earlier] at argsBefore
        rw [List.map_congr_left (fun a ha => agree a (argsBefore a ha).1)]
        rfl
      | false =>
        rw [sources ok run (perm.mem_iff.mp mem) kind]
        cases writer : sourceAt ref e with
        | none => rfl
        | some w =>
          unfold sourceAt observe at writer
          rw [earlier] at writer
          exact agree w (List.mem_reverse.mp (List.mem_of_find?_eq_some writer))
    intro a ha
    rcases List.mem_cons.mp ha with rfl | later
    · exact here
    · refine ih (past ++ [e]) (by simpa using split) ?_ a later
      intro b hb'
      rcases List.mem_append.mp hb' with old | new
      · exact agree b old
      · simpa [List.mem_singleton.mp new] using here

namespace DataflowExample

def load : Event := ⟨0, 0, false⟩
def copy : Event := ⟨1, 1, true⟩
def report : Event := ⟨2, 1, false⟩
def exampleTrace := [load, copy, report]
def operands : Inputs := fun e => if e = copy then [load, load] else []

-- Dropping the load-to-copy edge passes same-cell checks but breaks dataflow.
def missing : Order := fun a b => a == copy && b == report
def serial : Order := fun a b => decide (a.tag < b.tag)

example : validate exampleTrace exampleTrace missing (· == 0) [report] = true := by decide
example : dataflow exampleTrace missing operands = false := by decide
example : validate exampleTrace exampleTrace serial (· == 0) [report] && dataflow exampleTrace serial operands := by decide

end DataflowExample

#print axioms available
#print axioms computedValues

end Observations
