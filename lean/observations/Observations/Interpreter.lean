import Observations.Certificate

/-!
# Evaluate accesses in a single forward pass

The interpreter updates memory directly. It looks up the values of earlier
operands by occurrence, and never consults the intended sources or lane order.
-/

namespace Observations.Program

structure State (α : Type) where
  mem : Nat → α
  val : Event → α

variable {α : Type} (args : Inputs) (init : Nat → α) (compute : Event → List α → α)

def step (st : State α) (e : Event) : State α :=
  let v := if e.store then compute e ((args e).map st.val) else st.mem e.cell
  ⟨fun c => if writes c e then v else st.mem c,
    fun x => if x = e then v else st.val x⟩

/-- Values for unexecuted occurrences are immaterial on accepted inputs. -/
def interpret (trace : List Event) : State α :=
  trace.foldl (step args compute) ⟨init, fun e => init e.cell⟩

private theorem keepValue {e : Event} {rest : List Event} (st : State α) (h : e ∉ rest) :
    (rest.foldl (step args compute) st).val e = st.val e := by
  induction rest generalizing st with
  | nil => rfl
  | cons a rest ih =>
    simp only [List.mem_cons, not_or] at h
    rw [List.foldl_cons, ih _ h.2]
    simp [step, h.1]

private theorem keepCell {c : Nat} {rest : List Event} (st : State α)
    (h : ∀ e ∈ rest, writes c e ≠ true) :
    (rest.foldl (step args compute) st).mem c = st.mem c := by
  induction rest generalizing st with
  | nil => rfl
  | cons a rest ih =>
    rw [List.foldl_cons, ih _ (fun e he => h e (by simp [he]))]
    simp [step, h a (by simp)]

theorem memory (trace : List Event) (c : Nat) :
    (interpret args init compute trace).mem c =
      (observe trace c).elim (init c) (interpret args init compute trace).val := by
  cases found : observe trace c with
  | none =>
    have miss := List.find?_eq_none.mp found
    exact keepCell args compute _ (fun e he => miss e (List.mem_reverse.mpr he))
  | some w =>
    obtain ⟨hit, tail, head, split, miss⟩ := List.find?_eq_some_iff_append.mp found
    have unchanged : ∀ x ∈ tail.reverse, writes c x ≠ true :=
      fun x hx => by simpa using miss x (List.mem_reverse.mp hx)
    have absent : w ∉ tail.reverse := fun hw => unchanged w hw hit
    have decomposition : trace = head.reverse ++ [w] ++ tail.reverse := by
      simpa using congrArg List.reverse split
    rw [decomposition, Option.elim_some]
    unfold interpret
    rw [List.foldl_append, keepCell args compute _ unchanged,
      keepValue args compute _ absent, List.foldl_append]
    simp [step, hit]

def ready (trace : List Event) (args : Inputs) : Prop :=
  ∀ e ∈ trace, e.store = true → ∀ a ∈ args e, a ∈ trace.takeWhile (· != e)

private theorem prefixOf {past future : List Event} {e : Event}
    (unique : (past ++ e :: future).Nodup) :
    (past ++ e :: future).takeWhile (· != e) = past := by
  have h : ∀ a ∈ past, (a != e) = true := fun a ha =>
    bne_iff_ne.mpr ((List.nodup_append.mp unique).2.2 a ha e (by simp))
  simp [List.takeWhile_append_of_pos h]

theorem evaluates {trace : List Event} (unique : trace.Nodup) (prior : ready trace args) :
    Evaluates trace args init compute (interpret args init compute trace).val := by
  intro e he
  obtain ⟨past, future, split⟩ := List.mem_iff_append.mp he
  subst trace
  have earlier := prefixOf unique
  have old (a : Event) (ha : a ∈ past) :
      (interpret args init compute (past ++ e :: future)).val a =
      (interpret args init compute past).val a := by
    unfold interpret
    rw [List.foldl_append, keepValue args compute _ (fun bad =>
      (List.nodup_append.mp unique).2.2 a ha a bad rfl)]
  have current : (interpret args init compute (past ++ e :: future)).val e =
      (step args compute (interpret args init compute past) e).val e := by
    unfold interpret
    rw [List.foldl_append, List.foldl_cons, keepValue args compute _
      (List.nodup_cons.mp (List.nodup_append.mp unique).2.1).1]
  rw [current]
  cases store : e.store with
  | true =>
    have inputs := prior e he store
    rw [earlier] at inputs
    rw [List.map_congr_left (fun a ha => old a (inputs a ha))]
    simp [step, store]
  | false =>
    simp only [step, ↓reduceIte, store, Bool.false_eq_true, sourceAt, earlier]
    rw [memory]
    cases writer : observe past e.cell with
    | none => rfl
    | some w =>
      exact (old w (List.mem_reverse.mp (List.mem_of_find?_eq_some writer))).symm

variable {spec : Specification} {p : Candidate} {run : List Token}

/-- Actual evaluations and final output memory, with no valuation hypotheses. -/
theorem execute_correct (ok : certify spec p = true)
    (exec : executes p.space p.lanes run = true) :
    let original := interpret spec.args init compute spec.ref
    let candidate := interpret spec.args init compute (accesses run)
    (∀ e ∈ spec.ref, candidate.val e = original.val e) ∧
    (∀ r ∈ spec.reports, candidate.mem r.cell = original.mem r.cell) := by
  have cert := ok
  simp only [certify, Bool.and_eq_true] at cert
  have valid := cert.1.2
  simp only [validate, Bool.and_eq_true, decide_eq_true_eq] at valid
  have legalRun := legal exec
  have witness := legal cert.1.1.2
  have other : Legal (accesses p.witness) (order p.space p.lanes) (accesses run) :=
    ⟨witness.1.symm.trans legalRun.1, legalRun.2⟩
  have fresh : (accesses run).Nodup := legalRun.2.imp fun h => h.1
  have refFresh := (valid.1.1.trans other.1).nodup_iff.mpr fresh
  have before : ready spec.ref spec.args := by
    intro e he store a ha
    have checked := List.all_eq_true.mp cert.2 e he
    simp only [store, Bool.not_true, Bool.false_or, List.all_eq_true,
      Bool.and_eq_true, decide_eq_true_eq] at checked
    exact (checked a ha).1
  have after : ready (accesses run) spec.args := by
    intro e he store
    obtain ⟨past, future, split⟩ := List.mem_iff_append.mp he
    rw [split] at other fresh ⊢
    rw [prefixOf fresh]
    exact available cert.1.2 cert.2 other store
  have agree := values ok exec (evaluates spec.args init compute refFresh before)
    (evaluates spec.args init compute fresh after)
  refine ⟨agree, ?_⟩
  intro r hr
  rw [memory, memory, (observations ok exec).2 r hr]
  cases writer : observe spec.ref r.cell with
  | none => rfl
  | some w =>
    exact agree w (List.mem_reverse.mp (List.mem_of_find?_eq_some writer))

namespace Copy

open DataflowExample

-- One lane doubles a value, the other reads it after a device barrier.
def extra : Event := ⟨3, 4, false⟩
def barrier : Barrier := ⟨0, true, false⟩
def problem : Specification :=
  ⟨[load, copy, extra, report], (· != 1), [report], operands⟩
def plan : Candidate where
  space := .device
  roster := [(0,0), (0,1)]
  lanes := [
    ⟨(0,0), [.access load, .access copy, .sync barrier]⟩,
    ⟨(0,1), [.access extra, .sync barrier, .access report]⟩]
  witness := [.act load, .act copy, .act extra, .cut 0 0, .act report]

def alternate : List Token := [.act extra, .act load, .act copy, .cut 0 0, .act report]

example : certify problem plan = true := by decide
example : executes .device plan.lanes alternate = true := by decide
example : (interpret operands (fun _ => 17) (fun _ vs => vs.sum)
    (accesses alternate)).val report = 34 := by decide
example (x : Nat) : (interpret operands (fun _ => x) (fun _ vs => vs.sum)
    (accesses alternate)).mem 1 = x + x := by
  have eq := (execute_correct (spec := problem) (p := plan) (run := alternate)
    (fun _ => x) (fun _ vs => vs.sum) (by decide) (by decide)).2 report (by decide)
  exact eq

end Copy

#print axioms memory
#print axioms evaluates
#print axioms execute_correct

end Observations.Program
