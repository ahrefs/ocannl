import Observations.Program
import Observations.Dataflow

/-! # Certifying a candidate with one shuffle, reasoning about all of them -/

namespace Observations.Program

structure Specification where
  ref : List Event
  initial : Nat → Bool
  reports : List Event
  args : Inputs

structure Candidate where
  space : Space
  roster : List Id
  lanes : List Lane
  witness : List Token

/-- The witness establishes non-vacuity. It never supplies ordering edges. -/
def certify (spec : Specification) (p : Candidate) : Bool :=
  uniform p.roster p.lanes && executes p.space p.lanes p.witness &&
  validate spec.ref (accesses p.witness) (order p.space p.lanes) spec.initial spec.reports &&
  dataflow spec.ref (order p.space p.lanes) spec.args

variable {spec : Specification} {p : Candidate} {run : List Token}

theorem realizable (ok : certify spec p = true) :
    uniform p.roster p.lanes = true ∧ executes p.space p.lanes p.witness = true := by
  simp only [certify, Bool.and_eq_true] at ok
  exact ok.1.1

private theorem otherShuffle (ok : certify spec p = true)
    (exec : executes p.space p.lanes run = true) :
    Legal (accesses p.witness) (order p.space p.lanes) (accesses run) := by
  have witness := legal (realizable ok).2
  have other := legal exec
  exact ⟨witness.1.symm.trans other.1, other.2⟩

/-- For every issuing lane, the output trace has the same writers
as the sequential reference, including the initial-value case. -/
theorem observations (ok : certify spec p = true)
    (exec : executes p.space p.lanes run = true) :
    (∀ r ∈ inventory p.lanes, r.store = false →
      sourceAt (accesses run) r = sourceAt spec.ref r) ∧
    (∀ r ∈ spec.reports, observe (accesses run) r.cell = observe spec.ref r.cell) := by
  have cert := ok
  simp only [certify, Bool.and_eq_true] at cert
  exact ⟨fun _ mem => sources cert.1.2 (otherShuffle ok exec)
    ((legal cert.1.1.2).1.mem_iff.mp mem), fun _ => finalSources cert.1.2 (otherShuffle ok exec)⟩

theorem values {α : Type} (ok : certify spec p = true)
    (exec : executes p.space p.lanes run = true)
    {init : Nat → α} {compute : Event → List α → α} {u v : Event → α}
    (original : Evaluates spec.ref spec.args init compute u)
    (candidate : Evaluates (accesses run) spec.args init compute v) :
    ∀ e ∈ spec.ref, v e = u e := by
  have cert := ok
  simp only [certify, Bool.and_eq_true] at cert
  exact computedValues cert.1.2 cert.2 (otherShuffle ok exec) original candidate

private theorem emitted {g i : Nat} {ops : List Op} {e : Event} {s : Space} :
    Token.act e ∈ emit s g i ops ↔ Op.access e ∈ ops := by
  induction ops generalizing i with
  | nil => simp [emit]
  | cons op ops ih =>
    cases op with
    | access a => simp [emit, ih]
    | sync b => cases h : b.covers s <;> simp [emit, h, ih]

private theorem groupOfCut {g i j k : Nat} {ops : List Op} {s : Space}
    (h : Token.cut k j ∈ emit s g i ops) : g = k := by
  induction ops generalizing i with
  | nil => simp [emit] at h
  | cons op ops ih =>
    cases op with
    | access a => exact ih (by simpa [emit] using h : Token.cut k j ∈ emit s g i ops)
    | sync b =>
      cases h' : b.covers s
      · exact ih (by simpa [emit, h'] using h : Token.cut k j ∈ emit s g (i+1) ops)
      · simp [emit, h'] at h
        exact h.elim (fun eq => eq.1.symm) (fun rest => ih rest)

private theorem issuer {lanes : List Lane} (unique : (inventory lanes).Nodup)
    {l k : Lane} {e : Event} (hl : l ∈ lanes) (hk : k ∈ lanes)
    (el : Op.access e ∈ l.code) (ek : Op.access e ∈ k.code) : l = k := by
  induction lanes with
  | nil => contradiction
  | cons a lanes ih =>
    simp only [inventory, List.flatMap_cons, List.nodup_append] at unique
    have fromTail {m : Lane} (hm : m ∈ lanes) (em : Op.access e ∈ m.code) :
        e ∈ inventory lanes :=
      List.mem_flatMap.mpr ⟨m, hm, List.mem_filterMap.mpr ⟨.access e, em, rfl⟩⟩
    rcases List.mem_cons.mp hl with rfl | hl' <;> rcases List.mem_cons.mp hk with rfl | hk'
    · rfl
    · exact (unique.2.2 e (List.mem_filterMap.mpr ⟨.access e, el, rfl⟩)
        e (fromTail hk' ek) rfl).elim
    · exact (unique.2.2 e (List.mem_filterMap.mpr ⟨.access e, ek, rfl⟩)
        e (fromTail hl' el) rfl).elim
    · exact ih unique.2.1 hl' hk'

private theorem groupOfEdge {lanes : List Lane} {s : Space}
    (unique : (inventory lanes).Nodup)
    {l k : Lane} {a b : Event} (hl : l ∈ lanes) (hk : k ∈ lanes)
    (ha : Op.access a ∈ l.code) (hb : Op.access b ∈ k.code)
    (edge : order s lanes a b = true) : l.id.1 = k.id.1 := by
  simp only [order, localEdge, Bool.or_eq_true, List.any_eq_true, decide_eq_true_eq] at edge
  rcases edge with ⟨m, hm, h⟩ | ⟨m, hm, t, _, h⟩
  · have left := issuer unique hl hm ha (emitted.mp (h.subset (by simp)))
    have right := issuer unique hk hm hb (emitted.mp (h.subset (by simp)))
    rw [left, right]
  cases t with
  | act _ => contradiction
  | cut g i =>
    simp only [Bool.and_eq_true, decide_eq_true_eq, List.any_eq_true] at h
    obtain ⟨first, n, hn, second⟩ := h
    have left := issuer unique hl hm ha (emitted.mp (first.subset (by simp)))
    have right := issuer unique hk hn hb (emitted.mp (second.subset (by simp)))
    rw [left, right]
    exact (groupOfCut (first.subset (by simp : Token.cut g i ∈ _))).trans
      (groupOfCut (second.subset (by simp : Token.cut g i ∈ _))).symm

/-- Even with device fences, no two workgroups in a certified candidate
can have conflicting ordinary accesses. Read-only sharing is allowed. -/
theorem conflictLocal (ok : certify spec p = true)
    {l k : Lane} {a b : Event} (hl : l ∈ p.lanes) (hk : k ∈ p.lanes)
    (ha : Op.access a ∈ l.code) (hb : Op.access b ∈ k.code)
    (bad : conflict a b = true) : l.id.1 = k.id.1 := by
  have witness := legal (realizable ok).2
  have unique : (inventory p.lanes).Nodup :=
    witness.1.nodup_iff.mpr (witness.2.imp fun h => h.1)
  have inside {m : Lane} {e : Event} (hm : m ∈ p.lanes) (he : Op.access e ∈ m.code) :
      e ∈ accesses p.witness :=
    witness.1.mem_iff.mp (List.mem_flatMap.mpr
      ⟨m, hm, List.mem_filterMap.mpr ⟨.access e, he, rfl⟩⟩)
  simp only [certify, validate, Bool.and_eq_true] at ok
  rcases ordered ok.1.2.1.2 (inside hl ha) (inside hk hb) bad with f | b
  · exact groupOfEdge unique hl hk ha hb f
  · exact (groupOfEdge unique hk hl hb ha b).symm

#print axioms realizable
#print axioms observations
#print axioms values
#print axioms conflictLocal

end Observations.Program
