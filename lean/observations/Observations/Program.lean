import Observations.Checker

/-!
# A synchronizing shuffle for one memory space

The input is a finite unrolling for every physical lane, including idle lanes.
A barrier contributes one common visibility point to all lanes of the workgroup
when its fence covers the chosen space. The participation check sees even barriers
with no effect on that space. Inter-group visibility requires a different model.
-/

namespace Observations.Program

inductive Space where
  | device | threadgroup
  deriving DecidableEq

structure Barrier where
  site : Nat
  device : Bool
  threadgroup : Bool
  deriving DecidableEq

def Barrier.covers (b : Barrier) : Space → Bool
  | .device => b.device
  | .threadgroup => b.threadgroup

inductive Op where
  | access (e : Event)
  | sync (b : Barrier)
  deriving DecidableEq

/-- Workgroup and lane within that workgroup. -/
abbrev Id := Nat × Nat

structure Lane where
  id : Id
  code : List Op

def Lane.barriers (l : Lane) : List Barrier :=
  l.code.filterMap fun op => match op with
    | .access _ => none
    | .sync b => some b

def uniform (roster : List Id) (lanes : List Lane) : Bool :=
  decide roster.Nodup && decide (roster.Perm (lanes.map Lane.id)) &&
  lanes.all fun l => lanes.all fun k =>
    l.id.1 != k.id.1 || decide (l.barriers = k.barriers)

/-- Dynamic ordinal, rather than site, distinguishes loop iterations.
The token for an occurrence is shared by the lanes of one workgroup. -/
inductive Token where
  | act (e : Event)
  | cut (group ordinal : Nat)
  deriving DecidableEq

def emit (s : Space) (group : Nat) : Nat → List Op → List Token
  | _, [] => []
  | n, .access e :: ops => .act e :: emit s group n ops
  | n, .sync b :: ops =>
    let rest := emit s group (n + 1) ops
    if b.covers s then .cut group n :: rest else rest

def word (s : Space) (l : Lane) := emit s l.id.1 0 l.code

def accesses (run : List Token) : List Event :=
  run.filterMap fun t => match t with
    | .act e => some e
    | .cut _ _ => none

def inventory (lanes : List Lane) : List Event :=
  lanes.flatMap fun l => l.code.filterMap fun op => match op with
    | .access e => some e
    | .sync _ => none

/-- A single global word includes every lane in order. Tokens are unique
and come from the lanes. Multiplicity of accesses must match the original
inventory, so unlike cuts they cannot be shared. -/
def executes (s : Space) (lanes : List Lane) (run : List Token) : Bool :=
  decide run.Nodup &&
  decide ((inventory lanes).Perm (accesses run)) &&
  run.all (fun t => lanes.any fun l => decide (t ∈ word s l)) &&
  lanes.all (fun l => decide ((word s l).Sublist run))

def localEdge (s : Space) (lanes : List Lane) (a b : Token) : Bool :=
  lanes.any fun l => decide ([a,b].Sublist (word s l))

/-- Infer edges without using the global word. An edge is witnessed
either by one lane or by two lanes meeting at a common cut. -/
def order (s : Space) (lanes : List Lane) : Order := fun a b =>
  localEdge s lanes (.act a) (.act b) ||
  lanes.any fun l => (word s l).any fun t => match t with
    | .act _ => false
    | .cut g i => decide ([.act a, .cut g i].Sublist (word s l)) &&
        localEdge s lanes (.cut g i) (.act b)

variable {s : Space} {lanes : List Lane} {run : List Token} {roster : List Id}

theorem participation (ok : uniform roster lanes = true) :
    roster.Nodup ∧ roster.Perm (lanes.map Lane.id) ∧
    ∀ l ∈ lanes, ∀ k ∈ lanes, l.id.1 = k.id.1 → l.barriers = k.barriers := by
  simp only [uniform, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at ok
  refine ⟨ok.1.1, ok.1.2, ?_⟩
  intro l hl k hk same
  simpa [same] using ok.2 l hl k hk

def cuts (ts : List Token) : List Token :=
  ts.filter fun t => match t with
    | .act _ => false
    | .cut _ _ => true

private theorem emit_cuts (g n : Nat) (ops : List Op) :
    cuts (emit s g n ops) =
      emit s g n ((Lane.barriers ⟨(g, 0), ops⟩).map Op.sync) := by
  induction ops generalizing n with
  | nil => rfl
  | cons op ops ih =>
    cases op with
    | access e => exact ih n
    | sync b =>
      cases h : b.covers s <;>
        simpa [cuts, emit, h, Lane.barriers] using ih (n + 1)

/-- Every listed participant in a group contributes exactly the same
sequence of visible cuts, even if its own access list is empty. -/
theorem sharedCuts (ok : uniform roster lanes = true)
    {l k : Lane} (hl : l ∈ lanes) (hk : k ∈ lanes) (same : l.id.1 = k.id.1) :
    cuts (word s l) = cuts (word s k) := by
  have agree := (participation ok).2.2 l hl k hk same
  unfold word
  rw [emit_cuts, emit_cuts, same]
  exact congrArg (fun bs : List Barrier => emit s k.id.1 0 (bs.map Op.sync)) agree

private theorem increasing (h : run.Nodup) :
    run.Pairwise (fun a b => run.idxOf a < run.idxOf b) := by
  rw [List.pairwise_iff_getElem]
  intro i j hi hj lt
  rw [h.idxOf_getElem i hi, h.idxOf_getElem j hj]
  exact lt

theorem order_sound (exec : executes s lanes run = true) {a b : Event}
    (edge : order s lanes a b = true) :
    run.idxOf (.act a) < run.idxOf (.act b) := by
  simp only [executes, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at exec
  have step {l : Lane} {x y : Token} (hl : l ∈ lanes)
      (p : [x,y].Sublist (word s l)) : run.idxOf x < run.idxOf y :=
    List.pairwise_iff_forall_sublist.mp (increasing exec.1.1.1) (p.trans (exec.2 l hl))
  simp only [order, localEdge, Bool.or_eq_true, List.any_eq_true, decide_eq_true_eq] at edge
  rcases edge with ⟨l, hl, h⟩ | ⟨l, hl, t, _, h⟩
  · exact step hl h
  cases t with
  | act _ => contradiction
  | cut g i =>
    simp only [Bool.and_eq_true, decide_eq_true_eq, List.any_eq_true] at h
    obtain ⟨left, k, hk, right⟩ := h
    exact Nat.lt_trans (step hl left) (step hk right)

/-- The certificate checker can use the extracted order for *any*
synchronizing shuffle of this input, irrespective of the witness supplied. -/
theorem legal (exec : executes s lanes run = true) :
    Legal (inventory lanes) (order s lanes) (accesses run) := by
  have verified := exec
  simp only [executes, Bool.and_eq_true, decide_eq_true_eq] at verified
  refine ⟨verified.1.1.2, List.Pairwise.filterMap _ ?_ (increasing verified.1.1.1)⟩
  intro x y lt a hx b hy
  cases x <;> cases y <;> simp_all only [Option.some.injEq, reduceCtorEq]
  subst a b
  refine ⟨fun e => ?_, Bool.eq_false_iff.mpr fun back => ?_⟩
  · cases e
    exact Nat.lt_irrefl _ lt
  · exact Nat.lt_asymm lt (order_sound exec back)

namespace Controls

private def f : Barrier := ⟨7, true, false⟩
private def p : Lane := ⟨(0,0), [.sync f, .access ⟨3,0,true⟩, .sync f]⟩
private def idle : Lane := ⟨(0,1), [.sync f, .sync f]⟩

example : uniform [(0,0), (0,1)] [p, idle] = true := by decide
example : uniform [(0,0), (0,1)] [p] = false := by decide
example : uniform [(0,0), (0,0)] [p, p] = false := by decide
example : uniform [(0,0), (0,1)] [p, {idle with code := [.sync f]}] = false := by decide
example : word .device p = [.cut 0 0, .act ⟨3,0,true⟩, .cut 0 1] := by decide
example : executes .device [p, idle] (word .device p) = true := by decide
example : executes .threadgroup [p, idle] [.act ⟨3,0,true⟩] = true := by decide
-- Two different lanes cannot coalesce a memory occurrence like a cut.
example : executes .device [p, { p with id := (0,1) }] (word .device p) = false := by decide

end Controls

#print axioms participation
#print axioms sharedCuts
#print axioms order_sound
#print axioms legal

end Observations.Program
