import Observations.Reference

namespace Observations.Examples

/-- Independent forward interpreter. It records the contents seen by each
reader by updating a memory function, without using the certificate machinery. -/
def replay {α : Type} (value : Event → α) (mem : Nat → α) : List Event → List (Event × α)
  | [] => []
  | e :: rest =>
    if e.store then replay value (fun i => if i = e.cell then value e else mem i) rest
    else (e, mem e.cell) :: replay value mem rest

def seqOrder (trace : List Event) : Order := fun a b => decide (trace.idxOf a < trace.idxOf b)

namespace Fusion

-- Iteration i first zeros both cells then stores i + 1 in cell i.
def z00 : Event := ⟨0, 0, true⟩
def z01 : Event := ⟨1, 1, true⟩
def p0 : Event := ⟨2, 0, true⟩
def z10 : Event := ⟨3, 0, true⟩
def z11 : Event := ⟨4, 1, true⟩
def p1 : Event := ⟨5, 1, true⟩
def t0 : Event := ⟨6, 0, false⟩
def t1 : Event := ⟨7, 1, false⟩

def ref := [z00, z01, p0, z10, z11, p1, t0, t1]
def fused := [z00, z01, p0, t0, z10, z11, p1, t1]

def tailValues (trace : List Event) : List Nat :=
  let value := fun w => if w = p0 then 1 else if w = p1 then 2 else 0
  (replay value (fun _ => 99) trace).map (fun pair => pair.2 + 10)

example : tailValues ref = [10, 12] := by decide
example : tailValues fused = [11, 12] := by decide
example : sourceAt ref t0 = some z10 ∧ sourceAt fused t0 = some p0 := by decide
example : raceFree fused (seqOrder fused) = true := by decide
example : validate ref ref (seqOrder ref) (fun _ => false) [t0, t1] = true := by decide
-- No final readbacks requested here. The changed read itself suffices to refuse.
example : validate ref fused (seqOrder fused) (fun _ => false) [] = false := by decide

-- A read can be valid in a trace and still be unfit to report final memory.
example : validate fused fused (seqOrder fused) (fun _ => false) [] = true := by decide
example : validate fused fused (seqOrder fused) (fun _ => false) [t0] = false := by decide

-- When each iteration zeros only its own cell, the same relocation is safe.
def separate := [z00, p0, z11, p1, t0, t1]
def moved := [z00, p0, t0, z11, p1, t1]
example : validate separate moved (seqOrder moved) (fun _ => false) [t0, t1] = true := by decide
example : tailValues moved = tailValues separate := by decide

end Fusion
end Observations.Examples
