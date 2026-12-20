import Observations.Checker

namespace Observations.Controls

def serial (a b : Event) := decide (a.tag < b.tag)
def empty : Nat → Bool := fun _ => false
def first : Event := ⟨0, 0, true⟩
def next : Event := ⟨1, 0, true⟩
def read : Event := ⟨2, 0, false⟩

-- A genuine preceding write is insufficient when another store intervenes.
example : check [first, next, read] serial empty (fun _ => some next) = true := by decide
example : check [first, next, read] serial empty (fun _ => some first) = false := by decide
example : check [next, read] serial empty (fun _ => some first) = false := by decide
example : check [next, read] serial (fun _ => true) (fun _ => none) = false := by decide

-- Reject unordered stores even without a read, cycles and duplicated events.
example : check [first, next] (fun _ _ => false) empty (fun _ => none) = false := by decide
example : check [first, next] (fun a b => a != b) empty (fun _ => none) = false := by decide
example : check [first, first] serial empty (fun _ => none) = false := by decide

-- #1976, a two-cell footprint with a hole at 1. Also test partial initial coverage.
def hole : Event := ⟨2, 1, false⟩
example : check [first, read] serial empty (fun _ => some first) = true := by decide
example : check [first, hole] serial empty (fun _ => some first) = false := by decide
example : check [read] serial (· == 0) (fun _ => none) = true := by decide
example : check [hole] serial (· == 0) (fun _ => none) = false := by decide

end Observations.Controls
