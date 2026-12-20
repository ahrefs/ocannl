import Observations.Certificate

namespace Observations.Program.Grid

/-- Same barrier ordinal and site in different groups cannot publish a
device write across the grid. The chosen witness even puts that write first. -/
def w : Event := ⟨0, 0, true⟩
def r (cell : Nat) : Event := ⟨1, cell, false⟩
def fence : Barrier := ⟨42, true, true⟩

def spec (cell : Nat) : Specification :=
  ⟨[w, r cell], (· == 1), [r cell], fun _ => []⟩

def grid (cell : Nat) : Candidate where
  space := .device
  roster := [(0,0), (1,0)]
  lanes := [
    ⟨(0,0), [.access w, .sync fence]⟩,
    ⟨(1,0), [.sync fence, .access (r cell)]⟩]
  witness := [.act w, .cut 0 0, .cut 1 0, .act (r cell)]

example : certify (spec 1) (grid 1) = true := by decide
example : uniform (grid 0).roster (grid 0).lanes = true := by decide
example : executes .device (grid 0).lanes (grid 0).witness = true := by decide
example : certify (spec 0) (grid 0) = false := by decide

def reversed (cell : Nat) : List Token :=
  [.cut 1 0, .act (r cell), .act w, .cut 0 0]

example : executes .device (grid 0).lanes (reversed 0) = true := by decide
example : sourceAt (accesses (reversed 0)) (r 0) = none := by decide
example : sourceAt (spec 0).ref (r 0) = some w := by decide

-- Derive read agreement on a different shuffle, using the theorem.
example : sourceAt (accesses (reversed 1)) (r 1) = sourceAt (spec 1).ref (r 1) :=
  (observations (spec := spec 1) (p := grid 1) (run := reversed 1)
    (by decide) (by decide)).1 (r 1) (by decide) rfl

/-- Distinct groups may read the same initial state. -/
def peer : Event := ⟨2, 1, false⟩

example : certify ⟨[r 1, peer], (· == 1), [r 1, peer], fun _ => []⟩
    ⟨.device, [(0,0), (1,0)],
      [⟨(0,0), [.access (r 1)]⟩, ⟨(1,0), [.access peer]⟩],
      [.act peer, .act (r 1)]⟩ = true := by decide

end Observations.Program.Grid
