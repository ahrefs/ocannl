import Observations.Fusion

namespace Observations.Examples.Barriers

/-- Two lanes, one workgroup, uniform participation. Count only barriers
that publish the memory space of the trace. -/
inductive Space where
  | device | threadgroup
  deriving DecidableEq

abbrev Fence := List Space

structure Brackets where
  leading : Fence
  trailing : Fence

def init0 : Event := ⟨0, 0, true⟩
def init1 : Event := ⟨1, 1, true⟩
def writeBack : Event := ⟨2, 1, true⟩
def read0 : Event := ⟨3, 1, false⟩
def read1 : Event := ⟨4, 1, false⟩

def lane1 (e : Event) : Bool := e == init1 || e == read1

def epoch (space : Space) (sync : Brackets) (e : Event) : Nat :=
  let pre := if space ∈ sync.leading then 1 else 0
  let post := if space ∈ sync.trailing then 1 else 0
  if e == init0 || e == init1 then 0 else if e == writeBack then pre else pre + post

def bracketed (space : Space) (sync : Brackets) : Order := fun a b =>
  (lane1 a == lane1 b && decide (a.tag < b.tag)) ||
  decide (epoch space sync a < epoch space sync b)

def ref := [init0, init1, writeBack, read0, read1]
def checked (space : Space) (sync : Brackets) :=
  validate ref ref (bracketed space sync) (fun _ => false) [read0, read1]

def both : Fence := [.device, .threadgroup]
def localOnly : Fence := [.threadgroup]
def strong : Brackets := ⟨both, both⟩
def weak : Brackets := ⟨localOnly, localOnly⟩

example : checked .device strong = true := by decide
example : checked .device weak = false := by decide
example : checked .threadgroup weak = true := by decide
-- Without a leading bracket, lane 1's zero conflicts with lane 0's writeback.
example : checked .device ⟨[], both⟩ = false := by decide
-- Without a trailing bracket, lane 1 can read before the writeback.
example : checked .device ⟨both, []⟩ = false := by decide

private def place (x : Event) (xs : List Event)
    (tailRuns : List Event → List (List Event)) : List Event → List (List Event)
  | [] => [x :: xs]
  | y :: rest =>
    (tailRuns (y :: rest)).map (x :: ·) ++ (place x xs tailRuns rest).map (y :: ·)

/-- Enumerate every shuffle preserving each lane's program order. -/
def shuffles : List Event → List Event → List (List Event)
  | [] => fun ys => [ys]
  | x :: xs => place x xs (shuffles xs)

/-- Replay independently of the ordering predicate, source extraction and checker.
Record the tag of the observed writer, even for equal-valued stores. -/
def agrees (trace : List Event) : Bool :=
  (replay (fun w => some w.tag) (fun _ => none) trace).all
    (fun pair => pair.2 == some writeBack.tag)

def census (sync : Brackets) : Nat × Nat :=
  let candidates := shuffles [init0, writeBack, read0] [init1, read1]
  let runs := candidates.filter (fun t =>
    decide ((t.map (epoch .device sync)).Pairwise (· ≤ ·)))
  (runs.length, (runs.filter agrees).length)

example : [strong, ⟨[], both⟩, ⟨both, []⟩, weak].map census =
    [(4, 4), (6, 4), (6, 4), (10, 4)] := by decide

-- Single writer, two lanes reading the old cell. Only lane 0 orders its read.
def update := [read0, read1, writeBack]
def sameLane : Order := fun a b => lane1 a == lane1 b && seqOrder update a b
example : raceFree update sameLane = false := by decide
example : validate update update sameLane (fun _ => true) [] = false := by decide
example : (shuffles [read0, writeBack] [read1]).map
    (fun t => (replay (fun _ => 1) (fun _ => 0) t).map Prod.snd) =
    [[0, 1], [0, 0], [0, 0]] := by decide

end Observations.Examples.Barriers
