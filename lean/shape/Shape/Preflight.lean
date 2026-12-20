import Shape.RankCheck
import Shape.DeferredQueue

/-!
# A rank-checked entry point for the deferred worklist

Initial rows have a closed middle or an original name. Only a worklist
step can introduce a cache name. The checker ignores dimensions and keeps
both directions of an equality, even when the flanks cross.
-/

namespace Shape.Rank.Preflight
open Deferred Check

structure Side where
  v : Vertex
  leading : Nat
  trailing : Nat
  deriving Repr

structure Input where
  lhs : Side
  rhs : Side
  equality : Bool := false
  deriving Repr

def Side.row (s : Side) : Row :=
  ⟨s.v.elim Head.closed Head.root, s.leading, s.trailing⟩

def Input.job (j : Input) : Job := ⟨j.lhs.row, j.rhs.row, j.equality⟩

def edge (a b : Side) : Edge := ⟨a.v, a.row.width, b.v, b.row.width⟩

def Input.edges (j : Input) : List Edge :=
  edge j.lhs j.rhs :: if j.equality then [edge j.rhs j.lhs] else []

def graph (xs : List Input) := xs.flatMap Input.edges

def start (xs : List Input) (passes : Nat) : State := ⟨xs.map Input.job, [], passes⟩

def witness (xs : List Input) (i : Nat) := candidate (graph xs) (some i)

private theorem read_side (s : Side) (r : Values) (zero : r none = 0) :
    s.row.rank (fun i => r (some i)) = r s.v + s.row.width := by
  rcases s with ⟨_ | v, l, t⟩ <;> simp [Side.row, Row.rank, Head.rank, zero]

private theorem transport (j : Input) (r : Values) (zero : r none = 0) :
    (∀ e ∈ j.edges, e.Holds r) ↔ j.job.Holds (fun i => r (some i)) := by
  simp only [Input.job, Job.Holds, read_side _ _ zero]
  cases h : j.equality <;>
    simp [Input.edges, h, edge, Edge.Holds] <;> omega

theorem correspondence (xs : List Input) (passes : Nat) (r : Values) (zero : r none = 0) :
    Model (graph xs) r ↔ (start xs passes).Valid (fun i => r (some i)) := by
  simp only [Model, zero, true_and, graph, List.mem_flatMap, State.Valid, State.jobs,
    start, List.append_nil, List.mem_map]
  constructor
  · rintro h _ ⟨j, m, rfl⟩
    exact (transport j r zero).mp (fun _ he => h _ ⟨j, m, he⟩)
  · rintro h _ ⟨j, m, he⟩
    exact (transport j r zero).mpr (h _ ⟨j, m, rfl⟩) _ he

theorem checked {xs : List Input} (yes : accepts (graph xs) = true) (passes : Nat) :
    (start xs passes).Valid (witness xs) := by
  obtain ⟨_, ok⟩ := (accepts_iff _).mp yes
  have h := complete ok
  exact (correspondence _ _ _ h.1).mp h

theorem least_witness {xs : List Input} {passes : Nat} {R : Nat → Nat}
    (ok : (start xs passes).Valid R) :
    accepts (graph xs) = true ∧ ∀ i, witness xs i ≤ R i := by
  let r : Values := fun i => i.elim 0 R
  have m := (correspondence xs passes r rfl).mpr ok
  exact ⟨(accepts_iff _).mpr ⟨r, m⟩, fun i => least m _ (some i)⟩

/-- An inconsistent input is rejected before the first inspection.
An accepted input gets computable bounds on exposure and all steps. -/
theorem dichotomy (xs : List Input) (passes : Nat) :
    let s := start xs passes
    let R := witness xs
    if accepts (graph xs) then
      s.Valid R ∧ Acc (fun t s => ∃ k, Step s t k) s ∧
      ∀ {u n d}, Run s u n d → d ≤ charge R s.jobs ∧ n ≤ s.ticks R
    else ¬ ∃ r, s.Valid r := by
  dsimp only
  split
  · rename_i h
    have ok := checked h passes
    exact ⟨ok, terminates ok, fun run => bounds ok run⟩
  · rename_i h
    rintro ⟨_, ok⟩
    exact h (least_witness ok).1

-- The shifted cycle in gh-ocannl-2978, and its satisfiable neighbour.
private def shifted (extra : Nat) : List Input :=
  [⟨⟨some 0, 1, 0⟩, ⟨some 1, 0, 2⟩, false⟩,
   ⟨⟨some 1, 1 + extra, 0⟩, ⟨some 0, 0, 1⟩, false⟩]

example : accepts (graph (shifted 0)) = false := by decide
example : accepts (graph (shifted 1)) = true := by decide
example : [witness (shifted 1) 0, witness (shifted 1) 1] = [1, 0] := by decide

-- Crossing siblings share a left variable but spend two occurrences' credit.
private def crossed : List Input :=
  [⟨⟨some 0, 0, 0⟩, ⟨some 1, 0, 1⟩, false⟩,
   ⟨⟨some 0, 0, 0⟩, ⟨some 2, 1, 0⟩, false⟩]

example : accepts (graph crossed) = true := by decide
example : charge (witness crossed) (start crossed 0).jobs = 2 := by decide

#print axioms correspondence
#print axioms least_witness
#print axioms dichotomy

end Shape.Rank.Preflight
