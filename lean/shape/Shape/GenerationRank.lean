import Shape.Generation
import Shape.Preflight

/-!
# Applying the signed rank preflight to a generated store

Both marked and flat equations imply equal total lengths. The relaxation
forgets the marker equation and all axis comparisons. We number the holes
directly from the syntax so repeated occurrences share a rank.
-/

namespace Shape.GenerationRank

open Binding Rank.Preflight

variable {A D R : Type}

def size (r : R → Nat) (t : Term A D R) :=
  (t.hole.map r).getD 0 + (t.left.length + t.right.length)

def requiresRank (r : R → Nat) : Constraint A D R → Prop
  | .same .. | .below .. => True
  | .flat t u | .marked t u => size r t = size r u
  | .fits t u => size r u ≤ size r t

def ranks (cs : Store A D R) (r : R → Nat) := ∀ c ∈ cs, requiresRank r c

def lengths (g : Val A D R) := fun x => (g.row x).flat.length

private theorem size_eval (g : Val A D R) (t : Term A D R) :
    size (lengths g) t = (t.eval g).flat.length := by
  obtain ⟨_, _ | _, _⟩ := t <;> simp [size, lengths, Term.eval, Row.flat] <;> omega

theorem necessary {g : Val A D R} {cs : Store A D R} (ok : Models g cs) :
    ranks cs (lengths g) := by
  intro c mem
  have p := ok c mem
  cases c <;> simp only [Constraint.holds] at p <;> simp only [requiresRank, size_eval]
  · rw [p]
  · simpa only [Row.flat, List.length_append] using p.1
  · rw [p]

private def side (idx : R → Nat) (t : Term A D R) : Side :=
  ⟨t.hole.map idx, t.left.length, t.right.length⟩

private def jobs (idx : R → Nat) : Constraint A D R → List Input
  | .same .. | .below .. => []
  | .flat t u | .marked t u => [⟨side idx t, side idx u, true⟩]
  | .fits t u => [⟨side idx t, side idx u, false⟩]

private theorem side_rank (idx : R → Nat) (r : Nat → Nat) (t : Term A D R) :
    (side idx t).row.rank r = size (r ∘ idx) t := by
  obtain ⟨_, _ | _, _⟩ := t <;>
    simp [size, side, Side.row, Rank.Deferred.Row.rank, Rank.Deferred.Head.rank,
      Rank.Deferred.Row.width]

private theorem valid_iff (cs : Store A D R) (idx : R → Nat) (r : Nat → Nat) :
    (start (cs.flatMap (jobs idx)) 0).Valid r ↔ ranks cs (r ∘ idx) := by
  simp only [Rank.Deferred.State.Valid, Rank.Deferred.State.jobs, start, List.append_nil,
    List.forall_mem_map, List.forall_mem_flatMap, ranks]
  apply forall_congr'
  intro c
  apply forall_congr'
  intro _
  cases c <;> simp [jobs, Input.job, Rank.Deferred.Job.Holds, requiresRank, side_rank] <;> omega

variable [DecidableEq R]

def index (cs : Store A D R) (x : R) := (cs.flatMap Decision.holes).idxOf x

def inputs (cs : Store A D R) := cs.flatMap (jobs (index cs))

def check (cs : Store A D R) := Rank.Check.accepts (graph (inputs cs))

private def encode (cs : Store A D R) (r : R → Nat) (i : Nat) : Nat :=
  ((cs.flatMap Decision.holes)[i]?.map r).getD 0

private theorem encode_eq {cs : Store A D R} {x : R}
    (h : x ∈ cs.flatMap Decision.holes) (r : R → Nat) :
    encode cs r (index cs x) = r x := by
  have lt := List.idxOf_lt_length_iff.mpr h
  simp only [index, encode, List.getElem?_eq_getElem lt, List.getElem_idxOf lt,
    Option.map_some, Option.getD_some]

private theorem encode_size {cs : Store A D R} (r : R → Nat) (t : Term A D R)
    (sub : ∀ x ∈ t.hole.toList, x ∈ cs.flatMap Decision.holes) :
    size (encode cs r ∘ index cs) t = size r t := by
  unfold size
  cases h : t.hole with
  | none => rfl
  | some x => simp [encode_eq (sub x (by simp [h])) r]

private theorem encode_valid {cs : Store A D R} {r : R → Nat} (ok : ranks cs r) :
    (start (inputs cs) 0).Valid (encode cs r) := by
  apply (valid_iff ..).mpr
  intro c mem
  have sub : ∀ x ∈ Decision.holes c, x ∈ cs.flatMap Decision.holes :=
    fun x hx => List.mem_flatMap.mpr ⟨c, mem, hx⟩
  have p := ok c mem
  cases c <;> simp only [requiresRank, Decision.holes, List.forall_mem_append] at sub p ⊢
  all_goals rw [encode_size r _ sub.1, encode_size r _ sub.2]; exact p

theorem witness_ranks {cs : Store A D R} (yes : check cs = true) :
    ranks cs (witness (inputs cs) ∘ index cs) :=
  (valid_iff cs (index cs) _).mp (checked yes 0)

theorem check_iff (cs : Store A D R) :
    check cs = true ↔ ∃ r, ranks cs r := by
  constructor
  · intro yes
    exact ⟨_, witness_ranks yes⟩
  · rintro ⟨r, ok⟩
    exact (least_witness (encode_valid ok)).1

theorem source_requires (s : Generation.Layout A D R) (i : Nat)
    (g : Val A D R) (ops : List Generation.Op) (ok : Generation.acceptsGraph (Generation.read s g) ops) :
    check (Generation.generate s i ops) = true := by
  obtain ⟨_, _, h⟩ := (Generation.generate_iff s i g ops).mpr ok
  exact (check_iff _).mpr ⟨_, necessary h⟩

/-- The preflight witness lower-bounds the length of every actual
binding of a name in the store. It need not itself be realizable. -/
theorem lower_bound {g : Val A D R} {cs : Store A D R} (ok : Models g cs)
    {x : R} (h : x ∈ cs.flatMap Decision.holes) :
    witness (inputs cs) (index cs x) ≤ (g.row x).flat.length := by
  have le := (least_witness (encode_valid (necessary ok))).2 (index cs x)
  rwa [encode_eq h] at le

open Generation (generate)
open Generation.Example (first second identity)

/-- A positive result on the Lean signed preflight despite a
contradiction between two clients of one common source row. -/
theorem false_positive :
    let cs := generate Generation.Example.graph 0 [identity, first, second]
    check cs = true ∧
    witness (inputs cs) (index cs (.inl ())) = 2 ∧
    witness (inputs cs) (index cs (.inr (0, 0))) = 2 ∧
    ¬ ∃ h, Models h cs := by
  exact ⟨by decide, by decide, by decide, Generation.Example.incompatible⟩

/-- gh-ocannl-2978 as an annotated graph. The two output constraints
are [2]a ≼ b[2,2] and [2]b ≼ a[2]. A second leading 2 in the last
result changes the rank verdict. -/
private def shifted (extra : Bool) : Generation.Layout Generation.Example.Atom Empty Bool :=
  let two := Sum.inr (Generation.Example.d 2)
  fun x k => match x, k with
    | 0, .output => ⟨[two], some false, []⟩
    | 1, .output => ⟨[], some true, [two, two]⟩
    | 2, .output => ⟨if extra then [two, two] else [two], some true, []⟩
    | 3, .output => ⟨[], some false, [two]⟩
    | _, _ => ⟨[], none, []⟩

theorem shifted_cycle :
    let ops := [Generation.Op.point 0 [1], .point 2 [3]]
    let ok : Val Generation.Example.Atom Empty Bool :=
      ⟨Empty.elim, fun b => if b then ⟨[], []⟩ else ⟨[Generation.Example.d 2], []⟩⟩
    check (generate (shifted false) 0 ops) = false ∧
    check (generate (shifted true) 0 ops) = true ∧
    Decision.replay (Generation.pack ok Generation.Example.witness)
      (generate (shifted true) 0 ops) = true := by
  decide

#print axioms check_iff
#print axioms source_requires
#print axioms lower_bound
#print axioms false_positive
#print axioms shifted_cycle

end Shape.GenerationRank
