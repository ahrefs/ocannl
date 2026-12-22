import Shape.Attention

/-!
# The two sharp attention ranks

The two solutions differ only in their marked batch rows. Prove the
common work once, including all input and output comparisons, both
reductions, local specs, weight parameters and the final residual.
-/

namespace Shape.Attention

open Binding Generation Port

variable {k : Nat}

private def lead (w : Axes) : Row Atom := ⟨[], w⟩

/-- Data that vary between the two assignments. The final axis of
the weights is 3 in both witnesses, unlike in the lower bounds. -/
private structure Plan (k : Nat) where
  front : Axes
  hinge : Row Atom
  projection : Row Atom
  result : Axes
  hingeEq : hinge.flat = X k
  projectEq : projection.flat = front ++ [d 3]
  sourceFits : accepts (lead (front ++ [d 3])) ⟨S k, []⟩
  divideFits : accepts (lead (front ++ [d 3])) hinge
  skipFits : accepts (lead result) ⟨X k, []⟩
  addFits : accepts (lead result) projection

private def assign (p : Plan k) : Assignment
  | x => tensor ⟨X k, []⟩ [] [d 8]
  | source => tensor ⟨S k, []⟩ [] [d 8]
  | scalar | scale => tensor (lead []) [] [none]
  | wq | wk => tensor (lead []) [d 8] [d 2, d 4]
  | wv => tensor (lead []) [d 8] [d 2, d 3]
  | wo => tensor (lead []) [d 2, d 3] [d 8]
  | query | key => tensor (lead (X k)) [] [d 2, d 4]
  | value | context => tensor (lead (p.front ++ [d 3])) [] [d 2, d 3]
  | scores | scaled | centered => tensor (lead (X k)) [d 3] [d 2]
  | maxima => tensor (lead (X k)) [none] [d 2]
  | exponential => tensor p.hinge [d 3] [d 2]
  | total => tensor p.hinge [none] [d 2]
  | weights => tensor (lead (p.front ++ [d 3])) [d 3] [d 2]
  | projected => tensor p.projection [] [d 8]
  | residual => tensor (lead p.result) [] [d 8]
  | _ => tensor (lead []) [] []

private def contract (front : Axes) (width : Option Atom) : Labels Atom :=
  ⟨(fun | 0 | 1 => d 3 | 2 => d 2 | _ => width),
   (fun | 0 => lead front | _ => lead [])⟩

private def reduce (k : Nat) : Labels Atom :=
  ⟨(fun | 0 => d 3 | _ => none), (fun | 0 => lead (X k) | _ => lead [d 2])⟩

private theorem same {a b : Row Atom} (h : a.flat = b.flat) : accepts a b :=
  Contiguous.insert [] (by simpa [Row.flat] using h)

private theorem empty (a : Row Atom) : accepts a ⟨[], []⟩ :=
  Contiguous.insert a.flat (by simp)

/-- A finite list of edges is easier to read in proof goals. -/
private theorem allPorts (P : Port → Prop) :
    (∀ i, P i) ↔ P batch ∧ P input ∧ P output :=
  ⟨fun h => ⟨h batch, h input, h output⟩, by
    rintro ⟨a, b, c⟩ (_ | _ | _) <;> assumption⟩

private theorem planValid (p : Plan k) : Solution k (assign p) := by
  refine ⟨⟨rfl, rfl, rfl, ?_, rfl, ⟨d 2, rfl⟩⟩, ?_⟩
  · simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
    exact ⟨rfl, rfl, rfl, rfl⟩
  simp only [acceptsGraph, graph, List.forall_mem_cons, List.not_mem_nil, false_implies,
    implies_true, and_true]
  have tail : d 2 :: (List.replicate k (d 3) ++ [d 3]) = X k := by
    rw [X, List.replicate_succ']
  have hx : accepts (lead (X k)) ⟨X k, []⟩ := same (by simp [lead, Row.flat])
  have hinge : p.hinge.left ++ p.hinge.right = X k := p.hingeEq
  let anyLabels := reduce k
  refine ⟨⟨anyLabels, ?_⟩, ⟨anyLabels, ?_⟩, ⟨anyLabels, ?_⟩,
    ⟨contract (d 2 :: List.replicate k (d 3)) (d 4), ?_⟩, ⟨anyLabels, ?_⟩, ⟨anyLabels, ?_⟩,
    ⟨reduce k, ?_⟩, ⟨anyLabels, ?_⟩, ⟨anyLabels, ?_⟩, ⟨reduce k, ?_⟩, ⟨anyLabels, ?_⟩,
    ⟨contract p.front (d 3), ?_⟩, ⟨anyLabels, ?_⟩, ⟨anyLabels, ?_⟩⟩
  all_goals
    simp [scoreOp, contextOp, valid, allPorts, assign, tensor, word, hd, th, lead, Row.flat,
      reduce, reduced, contract, hinge, tail]
    repeat' first
      | apply And.intro
      | exact hx
      | exact p.sourceFits
      | exact p.divideFits
      | exact p.skipFits
      | exact p.addFits
      | exact empty _
      | exact same rfl
      | exact same p.hingeEq
      | exact same p.projectEq
      | exact show accepts (lead [d 3]) (lead [none]) from ⟨0, Or.inl rfl, trivial⟩
      | exact show accepts (lead [d 2]) (lead [none]) from ⟨0, Or.inl rfl, trivial⟩

/-- Put the marker after the first 2 on both sides of the division
and on the projection. The residual inserts the threes a second time. -/
private def interior (k : Nat) : Plan k where
  front := d 2 :: d 5 :: List.replicate k (d 3)
  hinge := ⟨[d 2], List.replicate (k+1) (d 3)⟩
  projection := ⟨[d 2], d 5 :: List.replicate (k+1) (d 3)⟩
  result := X k ++ d 5 :: List.replicate (k+1) (d 3)
  hingeEq := rfl
  projectEq := by simp [Row.flat, List.replicate_succ']
  sourceFits := same (by simp [Row.flat, lead, S, List.replicate_succ'])
  divideFits := Contiguous.insert [d 5] (by simp [Row.flat, lead, List.replicate_succ'])
  skipFits := Contiguous.insert (d 5 :: List.replicate (k+1) (d 3)) (by simp [Row.flat, lead])
  addFits := Contiguous.insert (List.replicate (k+1) (d 3)) rfl

/-- Insert S before X on division and X before S X on addition.
Every inferred marker is leading. -/
private def outer (k : Nat) : Plan k where
  front := S k ++ d 2 :: List.replicate k (d 3)
  hinge := lead (X k)
  projection := lead (S k ++ X k)
  result := X k ++ S k ++ X k
  hingeEq := rfl
  projectEq := by simp [Row.flat, lead, X, List.replicate_succ']
  sourceFits := Contiguous.insert (X k) (by simp [Row.flat, lead, X, List.replicate_succ'])
  divideFits := Contiguous.insert (S k) (by simp [Row.flat, lead, X, List.replicate_succ'])
  skipFits := Contiguous.insert (S k ++ X k) (by simp [Row.flat, lead])
  addFits := Contiguous.insert (X k) (by simp [Row.flat, lead])

private theorem outerEnds (k : Nat) : Endpoints (assign (outer k)) := by
  intro v _ p
  unfold assign
  split <;> cases p <;> simp [Contiguous.Endpoint, tensor, lead, outer]

/-- Both assignments are explicit functions, with no search for ranks. -/
def withInterior (k : Nat) : Assignment := assign (interior k)
def withEndpoints (k : Nat) : Assignment := assign (outer k)

theorem interiorWitness (k : Nat) :
    Solution k (withInterior k) ∧ rank (withInterior k) = k + 2 + 1 := by
  refine ⟨planValid _, ?_⟩
  simp [rank, withInterior, assign, tensor, lead, Row.flat, interior]

theorem endpointWitness (k : Nat) :
    Solution k (withEndpoints k) ∧ Endpoints (withEndpoints k) ∧
      rank (withEndpoints k) = 2 * (k + 2) + 1 := by
  refine ⟨planValid _, outerEnds k, ?_⟩
  simp [rank, withEndpoints, assign, tensor, lead, Row.flat, outer, S]
  omega

/-- A minimum is both attained and a lower bound over *all* assignments. -/
def Minimum (P : Assignment → Prop) (r : Nat) : Prop :=
  (∃ t, P t ∧ rank t = r) ∧ ∀ t, P t → r ≤ rank t

/-- Simultaneous sharp bounds for every input rank n ≥ 2. -/
theorem separation (n : Nat) (hn : 2 ≤ n) :
    Minimum (Solution (n - 2)) (n + 1) ∧
    Minimum (fun t => Solution (n - 2) t ∧ Endpoints t) (2 * n + 1) := by
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 2 := ⟨n - 2, by omega⟩
  rw [Nat.add_sub_cancel]
  obtain ⟨ok, ends, eq⟩ := endpointWitness k
  exact ⟨⟨⟨withInterior k, interiorWitness k⟩, fun _ h => lower h⟩,
    ⟨⟨withEndpoints k, ⟨ok, ends⟩, eq⟩, fun _ h => endpointLower h.1 h.2⟩⟩

#print axioms interiorWitness
#print axioms endpointWitness
#print axioms separation

end Shape.Attention
