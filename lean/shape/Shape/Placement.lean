import Std

/-!
# Which placements survive a list of consumers?

One operand with a known **flat** row may be used at multiple larger
ranks. For this fragment the operand's explicit axes are exact (no
broadcastable singleton or basis variable). Its marker permits a block
of arbitrary extra axes. All consumers must use the same placement.
-/

namespace Shape.Placement

abbrev Row := List Nat

/-- Align the explicit prefix and suffix and leave the intervening gap free. -/
def accepts (left right consumer : Row) : Bool :=
  decide (left.length + right.length ≤ consumer.length) &&
    consumer.take left.length == left &&
    consumer.drop (consumer.length - right.length) == right

theorem accepts_iff (l r c : Row) :
    accepts l r c ↔ ∃ gap : Row, c = l ++ gap ++ r := by
  simp only [accepts, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
  constructor
  · rintro ⟨⟨length, prefixEq⟩, suffixEq⟩
    refine ⟨(c.take (c.length - r.length)).drop l.length, ?_⟩
    have left : (c.take (c.length - r.length)).take l.length = l := by
      rw [List.take_take, Nat.min_eq_left (by omega), prefixEq]
    calc
      c = c.take (c.length - r.length) ++ r := by
        exact (List.take_append_drop (c.length - r.length) c).symm.trans
          (congrArg (c.take (c.length - r.length) ++ ·) suffixEq)
      _ = _ := by
        have split := List.take_append_drop l.length (c.take (c.length - r.length))
        rw [left] at split
        rw [split]
  · rintro ⟨gap,rfl⟩
    refine ⟨⟨by simp, by simp [List.append_assoc]⟩, ?_⟩
    rw [List.length_append, Nat.add_sub_cancel, List.drop_left]

def positions (flat : Row) (uses : List Row) : List Nat :=
  (List.range (flat.length + 1)).filter fun i =>
    uses.all (accepts (flat.take i) (flat.drop i))

theorem positions_iff (flat : Row) (uses : List Row) (i : Nat) :
    i ∈ positions flat uses ↔ ∃ l r : Row, flat = l ++ r ∧ i = l.length ∧
      ∀ c ∈ uses, ∃ gap : Row, c = l ++ gap ++ r := by
  simp only [positions, List.mem_filter, List.mem_range, List.all_eq_true, accepts_iff]
  constructor
  · rintro ⟨le, ok⟩
    exact ⟨_, _, (List.take_append_drop i flat).symm, by simp [List.length_take]; omega, ok⟩
  · rintro ⟨l,r,rfl,rfl,ok⟩
    simpa using And.intro (show l.length < (l ++ r).length + 1 by simp; omega) ok

/-- A prefix requirement must stop before the first marker.
Otherwise its next entry would have to equal both 2 and 3. -/
theorem prefix_of_probes {l r u v : Row}
    (a : accepts u v (l ++ [2] ++ r)) (b : accepts u v (l ++ [3] ++ r)) :
    ∃ x : Row, l = u ++ x := by
  have read (d : Nat) (h : accepts u v (l ++ [d] ++ r)) (long : l.length < u.length) :
      some d = u[l.length]? := by
    obtain ⟨gap, eq⟩ := (accepts_iff _ _ _).mp h
    simp only [List.append_assoc] at eq
    have atIndex := congrArg (fun c : Row => c[l.length]?) eq
    change (l ++ ([d] ++ r))[l.length]? = (u ++ (gap ++ v))[l.length]? at atIndex
    rw [List.getElem?_append_right (Nat.le_refl _), List.getElem?_append_left long] at atIndex
    simpa using atIndex
  have le : u.length ≤ l.length := by
    apply Nat.le_of_not_gt
    intro long
    have := (read 2 a long).trans (read 3 b long).symm
    contradiction
  simp only [accepts, Bool.and_eq_true, beq_iff_eq] at a
  have eq := a.1.2
  rw [List.append_assoc, List.take_append_of_le_length le] at eq
  exact ⟨l.drop u.length, by rw [← eq, List.length_take, Nat.min_eq_left le, List.take_append_drop]⟩

private theorem prefix_bound {l r u v : Row}
    (h : ∀ c, accepts l r c → accepts u v c) : u.length ≤ l.length := by
  obtain ⟨x,rfl⟩ := prefix_of_probes
    (h _ ((accepts_iff l r _).mpr ⟨[2], rfl⟩))
    (h _ ((accepts_iff l r _).mpr ⟨[3], rfl⟩))
  simp

/-- The shortest accepted consumer has exactly the flat content.
Agreement on all larger consumers also recovers the marker. -/
theorem observable_eq_iff (l r u v : Row) :
    (∀ c, accepts l r c ↔ accepts u v c) ↔ l = u ∧ r = v := by
  constructor
  · intro h
    have le := prefix_bound fun c => (h c).mp
    have ge := prefix_bound fun c => (h c).mpr
    have self (a b : Row) : accepts a b (a ++ b) :=
      (accepts_iff _ _ _).mpr ⟨[], by simp⟩
    obtain ⟨g, hg⟩ := (accepts_iff _ _ _).mp ((h _).mp (self l r))
    obtain ⟨k, hk⟩ := (accepts_iff _ _ _).mp ((h _).mpr (self u v))
    have empty : g = [] := by
      have len₁ := congrArg List.length hg
      have len₂ := congrArg List.length hk
      simp only [List.length_append] at len₁ len₂
      exact List.eq_nil_of_length_eq_zero (by omega)
    rw [empty, List.append_nil] at hg
    exact List.append_inj hg (Nat.le_antisymm ge le)
  · rintro ⟨rfl, rfl⟩ c
    exact Iff.rfl

-- Flat identity followed by a consumer requiring an internal broadcast.
-- The left-edge policy would select 0. A second use can preclude either choice.
#guard positions [3,5] [[3,9,5]] == [1]
#guard positions [3,5] [[9,3,5]] == [0]
#guard positions [3,5] [[3,9,5], [9,3,5]] == []
#guard positions [3,5] [[3,5]] == [0,1,2]
#guard positions [3,5] [[3]] == []

#print axioms positions_iff
#print axioms observable_eq_iff

end Shape.Placement
