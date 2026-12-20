import Shape.Placement

/-!
# When does a marked comparison compose?

An intermediate result forgets its marker. Used as an operand it
remembers it. For exact axes, characterize when forwarding is valid
for every incoming consumer, and what intersecting two caps loses.
-/

namespace Shape.Placement

private theorem flip {u v c : Row} (h : accepts u v c) :
    accepts v.reverse u.reverse c.reverse := by
  obtain ⟨g,rfl⟩ := (accepts_iff _ _ _).mp h
  exact (accepts_iff _ _ _).mpr ⟨g.reverse, by simp [List.append_assoc]⟩

def forward (l r u v : Row) : Bool :=
  accepts u v (l ++ [2] ++ r) && accepts u v (l ++ [3] ++ r)

theorem forward_iff (l r u v : Row) :
    forward l r u v ↔ (∃ x, l = u ++ x) ∧ ∃ y, r = y ++ v := by
  constructor
  · intro h
    simp only [forward, Bool.and_eq_true] at h
    obtain ⟨a,b⟩ := h
    refine ⟨prefix_of_probes a b, ?_⟩
    have rev (d : Nat) (ok : accepts u v (l ++ [d] ++ r)) :
        accepts v.reverse u.reverse (r.reverse ++ [d] ++ l.reverse) := by
      simpa [List.append_assoc] using flip ok
    obtain ⟨y, eq⟩ := prefix_of_probes (rev 2 a) (rev 3 b)
    exact ⟨y.reverse, by simpa using congrArg List.reverse eq⟩
  · rintro ⟨⟨x,rfl⟩,⟨y,rfl⟩⟩
    simp only [forward, Bool.and_eq_true]
    exact ⟨(accepts_iff _ _ _).mpr ⟨x ++ [2] ++ y, by simp [List.append_assoc]⟩,
      (accepts_iff _ _ _).mpr ⟨x ++ [3] ++ y, by simp [List.append_assoc]⟩⟩

theorem safe_iff (l r u v : Row) :
    (∀ c, accepts l r c → accepts u v c) ↔ forward l r u v := by
  constructor
  · intro safe
    simp only [forward, Bool.and_eq_true]
    exact ⟨safe _ ((accepts_iff _ _ _).mpr ⟨[2],rfl⟩),
      safe _ ((accepts_iff _ _ _).mpr ⟨[3],rfl⟩)⟩
  · intro h c ok
    obtain ⟨⟨x,rfl⟩,⟨y,rfl⟩⟩ := (forward_iff _ _ _ _).mp h
    obtain ⟨g,rfl⟩ := (accepts_iff _ _ _).mp ok
    exact (accepts_iff _ _ _).mpr ⟨x ++ g ++ y, by simp [List.append_assoc]⟩

/-- Taking independent flank minima preserves the rank cap exactly
when one pair of flank lengths bounds the other componentwise. -/
theorem cap_iff (l r u v : Nat) :
    min l u + min r v = min (l+r) (u+v) ↔
      (l ≤ u ∧ r ≤ v) ∨ (u ≤ l ∧ v ≤ r) := by omega

/-- Equal flat lengths make every position between the two markers
unavailable to the merged cap, however the literal axes are chosen. -/
theorem lost (n a b : Nat) (lo : a ≤ b) (hi : b ≤ n) :
    min a b + min (n-a) (n-b) + (b-a) = n := by omega

example : accepts [2] [] [2,9] ∧ accepts [] [2] [2] ∧ ¬ accepts [] [2] [2,9] := by decide
example : ¬ forward [2] [] [] [2] := by decide

#print axioms safe_iff
#print axioms forward_iff
#print axioms cap_iff
#print axioms lost

end Shape.Placement
