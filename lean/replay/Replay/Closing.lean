import Replay.Instantiate

/-! Exact readback of demanded sizes at a closing boundary. -/

namespace Replay

/-- Eliminate variables while carrying a query through the same substitutions.
    Only meaningful for consistent inputs. -/
def resolve : System → Atom → Option Nat
  | [], .dim n => some n
  | [], .var _ => none
  | (.var x, b) :: cs, a => resolve (substSystem x b cs) (replace x b a)
  | (.dim n, .var x) :: cs, a =>
    resolve (substSystem x (.dim n) cs) (replace x (.dim n) a)
  | (.dim _, .dim _) :: cs, a => resolve cs a
termination_by cs _ => cs.length
decreasing_by all_goals simp [substSystem]

/-- A size is possible when some complete assignment gives it to the query. -/
def Admits (cs : System) (a : Atom) (n : Nat) :=
  ∃ ρ, Solves ρ cs ∧ value ρ a = n

theorem admits_subst (x : Var) (b : Atom) (cs : System) (a : Atom) (n : Nat) :
    Admits ((.var x, b) :: cs) a n ↔
      Admits (substSystem x b cs) (replace x b a) n := by
  simp only [Admits, solves_cons, solves_subst, value_replace]
  constructor
  · rintro ⟨ρ, ⟨eq, h⟩, e⟩
    have id : patch ρ x b = ρ := by
      funext y
      change ρ x = value ρ b at eq
      by_cases yes : y = x <;> simp [patch, yes, eq]
    exact ⟨ρ, by rwa [id], by rwa [id]⟩
  · rintro ⟨ρ, h, e⟩
    refine ⟨patch ρ x b, ⟨?_, h⟩, e⟩
    cases b with
    | dim => simp [value, patch]
    | var y => by_cases yes : y = x <;> simp [value, patch, yes]

/-- The possible sizes are either a singleton or *all* naturals.
    The latter case explains exactly why a required axis cannot be read. -/
theorem resolve_exact (cs : System) (a : Atom) (ok : consistent cs = true) (n : Nat) :
    Admits cs a n ↔ resolve cs a = none ∨ resolve cs a = some n := by
  have sub (x : Var) (b : Atom) (tail : System) (sat : consistent ((.var x,b)::tail) = true) :
      consistent (substSystem x b tail) = true := by
    obtain ⟨ρ, h⟩ := (consistent_iff _).mp sat
    obtain ⟨τ, h', _⟩ := (admits_subst x b tail a (value ρ a)).mp ⟨ρ, h, rfl⟩
    exact (consistent_iff _).mpr ⟨τ,h'⟩
  fun_induction resolve cs a with
  | case1 => simp [Admits, Solves, value]
  | case2 x =>
    simp only [Admits, value, true_or, iff_true]
    exact ⟨fun _ => n, by simp [Solves], rfl⟩
  | case3 x b tail a ih =>
    rw [admits_subst]
    exact ih (sub x b tail ok)
  | case4 k x tail a ih =>
    have swap : Equivalent ((.dim k,.var x)::tail) ((.var x,.dim k)::tail) := by
      intro ρ
      simp [eq_comm]
    rw [show Admits ((.dim k,.var x)::tail) a n ↔ Admits ((.var x,.dim k)::tail) a n
        from exists_congr (fun ρ => and_congr (swap ρ) Iff.rfl),
      admits_subst]
    exact ih (sub x (.dim k) tail (swap.consistency.symm.trans ok))
  | case5 k l tail a ih =>
    obtain ⟨ρ, h⟩ := (consistent_iff _).mp ok
    obtain ⟨e,h'⟩ := (solves_cons ..).mp h
    change k = l at e
    subst l
    refine Iff.trans ?_ (ih ((consistent_iff _).mpr ⟨ρ,h'⟩))
    simp [Admits]

theorem resolve_unique (cs : System) (a : Atom) (ok : consistent cs = true) (n : Nat) :
    resolve cs a = some n ↔ ∀ ρ, Solves ρ cs → value ρ a = n := by
  constructor
  · intro h ρ sat
    have admits := (resolve_exact cs a ok (value ρ a)).mp ⟨ρ,sat,rfl⟩
    simpa [h, eq_comm] using admits
  · intro unique
    cases e : resolve cs a with
    | some m =>
      obtain ⟨ρ,h,eq⟩ := (resolve_exact cs a ok m).mpr (.inr e)
      rw [← eq, unique ρ h]
    | none =>
      obtain ⟨ρ,h,eq⟩ := (resolve_exact cs a ok (n+1)).mpr (.inl e)
      rw [unique ρ h] at eq
      omega

/-- A closing policy for externally required dimensions. There is no size
    default. The caller supplies the list of axes it wants to publish. -/
def close (cs : System) (required : List Atom) : Option (List Nat) :=
  if consistent cs then required.mapM (resolve cs) else none

theorem close_exact (cs : System) (required : List Atom) (dims : List Nat) :
    close cs required = some dims ↔
      consistent cs = true ∧ ∀ ρ, Solves ρ cs → required.map (value ρ) = dims := by
  unfold close
  split
  · rename_i ok
    simp only [ok, true_and]
    obtain ⟨σ, sat⟩ := (consistent_iff _).mp ok
    induction required generalizing dims with
    | nil =>
      cases dims with
      | nil => simp
      | cons => simp; exact ⟨σ, sat⟩
    | cons a as ih =>
      cases dims with
      | nil => simp [List.mapM_cons, Option.bind_eq_some_iff]; exact ⟨σ, sat⟩
      | cons d ds =>
        simp [List.mapM_cons, Option.bind_eq_some_iff, ih, resolve_unique cs a ok,
          forall_and]
  · rename_i bad; simp [bad]

theorem Equivalent.close_eq {cs ds : System} (h : Equivalent cs ds) (required : List Atom) :
    close cs required = close ds required := by
  apply Option.ext
  intro dims
  rw [close_exact, close_exact, h.consistency]
  exact and_congr Iff.rfl (forall_congr' fun ρ => imp_congr (h ρ) Iff.rfl)

example : close [(.var (.result 0), .var (.param 0))] [.var (.result 0)] = none := by
  decide +kernel

example : close [(.var (.result 0), .var (.param 0)), (.var (.param 0), .dim 7)]
    [.var (.result 0), .var (.param 0)] = some [7,7] := by decide +kernel

#print axioms resolve_exact
#print axioms resolve_unique
#print axioms close_exact
#print axioms Equivalent.close_eq

end Replay
