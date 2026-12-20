import Replay.Instantiate

/-! A small language for the axis effects of identities and contractions.
    The type index counts local axes already bound, oldest first. -/

namespace Replay.Surface

inductive Axis (n : Nat)
  | arg (i : Nat)
  | param (i : Nat)
  | fixed (size : Nat)
  | localAxis (slot : Fin n)

def Axis.atom {n : Nat} : Axis n → Atom
  | .arg i => .var (.arg i)
  | .param i => .var (.param i)
  | .fixed d => .dim d
  | .localAxis i => .var (.tmp i.val)

/-- `copy` introduces a new axis and optionally ties it to a caller's capture.
    `contract` consumes two axes at equal sizes. The next expression describes
    the surviving axes, of which this fragment returns one. -/
inductive Body : Nat → Type
  | yield {n} (src : Axis n) : Body n
  | contract {n} (left right : Axis n) (rest : Body n) : Body n
  | copy {n} (src : Axis n) (capture : Option Nat) (rest : Body (n+1)) : Body n

def target (n : Nat) : Option Nat → Atom
  | some i => .var (.capture i)
  | none => .var (.tmp n)

/-- Interpret the body on concrete inputs and a proposed assignment of
    shared axes. Each copy overwrites a previously inaccessible slot. -/
def eval {n : Nat} (ρ : Env) : Body n → Option Nat
  | .yield src => some (value ρ src.atom)
  | .contract a b rest =>
    if value ρ a.atom = value ρ b.atom then eval ρ rest else none
  | .copy a cap rest =>
    let σ := patch ρ (.tmp n) a.atom
    if value σ (target n cap) = value ρ a.atom then eval σ rest else none

/-- Emit constraints without consulting the caller or executing the body. -/
def emit {n : Nat} : Body n → System
  | .yield a => [(.var (.result 0), a.atom)]
  | .contract a b rest => (a.atom, b.atom) :: emit rest
  | .copy a cap rest =>
    (.var (.tmp n), a.atom) :: (target n cap, .var (.tmp n)) :: emit rest

def internal (n : Nat) : Var → Bool
  | .tmp i => decide (n ≤ i)
  | _ => false

theorem read {n : Nat} (a : Axis n) {ρ τ : Env}
    (h : ∀ x, internal n x = false → τ x = ρ x) :
    value τ a.atom = value ρ a.atom := by
  cases a with
  | fixed => rfl
  | arg | param => exact h _ rfl
  | localAxis i => exact h _ (by simp [internal, i.isLt])

/-- The continuation can choose all later locals freely. The new local,
    in contrast, must agree with the source in the incoming environment. -/
theorem copy_step {n : Nat} (ρ : Env) (a : Axis n) (cap : Option Nat) (cs : System) :
    Extends (internal n) ρ
      ((.var (.tmp n), a.atom) :: (target n cap, .var (.tmp n)) :: cs) ↔
    value (patch ρ (.tmp n) a.atom) (target n cap) = value ρ a.atom ∧
    Extends (internal (n+1)) (patch ρ (.tmp n) a.atom) cs := by
  let σ := patch ρ (.tmp n) a.atom
  have next : ∀ τ : Env, (∀ x, internal (n+1) x = false → τ x = σ x) ↔
      (∀ x, internal n x = false → τ x = ρ x) ∧ τ (.tmp n) = value ρ a.atom := by
    intro τ
    constructor
    · intro h
      refine ⟨?_, by simpa [σ, patch] using h (.tmp n) (by simp [internal])⟩
      intro x hx
      cases x with
      | tmp i =>
        have hi : i < n := by simpa [internal] using hx
        simpa [σ, patch, Nat.ne_of_lt hi] using h (.tmp i) (by simp [internal]; omega)
      | _ => exact h _ rfl
    · rintro ⟨h, eq⟩ x hx
      cases x with
      | tmp i =>
        by_cases e : i = n
        · subst i; simpa [σ, patch] using eq
        · simp [internal] at hx
          simpa [σ, patch, e] using h (.tmp i) (by simp [internal]; omega)
      | _ => exact h _ rfl
  have freeze (τ : Env) (h : ∀ x, internal (n+1) x = false → τ x = σ x) :
      value τ (target n cap) = value σ (target n cap) := by
    cases cap with
    | some => exact h _ rfl
    | none => exact h _ (by simp [internal])
  simp only [Extends, solves_cons]
  constructor
  · rintro ⟨τ, h, eq, capEq, tail⟩
    rw [read a h] at eq
    have h' := (next τ).mpr ⟨h, eq⟩
    exact ⟨(freeze τ h').symm.trans (capEq.trans eq), τ, h', tail⟩
  · rintro ⟨capEq, τ, h', tail⟩
    obtain ⟨h, eq⟩ := (next τ).mp h'
    exact ⟨τ, h, eq.trans (read a h).symm,
      (freeze τ h').trans (capEq.trans eq.symm), tail⟩

theorem emit_correct {n : Nat} (body : Body n) (ρ : Env) :
    Extends (internal n) ρ (emit body) ↔ eval ρ body = some (ρ (.result 0)) := by
  induction body generalizing ρ with
  | yield a =>
    simp only [eval, emit, Option.some.injEq]
    constructor
    · rintro ⟨τ,h,eq⟩
      rw [← read a h, ← h (.result 0) rfl]
      exact ((solves_cons ..).mp eq).1.symm
    · intro h
      exact ⟨ρ, by simp, (solves_cons ..).mpr ⟨h.symm, by simp [Solves]⟩⟩
  | @contract k a b rest ih =>
    simp only [emit, eval]
    have joined : Extends (internal k) ρ ((a.atom,b.atom) :: emit rest) ↔
        value ρ a.atom = value ρ b.atom ∧ Extends (internal k) ρ (emit rest) := by
      simp only [Extends, solves_cons]
      constructor
      · rintro ⟨τ,h,eq,tail⟩
        exact ⟨by rwa [read a h, read b h] at eq, τ, h, tail⟩
      · rintro ⟨eq, τ,h,tail⟩
        exact ⟨τ,h, by rwa [read a h, read b h], tail⟩
    rw [joined, ih]
    split <;> simp_all
  | copy a cap rest ih =>
    rw [emit, copy_step, ih, eval]
    split <;> simp_all [patch]

theorem summary_correct (body : Body 0) (ρ : Env) :
    Solves ρ (trace (emit body)) ↔ eval ρ body = some (ρ (.result 0)) := by
  have eq : temporary = internal 0 := by funext x; cases x <;> simp [temporary, internal]
  rw [trace, project_correct, eq, emit_correct]

/-- Interpret each call under its own wiring. Callers may alias any
    external ports. The body has access only to the slots it has bound. -/
theorem call_correct (body : Body 0) (c : Call) (s t : Supply) (ρ : Env) :
    (Solves ρ (fresh (emit body) c s) ↔
      eval (pull c t ρ) body = some (value ρ (c.result 0))) ∧
    (Solves ρ (replay (trace (emit body)) c t) ↔
      eval (pull c t ρ) body = some (value ρ (c.result 0))) := by
  rw [replay_correct (emit body) c s t ρ, replay, solves_plug, summary_correct]
  exact ⟨Iff.rfl, Iff.rfl⟩

namespace Examples

/-- Two identity copies of the first axis, followed by contraction of the
    second against a shared parameter. Both copies may use capture 0. -/
def layer (cap : Option Nat) : Body 0 :=
  .copy (.arg 0) cap <|
  .copy (.localAxis 0) cap <|
  .contract (.arg 1) (.param 0) <|
  .yield (.localAxis 1)

/-- Old and new locals remain distinguishable even when both are live. -/
def older : Body 0 :=
  .copy (.fixed 3) none <|
  .copy (.fixed 7) none <|
  .yield (.localAxis 0)

example (ρ : Env) : eval ρ older = some 3 := by rfl
example : consistent (trace (emit older) ++ [(.var (.result 0), .dim 7)]) = false := by
  decide +kernel

end Examples

#print axioms summary_correct
#print axioms call_correct

end Replay.Surface
