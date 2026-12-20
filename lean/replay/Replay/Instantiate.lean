import Replay.Eliminate

namespace Replay

/-- No injectivity requirement at the boundary. Two actual arguments can be
    the same axis. They may even point at a fixed parameter or capture. -/
structure Call where
  arg : Nat → Atom
  result : Nat → Atom
  arg_ok : ∀ i, pivot temporary (arg i) = none
  result_ok : ∀ i, pivot temporary (result i) = none

/-- Private names have their own scope. The left inverse prevents collisions
    within that scope. Different calls can choose different supplies. -/
structure Supply where
  name : Nat → Nat
  index : Nat → Nat
  left : ∀ i, index (name i) = i

def route (c : Call) (s : Supply) : Var → Atom
  | .arg i => c.arg i
  | .result i => c.result i
  | .tmp i => .var (.tmp (s.name i))
  | .param i => .var (.param i)
  | .capture i => .var (.capture i)

def plugAtom (c : Call) (s : Supply) : Atom → Atom
  | .var x => route c s x
  | .dim n => .dim n

def plug (c : Call) (s : Supply) (cs : System) : System :=
  cs.map fun (a,b) => (plugAtom c s a, plugAtom c s b)

def pull (c : Call) (s : Supply) (ρ : Env) : Env :=
  fun x => value ρ (route c s x)

theorem solves_plug (c : Call) (s : Supply) (ρ : Env) (cs : System) :
    Solves ρ (plug c s cs) ↔ Solves (pull c s ρ) cs := by
  have ev (a) : value ρ (plugAtom c s a) = value (pull c s ρ) a := by cases a <;> rfl
  induction cs with
  | nil => simp [plug, Solves]
  | cons e cs ih =>
    obtain ⟨a,b⟩ := e
    change Solves ρ ((plugAtom c s a, plugAtom c s b) :: plug c s cs) ↔ _
    rw [solves_cons, solves_cons, ev, ev]
    exact and_congr Iff.rfl ih

theorem external_port (c : Call) (s : Supply) (x : Var) (h : temporary x = false) :
    pivot temporary (route c s x) = none := by
  cases x with
  | arg i => exact c.arg_ok i
  | result i => exact c.result_ok i
  | param | capture => rfl
  | tmp => contradiction

theorem pull_agree (c : Call) (s : Supply) {τ ρ : Env}
    (h : ∀ x, temporary x = false → τ x = ρ x) (x : Var) (hx : temporary x = false) :
    pull c s τ x = pull c s ρ x :=
  rigid (external_port c s x hx) h

/-- Plugging ports commutes with quantifying over fresh variables. The
    backwards direction transports a private witness along the supply. -/
theorem extends_plug (c : Call) (s : Supply) (ρ : Env) (cs : System) :
    Extends temporary ρ (plug c s cs) ↔ Extends temporary (pull c s ρ) cs := by
  constructor
  · rintro ⟨τ, agree, sat⟩
    exact ⟨pull c s τ, pull_agree c s agree, (solves_plug ..).mp sat⟩
  · rintro ⟨τ, agree, sat⟩
    let σ : Env := fun x => match x with
      | .tmp i => τ (.tmp (s.index i))
      | _ => ρ x
    have fixed : ∀ x, temporary x = false → σ x = ρ x := by
      intro x hx
      cases x <;> first | rfl | contradiction
    have undo : pull c s σ = τ := by
      funext x
      cases h : temporary x with
      | false => exact (pull_agree c s fixed x h).trans (agree x h).symm
      | true =>
        cases x <;> try contradiction
        simp [pull, route, value, σ, s.left]
    exact ⟨σ, fixed, (solves_plug ..).mpr (by rwa [undo])⟩

/-- Fresh inference wires the whole body before solving away local axes.
    Replay wires only the precomputed residual. -/
def fresh (body : System) (c : Call) (s : Supply) := trace (plug c s body)
def replay (summary : System) (c : Call) (s : Supply) := plug c s summary

def Equivalent (a b : System) := ∀ ρ, Solves ρ a ↔ Solves ρ b

theorem replay_correct (body : System) (c : Call) (s t : Supply) :
    Equivalent (fresh body c s) (replay (trace body) c t) := by
  intro ρ
  unfold fresh replay trace
  rw [project_correct, extends_plug, solves_plug, project_correct]
  have same (x : Var) (hx : temporary x = false) : pull c s ρ x = pull c t ρ x := by
    cases x <;> first | rfl | contradiction
  unfold Extends
  simp only [show ∀ τ : Env, (∀ x, temporary x = false → τ x = pull c s ρ x) ↔
      (∀ x, temporary x = false → τ x = pull c t ρ x) from fun τ =>
    ⟨fun h x hx => (h x hx).trans (same x hx), fun h x hx => (h x hx).trans (same x hx).symm⟩]

theorem Equivalent.consistency {a b : System} (h : Equivalent a b) :
    consistent a = consistent b := by
  apply Bool.eq_iff_iff.mpr
  rw [consistent_iff, consistent_iff]
  exact exists_congr h

theorem Equivalent.append {a b c d : System} (h : Equivalent a b) (k : Equivalent c d) :
    Equivalent (a ++ c) (b ++ d) := by
  intro ρ
  rw [solves_append, solves_append, h ρ, k ρ]

theorem trace_consistent (body : System) : consistent (trace body) = consistent body := by
  apply Bool.eq_iff_iff.mpr
  rw [consistent_iff, consistent_iff]
  simp only [trace, project_correct, Extends]
  exact ⟨fun ⟨_,τ,_,sat⟩ => ⟨τ,sat⟩, fun ⟨ρ,sat⟩ => ⟨ρ,ρ,by simp,sat⟩⟩

namespace Examples

def shift (k : Nat) : Supply :=
  ⟨fun i => i + k, fun j => j - k, fun i => Nat.add_sub_cancel i k⟩

def sameAxis : Call :=
  ⟨fun _ => .var (.arg 7), fun i => .var (.result i), fun _ => rfl, fun _ => rfl⟩

/-- Each argument alone can be instantiated, but their alias cannot. -/
def disjoint : System :=
  [(.var (.arg 0), .dim 2), (.var (.arg 1), .dim 3)]

example : consistent disjoint = true ∧
    consistent (replay (trace disjoint) sameAxis (shift 10)) = false := by decide +kernel

example : Equivalent (fresh chain sameAxis (shift 7))
    (replay (trace chain) sameAxis (shift 20)) :=
  replay_correct _ _ _ _

end Examples

#print axioms replay_correct
#print axioms trace_consistent

end Replay
