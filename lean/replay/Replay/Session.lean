import Replay.Instantiate

namespace Replay

/-- An application may have written an arbitrary successful prefix before a conflict.
    The failed window must be rewound before the caller can continue. -/
inductive Trial
  | ok (updated : System)
  | tainted (dirty : System)
  deriving DecidableEq, Repr

def register (state : System) : System → Trial
  | [] => if consistent state then .ok state else .tainted state
  | e :: es =>
    let next := state ++ [e]
    if consistent next then register next es else .tainted state

inductive Event
  | definitionError
  | applicationError
  | accepted
  | possible (yes : Bool)
  deriving DecidableEq, Repr

abbrev Report := List Event × System

def recover (checkpoint : System) : Trial → Event × System
  | .ok updated => (.accepted, updated)
  | .tainted _ => (.applicationError, checkpoint)

theorem recover_register (state delta : System) :
    recover state (register state delta) =
      if consistent (state ++ delta) then (.accepted, state ++ delta)
      else (.applicationError, state) := by
  suffices gen : ∀ checkpoint current : System,
      recover checkpoint (register current delta) =
      if consistent (current ++ delta) then (.accepted, current ++ delta)
      else (.applicationError, checkpoint) from gen state state
  induction delta with
  | nil =>
    intro checkpoint current
    simp only [register, List.append_nil]
    split <;> rfl
  | cons e es ih =>
    intro checkpoint current
    rw [register]
    split
    · rw [ih]
      simp
    · rename_i bad
      have fail : consistent (current ++ [e] ++ es) ≠ true := by
        intro good
        obtain ⟨ρ, sat⟩ := (consistent_iff _).mp good
        exact bad ((consistent_iff _).mpr ⟨ρ, (solves_append ..).mp sat |>.1⟩)
      simp at fail
      simp [fail, recover]

/-- A probe observes whether an additional shape constraint is still possible,
    without committing it. A successful application extends the caller state. -/
inductive Action
  | apply (c : Call)
  | probe (extra : System)

abbrev Engine := Call → System

def step (engine : Engine) (state : System) : Action → Event × System
  | .apply c => recover state (register state (engine c))
  | .probe extra => (.possible (consistent (state ++ extra)), state)

def run (engine : Engine) (state : System) : List Action → Report
  | [] => ([], state)
  | act :: rest =>
    let now := step engine state act
    let later := run engine now.2 rest
    (now.1 :: later.1, later.2)

def Same {α : Type} (a b : α × System) :=
  a.1 = b.1 ∧ Equivalent a.2 b.2

theorem step_correct {f g : Engine} (agree : ∀ c, Equivalent (f c) (g c))
    {a b : System} (h : Equivalent a b) (act : Action) :
    Same (step f a act) (step g b act) := by
  cases act with
  | probe extra =>
    exact ⟨congrArg Event.possible (h.append (fun _ => Iff.rfl : Equivalent extra extra)).consistency, h⟩
  | apply c =>
    have joined := h.append (agree c)
    simp only [step, recover_register, joined.consistency]
    split
    · exact ⟨rfl, joined⟩
    · exact ⟨rfl, h⟩

theorem run_correct {f g : Engine} (agree : ∀ c, Equivalent (f c) (g c))
    {a b : System} (h : Equivalent a b) (acts : List Action) :
    Same (run f a acts) (run g b acts) := by
  induction acts generalizing a b with
  | nil => exact ⟨rfl, h⟩
  | cons act rest ih =>
    obtain ⟨event, next⟩ := step_correct agree h act
    obtain ⟨events, final⟩ := ih next
    refine ⟨?_, final⟩
    simp only [run, event, events]

/-- Both clients check the definition eagerly, including when never applied.
    Definition checks here have open ports and no surrounding constraints. -/
def client (definition : System) (engine : Engine) (state : System)
    (acts : List Action) : Report :=
  if consistent definition then run engine state acts else ([.definitionError], state)

theorem history_correct (body : System) (s t : Supply) (state : System) (acts : List Action) :
    Same (client body (fun c => fresh body c s) state acts)
      (client (trace body) (fun c => replay (trace body) c t) state acts) := by
  simp only [client, trace_consistent]
  split
  · exact run_correct (fun c => replay_correct body c s t) (fun _ => Iff.rfl) acts
  · exact ⟨rfl, fun _ => Iff.rfl⟩

#print axioms recover_register
#print axioms history_correct

end Replay
