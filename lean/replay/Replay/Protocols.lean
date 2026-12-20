import Replay.Session
import Replay.Surface
import Replay.Closing

/-! Compare explicit instantiation, speculative checks and ordinary fresh
    inference, including the phase at which a contradiction can be observed. -/

namespace Replay.Surface

def summary (body : Body 0) := trace (emit body)

def hideDefinition : Var → Bool
  | .param _ => false
  | _ => true

/-- Arguments and results are open at definition. A capture is a single
    identity within a trace, but its current caller value is not baked in.
    Parameter constraints are read from the surrounding context. -/
def definable (body : Body 0) (state : System) : Bool :=
  consistent (state ++ project hideDefinition (summary body))

theorem definable_iff (body : Body 0) (state : System) :
    definable body state = true ↔
      ∃ ρ σ, Solves ρ state ∧ (∀ i, σ (.param i) = ρ (.param i)) ∧
        eval σ body = some (σ (.result 0)) := by
  simp only [definable, consistent_iff, solves_append, project_correct, Extends, summary,
    summary_correct]
  constructor
  · rintro ⟨ρ, sat, σ, shared, result⟩
    exact ⟨ρ, σ, sat, fun i => shared (.param i) rfl, result⟩
  · rintro ⟨ρ,σ,sat,shared,result⟩
    refine ⟨ρ, sat, σ, ?_, result⟩
    intro x hx
    cases x with
    | param i => exact shared i
    | _ => contradiction

def hideResult : Var → Bool
  | .result _ => true
  | _ => false

/-- The automatic check only sees the arguments, parameters and captures.
    Project formal results *before* plugging caller ports, since even a result
    may be wired to the same actual variable as an argument. -/
def precheck (body : Body 0) (c : Call) (t : Supply) (state : System) : Bool :=
  consistent (state ++ replay (project hideResult (summary body)) c t)

theorem precheck_iff (body : Body 0) (c : Call) (t : Supply) (state : System) :
    precheck body c t state = true ↔
      ∃ ρ σ, Solves ρ state ∧
        (∀ x, hideResult x = false → σ x = pull c t ρ x) ∧
        eval σ body = some (σ (.result 0)) := by
  simp only [precheck, consistent_iff, solves_append, replay, solves_plug,
    project_correct, Extends, summary, summary_correct]
  exact ⟨fun ⟨ρ, sat, σ, h, ev⟩ => ⟨ρ, σ, sat, h, ev⟩,
    fun ⟨ρ, σ, sat, h, ev⟩ => ⟨ρ, sat, σ, h, ev⟩⟩

def inlineBody (body : Body 0) (s : Supply) : Engine := fun c => fresh (emit body) c s
def instanceBody (body : Body 0) (t : Supply) : Engine := fun c => replay (summary body) c t

theorem necessary (body : Body 0) (c : Call) (s t : Supply) (state : System)
    (ok : consistent (state ++ inlineBody body s c) = true) :
    precheck body c t state = true := by
  obtain ⟨ρ, h⟩ := (consistent_iff _).mp ok
  obtain ⟨sat, app⟩ := (solves_append ..).mp h
  exact (precheck_iff body c t state).mpr
    ⟨ρ, pull c t ρ, sat, fun _ _ => rfl, (call_correct body c s t ρ).1.mp app⟩

/-- The check leaves no bindings behind. If it passes, fresh inference
    still runs, including recovery on a body failure. -/
def checkedStep (body : Body 0) (s t : Supply) (state : System) : Action → Event × System
  | .apply c =>
    if precheck body c t state then step (inlineBody body s) state (.apply c)
    else (.applicationError, state)
  | .probe extra => step (inlineBody body s) state (.probe extra)

theorem check_step (body : Body 0) (s t : Supply) (state : System) (a : Action) :
    checkedStep body s t state a = step (inlineBody body s) state a := by
  cases a with
  | probe => rfl
  | apply c =>
    rw [checkedStep]
    split
    · rfl
    · rename_i failed
      rw [step, recover_register, ite_eq_right (mt (necessary body c s t state) failed)]

def checkedRun (body : Body 0) (s t : Supply) (state : System) : List Action → Report
  | [] => ([], state)
  | a :: rest =>
    let now := checkedStep body s t state a
    let later := checkedRun body s t now.2 rest
    (now.1 :: later.1, later.2)

theorem check_run (body : Body 0) (s t : Supply) (state : System) (acts : List Action) :
    checkedRun body s t state acts = run (inlineBody body s) state acts := by
  induction acts generalizing state with
  | nil => rfl
  | cons a rest ih => simp only [checkedRun, check_step, ih, run]

inductive Outcome
  | definitionError
  | closing (history : List Event) (readback : Option (List Nat))
  deriving DecidableEq, Repr

def finish (required : List Atom) (report : Report) : Outcome :=
  .closing report.1 (close report.2 required)

def off (body : Body 0) (s : Supply) (state : System) (acts : List Action)
    (required : List Atom) : Outcome :=
  finish required (run (inlineBody body s) state acts)

def automatic (body : Body 0) (s t : Supply) (state : System) (acts : List Action)
    (required : List Atom) : Outcome :=
  if definable body state then finish required (checkedRun body s t state acts)
  else .definitionError

def explicitInstance (body : Body 0) (t : Supply) (state : System) (acts : List Action)
    (required : List Atom) : Outcome :=
  if definable body state then finish required (run (instanceBody body t) state acts)
  else .definitionError

/-- The two eager modes agree on the definition, all calls and probes,
    and the exact sizes published at the closing boundary. -/
theorem automatic_explicit (body : Body 0) (s t : Supply) (state : System)
    (acts : List Action) (required : List Atom) :
    automatic body s t state acts required =
      explicitInstance body t state acts required := by
  rw [automatic, explicitInstance, check_run]
  split
  · have same : Same (run (inlineBody body s) state acts) (run (instanceBody body t) state acts) :=
      run_correct (fun c => replay_correct (emit body) c s t) (fun _ => Iff.rfl) acts
    rw [finish, finish, same.1, same.2.close_eq]
  · rfl

/-- Without a definition check the exact boundary is definability.
    Even an empty script can distinguish an invalid, unused closure. -/
theorem automatic_off_iff (body : Body 0) (s t : Supply) (state : System)
    (acts : List Action) (required : List Atom) :
    automatic body s t state acts required = off body s state acts required ↔
      definable body state = true := by
  simp only [automatic, check_run, off, finish]
  split <;> simp_all

#print axioms definable_iff
#print axioms precheck_iff
#print axioms check_run
#print axioms automatic_explicit
#print axioms automatic_off_iff

end Replay.Surface
