import Replay.Session

namespace Replay.Examples

/-- The first axis is returned and captured. The second must match the
    shared parameter. An earlier call has already fixed that parameter to 5. -/
def layer : System :=
  [(.var (.tmp 0), .var (.arg 0)),
   (.var (.capture 0), .var (.tmp 0)),
   (.var (.result 0), .var (.tmp 0)),
   (.var (.param 0), .var (.arg 1))]

def caller : System := [(.var (.param 0), .dim 5)]

def call (height width out : Nat) : Call where
  arg i := .dim (if i = 0 then height else width)
  result i := .var (.result (out + i))
  arg_ok _ := rfl
  result_ok _ := rfl

def bad := call 3 4 0
def good := call 7 5 1
def conflict := call 3 5 2

def cached : Engine := fun c => replay (trace layer) c (shift 20)

def scenario : List Action :=
  [.apply bad, .apply good,
   .probe [(.var (.result 1), .dim 7)],
   .probe [(.var (.result 1), .dim 3)],
   .apply conflict,
   .probe [(.var (.capture 0), .dim 7)]]

theorem observed :
    (client (trace layer) cached caller scenario).1 =
      [.applicationError, .accepted, .possible true, .possible false,
       .applicationError, .possible true] := by decide +kernel

theorem observed_fresh :
    (client layer (fun c => fresh layer c (shift 9)) caller scenario).1 =
      [.applicationError, .accepted, .possible true, .possible false,
       .applicationError, .possible true] :=
  (history_correct layer (shift 9) (shift 20) caller scenario).1.trans observed

/-- Every solution after the last failure still has exactly these dimensions. -/
theorem inferred (ρ : Env) (h : Solves ρ (client (trace layer) cached caller scenario).2) :
    ρ (.param 0) = 5 ∧ ρ (.capture 0) = 7 ∧ ρ (.result 1) = 7 := by
  have finalState : (client (trace layer) cached caller scenario).2 =
      [(.var (.param 0), .dim 5), (.var (.capture 0), .dim 7),
       (.var (.result 1), .dim 7), (.var (.param 0), .dim 5)] := by decide +kernel
  rw [finalState] at h
  simp only [solves_cons, value] at h
  exact ⟨h.1, h.2.1, h.2.2.1⟩

/-- A rewind that forgets to restore the capture makes the retry fail.
    The leaked value comes from the actual successful prefix of registration. -/
def leakedCapture : System := caller ++ [(.var (.capture 0), .dim 3)]

def dirty : System := leakedCapture ++ [(.var (.result 0), .dim 3)]

theorem partial_write :
    register caller (cached bad) = .tainted dirty ∧
    (step cached leakedCapture (.apply good)).1 = .applicationError ∧
    (step cached caller (.apply good)).1 = .accepted := by decide +kernel

/-- Treating the external capture as private loses the cross-call conflict. -/
def forgetCapture (x : Var) : Bool :=
  match x with
  | .capture _ => true
  | _ => temporary x

def unshared : Engine := fun c => replay (project forgetCapture layer) c (shift 20)

theorem lost_sharing :
    (run unshared caller [.apply good, .apply conflict]).1 = [.accepted, .accepted] ∧
    (run cached caller [.apply good, .apply conflict]).1 = [.accepted, .applicationError] := by
  decide +kernel

/-- Baking a previous capture solution into the trace overconstrains a
    later call made after that binding was rewound. -/
def frozen : Engine := fun c =>
  replay (trace (layer ++ [(.var (.capture 0), .dim 3)])) c (shift 20)

theorem stale_capture :
    (step frozen caller (.apply good)).1 = .applicationError ∧
    (step cached caller (.apply good)).1 = .accepted := by decide +kernel

def invalid : System := [(.var (.tmp 0), .dim 2), (.var (.tmp 0), .dim 3)]

/-- Deferring every check to application loses an unused definition error. -/
theorem unused_invalid :
    (client (trace invalid) (fun c => replay (trace invalid) c (shift 0)) caller []).1 =
      [.definitionError] ∧
    (run (fun c => fresh invalid c (shift 0)) caller []).1 = [] := by decide +kernel

#print axioms observed_fresh
#print axioms inferred
#print axioms partial_write
#print axioms lost_sharing
#print axioms stale_capture
#print axioms unused_invalid

end Replay.Examples
