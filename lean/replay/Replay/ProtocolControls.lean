import Replay.Protocols
import Replay.Controls

namespace Replay.Surface.Examples

open Replay.Examples (caller shift call bad good conflict sameAxis)

def calls : List Action :=
  [.apply bad, .apply good, .apply conflict, .apply (call 7 5 3)]

def required : List Atom :=
  [.var (.param 0), .var (.capture 0), .var (.result 1), .var (.result 3)]

def observed : Outcome :=
  .closing [.applicationError, .accepted, .applicationError, .accepted] (some [5,7,7,7])

theorem shared_capture :
    automatic (layer (some 0)) (shift 9) (shift 20) caller calls required = observed := by
  decide +kernel

example : explicitInstance (layer (some 0)) (shift 20) caller calls required = observed :=
  (automatic_explicit _ (shift 9) _ _ _ _).symm.trans shared_capture

example : off (layer (some 0)) (shift 9) caller calls required = observed :=
  ((automatic_off_iff _ _ (shift 20) _ _ _).mpr (by decide +kernel)).symm.trans shared_capture

/-- Removing both capture bindings permits the third call. The new result
    is 3. The two results returned around it are still 7. -/
theorem local_only :
    explicitInstance (layer none) (shift 20) caller calls
      [.var (.result 1), .var (.result 2), .var (.result 3)] =
      .closing [.applicationError, .accepted, .accepted, .accepted] (some [7,3,7]) := by
  decide +kernel

/-- The output is already fixed by the caller. The automatic check sees
    only the arguments. Skipping the body here would lose the error. -/
def fixedResult : System := caller ++ [(.var (.result 1), .dim 9)]

theorem hidden_result :
    precheck (layer (some 0)) good (shift 20) fixedResult = true ∧
    automatic (layer (some 0)) (shift 9) (shift 20) fixedResult [.apply good]
      [.var (.result 1)] = .closing [.applicationError] (some [9]) := by
  decide +kernel

/-- The trace reads the parameter at definition and leaves external
    captures open even when the same caller previously bound one. -/
def needsFour : Body 0 := .contract (.param 0) (.fixed 4) (.yield (.arg 0))

def capturesFour : Body 0 := .copy (.fixed 4) (some 0) (.yield (.localAxis 0))

theorem phase :
    automatic needsFour (shift 9) (shift 20) caller [] [] = .definitionError ∧
    off needsFour (shift 9) caller [] [] = .closing [] (some []) ∧
    automatic capturesFour (shift 9) (shift 20) [(.var (.capture 0), .dim 5)]
      [.apply good] [.var (.capture 0)] = .closing [.applicationError] (some [5]) ∧
    automatic (.yield (.arg 0)) (shift 9) (shift 20) caller [.apply sameAxis]
      [.var (.result 0)] = .closing [.accepted] none := by
  decide +kernel

#print axioms shared_capture
#print axioms local_only
#print axioms hidden_result
#print axioms phase

end Replay.Surface.Examples
