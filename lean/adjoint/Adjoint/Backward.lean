import Adjoint.Routing
import Adjoint.Storage

/-!
# From a layout decision to the two pullbacks

The intermediate here is the per-event weight of a contraction. Its producer
is an arbitrary function of a supplied dependency key. A successful choice
permits replacing the weight by a read from the reference store. Neither
injective operand maps nor an injective weight function are required.
-/

namespace Adjoint.Backward

open Storage Routing

variable {I K A B C : Type}

/-- Store the weights and read one cell per event. The fallback makes
the function total off the active domain, including a zero-cell layout. -/
def reload (events : List I) (layout : Layout I) (w : I → Int) (i : I) : Int :=
  if h : layout.slot i < layout.cells then
    materialize events layout w ⟨layout.slot i, h⟩
  else 0

theorem selected_read [DecidableEq K] {events : List I} {key : I → K}
    {ps : List (Layout I)} {layout : Layout I}
    (selected : choose events key ps = some layout) (f : K → Int) :
    ∀ i ∈ events, reload events layout (f ∘ key) i = f (key i) := by
  have best := choose_spec events key ps
  rw [selected] at best
  obtain ⟨_, safe, _⟩ := best
  obtain ⟨bounds, same⟩ := store_iff.mp (safe Int f)
  intro i hi
  unfold reload
  rw [dite_eq_left (bounds i hi)]
  exact materialize_read same i hi _

theorem selected_pullbacks [DecidableEq K] [DecidableEq A] [DecidableEq B]
    {events : List I} {key : I → K} {ps : List (Layout I)} {layout : Layout I}
    (selected : choose events key ps = some layout) (f : K → Int)
    (p : I → A) (q : I → B) (r : I → C) (x : A → Int) (y : B → Int) (z : C → Int) :
    let w := f ∘ key
    let saved := reload events layout w
    pullLeft events p q r saved y z = pullLeft events p q r w y z ∧
    pullRight events p q r saved x z = pullRight events p q r w x z :=
  pull_congr events p q r _ x y z (selected_read selected f)

-- Run the whole selection and reconstruction on overlapping windows.
-- Compare a gate shared within each output to the max gate, which needs
-- its own value at each event. The cotangents distinguish both windows.
section
open Storage.Windows

private def evaluate {D : Type} [DecidableEq D] (dep : Event → D) (f : D → Int) :=
  (choose events dep candidates).map fun layout =>
    let mask := reload events layout (f ∘ dep)
    let z := fun c : Nat => if c = 0 then (7 : Int) else 11
    let back := pullLeft events (operand 1).slot (fun e => e.2.val) output.slot mask (fun _ => 1) z
    (layout.cells, [0,1,2].map back)

example : evaluate output.slot (fun c => if c = 0 then 2 else 3) =
    some (2, [14, 47, 33]) := by decide
example : evaluate key (fun k => if wins descending k then 1 else 0) =
    some (4, [7, 11, 0]) := by decide
end

#print axioms selected_pullbacks

end Adjoint.Backward
