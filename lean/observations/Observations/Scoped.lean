import Observations.Interpreter
import Observations.Barriers

/-! # Deriving the #963 visibility edges

Compare the inferred relation against the earlier hand-supplied epochs.
Show bad shuffles directly with a forward interpreter.
-/

namespace Observations.Program.Scoped

open Examples.Barriers (init0 init1 writeBack read0 read1 ref)

def pre (device : Bool) : Barrier := ⟨10, device, true⟩
def post (device : Bool) : Barrier := ⟨11, device, true⟩

def producer (lead trail : Bool) : Lane :=
  ⟨(0,0), [.access init0, .sync (pre lead), .access writeBack,
    .sync (post trail), .access read0]⟩

def consumer (first last : Barrier) : Lane :=
  ⟨(0,1), [.access init1, .sync first, .sync last, .access read1]⟩

def pipeline (s : Space) (lead trail : Bool) : Candidate where
  space := s
  roster := [(0,0), (0,1)]
  lanes := [producer lead trail, consumer (pre lead) (post trail)]
  witness := [.act init0, .act init1] ++
    (if (pre lead).covers s then [.cut 0 0] else []) ++ [.act writeBack] ++
    (if (post trail).covers s then [.cut 0 1] else []) ++ [.act read0, .act read1]

def spec : Specification := ⟨ref, fun _ => false, [read0, read1], fun _ => []⟩

def matchesEpochs (s : Space) (lead trail : Bool) : Bool :=
  let p := pipeline s lead trail
  let fence := fun present : Bool =>
    if present then Examples.Barriers.both else Examples.Barriers.localOnly
  let oldSpace := match s with
    | .device => Examples.Barriers.Space.device
    | .threadgroup => .threadgroup
  let old := Examples.Barriers.bracketed oldSpace ⟨fence lead, fence trail⟩
  ref.all fun a => ref.all fun b => order s p.lanes a b == old a b

-- All 25 ordered pairs, both spaces and every variation of device coverage.
theorem epochAgreement (s : Space) (lead trail : Bool) :
    matchesEpochs s lead trail = true := by
  cases s <;> cases lead <;> cases trail <;> decide

theorem accepted (s : Space) (lead trail : Bool) :
    certify spec (pipeline s lead trail) =
      (decide (s = .threadgroup) || (lead && trail)) := by
  cases s <;> cases lead <;> cases trail <;> decide

-- Every variant supplies a real shuffle. Its order alone would always pass.
example (s : Space) (lead trail : Bool) :
    let p := pipeline s lead trail
    executes s p.lanes p.witness = true ∧ accesses p.witness = ref := by
  cases s <;> cases lead <;> cases trail <;> decide

def earlyRead : List Token :=
  [.act init1, .act init0, .cut 0 0, .act read1, .act writeBack, .act read0]

def lateZero : List Token :=
  [.act init0, .act writeBack, .act init1, .cut 0 1, .act read0, .act read1]

def run (trace : List Event) :=
  interpret spec.args (fun _ => 9) (fun e _ => if e = writeBack then 37 else 0) trace

example : executes .device (pipeline .device true false).lanes earlyRead = true := by decide
example : executes .device (pipeline .device false true).lanes lateZero = true := by decide
example : (run ref).val read1 = 37 ∧ (run ref).mem 1 = 37 := by decide
example : (run (accesses earlyRead)).val read1 = 0 ∧
    (run (accesses earlyRead)).mem 1 = 37 := by decide
example : (run (accesses lateZero)).val read1 = 0 ∧
    (run (accesses lateZero)).mem 1 = 0 := by decide

-- The threadgroup cuts line up in both variants. Participation must still
-- reject different sites or masks, even for a space that both lanes cover.
def divergent (first : Barrier) : Candidate :=
  { pipeline .threadgroup true true with
    lanes := [producer true true, consumer first (post true)] }

def caughtByParticipation (first : Barrier) : Bool :=
  let p := divergent first
  executes p.space p.lanes p.witness &&
  validate ref (accesses p.witness) (order p.space p.lanes) spec.initial spec.reports &&
  !uniform p.roster p.lanes && !certify spec p

example : caughtByParticipation (pre false) = true := by decide
example : caughtByParticipation { pre true with site := 12 } = true := by decide

#print axioms epochAgreement
#print axioms accepted

end Observations.Program.Scoped
