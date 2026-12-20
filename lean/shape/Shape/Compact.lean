import Shape.GraphDecision

/-!
# Synchronization only has to hold for names actually used

The generated namespaces include infinitely many unused local labels.
Compress the row sort before looking for rank paths. A witness pulls back
to the original store. Unmentioned names can all be assigned empty rows.
-/
namespace Shape.Compact
open Binding SmallModel
variable {A D R : Type} [DecidableEq R]

def support (cs : Store A D R) := (cs.flatMap Decision.holes).eraseDups

def index (cs : Store A D R) : Sub A D R D { r // r ∈ support cs } :=
  ⟨Sum.inl, fun r => if h : r ∈ support cs then .var ⟨r, h⟩ else ⟨[],none,[]⟩⟩

def restrict (cs : Store A D R) := cs.map (Constraint.sub (index cs))

theorem restrict_iff (cs : Store A D R) :
    (∃ g, Models g (restrict cs)) ↔ ∃ v, Models v cs := by
  constructor
  · rintro ⟨g,h⟩
    exact ⟨_, (models_sub (index cs) g cs).mp h⟩
  · rintro ⟨v,h⟩
    let g : Val A D {r // r ∈ support cs} := ⟨v.dim, fun x => v.row x.val⟩
    refine ⟨g, (models_sub (index cs) g cs).mpr ?_⟩
    intro c hc
    apply (Decision.agree v ((index cs).pull g) c (fun _ _ => rfl) ?_).mpr (h c hc)
    intro r hr
    have mem : r ∈ support cs := List.mem_eraseDups.mpr (List.mem_flatMap.mpr ⟨c,hc,hr⟩)
    simp [Sub.pull, index, mem, g]

variable [DecidableEq A] [DecidableEq D]

def search (F K : Nat) (cs : Store A D R) :=
  let n := bound F K (support cs).length (Decision.alphabet (restrict cs)).length
  (Decision.solve n (restrict cs)).map (index cs).pull

/-- Only completeness needs the path certificate. -/
theorem sound {F K : Nat} {cs : Store A D R} {v : Val A D R}
    (h : search F K cs = some v) : Models v cs := by
  obtain ⟨g,hg,rfl⟩ := Option.map_eq_some_iff.mp h
  exact (models_sub (index cs) g cs).mp (Decision.sound hg).1

theorem search_iff {cs : Store A D R} {F K : Nat}
    (pos : 0 < F) (ok : ∀ c ∈ restrict cs, Within F c)
    (paths : ∀ x y, ∃ n ≤ K, Path (restrict cs) x y n) :
    (search F K cs).isSome = true ↔ ∃ v, Models v cs := by
  have h := unbounded_iff (support cs).attach (by simp) pos ok paths
  rw [List.length_attach] at h
  simpa [search] using h.trans (restrict_iff cs)

open Generation

/-- A closed correctness statement from operation graphs to finite
search, for synchronized generated stores only. -/
theorem graph_iff (s : Layout A D R) (ops : List Op) {F K : Nat}
    (pos : 0 < F) (ok : ∀ c ∈ restrict (generate s 0 ops), Within F c)
    (paths : ∀ x y, ∃ n ≤ K, Path (restrict (generate s 0 ops)) x y n) :
    (search F K (generate s 0 ops)).isSome = true ↔ ∃ g, acceptsGraph (read s g) ops := by
  rw [search_iff pos ok paths]
  constructor
  · rintro ⟨h,ok⟩
    exact ⟨_, Generation.sound s 0 h ops ok⟩
  · rintro ⟨g,hg⟩
    obtain ⟨h,_,ok⟩ := (generate_iff s 0 g ops).mpr hg
    exact ⟨h,ok⟩

#print axioms restrict_iff
#print axioms sound
#print axioms search_iff
#print axioms graph_iff
end Shape.Compact
