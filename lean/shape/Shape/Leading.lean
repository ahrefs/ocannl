import Shape.GenerationRank

/-!
# Simultaneous suffix restriction at leading markers

When every marker is at the start, a comparison aligns from the end.
Any pointwise decrease that still solves the rank problem preserves
a witness by keeping suffixes. Apply this to the signed rank preflight,
then eliminate all holes in favour of scalar variables. Sharing is
unrestricted and the comparison graph can contain cycles.
-/

namespace Shape.Leading
open Binding GenerationRank

variable {A D R : Type}

def Syntax : Constraint A D R → Prop
  | .same .. | .below .. => True
  | .flat t u | .fits t u | .marked t u => t.left = [] ∧ u.left = []

def Fragment (cs : Store A D R) := ∀ c ∈ cs, Syntax c

def Leads (g : Val A D R) := ∀ x, (g.row x).left = []

def cut (n : R → Nat) (g : Val A D R) : Val A D R :=
  ⟨g.dim, fun x => ⟨[], ((g.row x).right.reverse.take (n x)).reverse⟩⟩

private theorem check_take {x y : Caps.Word A} {m n : Nat} (le : n ≤ m)
    (ok : Caps.checks x y) : Caps.checks (x.take m) (y.take n) := by
  induction n generalizing x y m with
  | zero => simp [Caps.checks]
  | succ n ih =>
    cases m with
    | zero => omega
    | succ m =>
      cases y with
      | nil => simp [Caps.checks]
      | cons b y =>
        cases x with
        | nil => cases ok
        | cons a x => exact ⟨ok.1, ih (by omega) ok.2⟩

private theorem left {g : Val A D R} (lead : Leads g) {t : Term A D R}
    (h : t.left = []) : (t.eval g).left = [] := by
  obtain ⟨l, _ | x, r⟩ := t <;> simp [Term.eval, lead _, show l = [] from h]

private theorem rev {g : Val A D R} (n : R → Nat) (t : Term A D R)
    (h : t.left = []) :
    (t.eval (cut n g)).right.reverse = (t.eval g).right.reverse.take (size n t) := by
  obtain ⟨l, _ | x, r⟩ := t <;> simp [Term.eval, cut, size, show l = [] from h,
    List.take_append, List.take_of_length_le, Val.axis]

private theorem len {g : Val A D R} (lead : Leads g) (n : R → Nat) (t : Term A D R)
    (h : t.left = []) (bound : ∀ x ∈ t.hole.toList, n x ≤ lengths g x) :
    (t.eval (cut n g)).right.length = size n t := by
  obtain ⟨l, _ | x, r⟩ := t
  · simp [Term.eval, cut, size, show l = [] from h]
  · have le : n x ≤ (g.row x).right.length := by
      simpa [lengths, Row.flat, lead x] using bound x (by simp)
    simp [Term.eval, cut, size, show l = [] from h, Nat.min_eq_left le]

private theorem trimEq {g : Val A D R} (lead : Leads g) (n : R → Nat)
    {t u : Term A D R} (ht : t.left = []) (hu : u.left = [])
    (eq : (t.eval g).flat = (u.eval g).flat) (r : size n t = size n u) :
    t.eval (cut n g) = u.eval (cut n g) := by
  have lead' : Leads (cut n g) := fun _ => rfl
  simp only [Row.flat, left lead ht, left lead hu, List.nil_append] at eq
  have same : (t.eval (cut n g)).right.reverse = (u.eval (cut n g)).right.reverse := by
    rw [rev n t ht, rev n u hu, eq, r]
  rw [marked_iff]
  simp [Row.flat, left lead' ht, left lead' hu, List.reverse_inj.mp same]

/-- The same scalar assignment works after any simultaneous rank decrease
that respects the rank constraints. Only occurring names need bounds. -/
theorem restrict {cs : Store A D R} {g : Val A D R} {n : R → Nat}
    (frag : Fragment cs) (lead : Leads g) (ok : Models g cs) (r : ranks cs n)
    (bound : ∀ x ∈ cs.flatMap Decision.holes, n x ≤ lengths g x) :
    Models (cut n g) cs := by
  intro c mem
  have small : ∀ x ∈ Decision.holes c, n x ≤ lengths g x :=
    fun x h => bound x (List.mem_flatMap.mpr ⟨c, mem, h⟩)
  have p := ok c mem
  have q := r c mem
  have l := frag c mem
  cases c with
  | same | below => exact p
  | flat t u => exact congrArg Row.flat (trimEq lead n l.1 l.2 p q)
  | marked t u => exact trimEq lead n l.1 l.2 (congrArg Row.flat p) q
  | fits t u =>
    have lead' : Leads (cut n g) := fun _ => rfl
    simp only [Decision.holes, List.forall_mem_append] at small
    simp only [Constraint.holds, Caps.fits_iff, Row.flat, left lead l.1, left lead l.2,
      List.nil_append] at p
    simp only [Constraint.holds, Caps.fits_iff, Row.flat, left lead' l.1, left lead' l.2,
      List.nil_append, List.length_nil, Nat.zero_add, len lead n t l.1 small.1,
      len lead n u l.2 small.2, rev n t l.1, rev n u l.2]
    exact ⟨q, by simp [Caps.checks], check_take q p.2.2⟩

variable [DecidableEq R]

def minimum (cs : Store A D R) : R → Nat :=
  Rank.Preflight.witness (inputs cs) ∘ index cs

/-- The same leading assignment can be restricted to the preflight
ranks simultaneously. In particular the ranks are attainable, even
on a cyclic graph, if there is any leading witness. -/
theorem minimum_model {cs : Store A D R} {g : Val A D R}
    (frag : Fragment cs) (lead : Leads g) (ok : Models g cs) :
    Models (cut (minimum cs) g) cs ∧
      ∀ x ∈ cs.flatMap Decision.holes, lengths (cut (minimum cs) g) x = minimum cs x := by
  have yes := (check_iff cs).mpr ⟨_, necessary ok⟩
  refine ⟨restrict frag lead ok (witness_ranks yes) (fun _ h => lower_bound ok h), ?_⟩
  intro x h
  have le : minimum cs x ≤ (g.row x).right.length := by
    simpa only [minimum, Function.comp_apply, Row.flat, lead x, List.nil_append] using lower_bound ok h
  simp [lengths, Row.flat, cut, Nat.min_eq_left le]

/-- Each hole becomes a leading row over shared scalar names (x,i).
No row variables remain in the target store. -/
def slots (n : R → Nat) : Sub A D R (D ⊕ R × Nat) Empty where
  dim d := .inl (.inl d)
  row x := ⟨[], none, (List.range (n x)).map fun i => .inl (.inr (x,i))⟩

def scalar (cs : Store A D R) := cs.map (Constraint.sub (slots (minimum cs)))

private def pack (g : Val A D R) : Val A (D ⊕ R × Nat) Empty :=
  ⟨Sum.elim g.dim (fun p => ((g.row p.1).right[p.2]?).getD none), Empty.elim⟩

omit [DecidableEq R] in
private theorem pack_eq (n : R → Nat) (g : Val A D R) (x : R)
    (lead : Leads g) (len : lengths g x = n x) :
    ((slots n).pull (pack g)).row x = g.row x := by
  have length : (g.row x).right.length = n x := by
    simpa [lengths, Row.flat, lead x] using len
  apply (marked_iff ..).mpr
  simp only [Row.flat, Sub.pull, slots, pack, Term.eval, Val.axis, Option.map_none,
    Option.getD_none, List.map_nil, List.nil_append, lead x, List.map_map,
    Function.comp_def, Sum.elim_inl, Sum.elim_inr, and_true]
  apply List.ext_getElem (by simp [length])
  intro i _ hi
  simp [List.getElem?_eq_getElem hi]

theorem scalar_iff {cs : Store A D R} (frag : Fragment cs) :
    (∃ v, Models v (scalar cs)) ↔ ∃ g, Leads g ∧ Models g cs := by
  constructor
  · rintro ⟨v,h⟩
    exact ⟨_, fun _ => rfl, (models_sub (slots (minimum cs)) v cs).mp h⟩
  · rintro ⟨g, lead, ok⟩
    obtain ⟨model, exactRanks⟩ := minimum_model frag lead ok
    let u := cut (minimum cs) g
    refine ⟨pack u, (models_sub _ _ _).mpr ?_⟩
    intro c mem
    apply (Decision.agree u ((slots (minimum cs)).pull (pack u)) c (fun _ _ => rfl) ?_).mpr (model c mem)
    intro x hx
    exact pack_eq _ u x (fun _ => rfl) (exactRanks x (List.mem_flatMap.mpr ⟨c,mem,hx⟩))

variable [DecidableEq A] [DecidableEq D]

/-- Reject infeasible ranks before allocating any scalar slots. The bound
zero applies only to the empty set of remaining holes. -/
def solve (cs : Store A D R) : Option (Val A D R) :=
  if check cs then
    (Decision.solve 0 (scalar cs)).map (slots (minimum cs)).pull
  else none

theorem solve_iff {cs : Store A D R} (frag : Fragment cs) :
    (solve cs).isSome = true ↔ ∃ g, Leads g ∧ Models g cs := by
  by_cases yes : check cs = true
  · rw [← scalar_iff frag, solve, ite_eq_left yes, Option.isSome_map, Decision.solve_iff]
    constructor
    · rintro ⟨g,h,_⟩
      exact ⟨g,h⟩
    · rintro ⟨g,h⟩
      exact ⟨g,h,fun x => x.elim⟩
  · rw [solve, ite_eq_right yes]
    constructor
    · intro impossible
      contradiction
    · rintro ⟨g,_,ok⟩
      exact (yes ((check_iff cs).mpr ⟨_, necessary ok⟩)).elim

theorem sound {cs : Store A D R} {v : Val A D R} (h : solve cs = some v) :
    Leads v ∧ Models v cs ∧ lengths v = minimum cs := by
  unfold solve at h
  split at h
  · obtain ⟨u, ok, rfl⟩ := Option.map_eq_some_iff.mp h
    refine ⟨fun _ => rfl, (models_sub _ _ _).mp (Decision.sound ok).1, ?_⟩
    funext x
    simp [lengths, slots, Sub.pull, Term.eval, Row.flat]
  · contradiction

#print axioms sound
#print axioms restrict
#print axioms minimum_model
#print axioms scalar_iff
#print axioms solve_iff

section Graph
open Generation

def suffixSpec : Op → Prop
  | .spec _ lhs args =>
    (∀ k, (lhs k).before = []) ∧ ∀ a ∈ args, ∀ k, (a.2 k).before = []
  | _ => True

section
omit [DecidableEq A] [DecidableEq R] [DecidableEq D]

/-- No explicit leading axes in any layout or specification. -/
theorem generated {s : Layout A D R} (i : Nat) (ops : List Op)
    (layout : ∀ x k, (s x k).left = []) (spec : ∀ op ∈ ops, suffixSpec op) :
    Fragment (generate s i ops) := by
  have port (x k) : ((s x k).sub external).left = [] := by
    cases h : (s x k).hole <;> simp [Term.sub, h, layout, external, Term.var]
  induction ops generalizing i with
  | nil => simp [generate, Fragment]
  | cons op ops ih =>
    obtain ⟨here, tail⟩ := List.forall_mem_cons.mp spec
    rw [generate, Fragment, List.forall_mem_append]
    refine ⟨?_, ih _ tail⟩
    cases op with
    | spec c lhs args =>
      simp only [emit, List.forall_mem_append, List.forall_mem_map, List.forall_mem_flatMap,
        Syntax, port, Generation.template, true_and, and_true]
      exact ⟨fun k _ => by simp [here.1 k], fun a h k _ => by simp [here.2 a h k]⟩
    | point =>
      simp only [emit, List.forall_mem_flatMap, List.forall_mem_map, Syntax, port]
      simp
    | _ => simp [emit, Syntax, port]

private def reset (v : Labels A) : Labels A :=
  ⟨v.dim, fun x => ⟨[], (v.row x).flat⟩⟩

private theorem resetWord (v : Labels A) (p : Pattern) : word (reset v) p = word v p := by
  simp [word, reset, Row.flat]

private theorem resetValid (t : Ground A) (v : Labels A) (op : Op) :
    valid t (reset v) op ↔ valid t v op := by
  cases op <;> simp only [valid, resetWord]

private theorem resetLabels (s : Layout A D R) (i : Nat) (g : Val A D R)
    (f : Nat → Labels A) (ops : List Op) :
    Models (Generation.pack g (reset ∘ f)) (generate s i ops) ↔
      Models (Generation.pack g f) (generate s i ops) := by
  induction ops generalizing i with
  | nil => simp [Models, generate]
  | cons op ops ih =>
    simp only [generated_cons, pull_pack, labels_pack, Function.comp_apply, resetValid, ih]

end

/-- Decide the source shape problem with leading visible assignments.
Internal spec labels may have any split since they enter only as words. -/
theorem graph_iff (s : Layout A D R) (i : Nat) (ops : List Op)
    (frag : Fragment (generate s i ops)) :
    (solve (generate s i ops)).isSome = true ↔
      ∃ g, Leads g ∧ acceptsGraph (read s g) ops := by
  rw [solve_iff frag]
  constructor
  · rintro ⟨v, lead, ok⟩
    refine ⟨external.pull v, ?_, Generation.sound s i v ops ok⟩
    intro x
    simpa [external, Sub.pull] using lead (.inl x)
  · rintro ⟨g, lead, ok⟩
    obtain ⟨f, hf⟩ := Generation.complete s i g ops ok
    refine ⟨_, ?_, (resetLabels s i g f ops).mpr hf⟩
    rintro (x | y)
    · exact lead x
    · rfl

#print axioms generated
#print axioms graph_iff
end Graph

namespace Example

private def lit (ns : List Nat) : Term Nat Empty Bool :=
  ⟨[], none, ns.map fun k => .inr (some k)⟩

private def cycle (result : List Nat) : Store Nat Empty Bool :=
  let x := Term.var false
  let y := Term.var true
  [.fits x y, .fits y x, .fits x (lit [2]), .fits (lit result) y]

private theorem fragment (result : List Nat) : Fragment (cycle result) := by
  simp [Fragment, cycle, Syntax, Term.var, lit]

/-- The cycle allows ranks one and two. Rank one suffices. -/
theorem cyclic :
    (solve (cycle [3,2])).isSome = true ∧ minimum (cycle [3,2]) true = 1 := by
  decide

/-- Swapping the result axes requires a nonleading marker. -/
theorem need_marker :
    (∃ g, Models g (cycle [2,3])) ∧ ¬∃ g, Leads g ∧ Models g (cycle [2,3]) := by
  constructor
  · refine ⟨⟨Empty.elim, fun _ => ⟨[some 2],[]⟩⟩, ?_⟩
    rw [← Decision.replay_iff]
    decide
  · rw [← solve_iff (fragment _)]
    decide

/-- The impossible cycle requires |x| ≥ |x| + 40. Its preflight
candidate alone would send 40 binary choices to exhaustive search. -/
private def growing : Store Nat Empty Unit :=
  [.fits (.var ()) ⟨[], some (), List.replicate 40 (.inr (some 2))⟩]

#guard !check growing
#guard (solve growing).isNone

private def prefixStore : Store Nat Empty Bool :=
  [.fits ⟨[.inr (some 2)], some true, []⟩ (lit [3])]

/-- Allowing explicit axes before a hole breaks the minimum-rank
conclusion even if the assigned hole itself has a leading marker. -/
theorem need_syntax :
    (∃ g, Leads g ∧ Models g prefixStore) ∧ (solve prefixStore).isSome = false := by
  constructor
  · refine ⟨⟨Empty.elim, fun _ => ⟨[],[some 3]⟩⟩, fun _ => rfl, ?_⟩
    rw [← Decision.replay_iff]
    decide
  · decide

#print axioms cyclic
#print axioms need_marker
#print axioms need_syntax

end Example
end Shape.Leading
