import Shape.SmallModel

/-!
# Independent groups of rows sharing one scalar assignment

A finite store can couple disjoint sets of row holes via dimension names.
Use a common alphabet reduction. Within each group compress its rows while
preserving the reduced dimension assignment. The per-hole cutoff uses the
group size in its exponent. Only pairs of holes inside one group need
rank paths. No path between unrelated ellipses is required.
-/

namespace Shape.Components

open Binding
open SmallModel (Within Skew Path bound)

variable {A D R : Type} {F K : Nat}

def names : Constraint A D R → List R
  | .same _ _ | .below _ _ => []
  | .flat t u | .fits t u | .marked t u => t.hole.toList ++ u.hole.toList

/-- Every pair of holes in one constraint has the same group.
Dimension names play no role in the partition. -/
def Linked (group : R → List R) (c : Constraint A D R) : Prop :=
  ∀ x ∈ names c, ∀ y ∈ names c, group x = group y

private theorem frame {g u : Val A D R}
    (c : Constraint A D R) (hd : g.dim = u.dim)
    (hr : ∀ x ∈ names c, g.row x = u.row x)
    (hc : c.holds g) : c.holds u := by
  have ax : g.axis = u.axis := by simp [Val.axis, hd]
  have ev (t : Term A D R) (h : ∀ x ∈ t.hole.toList, g.row x = u.row x) :
      t.eval g = t.eval u := by
    cases e : t.hole with
    | none => simp [Term.eval, e, ax]
    | some y => simp [Term.eval, ax, e, h y (by simp [e])]
  cases c <;> simp only [names, List.forall_mem_append] at hr <;>
    simp only [Constraint.holds] at hc ⊢
  · rwa [← ax]
  · rwa [← ax]
  · rwa [← ev _ hr.1, ← ev _ hr.2]
  · rwa [← ev _ hr.1, ← ev _ hr.2]
  · rwa [← ev _ hr.1, ← ev _ hr.2]

variable [DecidableEq R] {cs : Store A D R} {group : R → List R}

private def localStore (cs : Store A D R) (s : List R) : Store A D R :=
  cs.filter fun c => (names c).all (· ∈ s)

private theorem mem_local {s : List R} {c : Constraint A D R} :
    c ∈ localStore cs s ↔ c ∈ cs ∧ ∀ x ∈ names c, x ∈ s := by
  simp [localStore]

private theorem compress_group {g : Val A D R} {xs : Caps.Word A}
    (cover : ∀ x, x ∈ group x) (pos : 0 < F) (ok : ∀ c ∈ cs, Within F c)
    (paths : ∀ x y z, y ∈ group x → z ∈ group x → ∃ n ≤ K, Path cs y z n)
    (hg : Models g cs) (hs : Decision.Supported xs g)
    (s : List R) (hit : ∃ x, group x = s) :
    ∃ u, Models u (localStore cs s) ∧ u.dim = g.dim ∧
      ∀ y, (u.row y).flat.length ≤ bound F K s.length xs.length := by
  obtain ⟨x,rfl⟩ := hit
  -- Outside the group, reuse a representative so every row value is counted.
  let rep (y : R) := if y ∈ group x then y else x
  let v : Val A D R := ⟨g.dim, g.row ∘ rep⟩
  have mem (y : R) : rep y ∈ group x := by
    unfold rep
    split
    · assumption
    · exact cover x
  have fix (y : R) (hy : y ∈ group x) : v.row y = g.row y := by simp [v, rep, hy]
  have all (y : R) : ∃ z ∈ group x, v.row y = v.row z :=
    ⟨rep y, mem y, (fix (rep y) (mem y)).symm⟩
  have sat : Models v (localStore cs (group x)) := by
    intro c hc
    obtain ⟨m,sub⟩ := mem_local.mp hc
    exact frame (g := g) c rfl (fun y hy => (fix y (sub y hy)).symm) (hg c m)
  have sk : Skew K v := by
    intro y z
    obtain ⟨n,le,p⟩ := paths x (rep z) (rep y) (mem z) (mem y)
    exact Nat.le_trans (p.sound hg) (Nat.add_le_add_left le _)
  have support : Decision.Supported xs v := ⟨hs.1, fun y => hs.2 (rep y)⟩
  obtain ⟨u,hu,_,dim,len⟩ := SmallModel.compress (group x) all pos
    (fun c hc => ok c (mem_local.mp hc).1) sat support sk
  exact ⟨u,hu,dim,len⟩


variable [DecidableEq A]

/-- A separate bound for each group suffices for a single joint witness.
The left side puts no absolute bound on any row rank. -/
theorem small_model_path (group : R → List R) (cover : ∀ x, x ∈ group x)
    (locality : ∀ c ∈ cs, Linked group c) (pos : 0 < F) (ok : ∀ c ∈ cs, Within F c)
    (paths : ∀ x y z, y ∈ group x → z ∈ group x → ∃ n ≤ K, Path cs y z n) :
    (∃ g, Models g cs) ↔ ∃ g, Models g cs ∧
      ∀ x, (g.row x).flat.length ≤ bound F K (group x).length (Decision.alphabet cs).length := by
  constructor
  · rintro ⟨v,hv⟩
    obtain ⟨g,hg,hs,_⟩ := Decision.reduce hv
    let key (x : R) : {s : List R // ∃ y, group y = s} := ⟨group x, x, rfl⟩
    have existsLocal (s : {s : List R // ∃ y, group y = s}) :=
      compress_group cover pos ok paths hg hs s.val s.property
    let localVal (x : R) : Val A D R := Classical.choose (existsLocal (key x))
    have coherent (x y : R) (same : group x = group y) : localVal x = localVal y := by
      have eq : key x = key y := Subtype.ext same
      unfold localVal
      rw [eq]
    let u : Val A D R := ⟨g.dim, fun x => (localVal x).row x⟩
    refine ⟨u,?_,fun x => (Classical.choose_spec (existsLocal (key x))).2.2 x⟩
    intro c hc
    by_cases present : ∃ x, x ∈ names c
    · obtain ⟨x,hx⟩ := present
      have link (y : R) (hy : y ∈ names c) := locality c hc x hx y hy
      have lives : c ∈ localStore cs (group x) := mem_local.mpr
        ⟨hc, fun y hy => by rw [link y hy]; exact cover y⟩
      have spec := Classical.choose_spec (existsLocal (key x))
      refine frame (g := localVal x) (u := u) c spec.2.1 ?_ (spec.1 c lives)
      intro y hy
      change (localVal x).row y = (localVal y).row y
      rw [coherent x y (link y hy)]
    · exact frame (g := g) c rfl (fun x hx => (present ⟨x,hx⟩).elim) (hg c hc)
  · rintro ⟨g,hg,_⟩
    exact ⟨g,hg⟩

theorem solve_iff [DecidableEq D] (group : R → List R) (cover : ∀ x, x ∈ group x)
    (locality : ∀ c ∈ cs, Linked group c) (pos : 0 < F) (ok : ∀ c ∈ cs, Within F c)
    (paths : ∀ x y z, y ∈ group x → z ∈ group x → ∃ n ≤ K, Path cs y z n) :
    (Decision.solveWith (fun x => bound F K (group x).length (Decision.alphabet cs).length)
      cs).isSome = true ↔ ∃ g, Models g cs := by
  rw [Decision.solveWith_iff]
  exact (small_model_path group cover locality pos ok paths).symm

#print axioms small_model_path
#print axioms solve_iff


/-! ## Shared dimension control

x[d] ≈ x[a] and y[d] ≈ y[b] leave both row ranks free and unrelated.
Each store alone is satisfiable. Their conjunction requires a = b.
-/

namespace Control

def pin (x : Bool) (a : A) : Constraint A Unit Bool :=
  .flat ⟨[], some x, [.inl ()]⟩ ⟨[], some x, [.inr (some a)]⟩

omit [DecidableEq A] in
private theorem pins (g : Val A Unit Bool) (x : Bool) (a : A) :
    (pin x a).holds g ↔ g.dim () = some a := by
  simp [pin, Constraint.holds, Term.eval, Val.axis, Row.flat, ← List.append_assoc]

def pair (a b : A) : Store A Unit Bool := [pin false a, pin true b]

theorem pair_iff (a b : A) :
    (Decision.solveWith (fun _ => SmallModel.bound 1 0 1 (Decision.alphabet (pair a b)).length)
      (pair a b)).isSome = true ↔ a = b := by
  let group (x : Bool) := [x]
  have linked (x : Bool) (t : A) : Linked group (pin x t) := by
    simp [Linked, names, pin]
  have localities : ∀ c ∈ pair a b, Linked group c := by simp [pair, linked]
  have widths : ∀ c ∈ pair a b, Within 1 c := by simp [pair, Within, pin, SmallModel.width]
  have paths (x y z : Bool) (hy : y ∈ group x) (hz : z ∈ group x) :
      ∃ n ≤ 0, Path (pair a b) y z n := by
    simp [group] at hy hz
    subst y z
    exact ⟨0, Nat.le_refl _, Path.refl _⟩
  have decidePair := solve_iff group (by simp [group]) localities (by omega) widths paths
  refine decidePair.trans ?_
  constructor
  · rintro ⟨g, hg⟩
    have ha := (pins g false a).mp (hg _ (by simp [pair]))
    have hb := (pins g true b).mp (hg _ (by simp [pair]))
    exact Option.some.inj (ha.symm.trans hb)
  · rintro rfl
    refine ⟨⟨fun _ => some a, fun _ => ⟨[], []⟩⟩, ?_⟩
    simp [pair, Models, pins]

#print axioms pair_iff
end Control
end Shape.Components
