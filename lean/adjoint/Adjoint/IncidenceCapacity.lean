import Adjoint.IncidenceLayout

/-!
# Capacity by distinct output neighborhoods

An output uses a set of operand pairs. A nontrivial set contributes its
cardinality once, even if many outputs use it. All singleton sets together
contribute at most one constant gate.
-/

namespace Adjoint.Tropical.Rounded.Incidence
open Storage

variable {I A B C : Type} (a : Assignment I A B C)
  [DecidableEq A] [DecidableEq B] [DecidableEq C]

/-- Canonical order comes from the whole assignment. -/
def neighborhood (c : C) :=
  (keys (pair a) a.events).filter fun p =>
    a.events.any fun i => decide (a.output i = c ∧ pair a i = p)

def windows := keys (neighborhood a) (keys a.output a.events)

def capacity : Nat :=
  let ws := windows a
  (if ws.any (fun w => w.length == 1) then 1 else 0) +
    ((ws.filter fun w => 1 < w.length).map List.length).sum

theorem mem_neighborhood (p : A × B) (c : C) :
    p ∈ neighborhood a c ↔ ∃ i ∈ a.events, a.output i = c ∧ pair a i = p := by
  simp only [neighborhood, List.mem_filter, List.any_eq_true, decide_eq_true_eq]
  exact ⟨And.right, fun ⟨i,hi,h,e⟩ => ⟨mem_keys.mpr ⟨i,hi,e⟩,i,hi,h,e⟩⟩

theorem mem_windows (w : List (A × B)) :
    w ∈ windows a ↔ ∃ i ∈ a.events, neighborhood a (a.output i) = w := by
  rw [windows, mem_keys]
  constructor
  · rintro ⟨c,hc,eq⟩
    obtain ⟨i,hi,rfl⟩ := mem_keys.mp hc
    exact ⟨i,hi,eq⟩
  · exact fun ⟨i,hi,eq⟩ => ⟨_, mem_keys.mpr ⟨i,hi,rfl⟩, eq⟩

private theorem nd (c : C) : (neighborhood a c).Nodup :=
  List.Pairwise.filter _ (keys_nodup _ _)

private theorem here {i : I} (hi : i ∈ a.events) : pair a i ∈ neighborhood a (a.output i) :=
  (mem_neighborhood a _ _).mpr ⟨i,hi,rfl,rfl⟩

theorem rivals_eq (i : I) :
    rivals a i = (neighborhood a (a.output i)).filter (· != pair a i) := by
  rw [neighborhood, List.filter_filter]
  apply List.filter_congr
  intro p _
  rw [Bool.eq_iff_iff]
  simp only [decide_eq_true_eq, Bool.and_eq_true, List.any_eq_true,
    bne_iff_ne, Assignment.describe, List.mem_map, List.mem_filter, pair]
  grind

theorem singleton {i : I} (hi : i ∈ a.events) :
    rivals a i = [] ↔ (neighborhood a (a.output i)).length = 1 := by
  rw [rivals_eq, List.eq_nil_iff_forall_not_mem]
  simp only [List.mem_filter, bne_iff_ne]
  have mem := here a hi
  constructor
  · intro h
    have sub : neighborhood a (a.output i) ⊆ [pair a i] := by
      intro p hp
      exact List.mem_singleton.mpr (Classical.byContradiction fun ne => h p ⟨hp,ne⟩)
    have le := (nd a _).length_le_of_subset sub
    have pos := List.length_pos_of_mem mem
    simp only [List.length_singleton] at le
    omega
  · intro len
    obtain ⟨p,e⟩ := List.length_eq_one_iff.mp len
    rw [e] at mem ⊢
    simp [List.mem_singleton.mp mem]

private def label (w : List (A × B)) (p : A × B) :=
  some (p, w.filter (· != p))

private theorem injective {w v : List (A × B)} {p q : A × B}
    (hw : w ∈ windows a) (hv : v ∈ windows a) (hp : p ∈ w) (hq : q ∈ v)
    (eq : label w p = label v q) : w = v := by
  obtain ⟨i,_,rfl⟩ := (mem_windows a w).mp hw
  obtain ⟨j,_,rfl⟩ := (mem_windows a v).mp hv
  obtain ⟨rfl, eq⟩ := Prod.mk.inj (Option.some.inj eq)
  apply List.filter_congr
  intro r mem
  have iff : r ∈ neighborhood a (a.output i) ↔ r ∈ neighborhood a (a.output j) := by
    by_cases h : r = p
    · simp [h, hp, hq]
    · have e := congrArg (fun ws => r ∈ ws) eq
      simpa [h] using e
  rw [Bool.eq_iff_iff]
  simpa only [neighborhood, List.mem_filter, mem, true_and] using iff

private def blocks (ws : List (List (A × B))) :=
  ws.flatMap fun w => w.map (label w)

private theorem blocks_nodup {ws : List (List (A × B))}
    (sub : ws ⊆ windows a) (uniq : ws.Nodup) : (blocks ws).Nodup := by
  induction ws with
  | nil => simp [blocks]
  | cons w ws ih =>
    obtain ⟨fresh,tail⟩ := List.nodup_cons.mp uniq
    have hw := sub (List.mem_cons_self (a := w) (l := ws))
    rw [show blocks (w :: ws) = w.map (label w) ++ blocks ws from List.flatMap_cons,
      List.nodup_append]
    refine ⟨?_, ih (fun _ h => sub (.tail _ h)) tail, ?_⟩
    · obtain ⟨i,_,rfl⟩ := (mem_windows a w).mp hw
      exact List.pairwise_map.mpr ((nd a _).imp fun ne eq => ne (Prod.mk.inj (Option.some.inj eq)).1)
    · rintro _ hx _ hy rfl
      obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hx
      obtain ⟨v,hv,entry⟩ := List.mem_flatMap.mp hy
      obtain ⟨q,hq,eq⟩ := List.mem_map.mp entry
      exact fresh (injective a hw (sub (.tail _ hv)) hp hq eq.symm ▸ hv)

/-- Distinct blocks need disjoint cells. Within each block a pair's
competitors are exactly the other pairs in the block. -/
private def catalog :=
  let ws := windows a
  (if ws.any (fun w => w.length == 1) then [none] else []) ++
    blocks (ws.filter fun w => 1 < w.length)

private theorem catalog_nodup : (catalog a).Nodup := by
  simp only [catalog, List.nodup_append]
  refine ⟨by split <;> simp, blocks_nodup a (fun _ h => (List.mem_filter.mp h).1)
    (List.Pairwise.filter _ (keys_nodup _ _)), ?_⟩
  intro x hx y hy
  obtain ⟨_,_,entry⟩ := List.mem_flatMap.mp hy
  obtain ⟨_,_,rfl⟩ := List.mem_map.mp entry
  split at hx <;> simp_all [label]

private theorem mem_catalog (z : Option ((A × B) × List (A × B))) :
    z ∈ keys (key a) a.events ↔ z ∈ catalog a := by
  rw [mem_keys]
  simp only [catalog, List.mem_append, blocks, List.mem_flatMap, List.mem_filter, List.mem_map,
    decide_eq_true_eq]
  constructor
  · rintro ⟨i,hi,rfl⟩
    have hw := (mem_windows a _).mpr ⟨i,hi,rfl⟩
    by_cases empty : rivals a i = []
    · left
      have any : ((windows a).any fun w => w.length == 1) = true :=
        List.any_eq_true.mpr ⟨_,hw,beq_iff_eq.mpr ((singleton a hi).mp empty)⟩
      simp [key,empty,any]
    · rw [key, ite_eq_right empty]
      have ne := mt (singleton a hi).mpr empty
      have pos := List.length_pos_of_mem (here a hi)
      exact .inr ⟨_, ⟨hw,by omega⟩, _,here a hi,by rw [rivals_eq]; rfl⟩
  · rintro (hz | ⟨w,⟨hw,many⟩,p,hp,rfl⟩)
    · split at hz
      · next any =>
        obtain ⟨w,hw,one⟩ := List.any_eq_true.mp any
        obtain ⟨i,hi,rfl⟩ := (mem_windows a w).mp hw
        obtain rfl := List.mem_singleton.mp hz
        exact ⟨i,hi,ite_eq_left ((singleton a hi).mpr (beq_iff_eq.mp one))⟩
      · contradiction
    · obtain ⟨i,_,rfl⟩ := (mem_windows a w).mp hw
      obtain ⟨j,hj,eq,rfl⟩ := (mem_neighborhood a p _).mp hp
      have ne : rivals a j ≠ [] := by
        intro empty
        rw [← eq,(singleton a hj).mp empty] at many
        omega
      exact ⟨j,hj,by rw [key, ite_eq_right ne,rivals_eq,eq]; rfl⟩

theorem capacity_eq : (packed a.events (key a)).cells = capacity a := by
  have size : (catalog a).length = capacity a := by
    simp only [catalog, capacity, List.length_append, blocks, List.length_flatMap, List.length_map]
    split <;> rfl
  rw [← size]
  exact Nat.le_antisymm
    ((keys_nodup _ _).length_le_of_subset fun z => (mem_catalog a z).mp)
    ((catalog_nodup a).length_le_of_subset fun z => (mem_catalog a z).mpr)

/-- Count only distinct output neighborhoods. The packed direct layout
attains this capacity for every comparison with the two contrast tables. -/
theorem minimum {X Y : Type} {s : OrderTest X Y} (w : Contrast s) :
    (∃ p, Safe a s p ∧ p.cells = capacity a) ∧ ∀ p, Safe a s p → capacity a ≤ p.cells :=
  ⟨⟨_,(packed_optimal a w).1,capacity_eq a⟩,
   fun p h => (capacity_eq a) ▸ (packed_optimal a w).2 p h⟩

#print axioms capacity_eq
#print axioms minimum
end Adjoint.Tropical.Rounded.Incidence

namespace Adjoint.Tropical.Rounded.Incidence.Examples
open Storage

private def pairs {T : Type} (xs : List Nat) (ys : List T) :=
  xs.flatMap fun i => ys.map fun j => (i,j)

-- Five neighborhoods of two pairs each. Anti-diagonals share a neighborhood.
private def diagonal : Assignment (Nat × Nat × Nat) (Nat × Nat) Nat (Nat × Nat) :=
  ⟨pairs [0,1,2] (pairs [0,1,2] [0,1]), fun (i,j,k) => (i+j,k),
   fun (_,_,k) => k, fun (i,j,_) => (i,j)⟩

-- One pair repeats within each of four outputs.
private def repeated :
    Assignment (Nat × Nat × Nat × Nat) (Nat × Nat) (Nat × Nat) (Nat × Nat) :=
  ⟨pairs [0,1] (pairs [0,1] (pairs [0,1] [0,1])), fun (i,_,u,v) => (i,u+v),
   fun (_,j,u,v) => (j,u+v), fun (i,j,_,_) => (i,j)⟩

-- Different singleton neighborhoods all share the constant gate.
private def outer : Assignment (Nat × Nat) Nat Nat (Nat × Nat) :=
  ⟨pairs [0,1] [0,1], Prod.fst, Prod.snd, id⟩

-- Two overlapping windows per column. Six pairs, eight required cells.
private def overlap : Assignment (Nat × Nat × Nat) Nat Nat (Nat × Nat) :=
  ⟨pairs [0,1] (pairs [0,1] [0,1]), fun (o,_,w) => o+w,
   fun (_,j,_) => j, fun (o,j,_) => (o,j)⟩

#guard diagonal.events.length == 18 && capacity diagonal == 10
#guard repeated.events.length == 16 && capacity repeated == 12
#guard outer.events.length == 4 && capacity outer == 1
#guard overlap.events.length == 8 && capacity overlap == 8
#guard !supports overlap.events (key overlap) (packed overlap.events (pair overlap))
#guard capacity { outer with events := [] } == 0

/-- One output sees three corners. The other adds the opposite corner.
Look at the selected (0,0) in each. -/
private def corners : Assignment (Nat × Nat × Nat) Nat Nat Nat :=
  ⟨[(0,0,0),(0,1,0),(0,0,1), (1,0,0),(1,1,0),(1,0,1),(1,1,1)],
   fun (_,i,_) => i, fun (_,_,j) => j, fun (o,_,_) => o⟩

-- Integer addition makes the extra comparison redundant.
#guard corners.signature (0,0,0) == corners.signature (1,0,0)
-- Raising both coordinates of the opposite pair rounds the two adjacent
-- corners down to the selected score and leaves a strict winner opposite.
#guard test corners rounded true (1,1) (0,0,0)
#guard !test corners rounded true (1,1) (1,0,0)
#guard capacity corners == 7

end Adjoint.Tropical.Rounded.Incidence.Examples
