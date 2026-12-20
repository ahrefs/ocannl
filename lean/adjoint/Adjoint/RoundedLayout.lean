import Adjoint.Rounded

/-! Direct storage and pullbacks for rounded matrix gates. -/

namespace Adjoint.Tropical.Rounded.Matrix
open Storage Routing

variable {I J K B X Y : Type} (m : Matrix I J K B)

def Safe (s : OrderTest X Y) (p : Layout (I × J × K)) : Prop :=
  ∀ x y, Stores m.assignment.events p (m.gate s x y)

variable [DecidableEq I] [DecidableEq K] [DecidableEq B]

/-- Safety for the six probe scores is necessary and sufficient
for any order test admitting the probe table. -/
theorem probe_iff {s : OrderTest X Y} (w : Witness s) (p : Layout (I × J × K)) :
    m.Safe probe p ↔ m.Safe s p := by
  constructor
  · intro tests x y
    obtain ⟨bounds,_⟩ := store_iff.mp (tests (fun _ => false) (fun _ => .zero))
    refine store_iff.mpr ⟨bounds, ?_⟩
    intro e he f hf eq
    exact m.key_sound he hf (m.recover hf (fun u v =>
      (store_iff.mp (tests u v)).2 e he f hf eq)) s x y
  · intro all x y
    rw [← show m.gate s (w.left ∘ x) (w.right ∘ y) = m.gate probe x y from
      funext (m.gate_probe w x y)]
    exact all _ _

theorem universal_iff {s : OrderTest X Y} (w : Witness s) (p : Layout (I × J × K)) :
    Universal m.assignment.events m.key p ↔ m.Safe s p := by
  constructor
  · intro u x y
    obtain ⟨bounds, same⟩ := store_iff.mp (u _ id)
    exact store_iff.mpr ⟨bounds, fun e he f hf eq =>
      m.key_sound he hf (same e he f hf eq) s x y⟩
  · intro safe V inst v
    obtain ⟨bounds,_⟩ := store_iff.mp (safe (fun _ => w.left false) (fun _ => w.right .zero))
    refine store_iff.mpr ⟨bounds, ?_⟩
    intro e he f hf eq
    exact congrArg v ((m.key_iff w he hf).mpr fun x y =>
      (store_iff.mp (safe x y)).2 e he f hf eq)

theorem supports_iff_safe {s : OrderTest X Y} (w : Witness s) (p : Layout (I × J × K)) :
    supports m.assignment.events m.key p = true ↔ m.Safe s p :=
  supports_iff.trans (m.universal_iff w p)

theorem packed_optimal {s : OrderTest X Y} (w : Witness s) :
    m.Safe s (packed m.assignment.events m.key) ∧
    ∀ p, m.Safe s p → (packed m.assignment.events m.key).cells ≤ p.cells :=
  ⟨(m.universal_iff w _).mp (packed_safe _ _),
    fun _ safe => packed_minimal ((m.universal_iff w _).mpr safe)⟩

omit [DecidableEq I] [DecidableEq K] [DecidableEq B] in
theorem reload_eq {s : OrderTest X Y} {p : Layout (I × J × K)} (safe : m.Safe s p)
    (x : I × K → X) (y : B → Y) (e : I × J × K) (he : e ∈ m.assignment.events) :
    m.assignment.reload p (m.gate s x y) e = m.gate s x y e := by
  obtain ⟨bounds, same⟩ := store_iff.mp (safe x y)
  unfold Assignment.reload
  rw [dite_eq_left (bounds e he)]
  exact materialize_read same e he _

omit [DecidableEq I] [DecidableEq K] [DecidableEq B] in
/-- Preserve the exact sequence of deposits, so the update may even
include rounding. Neither the fold order nor the state type changes. -/
theorem replay {s : OrderTest X Y} {p : Layout (I × J × K)} (safe : m.Safe s p)
    (x : I × K → X) (y : B → Y)
    {State : Type} (step : State → (I × J × K) → Bool → State) (init : State) :
    m.assignment.events.foldl
      (fun a e => step a e (m.assignment.reload p (m.gate s x y) e)) init =
    m.assignment.events.foldl (fun a e => step a e (m.gate s x y e)) init := by
  let run (g : I × J × K → Bool) :=
    m.assignment.events.map fun e => (e,g e)
  have eq : run (m.assignment.reload p (m.gate s x y)) = run (m.gate s x y) :=
    List.map_congr_left fun e he => congrArg (Prod.mk e) (m.reload_eq safe x y e he)
  have same := congrArg (fun l => List.foldl (fun a t => step a t.1 t.2) init l) eq
  simpa only [run, List.foldl_map] using same

theorem pullbacks {s : OrderTest X Y} {p : Layout (I × J × K)} (safe : m.Safe s p)
    (x : I × K → X) (y : B → Y) (z : I × J → Int) :
    m.assignment.gradients (m.assignment.reload p (m.gate s x y)) z =
      m.assignment.gradients (m.gate s x y) z := by
  unfold Assignment.gradients
  apply Prod.ext <;> apply scatter_congr <;> intro e he <;> rw [m.reload_eq safe x y e he]

#print axioms probe_iff
#print axioms supports_iff_safe
#print axioms packed_optimal
#print axioms replay
#print axioms pullbacks

section
variable {A C : Type}

private def pairs (as : List A) (cs : List C) := as.flatMap fun a => cs.map (a, ·)

private theorem pairs_mem {as : List A} {cs : List C} {a : A} {c : C} :
    (a,c) ∈ pairs as cs ↔ a ∈ as ∧ c ∈ cs := by
  simp [pairs]

private theorem pairs_nodup {as : List A} {cs : List C} (ha : as.Nodup) (hc : cs.Nodup) :
    (pairs as cs).Nodup := by
  induction as with
  | nil => simp [pairs]
  | cons a as ih =>
    obtain ⟨fresh,tail⟩ := List.nodup_cons.mp ha
    rw [show pairs (a :: as) cs = cs.map (a, ·) ++ pairs as cs from List.flatMap_cons,
      List.nodup_append]
    refine ⟨List.pairwise_map.mpr (hc.imp fun h eq => h (Prod.mk.inj eq).2), ih tail, ?_⟩
    rintro _ hx _ hy rfl
    obtain ⟨c,_,rfl⟩ := List.mem_map.mp hx
    exact fresh (pairs_mem.mp hy).1

private theorem pairs_length (as : List A) (cs : List C) :
    (pairs as cs).length = as.length * cs.length := by
  induction as with
  | nil => simp [pairs]
  | cons a as ih =>
    rw [show pairs (a :: as) cs = cs.map (a, ·) ++ pairs as cs from List.flatMap_cons,
      List.length_append, List.length_map, ih, List.length_cons, Nat.succ_mul, Nat.add_comm]

private theorem count {xs ys : List A} (nx : xs.Nodup) (ny : ys.Nodup)
    (same : ∀ a, a ∈ xs ↔ a ∈ ys) : xs.length = ys.length :=
  Nat.le_antisymm (nx.length_le_of_subset fun a => (same a).mp)
    (ny.length_le_of_subset fun a => (same a).mpr)

private theorem distinct [DecidableEq A] {a : A} {as : List A} :
    a ∈ keys id as ↔ a ∈ as := by simp [mem_keys]

end

/-- Inspect only row indices, tap indices and right profiles. In
particular this count does not enumerate any row-column pairs. -/
def capacity : Nat :=
  if m.rows.isEmpty || m.cols.isEmpty then 0
  else if (keys id m.taps).length = 1 then 1
  else (keys id m.rows).length * (keys id m.taps).length *
    (keys (fun j => m.taps.map (m.addr j)) m.cols).length

theorem capacity_eq : (packed m.assignment.events m.key).cells = m.capacity := by
  unfold capacity packed
  simp only [Bool.or_eq_true, List.isEmpty_iff]
  split
  · next empty =>
    have no : m.assignment.events = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      rintro ⟨i,j,k⟩ h
      obtain ⟨hi,hj,_⟩ := m.mem.mp h
      rcases empty with e | e <;> simp_all
    simp [no, keys]
  · next someData =>
    split
    · next one =>
      obtain ⟨k,hk⟩ := List.length_eq_one_iff.mp one
      have unique : ∀ l, l ∈ m.taps ↔ l = k := fun l => by
        rw [← distinct, hk, List.mem_singleton]
      obtain ⟨i,hi⟩ := List.exists_mem_of_ne_nil m.rows (fun h => someData (.inl h))
      obtain ⟨j,hj⟩ := List.exists_mem_of_ne_nil m.cols (fun h => someData (.inr h))
      have const : ∀ i j, m.key (i,j,k) = none := by
        intro a b
        simp [key, List.all_eq_true, unique]
      apply count (keys_nodup _ _) (show [none].Nodup from by simp)
      intro v
      rw [mem_keys, List.mem_singleton]
      constructor
      · rintro ⟨⟨a,b,l⟩,h,rfl⟩
        rw [(unique l).mp (m.mem.mp h).2.2, const]
      · rintro rfl
        exact ⟨_,m.mem.mpr ⟨hi,hj,(unique k).mpr rfl⟩, const i j⟩
    · next many =>
      have diff : ∀ k ∈ m.taps, ¬∀ l ∈ m.taps, l = k := by
        intro k hk all
        apply many
        apply count (keys_nodup _ _) (show [k].Nodup from by simp)
        intro l
        rw [distinct, List.mem_singleton]
        exact ⟨all l, by rintro rfl; exact hk⟩
      let ps := keys (fun j => m.taps.map (m.addr j)) m.cols
      let full := pairs (pairs (keys id m.rows) (keys id m.taps)) ps
      have nd : (full.map some).Nodup := by
        apply List.pairwise_map.mpr
        exact (pairs_nodup (pairs_nodup (keys_nodup _ _) (keys_nodup _ _))
          (keys_nodup _ _)).imp fun h eq => h (Option.some.inj eq)
      have size : (full.map some).length = (keys id m.rows).length *
          (keys id m.taps).length * ps.length := by simp [full, pairs_length]
      refine Eq.trans (count (keys_nodup _ _) nd ?_) size
      intro v
      rw [mem_keys, List.mem_map]
      constructor
      · rintro ⟨⟨i,j,k⟩,h,rfl⟩
        obtain ⟨hi,hj,hk⟩ := m.mem.mp h
        refine ⟨((i,k),m.taps.map (m.addr j)), pairs_mem.mpr
          ⟨pairs_mem.mpr ⟨distinct.mpr hi, distinct.mpr hk⟩, mem_keys.mpr ⟨j,hj,rfl⟩⟩, ?_⟩
        simp only [key, List.all_eq_true, decide_eq_true_eq, diff k hk, ↓reduceIte]
      · rintro ⟨⟨⟨i,k⟩,profile⟩,h,rfl⟩
        obtain ⟨hik,hp⟩ := pairs_mem.mp h
        obtain ⟨hi,hk⟩ := pairs_mem.mp hik
        obtain ⟨j,hj,rfl⟩ := mem_keys.mp hp
        refine ⟨_, m.mem.mpr ⟨distinct.mp hi,hj,distinct.mp hk⟩, ?_⟩
        simp only [key, List.all_eq_true, decide_eq_true_eq, diff k (distinct.mp hk), ↓reduceIte]

#print axioms capacity_eq
end Adjoint.Tropical.Rounded.Matrix

namespace Adjoint.Tropical.Rounded
open Storage

-- Distinguish profiles even if their *sets* of right addresses agree.
-- Two columns share [0,1], the third is [1,0].
private def partialAlias : Matrix Nat Nat Nat Nat :=
  ⟨[0,0,1], [0,1,2], [0,1,1], fun j k => if j = 2 then 1-k else k⟩

#guard partialAlias.capacity == 8
#guard !supports partialAlias.assignment.events partialAlias.key
  ⟨4, fun (i,_,k) => 2*i+k⟩
#guard supports partialAlias.assignment.events partialAlias.key
  ⟨8, fun (i,j,k) => 4*i + (if j = 2 then 2 else 0) + k⟩
#guard { partialAlias with taps := [1,1] }.capacity == 1
#guard { partialAlias with taps := [] }.capacity == 0
#guard { partialAlias with cols := [] }.capacity == 0
#guard { partialAlias with rows := ([] : List Nat) }.capacity == 0

end Adjoint.Tropical.Rounded
