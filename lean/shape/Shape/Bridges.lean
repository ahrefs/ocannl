import Shape.SmallModel

/-!
# Asynchronous pumping through a star of row comparisons

Project a cut on the shared result to each operand. It either stays on the
left, is absorbed by the broadcast gap, or reaches the right at an offset
depending on the gap. Each leaf keeps one marker for all its local uses.
-/

namespace Shape.Bridges

open Binding SmallModel
open Caps (Word)

variable {A D R : Type} {i j F d : Nat}

/-- A leaf can remain unchanged, or undergo a shortening compatible
with every one-hole source constraint up to width F. -/
private inductive Local (F : Nat) (r : Row A) : Row A → Prop
  | same : Local F r r
  | erase {p q : Nat} (lt : p < q) (long : q+F+F ≤ r.flat.length)
      (eq : signature F p r = signature F q r) : Local F r (shrink p q r)

private structure Move (i j F d : Nat) (r s : Row A) (e : Nat) : Prop where
  valid : Local F r s
  length : s.flat.length + e + (j-i) = r.flat.length + d
  gap : e ≤ d
  commute : ∀ a b : Word A, a.length ≤ F →
    cut (i+F) (j+F) (a ++ expand r d ++ b) = a ++ expand s e ++ b

private inductive Tag (A : Type)
  | left (xs : Word A)
  | right (xs : Word A)
  | gap
  | nearLeft (distance : Nat)
  | nearRight (distance : Nat)

private def tag (F d i : Nat) (r : Row A) : Tag A :=
  let m := r.left.length
  if i+F+F ≤ m then .left (window F i r.left)
  else if i < m then .nearLeft (m-i-1)
  else if i+F ≤ m+d then .gap
  else if i < m+d then .nearRight (m+d-i-1)
  else .right (window F (i-(m+d)) r.right)

private theorem left_move (r : Row A) (d : Nat) (lt : i < j)
    (long : j+F+F ≤ r.left.length) (eq : window F i r.left = window F j r.left) :
    Move i j F d r (shrink i j r) d := by
  have keep : cut (i-r.left.length) (j-r.left.length) r.right = r.right := by
    simp [cut, Nat.sub_eq_zero_of_le (show i ≤ r.left.length by omega),
      Nat.sub_eq_zero_of_le (show j ≤ r.left.length by omega)]
  refine ⟨.erase lt (by simp [Row.flat]; omega) ?_, ?_, Nat.le_refl _, ?_⟩
  · have side (k : Nat) (hk : k ≤ j) : window F k r.flat = window F k r.left := by
      unfold window Row.flat
      rw [List.drop_append_of_le_length (by omega), List.take_append_of_le_length (by
        simp only [List.length_drop]; omega)]
    rw [signature, signature, side i (by omega), side j (by omega), eq]
    congr 1
    omega
  · simp only [shrink, Row.flat, cut, List.length_append, List.length_take, List.length_drop]
    omega
  · intro a b pre
    have e := cut_ctx a r.left (List.replicate d none ++ r.right ++ b) lt
      F pre (by omega) (by omega) eq
    simpa only [expand, shrink, keep, List.append_assoc] using e

private theorem right_move (r : Row A) (lt : i < j)
    (start : r.left.length+d ≤ i) (long : j+F+F ≤ r.flat.length + d)
    (eq : window F (i-(r.left.length+d)) r.right = window F (j-(r.left.length+d)) r.right) :
    Move i j F d r (shrink (i-d) (j-d) r) d := by
  have keep : cut (i-d) (j-d) r.left = r.left := by
    simp [cut, List.take_of_length_le (show r.left.length ≤ i-d by omega),
      List.drop_of_length_le (show r.left.length ≤ j-d by omega)]
  refine ⟨.erase (by omega) (by omega) ?_, ?_, Nat.le_refl _, ?_⟩
  · have side (k : Nat) (hk : i ≤ k) :
        signature F (k-d) r = (0,window F (k-(r.left.length+d)) r.right) := by
      simp only [signature, window, Row.flat, List.drop_append,
        List.drop_of_length_le (show r.left.length ≤ k-d by omega), List.nil_append,
        show k-d-r.left.length = k-(r.left.length+d) by omega,
        show r.left.length - (k-d) = 0 by omega, Nat.min_zero]
    rw [side i (by omega), side j (by omega), eq]
  · simp only [shrink, Row.flat, cut, List.length_append, List.length_take, List.length_drop]
    simp only [Row.flat, List.length_append] at long
    omega
  · intro a b pre
    simp only [Row.flat, List.length_append] at long
    let m := r.left.length + d
    have e := cut_ctx (a ++ r.left ++ List.replicate d none) r.right b
      (show i-m < j-m by unfold m; omega) (F+m)
      (by simp [m]; omega) (by simp [m]; omega) (by unfold m; omega) eq
    rw [show i-m+(F+m) = i+F by unfold m; omega, show j-m+(F+m) = j+F by unfold m; omega] at e
    simpa only [expand, shrink, keep, List.append_assoc,
      show i-d-r.left.length = i-m by unfold m; omega,
      show j-d-r.left.length = j-m by unfold m; omega] using e

private theorem gap_move (r : Row A) (lt : i < j)
    (start : r.left.length ≤ i) (stop : j+F ≤ r.left.length+d) :
    Move i j F d r r (d-(j-i)) := by
  refine ⟨.same, by omega, by omega, ?_⟩
  intro a b pre
  have e := cut_gap (a ++ r.left) (r.right ++ b) d
    (show i+F < j+F by omega) (by simp; omega) (by simp; omega)
  simpa only [expand, List.append_assoc, show j+F-(i+F)=j-i by omega] using e

private theorem move (r : Row A) (lt : i < j) (long : j+F+F ≤ r.flat.length+d)
    (eq : tag F d i r = tag F d j r) : ∃ s e, Move i j F d r s e := by
  simp only [tag] at eq
  split at eq <;> split at eq <;> repeat' first | contradiction | split at eq
  · exact ⟨_,_, left_move r d lt (by omega) (Tag.left.inj eq)⟩
  · have := Tag.nearLeft.inj eq
    omega
  · exact ⟨_,_,gap_move r lt (by omega) (by omega)⟩
  · have := Tag.nearRight.inj eq
    omega
  · exact ⟨_,_,right_move r lt (by omega) long (Tag.right.inj eq)⟩


private theorem Local.support {r s : Row A} (l : Local F r s) {xs : Word A}
    (hr : ∀ a ∈ r.flat, a ∈ xs) : ∀ a ∈ s.flat, a ∈ xs := by
  cases l with
  | same => exact hr
  | erase =>
    intro a ha
    apply hr
    simp only [Row.flat, shrink, cut, List.mem_append] at ha ⊢
    rcases ha with (u|v) | (u|v)
    · exact .inl (List.mem_of_mem_take u)
    · exact .inl (List.mem_of_mem_drop v)
    · exact .inr (List.mem_of_mem_take u)
    · exact .inr (List.mem_of_mem_drop v)

private theorem Local.locality {g v : Val A D R} (dim : v.dim = g.dim)
    (x : R) (c : Constraint A D R) (only : ∀ y ∈ Decision.holes c, y = x)
    (pos : 0 < F) (l : Local F (g.row x) (v.row x)) (ok : Within F c)
    (hc : c.holds g) : c.holds v := by
  let u : Val A D R := ⟨g.dim,fun _ => g.row x⟩
  let z : Val A D R := ⟨g.dim,fun _ => v.row x⟩
  have start : c.holds u :=
    (Decision.agree g u c (fun _ _ => rfl)
      (fun y hy => by rw [only y hy])).mpr hc
  apply (Decision.agree z v c (fun a _ => congrFun dim a)
    (fun y hy => by rw [only y hy])).mpr
  have transfer {s : Row A} (m : Local F (g.row x) s) :
      c.holds (⟨g.dim,fun _ => s⟩ : Val A D R) := by
    cases m with
    | same => exact start
    | @erase p q lt long eq =>
      have cutOk : Pump u p q (F+0) := ⟨pos,lt,fun _ => by
        change q + (F+0) ≤ (g.row x).flat.length; omega, fun _ => eq⟩
      have sk : Skew 0 u := fun _ _ => Nat.le_refl _
      cases c with
      | flat t t' => exact cutOk.flat t t' ok.1 ok.2 start
      | fits t t' => exact cutOk.fits (fun _ => long) sk t t' ok.1 ok.2 start
      | marked _ _ => exact False.elim ok
      | _ => exact start
  exact transfer l

/-- A local constraint reads at most one row name. Arbitrarily many
such constraints can mention the same name. -/
def Own (c : Constraint A D R) := ∀ x ∈ Decision.holes c, ∀ y ∈ Decision.holes c, y = x

private theorem own_move {g v : Val A D R} (dim : v.dim = g.dim)
    (c : Constraint A D R) (own : Own c) (pos : 0 < F)
    (all : ∀ x, Local F (g.row x) (v.row x)) (ok : Within F c)
    (hc : c.holds g) : c.holds v := by
  by_cases h : ∃ x, x ∈ Decision.holes c
  · obtain ⟨x,hx⟩ := h
    exact Local.locality dim x c (own x hx) pos (all x) ok hc
  · exact (Decision.agree g v c (fun a _ => congrFun dim a)
      (fun x hx => (h ⟨x,hx⟩).elim)).mpr hc

private theorem Move.term {g v : Val A D R} {e : Nat} {x : R} (dim : v.dim = g.dim)
    (m : Move i j F d (g.row x) (v.row x) e)
    (t : Term A D R) (h : t.hole = some x) (ok : width t ≤ F) :
    cut (i+F) (j+F) (expand (t.eval g) d) = expand (t.eval v) e := by
  have axis : g.axis = v.axis := by simp [Val.axis,dim]
  unfold width at ok
  have k := m.commute (t.left.map g.axis) (t.right.map g.axis) (by simp; omega)
  simpa [Term.eval,h,expand,List.append_assoc,axis] using k

private theorem bridge_move {g v : Val A D R} {e : Nat} {x y : R} (dim : v.dim = g.dim)
    (m : Move i j F 0 (g.row x) (v.row x) 0)
    (n : Move i j F d (g.row y) (v.row y) e)
    (t u : Term A D R) (ht : t.hole = some x) (hu : u.hole = some y)
    (wt : width t ≤ F) (wu : width u ≤ F) (lt : i < j)
    (rank : (t.eval g).flat.length = (u.eval g).flat.length + d)
    (h : (Constraint.fits t u).holds g) : (Constraint.fits t u).holds v := by
  simp only [Constraint.holds,fits_gap] at h ⊢
  have eq : (t.eval v).flat.length = (u.eval v).flat.length + e := by
    have := m.length
    have := n.length
    rw [rank_open g t ht, rank_open g u hu] at rank
    rw [rank_open v t ht, rank_open v u hu]
    omega
  have hc := h.2
  rw [show (t.eval g).flat.length - (u.eval g).flat.length = d by omega] at hc
  have cc := checks_cut _ _ (by rw [expand_len, rank]) hc (show i+F < j+F by omega)
  have left : cut (i+F) (j+F) (t.eval g).flat = (t.eval v).flat := by
    simpa [expand,Row.flat] using m.term dim t ht wt
  rw [left,n.term dim u hu wu] at cc
  exact ⟨by omega, by rw [show (t.eval v).flat.length - (u.eval v).flat.length = e by omega]; exact cc⟩


private def tags (F : Nat) (xs : Word A) : List (Tag A) :=
  [.gap] ++ (words xs F).map Tag.left ++ (words xs F).map Tag.right ++
    (List.range (F+F)).map Tag.nearLeft ++ (List.range F).map Tag.nearRight

private theorem tag_mem {xs : Word A} {r : Row A}
    (support : ∀ a ∈ r.flat, a ∈ xs) (long : i+F ≤ r.flat.length+d) :
    tag F d i r ∈ tags F xs := by
  have l := (List.forall_mem_append.mp support).1
  have b := (List.forall_mem_append.mp support).2
  simp only [Row.flat,List.length_append] at long
  unfold tag
  dsimp only
  simp only [tags, List.mem_append, List.mem_singleton]
  split
  · refine .inl (.inl (.inl (.inr (List.mem_map.mpr ⟨_,?_,rfl⟩))))
    exact words_mem (by simp [window]; omega)
      (fun _ h => l _ (List.mem_of_mem_drop (List.mem_of_mem_take h)))
  split
  · exact .inl (.inr (List.mem_map.mpr ⟨_,List.mem_range.mpr (by omega),rfl⟩))
  split
  · exact .inl (.inl (.inl (.inl rfl)))
  split
  · exact .inr (List.mem_map.mpr ⟨_,List.mem_range.mpr (by omega),rfl⟩)
  · refine .inl (.inl (.inr (List.mem_map.mpr ⟨_,?_,rfl⟩)))
    exact words_mem (by simp [window]; omega)
      (fun _ h => b _ (List.mem_of_mem_drop (List.mem_of_mem_take h)))

/-- Two flank windows, one gap, and the starts near either end of the gap. -/
def states (F holes atoms : Nat) := (1 + atoms^F + atoms^F + (F+F) + F)^holes

variable {g : Val A D R} {xs : Word A}

private theorem repeat_tags (rs : List R) (all : ∀ x, x ∈ rs)
    (s : Decision.Supported xs g) (gap : R → Nat)
    (long : ∀ x, states F rs.length xs.length + F + F ≤ (g.row x).flat.length + gap x) :
    ∃ i j, i < j ∧ j ≤ states F rs.length xs.length ∧
      ∀ x, tag F (gap x) i (g.row x) = tag F (gap x) j (g.row x) := by
  let ys := words (tags F xs) rs.length
  have len : ys.length = states F rs.length xs.length := by
    simp [ys, states, tags, words_len]
    congr 1
    omega
  let f (i : Nat) := rs.map fun x => tag F (gap x) i (g.row x)
  have bounded (i : Nat) (hi : i ≤ ys.length) : f i ∈ ys := by
    apply words_mem (by simp [f])
    intro a ha
    obtain ⟨x, _, rfl⟩ := List.mem_map.mp ha
    exact tag_mem (s.2 x) (by have := long x; omega)
  obtain ⟨i,j,h,b,e⟩ := repeat_at f ys bounded
  exact ⟨i,j,h,by omega,fun x => List.map_eq_map_iff.mp e x (all x)⟩

/-- The shared result x and each operand y can have explicit flanks.
The bias F + width(t) − width(u) encodes the signed offset as a natural.
Parallel comparisons with the same signed offset use the same gap. -/
def Edge (F : Nat) (x : R) (bias : R → Nat) (t u : Term A D R) (y : R) :=
  t.hole = some x ∧ u.hole = some y ∧ F + width t = bias y + width u

structure Star (F : Nat) (x : R) (bias : R → Nat) (cs : Store A D R) : Prop where
  positive : 0 < F
  widths : ∀ c ∈ cs, Within F c
  center : bias x = F
  cover : ∀ y, y = x ∨ ∃ t u, .fits t u ∈ cs ∧ Edge F x bias t u y
  uses : ∀ c ∈ cs, Own c ∨ ∃ t u y, c = .fits t u ∧ Edge F x bias t u y

variable {cs : Store A D R} {x : R} {bias : R → Nat}

private def padding (F : Nat) (x : R) (bias : R → Nat) (g : Val A D R) (y : R) :=
  (g.row x).flat.length + bias y - ((g.row y).flat.length + F)

private theorem Star.ranks (star : Star F x bias cs) (sat : Models g cs) (y : R) :
    (g.row y).flat.length + padding F x bias g y + F = (g.row x).flat.length + bias y ∧
    bias y ≤ F + F := by
  unfold padding
  rcases star.cover y with rfl | ⟨t,u,h,ht,hu,off⟩
  · have := star.center
    omega
  · obtain ⟨lt,lu⟩ : width t ≤ F ∧ width u ≤ F := star.widths _ h
    have size := ((fits_gap _ _).mp (sat _ h)).1
    rw [rank_open g t ht, rank_open g u hu] at size
    omega

private theorem Star.pump (star : Star F x bias cs)
    (rs : List R) (all : ∀ x, x ∈ rs)
    (s : Decision.Supported xs g) (sat : Models g cs)
    (long : states F rs.length xs.length + F + F + F ≤ (g.row x).flat.length) :
    ∃ v, Decision.Supported xs v ∧ Models v cs ∧ (v.row x).flat.length < (g.row x).flat.length := by
  let gap := padding F x bias g
  have sizes (y : R) :
      (g.row y).flat.length + gap y + F = (g.row x).flat.length + bias y :=
    (star.ranks sat y).1
  have far (y : R) :
      states F rs.length xs.length + F + F ≤ (g.row y).flat.length + gap y := by
    have := sizes y
    omega
  obtain ⟨i,j,lt,le,eq⟩ := repeat_tags rs all s gap far
  have shifts (y : R) := move _ lt (by have := far y; omega) (eq y)
  let next (y : R) := Classical.choose (shifts y)
  let v : Val A D R := ⟨g.dim,next⟩
  let e (y : R) := Classical.choose (Classical.choose_spec (shifts y))
  have acts (y : R) : Move i j F (gap y) (g.row y) (v.row y) (e y) :=
    Classical.choose_spec (Classical.choose_spec (shifts y))
  have root : Move i j F 0 (g.row x) (v.row x) 0 := by
    have z : gap x = 0 := by have := sizes x; have := star.center; omega
    have zz : e x = 0 := by have := (acts x).gap; omega
    simpa only [z,zz] using acts x
  refine ⟨v, ⟨s.1,fun y => (acts y).valid.support (s.2 y)⟩, ?_, by have := root.length; omega⟩
  intro c hc
  rcases star.uses c hc with own | ⟨t,u,y,rfl,ht,hu,off⟩
  · exact own_move (g := g) (v := v) rfl c own star.positive (fun y => (acts y).valid) (star.widths c hc) (sat c hc)
  · obtain ⟨wt,wu⟩ : width t ≤ F ∧ width u ≤ F := star.widths _ hc
    refine bridge_move (g := g) (v := v) rfl root (acts y) t u ht hu wt wu lt ?_ (sat _ hc)
    rw [rank_open g t ht,rank_open g u hu]
    have := sizes y
    omega


/-- Absolute rank limit for a star. The common result needs fewer than
S + 3F axes. An operand can have at most F additional axes. -/
def bound (F holes atoms : Nat) := states F holes atoms + F + F + F + F

private theorem Star.compress (star : Star F x bias cs)
    (rs : List R) (all : ∀ y, y ∈ rs)
    (s : Decision.Supported xs g) (sat : Models g cs) (n : Nat)
    (le : (g.row x).flat.length ≤ n) :
    ∃ v, Models v cs ∧ ∀ y, (v.row y).flat.length ≤ bound F rs.length xs.length := by
  induction n generalizing g with
  | zero =>
    refine ⟨g,sat,?_⟩
    intro y
    obtain ⟨e,h⟩ := star.ranks sat y
    unfold bound
    omega
  | succ n ih =>
    by_cases long : states F rs.length xs.length + F + F + F ≤ (g.row x).flat.length
    · obtain ⟨v,sv,hv,lt⟩ := star.pump rs all s sat long
      exact ih sv hv (by omega)
    · refine ⟨g,sat,?_⟩
      intro y
      obtain ⟨e,h⟩ := star.ranks sat y
      unfold bound
      omega

/-- Every satisfiable star admits a bounded joint witness, even if
the rank difference across every directed edge is unbounded. -/
theorem small_model [DecidableEq A] (star : Star F x bias cs)
    (rs : List R) (all : ∀ y, y ∈ rs) :
    (∃ v, Models v cs) ↔ ∃ v, Models v cs ∧
      ∀ y, (v.row y).flat.length ≤ bound F rs.length (Decision.alphabet cs).length := by
  constructor
  · rintro ⟨v,hv⟩
    obtain ⟨u,hu,su,_⟩ := Decision.reduce hv
    exact star.compress rs all su hu _ (Nat.le_refl _)
  · rintro ⟨v,hv,_⟩
    exact ⟨v,hv⟩

theorem solve_iff [DecidableEq A] [DecidableEq D] [DecidableEq R]
    (star : Star F x bias cs) (rs : List R) (all : ∀ y, y ∈ rs) :
    (Decision.solve (bound F rs.length (Decision.alphabet cs).length) cs).isSome = true
      ↔ ∃ v, Models v cs := by
  rw [Decision.solve_iff]
  exact (small_model star rs all).symm

#print axioms small_model
#print axioms solve_iff

namespace Control

-- X is false and Y is true. Their two observations ask for b on both
-- outer axes of X and the single flat word [a] at Y.
private def outer (b : Nat) : Constraint Nat Empty Bool :=
  .fits (.var false) ⟨[.inr (some b)], none, [.inr (some b)]⟩

private def pin (a : Nat) : Constraint Nat Empty Bool :=
  .flat (.var true) ⟨[], none, [.inr (some a)]⟩

private def lhs (a : Nat) : Constraint Nat Empty Bool :=
  .fits ⟨[.inr (some a)], some false, []⟩ (.var true)

private def rhs (a : Nat) : Constraint Nat Empty Bool :=
  .fits ⟨[], some false, [.inr (some a)]⟩ (.var true)

def pair (a b : Nat) := [outer b, pin a, lhs a, rhs a]

theorem certificate (a b : Nat) : Star 2 false (fun y => if y then 3 else 2) (pair a b) := by
  refine ⟨by decide, ?_, rfl, ?_, ?_⟩
  · simp [pair,outer,pin,lhs,rhs,Within,width,Term.var]
  · intro y
    cases y with
    | false => exact .inl rfl
    | true => exact .inr ⟨_,_,List.mem_cons_of_mem _ (List.mem_cons_of_mem _
        List.mem_cons_self),rfl,rfl,rfl⟩
  · intro c hc
    simp only [pair,List.mem_cons,List.not_mem_nil,or_false] at hc
    rcases hc with rfl | rfl | rfl | rfl
    · left; simp [Own,outer,Decision.holes,Term.var]
    · left; simp [Own,pin,Decision.holes,Term.var]
    · right; exact ⟨_,_,true,rfl,rfl,rfl,rfl⟩
    · right; exact ⟨_,_,true,rfl,rfl,rfl,rfl⟩

private theorem bothEnds (g : Val Nat Empty Bool) (b : Nat) :
    (outer b).holds g ↔
      2 ≤ (g.row false).flat.length ∧
      Caps.checks (g.row false).flat [some b] ∧
      Caps.checks (g.row false).flat.reverse [some b] := by
  simp [outer,Constraint.holds,Caps.fits_iff,Term.eval,Term.var,Val.axis]

private theorem onRight (g : Val Nat Empty Bool) (a : Nat) :
    (rhs a).holds g ↔ Caps.fits ((g.row false).flat ++ [some a])
      (g.row true).left (g.row true).right := by
  simp [rhs,Constraint.holds,Term.eval,Term.var,Val.axis,Row.flat,List.append_assoc]

private theorem onLeft (g : Val Nat Empty Bool) (a : Nat) :
    (lhs a).holds g ↔ Caps.fits (some a :: (g.row false).flat)
      (g.row true).left (g.row true).right := by
  simp [lhs,Constraint.holds,Term.eval,Term.var,Val.axis,Row.flat]

private theorem force {a b : Nat} (xs : Word Nat) (p : Caps.checks xs [some b])
    (q : Caps.checks (xs ++ [some a]) [some a]) : a = b := by
  cases xs <;> simp [Caps.checks] at p q
  exact Option.some.inj (q.symm.trans p)

/-- No marker for Y works across the two bridges unless a = b. -/
theorem necessary {v : Val Nat Empty Bool} {a b : Nat} (h : Models v (pair a b)) :
    a = b := by
  simp [pair, Models] at h
  obtain ⟨xx,yy,ll,rr⟩ := h
  obtain ⟨_,front,back⟩ := (bothEnds _ _).mp xx
  have full : (v.row true).left ++ (v.row true).right = [some a] := by
    simpa [pin,Constraint.holds,Term.eval,Term.var,Val.axis,Row.flat] using yy
  have l := ((Caps.fits_iff _ _ _).mp ((onLeft _ _).mp ll)).2.2
  have r := ((Caps.fits_iff _ _ _).mp ((onRight _ _).mp rr)).2.1
  cases e : (v.row true).left with
  | nil =>
    simp [e] at full
    exact force _ back (by simpa [full] using l)
  | cons x xs =>
    simp [e] at full
    obtain ⟨rfl,rfl,_⟩ := full
    exact force _ front (by simpa [e] using r)


private def witness (a b k : Nat) (leading : Bool) : Val Nat Empty Bool :=
  ⟨fun _ => none, fun
    | false => ⟨[some b], List.replicate k none ++ [some b]⟩
    | true => if leading then ⟨[some a], []⟩ else ⟨[], [some a]⟩⟩

private theorem common (a b k : Nat) (leading : Bool) :
    (outer b).holds (witness a b k leading) ∧ (pin a).holds (witness a b k leading) := by
  rw [bothEnds]
  simp [witness,Row.flat,Caps.checks,pin,Constraint.holds,Term.eval,Term.var,Val.axis]
  split <;> simp

/-- Each comparison separately accepts arbitrarily large rank differences.
The witnesses place Y's axis at opposite ends. -/
theorem separate (a b k : Nat) :
    ∃ u v, Models u [outer b, pin a, lhs a] ∧ Models v [outer b, pin a, rhs a] ∧
      (u.row false).flat.length = (u.row true).flat.length + k + 1 ∧
      (v.row false).flat.length = (v.row true).flat.length + k + 1 := by
  refine ⟨witness a b k true, witness a b k false, ?_⟩
  simp [Models, (common a b k true).1, (common a b k true).2,
    (common a b k false).1, (common a b k false).2, onLeft, onRight, Caps.fits_iff]
  simp [witness, Row.flat, Caps.checks]
  omega

theorem unbounded (a k : Nat) :
    ∃ u, Models u (pair a a) ∧ ¬ Skew k u := by
  refine ⟨witness a a k true, ?_, ?_⟩
  · simp [Models, pair, (common a a k true).1, (common a a k true).2,
      onLeft, onRight, Caps.fits_iff]
    simp [witness, Row.flat, Caps.checks]
  · intro sk
    have h := sk false true
    simp [witness, Row.flat] at h
    omega

/-- The complete solver's verdict on the pair, without running exponential
enumeration. Even on success there is no uniform bound on the skew. -/
theorem joint (a b : Nat) :
    (Decision.solve (bound 2 2 (Decision.alphabet (pair a b)).length) (pair a b)).isSome = true
      ↔ a = b := by
  have h := solve_iff (certificate a b) [false,true] (by intro y; cases y <;> simp)
  refine h.trans ⟨fun ⟨_,m⟩ => necessary m, ?_⟩
  rintro rfl
  obtain ⟨u,m,_⟩ := unbounded a 0
  exact ⟨u,m⟩

#print axioms separate
#print axioms unbounded
#print axioms joint
end Control
end Shape.Bridges
