import Shape.Decision

/-!
# Synchronous pumping for marked rows

A store with bounded *differences* of hole ranks still permits unbounded
solutions. Over a finite axis alphabet, equal windows of all the holes
allow deleting a common interval. The marker's capped distance is part of
each window, so no deletion cuts across the gap inserted at an operand.
-/

namespace Shape.SmallModel

open Binding
open Caps (Word)

variable {A D R : Type} {i j w : Nat}

private def cut (i j : Nat) (xs : Word A) := xs.take i ++ xs.drop j

private theorem cut_len (xs : Word A) (h : i < j) (e : j ≤ xs.length) :
    (cut i j xs).length + (j-i) = xs.length := by
  simp only [cut, List.length_append, List.length_take, List.length_drop]
  omega

private def window (w i : Nat) (xs : Word A) := (xs.drop i).take w

/-- A deletion commutes with a short shift when the two windows coincide. -/
private theorem cut_shift (xs : Word A) (k : Nat) (hk : k ≤ w)
    (same : window w i xs = window w j xs) :
    cut (i+k) (j+k) xs = cut i j xs := by
  have eq := congrArg (List.take k) same
  simp only [window, List.take_take, Nat.min_eq_left hk] at eq
  unfold cut
  rw [List.take_add, eq, List.append_assoc, ← List.drop_drop, List.take_append_drop]

private theorem cut_ctx (a x b : Word A) (h : i < j) (k : Nat) (pre : a.length ≤ k) (endk : k ≤ a.length + w)
    (long : j + w ≤ x.length) (same : window w i x = window w j x) :
    cut (i+k) (j+k) (a ++ x ++ b) = a ++ cut i j x ++ b := by
  have hi : i + k - a.length ≤ x.length := by omega
  have hj : j + k - a.length ≤ x.length := by omega
  rw [List.append_assoc]
  conv =>
    lhs
    unfold cut
    rw [List.take_append, List.drop_append,
      List.take_of_length_le (show a.length ≤ i+k by omega),
      List.drop_of_length_le (show a.length ≤ j+k by omega), List.nil_append,
      List.take_append_of_le_length hi, List.drop_append_of_le_length hj,
      show i+k-a.length = i+(k-a.length) by omega,
      show j+k-a.length = j+(k-a.length) by omega]
  rw [← cut_shift x (k-a.length) (by omega) same]
  simp only [cut, List.append_assoc]

private def shrink (i j : Nat) (r : Row A) : Row A :=
  ⟨cut i j r.left, cut (i-r.left.length) (j-r.left.length) r.right⟩

def signature (w i : Nat) (r : Row A) :=
  (min w (r.left.length - i), window w i r.flat)

private def expand (r : Row A) (gap : Nat) : Word A :=
  r.left ++ List.replicate gap none ++ r.right

private theorem expand_len (r : Row A) (gap : Nat) :
    (expand r gap).length = r.flat.length + gap := by
  simp only [expand, Row.flat, List.length_append, List.length_replicate]
  omega

private theorem cut_marked (a b : Word A) (gap : Nat) (r : Row A)
    (pos : 0 < w) (h : i < j) (pre : a.length + gap ≤ w)
    (long : j + w ≤ r.flat.length) (same : signature w i r = signature w j r) :
    cut (i+w) (j+w) (a ++ expand r gap ++ b) = a ++ expand (shrink i j r) gap ++ b := by
  obtain ⟨mark, win⟩ := Prod.mk.inj same
  by_cases left : j + w ≤ r.left.length
  · have side (k : Nat) (hk : k ≤ j) :
        window w k r.flat = window w k r.left := by
      unfold window Row.flat
      rw [List.drop_append_of_le_length (by omega), List.take_append_of_le_length (by
        simp only [List.length_drop]; omega)]
    rw [side i (by omega), side j (by omega)] at win
    have e := cut_ctx a r.left (List.replicate gap none ++ r.right ++ b) h
      w (by omega) (by omega) left win
    have eq : cut (i-r.left.length) (j-r.left.length) r.right = r.right := by
      simp [cut, Nat.sub_eq_zero_of_le (show i ≤ r.left.length by omega),
        Nat.sub_eq_zero_of_le (show j ≤ r.left.length by omega)]
    simpa only [expand, shrink, eq, List.append_assoc] using e
  · have right : r.left.length ≤ i := by
      change min w (r.left.length - i) = min w (r.left.length - j) at mark
      omega
    have side (k : Nat) (hk : i ≤ k) :
        window w k r.flat = window w (k-r.left.length) r.right := by
      unfold window Row.flat
      rw [List.drop_append, List.drop_of_length_le (by omega), List.nil_append]
    rw [side i (by omega), side j (by omega)] at win
    simp only [Row.flat, List.length_append] at long
    have e := cut_ctx
      (a ++ r.left ++ List.replicate gap none) r.right b
      (show i-r.left.length < j-r.left.length by omega) (w+r.left.length)
      (by simp only [List.length_append, List.length_replicate]; omega)
      (by simp only [List.length_append, List.length_replicate]; omega)
      (by omega) win
    have eq : cut i j r.left = r.left := by
      simp [cut, List.take_of_length_le right, List.drop_of_length_le (show r.left.length ≤ j by omega)]
    rw [show i-r.left.length + (w+r.left.length) = i+w by omega,
        show j-r.left.length + (w+r.left.length) = j+w by omega] at e
    simpa only [expand, shrink, eq, List.append_assoc] using e


private theorem checks_cut (u v : Word A) (len : u.length = v.length)
    (hc : Caps.checks u v) (h : i < j) : Caps.checks (cut i j u) (cut i j v) := by
  have drop (n : Nat) : Caps.checks (u.drop n) (v.drop n) := by
    induction n generalizing u v with
    | zero => simpa using hc
    | succ n ih =>
      cases u <;> cases v <;> simp_all [Caps.checks]
  induction i generalizing u v j with
  | zero => simpa [cut] using drop j
  | succ i ih =>
    cases j with
    | zero => omega
    | succ j =>
      cases u <;> cases v <;> simp_all [cut, Caps.checks]
      exact ih _ _ len hc.2 h (fun n => by simpa using drop (n+1))

private theorem cut_gap (a b : Word A) (gap : Nat)
    (h : i < j) (l : a.length ≤ i) (u : j ≤ a.length + gap) :
    cut i j (a ++ List.replicate gap none ++ b) =
      a ++ List.replicate (gap - (j-i)) none ++ b := by
  unfold cut
  rw [List.take_append_of_le_length (by simp; omega),
      List.drop_append_of_le_length (by simp; omega),
      List.take_append, List.drop_append, List.take_of_length_le l,
      List.drop_of_length_le (show a.length ≤ j by omega), List.nil_append,
      List.take_replicate, List.drop_replicate, Nat.min_eq_left (by omega),
      ← List.append_assoc, List.append_assoc a (List.replicate _ none),
      List.replicate_append_replicate]
  congr 3
  omega

private def small (g : Val A D R) (i j : Nat) : Val A D R :=
  ⟨g.dim, fun x => shrink i j (g.row x)⟩

def width (t : Term A D R) := t.left.length + t.right.length

private structure Pump (g : Val A D R) (i j w : Nat) : Prop where
  positive : 0 < w
  lt : i < j
  long : ∀ x, j + w ≤ (g.row x).flat.length
  agree : ∀ x, signature w i (g.row x) = signature w j (g.row x)

variable {g : Val A D R} {F K : Nat}

private theorem Pump.expand_cut (p : Pump g i j w) (t : Term A D R)
    (ht : t.hole ≠ none) (gap : Nat) (h : t.left.length + gap ≤ w) :
    cut (i+w) (j+w) (expand (t.eval g) gap) = expand (t.eval (small g i j)) gap := by
  obtain ⟨l,_|x,r⟩ := t
  · exact absurd rfl ht
  have e := cut_marked (l.map g.axis) (r.map g.axis) gap (g.row x) p.positive p.lt
    (by simpa using h) (p.long x) (p.agree x)
  simpa [expand, Term.eval, small, Val.axis, List.append_assoc] using e

private theorem Pump.flat_cut (p : Pump g i j w) (t : Term A D R)
    (ht : t.hole ≠ none) (h : width t ≤ w) :
    cut (i+w) (j+w) (t.eval g).flat = (t.eval (small g i j)).flat := by
  unfold width at h
  simpa [expand, Row.flat] using p.expand_cut t ht 0 (by omega)

private theorem rank_open (g : Val A D R) (t : Term A D R)
    {x : R} (ht : t.hole = some x) :
    (t.eval g).flat.length = width t + (g.row x).flat.length := by
  simp [Term.eval, Row.flat, width, ht]
  omega

private theorem rank_closed (g : Val A D R) (t : Term A D R)
    (ht : t.hole = none) :
    (t.eval g).flat.length = width t := by simp [Term.eval, Row.flat, width, ht]

private theorem eval_closed (g : Val A D R) (t : Term A D R)
    (ht : t.hole = none) :
    t.eval (small g i j) = t.eval g := by simp [Term.eval, small, Val.axis, ht]

private theorem Pump.rank (p : Pump g i j w) (x : R) :
    ((small g i j).row x).flat.length + (j-i) = (g.row x).flat.length := by
  have e := p.flat_cut (.var x) (by simp [Term.var]) (by simp [width, Term.var])
  rw [eval_var, eval_var] at e
  rw [← e]
  simpa [show j+w-(i+w)=j-i by omega] using cut_len (g.row x).flat (show i+w < j+w by have := p.lt; omega) (p.long x)


/-- Source constraints only. Each side has at most F explicit axes. -/
def Within (F : Nat) : Constraint A D R → Prop
  | .flat t u | .fits t u => width t ≤ F ∧ width u ≤ F
  | .marked _ _ => False
  | _ => True

/-- A bound on relative ranks. No hole has to be anchored. -/
def Skew (K : Nat) (g : Val A D R) : Prop :=
  ∀ x y, (g.row x).flat.length ≤ (g.row y).flat.length + K

private theorem Pump.flat (p : Pump g i j (F+K)) (t u : Term A D R)
    (ht : width t ≤ F) (hu : width u ≤ F)
    (h : (t.eval g).flat = (u.eval g).flat) :
    (t.eval (small g i j)).flat = (u.eval (small g i j)).flat := by
  have e := congrArg List.length h
  have ij := p.lt
  cases a : t.hole with
  | none =>
    cases b : u.hole with
    | none => rw [eval_closed g t a, eval_closed g u b, h]
    | some y =>
      rw [rank_closed g t a, rank_open g u b] at e
      have := p.long y
      omega
  | some x =>
    cases b : u.hole with
    | none =>
      rw [rank_open g t a, rank_closed g u b] at e
      have := p.long x
      omega
    | some y =>
      rw [← p.flat_cut t (by simp [a]) (by omega), ← p.flat_cut u (by simp [b]) (by omega), h]

private theorem fits_gap (xs : Word A) (r : Row A) :
    Caps.fits xs r.left r.right ↔
      r.flat.length ≤ xs.length ∧ Caps.checks xs (expand r (xs.length-r.flat.length)) := by
  simp [Caps.fits, expand, Row.flat]

private theorem Pump.fits (p : Pump g i j (F+K))
    (far : ∀ x, j+(F+K)+F ≤ (g.row x).flat.length)
    (sk : Skew K g) (t u : Term A D R)
    (ht : width t ≤ F) (hu : width u ≤ F)
    (h : Caps.fits (t.eval g).flat (u.eval g).left (u.eval g).right) :
    Caps.fits (t.eval (small g i j)).flat (u.eval (small g i j)).left
      (u.eval (small g i j)).right := by
  rw [fits_gap] at h ⊢
  obtain ⟨len, chk⟩ := h
  have ij := p.lt
  cases a : t.hole with
  | none =>
    cases b : u.hole with
    | none => rw [eval_closed g t a, eval_closed g u b]; exact ⟨len, chk⟩
    | some y =>
      rw [rank_closed g t a, rank_open g u b] at len
      have := p.long y
      omega
  | some x =>
    let gap := (t.eval g).flat.length - (u.eval g).flat.length
    have same : (t.eval g).flat.length = (expand (u.eval g) gap).length := by
      rw [expand_len]
      unfold gap
      omega
    have cc := checks_cut _ _ same chk (show i+(F+K) < j+(F+K) by omega)
    rw [p.flat_cut t (by simp [a]) (by omega)] at cc
    have ta := rank_open g t a
    have tb := rank_open (small g i j) t a
    have tx := p.rank x
    have xf := far x
    cases b : u.hole with
    | some y =>
      have ua := rank_open g u b
      have ub := rank_open (small g i j) u b
      have uy := p.rank y
      have bound := sk x y
      have hg : u.left.length + gap ≤ F+K := by
        unfold gap
        unfold width at *
        omega
      rw [p.expand_cut u (by simp [b]) gap hg] at cc
      have eq : (t.eval (small g i j)).flat.length - (u.eval (small g i j)).flat.length = gap := by
        unfold gap
        omega
      rw [eq]
      exact ⟨by omega, cc⟩
    | none =>
      rw [eval_closed g u b]
      have ua := rank_closed g u b
      have uf : (u.eval g).flat.length =
          (u.eval g).left.length + (u.eval g).right.length := List.length_append
      unfold expand at cc
      rw [cut_gap _ _ gap (by omega) (by omega) (by unfold gap; omega)] at cc
      have eq : (t.eval (small g i j)).flat.length - (u.eval g).flat.length =
          gap - (j+(F+K)-(i+(F+K))) := by unfold gap; omega
      rw [eq]
      exact ⟨by omega, cc⟩


/-- A repeated vector of windows can be deleted in *every* hole at once.
The shorter model keeps the same dimension assignment, relative ranks and
all identities among the original row values. -/
theorem pump {cs : Store A D R} {xs : Word A}
    (ok : ∀ c ∈ cs, Within F c) (pos : 0 < F) (sk : Skew K g)
    (sat : Models g cs) (support : Decision.Supported xs g)
    (h : i < j) (far : ∀ x, j+(F+K)+F ≤ (g.row x).flat.length)
    (eq : ∀ x, signature (F+K) i (g.row x) = signature (F+K) j (g.row x)) :
    ∃ u, Models u cs ∧ Decision.Supported xs u ∧ Skew K u ∧ u.dim = g.dim ∧
      (∀ x y, g.row x = g.row y → u.row x = u.row y) ∧
      ∀ x, (u.row x).flat.length + (j-i) = (g.row x).flat.length := by
  have p : Pump g i j (F+K) := ⟨by omega, h, fun x => by have := far x; omega, eq⟩
  refine ⟨small g i j, ?_, ⟨support.1, ?_⟩, ?_, rfl,
    fun _ _ hx => congrArg (shrink i j) hx, p.rank⟩
  · intro c mem
    have hc := sat c mem
    have lim := ok c mem
    cases c with
    | flat t u => exact p.flat t u lim.1 lim.2 hc
    | fits t u => exact p.fits far sk t u lim.1 lim.2 hc
    | marked _ _ => exact False.elim lim
    | _ => exact hc
  · intro x a mem
    have e := p.flat_cut (.var x) (by simp [Term.var]) (by simp [width, Term.var])
    rw [eval_var, eval_var] at e
    rw [← e] at mem
    apply support.2 x
    exact (List.mem_append.mp mem).elim List.mem_of_mem_take List.mem_of_mem_drop
  · intro x y
    have := sk x y
    have := p.rank x
    have := p.rank y
    omega

#print axioms pump


private def words {α : Type} (xs : List α) : Nat → List (List α)
  | 0 => [[]]
  | n+1 => xs.flatMap fun a => (words xs n).map (a :: ·)

private theorem flat_const {α β : Type} (xs : List α) (f : α → List β)
    (n : Nat) (len : ∀ a, (f a).length = n) :
    (xs.flatMap f).length = xs.length * n := by
  induction xs with
  | nil => simp
  | cons a xs ih => simp [len, ih, Nat.succ_mul, Nat.add_comm]

private theorem words_len {α : Type} (xs : List α) (n : Nat) :
    (words xs n).length = xs.length ^ n := by
  induction n with
  | zero => simp [words]
  | succ n ih =>
    rw [words, Nat.pow_succ, Nat.mul_comm]
    exact flat_const xs _ _ (by simp [ih])

private theorem words_mem {α : Type} {xs ys : List α} {n : Nat}
    (len : ys.length = n) (sub : ys ⊆ xs) : ys ∈ words xs n := by
  subst n
  induction ys with
  | nil => simp [words]
  | cons a ys ih =>
    rw [List.length_cons, words]
    exact List.mem_flatMap.mpr ⟨a, sub (by simp), List.mem_map.mpr
      ⟨ys, ih (fun _ h => sub (List.mem_cons_of_mem _ h)), rfl⟩⟩

private theorem repeat_at {α : Type} (f : Nat → α) (ys : List α)
    (bounded : ∀ i ≤ ys.length, f i ∈ ys) :
    ∃ i j, i < j ∧ j ≤ ys.length ∧ f i = f j := by
  apply Classical.byContradiction
  intro h
  have distinct : ((List.range (ys.length+1)).map f).Nodup := by
    rw [List.Nodup, List.pairwise_iff_getElem]
    intro i j hi hj lt
    simp only [List.getElem_map, List.getElem_range]
    exact fun e => h ⟨i, j, lt, by simp at hj; omega, e⟩
  have len := distinct.length_le_of_subset (l₂ := ys) (by
    intro a ha
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ha
    exact bounded i (by simp at hi; omega))
  simp at len
  omega

/-- At ordinary positions the clipped distances are all 0 or w. They
decrease coordinatewise, so only h+1 vectors occur for h holes. Each
intermediate distance occurs at most once per hole, regardless of the
window contents. -/
def states (w variables atoms : Nat) :=
  (variables+1) * atoms^(w*variables) + variables * (w-1)

private def ahead (g : Val A D R) (rs : List R) (i : Nat) :=
  (rs.map fun x => if i < (g.row x).left.length then 1 else 0).sum

private theorem ahead_le (rs : List R) : ahead g rs i ≤ rs.length := by
  induction rs with
  | nil => simp [ahead]
  | cons x rs ih =>
    simp only [ahead, List.map_cons, List.sum_cons, List.length_cons] at *
    split <;> omega

private theorem ahead_mono (rs : List R) (h : i < j) :
    ahead g rs j ≤ ahead g rs i ∧
    (ahead g rs i = ahead g rs j →
     ∀ x ∈ rs, (i < (g.row x).left.length ↔ j < (g.row x).left.length)) := by
  induction rs with
  | nil => simp [ahead]
  | cons x rs ih =>
    have monotone := ih.1
    have eq : ahead g (x::rs) i =
        (if i < (g.row x).left.length then 1 else 0) + ahead g rs i := by simp [ahead]
    have eq' : ahead g (x::rs) j =
        (if j < (g.row x).left.length then 1 else 0) + ahead g rs j := by simp [ahead]
    rw [eq,eq']
    constructor
    · split <;> split <;> omega
    intro same y hy
    rcases List.mem_cons.mp hy with rfl | m
    · split at same <;> split at same <;> omega
    · exact ih.2 (by split at same <;> split at same <;> omega) y m

-- Saturating subtraction can conservatively mark position zero as
-- exceptional too. Counting the list with duplicates still bounds its size.
private def exceptional (g : Val A D R) (rs : List R) (w : Nat) :=
  rs.flatMap fun x => (List.range (w-1)).map fun d => (g.row x).left.length - (d+1)

private theorem clear_marker {rs : List R} {x : R} (hx : x ∈ rs)
    (clear : i ∉ exceptional g rs w) :
    (g.row x).left.length ≤ i ∨ i+w ≤ (g.row x).left.length := by
  apply Classical.byContradiction
  intro bad
  apply clear
  exact List.mem_flatMap.mpr ⟨x, hx, List.mem_map.mpr
    ⟨(g.row x).left.length - i - 1, List.mem_range.mpr (by omega), by omega⟩⟩

private theorem repeat_windows (rs : List R)
    (all : ∀ x, ∃ y ∈ rs, g.row x = g.row y)
    (xs : Word A) (support : Decision.Supported xs g)
    (long : ∀ x, states w rs.length xs.length + w ≤ (g.row x).flat.length) :
    ∃ i j, i < j ∧ j ≤ states w rs.length xs.length ∧
      ∀ x, signature w i (g.row x) = signature w j (g.row x) := by
  let bad := exceptional g rs w
  let plain := (List.range (rs.length+1)).flatMap fun k =>
    (words (words xs w) rs.length).map (k, ·)
  let ys : List (Nat ⊕ (Nat × List (Word A))) := plain.map Sum.inr ++ bad.map Sum.inl
  have len : ys.length = states w rs.length xs.length := by
    have size : plain.length = (rs.length+1) * xs.length^(w*rs.length) := by
      unfold plain
      rw [flat_const _ _ (xs.length^(w*rs.length)) (by simp [words_len, Nat.pow_mul]),
        List.length_range]
    have count : bad.length = rs.length * (w-1) := by
      unfold bad exceptional
      exact flat_const _ _ _ (by simp)
    simp only [ys, List.length_append, List.length_map, size, count, states]
  let f (i : Nat) : Nat ⊕ (Nat × List (Word A)) :=
    if i ∈ bad then .inl i
    else .inr (ahead g rs i, rs.map fun x => window w i (g.row x).flat)
  have bounded (i : Nat) (hi : i ≤ ys.length) : f i ∈ ys := by
    unfold f
    split
    · exact List.mem_append_right _ (List.mem_map.mpr ⟨i,by assumption,rfl⟩)
    apply List.mem_append_left
    apply List.mem_map.mpr
    refine ⟨_,?_,rfl⟩
    apply List.mem_flatMap.mpr
    refine ⟨ahead g rs i, List.mem_range.mpr (Nat.lt_succ_of_le (ahead_le rs)), ?_⟩
    apply List.mem_map.mpr
    refine ⟨_,?_,rfl⟩
    apply words_mem (by simp)
    intro a ha
    obtain ⟨x, _, rfl⟩ := List.mem_map.mp ha
    apply words_mem
    · have := long x
      simp only [window, List.length_take, List.length_drop]
      omega
    · exact fun _ h => support.2 x _ (List.mem_of_mem_drop (List.mem_of_mem_take h))
  obtain ⟨i,j,h,b,e⟩ := repeat_at f ys bounded
  refine ⟨i,j,h,by omega,?_⟩
  unfold f at e
  split at e <;> split at e
  · exact (Nat.ne_of_lt h (Sum.inl.inj e)).elim
  · contradiction
  · contradiction
  rename_i ci cj
  obtain ⟨n,win⟩ := Prod.mk.inj (Sum.inr.inj e)
  intro x
  obtain ⟨y,hy,hxy⟩ := all x
  rw [hxy]
  apply Prod.ext
  · have side := (ahead_mono rs h).2 n y hy
    have := clear_marker hy ci
    have := clear_marker hy cj
    change min w ((g.row y).left.length-i) = min w ((g.row y).left.length-j)
    omega
  · exact List.map_eq_map_iff.mp win y hy

/-- Maximal rank needed for satisfiability with constants from an alphabet
of the given size. A deliberately generous margin protects closed operands. -/
def bound (F K variables atoms : Nat) :=
  K + states (F+K) variables atoms + (F+K) + F

private theorem compressAux (rs : List R)
    (all : ∀ x, ∃ y ∈ rs, g.row x = g.row y)
    {cs : Store A D R} (pos : 0 < F) (ok : ∀ c ∈ cs, Within F c)
    (xs : Word A) (n : Nat) (sat : Models g cs) (support : Decision.Supported xs g)
    (sk : Skew K g) (h : ∀ x, (g.row x).flat.length ≤ n) :
    ∃ u, Models u cs ∧ Decision.Supported xs u ∧ u.dim = g.dim ∧
      ∀ x, (u.row x).flat.length ≤ bound F K rs.length xs.length := by
  induction n generalizing g with
  | zero => exact ⟨g, sat, support, rfl, fun x => Nat.le_trans (h x) (Nat.zero_le _)⟩
  | succ n ih =>
    by_cases done : ∀ x, (g.row x).flat.length ≤ bound F K rs.length xs.length
    · exact ⟨g, sat, support, rfl, done⟩
    have far (x : R) :
        states (F+K) rs.length xs.length + (F+K) + F ≤ (g.row x).flat.length := by
      apply Classical.byContradiction
      intro bad
      apply done
      intro y
      have := sk y x
      unfold bound
      omega
    obtain ⟨i,j,lt,lim,eq⟩ := repeat_windows (w := F+K) rs all xs support
      (fun x => by have := far x; omega)
    obtain ⟨u,hu,us,uk,dim,alias,delta⟩ := pump ok pos sk sat support lt
      (fun x => by have := far x; omega) eq
    have cover (x : R) : ∃ y ∈ rs, u.row x = u.row y := by
      obtain ⟨y,hy,hxy⟩ := all x
      exact ⟨y,hy,alias x y hxy⟩
    obtain ⟨v,hv,vs,vd,small⟩ := ih cover hu us uk
      (fun x => by have := h x; have := delta x; omega)
    exact ⟨v,hv,vs,vd.trans dim,small⟩

/-- A finite list of representatives for all hole values suffices. Components
can thus use their own variable counts while sharing the scalar assignment. -/
theorem compress (rs : List R) (all : ∀ x, ∃ y ∈ rs, g.row x = g.row y)
    {cs : Store A D R} (pos : 0 < F) (ok : ∀ c ∈ cs, Within F c)
    {xs : Word A} (sat : Models g cs) (support : Decision.Supported xs g) (sk : Skew K g) :
    ∃ u, Models u cs ∧ Decision.Supported xs u ∧ u.dim = g.dim ∧
      ∀ x, (u.row x).flat.length ≤ bound F K rs.length xs.length := by
  let size (r : R) := (g.row r).flat.length
  apply compressAux rs all pos ok _ (rs.map size).sum sat support sk
  intro x
  obtain ⟨r,mem,e⟩ := all x
  rw [e]
  change size r ≤ _
  clear all
  induction rs with
  | nil => simp at mem
  | cons y rs ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp mem with rfl | hm
    · omega
    · have := ih hm
      omega

#print axioms compress

theorem small_model [DecidableEq A] (rs : List R) (all : ∀ r, r ∈ rs)
    {cs : Store A D R} (pos : 0 < F) (ok : ∀ c ∈ cs, Within F c)
    (sync : ∀ v, Models v cs → Skew K v) :
    (∃ v, Models v cs) ↔ ∃ v, Models v cs ∧
      ∀ r, (v.row r).flat.length ≤ bound F K rs.length (Decision.alphabet cs).length := by
  constructor
  · rintro ⟨v, sat⟩
    obtain ⟨u, hu, us, _⟩ := Decision.reduce sat
    obtain ⟨z,hz,_,_,le⟩ := compress rs (fun x => ⟨x,all x,rfl⟩) pos ok hu us (sync u hu)
    exact ⟨z,hz,le⟩
  · rintro ⟨v, hv, _⟩
    exact ⟨v,hv⟩

#print axioms small_model


/-- Rank paths go from result to operand. On flat equations either orientation
is available. A closed result gives a bound independent of the source vertex.
Truncating a negative excess to zero weakens the bound safely. -/
inductive Path (cs : Store A D R) : R → R → Nat → Prop where
  | refl (x : R) : Path cs x x 0
  | step {t u : Term A D R} {x y : R}
      (mem : .fits t u ∈ cs ∨ .flat t u ∈ cs ∨ .flat u t ∈ cs)
      (fromResult : t.hole = some x ∨ t.hole = none)
      (toOperand : u.hole = some y) :
      Path cs x y (width t - width u)
  | trans {x y z : R} {m n : Nat} :
      Path cs x y m → Path cs y z n → Path cs x z (m+n)

theorem Path.sound {cs : Store A D R} {x y : R} {n : Nat}
    (p : Path cs x y n) (sat : Models g cs) :
    (g.row y).flat.length ≤ (g.row x).flat.length + n := by
  induction p with
  | refl x => omega
  | trans _ _ ih ih' => omega
  | @step t u x y mem src tgt =>
    have order : (u.eval g).flat.length ≤ (t.eval g).flat.length := by
      rcases mem with h | h | h
      · exact ((fits_gap _ _).mp (sat _ h)).1
      · exact Nat.le_of_eq (congrArg List.length
          (show (t.eval g).flat = (u.eval g).flat from sat _ h).symm)
      · exact Nat.le_of_eq (congrArg List.length
          (show (u.eval g).flat = (t.eval g).flat from sat _ h))
    rw [rank_open g u tgt] at order
    rcases src with e | e
    · rw [rank_open g t e] at order
      omega
    · rw [rank_closed g t e] at order
      omega

/-- Syntactic certificate. Positive F bounds the explicit flank counts, K
bounds the cost of one directed rank path for every ordered pair. -/
theorem small_model_path [DecidableEq A] (rs : List R) (all : ∀ r, r ∈ rs)
    {cs : Store A D R} (pos : 0 < F) (ok : ∀ c ∈ cs, Within F c)
    (paths : ∀ x y, ∃ n ≤ K, Path cs x y n) :
    (∃ v, Models v cs) ↔ ∃ v, Models v cs ∧
      ∀ r, (v.row r).flat.length ≤ bound F K rs.length (Decision.alphabet cs).length := by
  apply small_model rs all pos ok
  intro v sat y x
  obtain ⟨n,le,p⟩ := paths x y
  have := p.sound sat
  omega

/-- In particular, one repeated hole needs no path hypothesis. -/
theorem one_hole [DecidableEq A] {cs : Store A D Unit}
    (pos : 0 < F) (ok : ∀ c ∈ cs, Within F c) :
    (∃ v, Models v cs) ↔ ∃ v, Models v cs ∧
      (v.row ()).flat.length ≤ bound F 0 1 (Decision.alphabet cs).length := by
  have forallUnit (p : Unit → Prop) : (∀ r, p r) ↔ p () := ⟨fun h => h (), fun h _ => h⟩
  simpa [forallUnit] using small_model_path (K := 0) [()] (by simp) pos ok
    (fun x y => ⟨0, Nat.le_refl _, Path.refl x⟩)

#print axioms Path.sound
#print axioms small_model_path
#print axioms one_hole
end Shape.SmallModel
