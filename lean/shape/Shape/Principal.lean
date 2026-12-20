/-!
# Principal substitutions for dimension residuals

A visible residual store contains only atom caps `a ⊑ x` and directed
comparisons `x ⊑ y`. Every variable is observable. There is no projection
of auxiliary variables, row syntax or arithmetic. The atoms can carry
basis tags. As in Shape.Surface, the broadcast top is `none`, distinct
from every exact axis including a width-one atom.

With at least two distinct atoms, `Store.principal_iff` works even before
propagating caps and contracting cycles. `Store.normalized_iff` specializes
it to a graph with those simplifications. The positive direction constructs
an idempotent principal substitution on the original variables, hence
finite for finite inputs.
-/
namespace Shape.Principal

variable {X A P Q : Type}

def Below (u v : Option A) : Prop := v = none ∨ u = v

private theorem Below.trans {u v w : Option A} (h : Below u v) (k : Below v w) :
    Below u w := by
  rcases k with ht | rfl
  · exact .inl ht
  · exact h

inductive Term (A P : Type)
  | const (d : Option A)
  | var (p : P)

def Term.eval (ρ : P → Option A) : Term A P → Option A
  | .const d => d
  | .var p => ρ p

def Term.subst (u : P → Term A Q) : Term A P → Term A Q
  | .const d => .const d
  | .var p => u p

private theorem Term.ext (a : A) {t u : Term A P}
    (h : ∀ ρ, t.eval ρ = u.eval ρ) : t = u := by
  classical
  cases t <;> cases u
  · exact congrArg Term.const (h (fun _ => none))
  · have k := (h (fun _ => none)).symm.trans (h (fun _ => some a))
    contradiction
  · have k := (h (fun _ => none)).trans (h (fun _ => some a)).symm
    contradiction
  · rename_i p q
    by_cases e : p = q
    · rw [e]
    · simpa [eval, e] using h (fun r => if p = r then some a else none)

structure Store (X A : Type) where
  cap : A → X → Prop
  edge : X → X → Prop

namespace Store
variable {s : Store X A}

def Solution (s : Store X A) (v : X → Option A) : Prop :=
  (∀ a x, s.cap a x → Below (some a) (v x)) ∧
  (∀ x y, s.edge x y → Below (v x) (v y))

theorem top (s : Store X A) : s.Solution (fun _ => none) :=
  ⟨fun _ _ _ => .inl rfl, fun _ _ _ => .inl rfl⟩

def Model (s : Store X A) (σ : X → Term A P) : Prop :=
  ∀ ρ, s.Solution (fun x => (σ x).eval ρ)

def Covers (s : Store X A) (σ : X → Term A P) : Prop :=
  ∀ v, s.Solution v → ∃ ρ, ∀ x, (σ x).eval ρ = v x

/-- Factorization on all original variables. The other model may use
a different parameter type. -/
def Principal (s : Store X A) (σ : X → Term A P) : Prop :=
  s.Model σ ∧ ∀ (Q : Type) (τ : X → Term A Q), s.Model τ →
    ∃ u : P → Term A Q, ∀ x, (σ x).subst u = τ x

theorem Principal.covers {σ : X → Term A P} (h : s.Principal σ) : s.Covers σ := by
  intro v sol
  obtain ⟨u, hu⟩ := h.2 Unit (fun x => .const (v x)) (fun _ => sol)
  refine ⟨fun p => (u p).eval (fun _ => none), fun x => ?_⟩
  have e := congrArg (Term.eval (fun _ => none)) (hu x)
  cases hσ : σ x <;> rw [hσ] at e <;> exact e

/-- Ground coverage lifts to symbolic factorization for the
constant/variable dimension grammar. For each parameter in the image
of σ choose one output containing it. Every grounding of τ respects
all constants and shared parameters in σ, so these choices suffice.
This argument would not extract a dimension term from a row splice. -/
theorem principal_iff_covers (a : A) {σ : X → Term A P} :
    s.Principal σ ↔ s.Model σ ∧ s.Covers σ := by
  refine ⟨fun h => ⟨h.1, h.covers⟩, ?_⟩
  rintro ⟨model,cover⟩
  refine ⟨model, ?_⟩
  intro Q τ m
  classical
  let u : P → Term A Q := fun p =>
    if h : ∃ x, σ x = .var p then τ h.choose else .const none
  refine ⟨u, fun x => ?_⟩
  apply Term.ext a
  intro ρ
  obtain ⟨μ,eq⟩ := cover _ (m ρ)
  cases hx : σ x with
  | const d =>
    have e := eq x
    rw [hx] at e
    exact e
  | var p =>
    have h : ∃ y, σ y = .var p := ⟨x,hx⟩
    have e := eq h.choose
    rw [h.choose_spec] at e
    have f := eq x
    rw [hx] at f
    simpa [Term.subst, u, h] using e.symm.trans f

inductive Path (s : Store X A) (x : X) : X → Prop
  | refl : Path s x x
  | step {y z} : Path s x y → s.edge y z → Path s x z

variable {x y z : X}

theorem Path.trans (h : s.Path x y) (k : s.Path y z) : s.Path x z := by
  induction k with
  | refl => exact h
  | step _ e ih => exact ih.step e

theorem Solution.path {v : X → Option A} (sol : s.Solution v)
    (p : s.Path x y) : Below (v x) (v y) := by
  induction p with
  | refl => exact .inr rfl
  | step _ e ih => exact ih.trans (sol.2 _ _ e)

/-- An atom reaches x if a cap on a predecessor of x supplies it. -/
def Incoming (s : Store X A) (x : X) (a : A) : Prop :=
  ∃ y, s.cap a y ∧ s.Path y x

def Clash (s : Store X A) (x : X) : Prop :=
  ∃ a b, s.Incoming x a ∧ s.Incoming x b ∧ a ≠ b

theorem Solution.clash {v : X → Option A} (sol : s.Solution v)
    (h : s.Clash x) : v x = none := by
  obtain ⟨a,b,⟨i,ai,ix⟩,⟨j,bj,jx⟩,hne⟩ := h
  rcases (sol.1 a i ai).trans (sol.path ix) with ht | ha
  · exact ht
  rcases (sol.1 b j bj).trans (sol.path jx) with ht | hb
  · exact ht
  exact absurd (Option.some.inj (ha.trans hb.symm)) hne

/-- Witness the freedom at any vertex with no clash. Use the unique
incoming atom, or an arbitrary atom when there are no incoming caps,
throughout its predecessor cone. Leave all other vertices at top. -/
theorem cone (defaultAtom : A) (h : ¬ s.Clash x) :
    ∃ v, s.Solution v ∧ v x ≠ none ∧ ∀ y, ¬ s.Path y x → v y = none := by
  classical
  have common : ∃ a, ∀ b, s.Incoming x b → b = a := by
    by_cases k : ∃ a, s.Incoming x a
    · obtain ⟨a,ha⟩ := k
      exact ⟨a, fun b hb => Classical.byContradiction fun e => h ⟨b,a,hb,ha,e⟩⟩
    · exact ⟨defaultAtom, fun b hb => absurd ⟨b,hb⟩ k⟩
  obtain ⟨a,ha⟩ := common
  refine ⟨fun y => if s.Path y x then some a else none, ⟨?_,?_⟩, ?_, ?_⟩
  · intro b y hy
    by_cases p : s.Path y x
    · exact .inr (by simp [p, ha b ⟨y,hy,p⟩])
    · exact .inl (ite_eq_right p)
  · intro y z e
    by_cases p : s.Path z x
    · have q := (Path.step .refl e).trans p
      exact .inr (by simp [p, q])
    · exact .inl (ite_eq_right p)
  · simp [Path.refl]
  · exact fun y p => ite_eq_right p

theorem clash_iff (a : A) (s : Store X A) (x : X) :
    s.Clash x ↔ ∀ v, s.Solution v → v x = none := by
  refine ⟨fun h _ sol => sol.clash h, fun h => ?_⟩
  apply Classical.byContradiction
  intro k
  obtain ⟨v,hv,hx,_⟩ := cone a k
  exact hx (h v hv)

theorem Clash.mono (h : s.Clash x) (p : s.Path x y) : s.Clash y := by
  obtain ⟨a,b,⟨i,ai,ix⟩,⟨j,bj,jx⟩,hne⟩ := h
  exact ⟨a,b,⟨i,ai,ix.trans p⟩,⟨j,bj,jx.trans p⟩,hne⟩

/-- A cap can only remain on a forced top. Every comparison must
either end at a forced top or be an equality in disguise. -/
def Criterion (s : Store X A) : Prop :=
  (∀ a x, s.cap a x → s.Clash x) ∧
  (∀ x y, s.edge x y → s.Clash y ∨ s.Path y x)

private theorem Covers.variable {σ : X → Term A P} (h : s.Covers σ)
    (a : A) (free : ¬ s.Clash x) : ∃ p, σ x = .var p := by
  obtain ⟨v,hv,hx,_⟩ := cone a free
  obtain ⟨ρ,hρ⟩ := h v hv
  obtain ⟨μ,hμ⟩ := h _ s.top
  cases e : σ x with
  | var p => exact ⟨p,rfl⟩
  | const d =>
    have k := hρ x
    have t := hμ x
    rw [e] at k t
    exact absurd (k.symm.trans t) hx

/-- Necessity holds even if only ground factorization is required,
allowing a candidate arbitrarily many fresh parameters. -/
theorem necessary {a b : A} (diff : a ≠ b) {σ : X → Term A P}
    (m : s.Model σ) (h : s.Covers σ) : s.Criterion := by
  classical
  constructor
  · intro d x cap
    apply Classical.byContradiction
    intro free
    obtain ⟨p,hp⟩ := h.variable a free
    have equal (c : A) : d = c := by
      have e := (m (fun _ => some c)).1 _ _ cap
      simpa [hp, Below, Term.eval] using e
    exact diff ((equal a).symm.trans (equal b))
  · intro x y edge
    by_cases cy : s.Clash y
    · exact .inl cy
    right
    apply Classical.byContradiction
    intro noPath
    have cx : ¬ s.Clash x := fun k => cy (k.mono (.step .refl edge))
    obtain ⟨p,hp⟩ := h.variable a cx
    obtain ⟨q,hq⟩ := h.variable a cy
    have eq : p = q := by
      apply Classical.byContradiction
      intro neq
      have e := (m (fun r => if p = r then none else some a)).2 _ _ edge
      simp [hp, hq, Below, Term.eval, neq] at e
    obtain ⟨v,hv,hx,outer⟩ := cone a cx
    obtain ⟨ρ,hρ⟩ := h v hv
    exact hx ((hρ x).symm.trans (by rw [hp, eq, ← hq, hρ, outer y noPath]))

/-- Vertices in a strongly connected component have exactly the same
reachable set. Choose one original variable for each distinct set. -/
noncomputable def rep (s : Store X A) (x : X) : X :=
  letI : Nonempty X := ⟨x⟩
  Classical.epsilon (fun z => s.Path z = s.Path x)

theorem rep_path (s : Store X A) (x : X) : s.Path (s.rep x) = s.Path x := by
  letI : Nonempty X := ⟨x⟩
  exact Classical.epsilon_spec (p := fun z => s.Path z = s.Path x) ⟨x,rfl⟩

private theorem rep_eq (xy : s.Path x y) (yx : s.Path y x) : s.rep x = s.rep y := by
  have e : s.Path x = s.Path y :=
    funext fun _ => propext ⟨yx.trans, xy.trans⟩
  unfold rep
  rw [e]

private theorem Solution.rep_eq {v : X → Option A} (sol : s.Solution v) (x : X) :
    v (s.rep x) = v x := by
  have f : s.Path (s.rep x) x := by rw [rep_path]; exact .refl
  have g : s.Path x (s.rep x) := by rw [← s.rep_path x]; exact .refl
  rcases sol.path f with ht | e
  · rcases sol.path g with hu | e
    · exact hu.trans ht.symm
    · exact e.symm
  · exact e

noncomputable def canonical (s : Store X A) (x : X) : Term A X := by
  classical
  exact if s.Clash x then .const none else .var (s.rep x)

theorem canonical_model (h : s.Criterion) : s.Model s.canonical := by
  classical
  intro ρ
  constructor
  · exact fun a x cap => .inl (by simp [canonical, h.1 _ _ cap, Term.eval])
  · intro x y e
    by_cases cy : s.Clash y
    · exact .inl (by simp [canonical, cy, Term.eval])
    have xy : s.Path x y := .step .refl e
    have cx : ¬ s.Clash x := fun k => cy (k.mono xy)
    have same := rep_eq xy ((h.2 x y e).resolve_left cy)
    exact .inr (by simp [canonical, cy, cx, same])

/-- Every symbolic model already agrees with the forced constants and
component equalities, so the model itself witnesses factorization. -/
theorem factor (a : A) {τ : X → Term A Q} (m : s.Model τ) (x : X) :
    (s.canonical x).subst τ = τ x := by
  classical
  apply Term.ext a
  intro ρ
  by_cases h : s.Clash x
  · simpa [canonical, h, Term.subst, Term.eval] using ((m ρ).clash h).symm
  · simpa [canonical, h, Term.subst] using (m ρ).rep_eq x

theorem sufficient (a : A) (h : s.Criterion) :
    s.Principal s.canonical ∧ ∀ x, (s.canonical x).subst s.canonical = s.canonical x :=
  ⟨⟨canonical_model h, fun _ τ m => ⟨τ, factor a m⟩⟩, factor a (canonical_model h)⟩

/-- With two distinct atoms the criterion is exact. A single atom
would make a lone cap vacuous, even in the absence of a clash. -/
theorem principal_iff {a b : A} (diff : a ≠ b) (s : Store X A) :
    (∃ P : Type, ∃ σ : X → Term A P, s.Principal σ) ↔ s.Criterion := by
  constructor
  · rintro ⟨_,_,h⟩
    exact necessary diff h.1 h.covers
  · exact fun h => ⟨X, s.canonical, (sufficient a h).1⟩

/-- No two distinct atoms reach a vertex and each strongly connected
component is a singleton. Reflexive edges are harmless. -/
def Normalized (s : Store X A) : Prop :=
  (∀ x, ¬ s.Clash x) ∧ (∀ x y, s.Path x y → s.Path y x → x = y)

theorem normalized_iff {a b : A} (diff : a ≠ b) (h : s.Normalized) :
    (∃ P : Type, ∃ σ : X → Term A P, s.Principal σ) ↔
      (∀ d x, ¬ s.cap d x) ∧ (∀ x y, s.edge x y → x = y) := by
  rw [principal_iff diff]
  constructor
  · intro c
    exact ⟨fun d x cap => h.1 x (c.1 d x cap),
      fun x y e => h.2 x y (.step .refl e) ((c.2 x y e).resolve_left (h.1 y))⟩
  · rintro ⟨noCaps,loops⟩
    refine ⟨fun d x cap => absurd cap (noCaps d x), fun x y e => .inr ?_⟩
    rw [loops x y e]
    exact .refl

/-- A single atom cap from Example 3.6 of the technical report.
The criterion excludes every possible common generalization of
the two ground models that choose the atom and top. -/
theorem single_cap_no_principal {a b : A} (diff : a ≠ b) :
    let bound : Store Unit A := ⟨fun d _ => d = a, fun _ _ => False⟩
    ¬ ∃ P : Type, ∃ σ : Unit → Term A P, bound.Principal σ := by
  intro bound
  rw [principal_iff diff]
  intro c
  obtain ⟨d,e,⟨_,hd,_⟩,⟨_,he,_⟩,ne⟩ := c.1 a () rfl
  exact ne ((show d = a from hd).trans (show e = a from he).symm)

/-- The sole adjacency α ⊑ β, with false naming α and true naming β. -/
def single : Store Bool Nat :=
  ⟨fun _ _ => False, fun x y => x = false ∧ y = true⟩

theorem single_identity_fails : ¬ single.Model Term.var := by
  intro m
  have bad := (m (fun x => some (if x then 3 else 2))).2 false true ⟨rfl,rfl⟩
  simp [Below, Term.eval] at bad

theorem single_no_principal :
    ¬ ∃ P : Type, ∃ σ : Bool → Term Nat P, single.Principal σ := by
  rw [principal_iff (show (2 : Nat) ≠ 3 by decide)]
  intro c
  rcases c.2 false true ⟨rfl,rfl⟩ with clash | path
  · obtain ⟨_,_,⟨_,cap,_⟩,_⟩ := clash
    exact cap
  · have same {y} (p : single.Path true y) : y = true := by
      cases p with
      | refl => rfl
      | step _ e => exact e.2
    exact Bool.false_ne_true (same path)

#print axioms principal_iff_covers
#print axioms clash_iff
#print axioms sufficient
#print axioms principal_iff
#print axioms normalized_iff
#print axioms single_cap_no_principal
#print axioms single_identity_fails
#print axioms single_no_principal

end Store
end Shape.Principal
