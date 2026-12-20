import Shape.Program

/-!
# How much of a closed environment can a later program observe?

A retained operand can be used through any chain of identity permutations,
including permutations that force the inherited marker into a subinterval.
Show that these do not distinguish any more rows than direct composition.
The observable is rejection or the ordered result of an arbitrary fold at
each contraction. References can be shared between the uses.
-/
namespace Shape.Surface.Program

private theorem inside (l x r : Pattern) (h : ∀ y ∈ x, y = none) (i : Nat)
    (lo : l.length ≤ i) (hi : i ≤ l.length + x.length) :
    (place (l ++ (x ++ r)) i).signature = (Row.mk l (x ++ r)).signature := by
  let k := i - l.length
  have hk : k ≤ x.length := by unfold k; omega
  unfold place
  rw [List.take_append, List.take_of_length_le lo, List.take_append_of_le_length hk,
      List.drop_append, List.drop_eq_nil_of_le lo, List.nil_append,
      List.drop_append_of_le_length hk]
  have s := (shift_iff l (x.take k) (x.drop k ++ r)).mpr
    (fun y hy => h y (List.mem_of_mem_take hy))
  rw [← List.append_assoc (x.take k), List.take_append_drop] at s
  exact s.symm

private theorem narrow (l x r : Pattern) (h : ∀ y ∈ x, y = none) (a b : Nat) :
    (permute ⟨l, x ++ r⟩ a b).map Row.signature =
      (permute ⟨l ++ x, r⟩ a b).map Row.signature := by
  rw [permute_eq, permute_eq]
  simp only [Row.flat, List.append_assoc, List.length_append (as := l) (bs := x)]
  by_cases len : a + b ≤ (l ++ (x ++ r)).length
  · simp only [len, ↓reduceIte, Option.map_some, Option.some.injEq]
    let n := (l ++ (x ++ r)).length
    let i := min (max a l.length) (n - b)
    let j := min (max a (l.length + x.length)) (n - b)
    by_cases eq : i = j
    · rw [show min (max a l.length) (n - b) = j from eq]
    · exact (inside l x r h i (by omega) (by omega)).trans
        (inside l x r h j (by omega) (by omega)).symm
  · simp only [len, ↓reduceIte]

/-- Clamping can erase a visible difference. It cannot create one from
a displacement confined to broadcast tops. -/
theorem permute_congr {p q : Row} (h : p.signature = q.signature) (a b : Nat) :
    (permute p a b).map Row.signature = (permute q a b).map Row.signature := by
  obtain ⟨l, r⟩ := p
  obtain ⟨u, v⟩ := q
  have flat : l ++ r = u ++ v := congrArg Prod.fst h
  rcases List.append_eq_append_iff.mp flat with ⟨x, rfl, rfl⟩ | ⟨x, rfl, rfl⟩
  · exact narrow _ _ _ ((shift_iff _ _ _).mp h) a b
  · exact (narrow _ _ _ ((shift_iff _ _ _).mp h.symm) a b).symm

def summary (env : List Row) := env.map Row.signature

private theorem lookup {e f : List Row} (h : summary e = summary f) (i : Nat) :
    e[i]?.map Row.signature = f[i]?.map Row.signature := by
  rw [← List.getElem?_map, ← List.getElem?_map, show e.map _ = f.map _ from h]

private theorem rebuild_congr (σ : Subst) {e f : List Row}
    (h : summary e = summary f) (d : Binding) :
    (rebuild σ e d).map Row.signature = (rebuild σ f d).map Row.signature := by
  cases d with
  | literal => rfl
  | identity src a b =>
    have eq := lookup h src
    unfold rebuild
    cases he : e[src]? <;> cases hf : f[src]? <;> simp [he, hf] at eq ⊢
    exact permute_congr eq _ _

def extend (σ : Subst) (env : List Row) : List Binding → Option (List Row)
  | [] => some env
  | d :: ds => do
    let prev ← extend σ env ds
    let p ← rebuild σ prev d
    some (p :: prev)

theorem extend_empty (σ : Subst) (ds : List Binding) : extend σ [] ds = replay σ ds := by
  induction ds with
  | nil => rfl
  | cons d ds ih => rw [extend, replay, ih]

private theorem extend_congr (σ : Subst) {e f : List Row}
    (h : summary e = summary f) (ds : List Binding) :
    (extend σ e ds).map summary = (extend σ f ds).map summary := by
  induction ds with
  | nil => exact congrArg some h
  | cons d ds ih =>
    rw [extend, extend]
    cases he : extend σ e ds <;> cases hf : extend σ f ds <;>
      simp [he, hf] at ih ⊢
    rename_i e' f'
    have eq := rebuild_congr σ ih d
    cases hp : rebuild σ e' d <;> cases hq : rebuild σ f' d <;>
      simp [hp, hq] at eq ⊢
    unfold summary at *
    simp [eq, ih]

/-- Extend the environment, then consume any of its rows. With no previous
bindings this coincides with the direct interpretation in Program. -/
def observe {S : Type} (env : List Row) (σ : Subst) (pr : Program)
    (step : S → List Nat → S) (s : S) : Option (List S) := do
  let next ← extend σ env pr.definitions
  pr.uses.mapM (directUse σ next step s)

theorem from_empty {S : Type} (σ : Subst) (pr : Program)
    (step : S → List Nat → S) (s : S) :
    observe [] σ pr step s =
      (compile σ pr).map (List.map fun t => t.execute step s) := by
  rw [observe, extend_empty, execution, interpret]

private theorem table_eq {p q : Row} (h : p.signature = q.signature)
    (c : Literal) (ok : accepts p c) : Contraction.table p c = Contraction.table q c := by
  have eq := (observable_iff p q).mpr h
  have hq := (eq c).mp ok
  have same := (events_iff p q).mpr ((eight_probes p q).mpr eq) c
  simpa [events, ok, hq, Contraction.ordered p c ok, Contraction.ordered q c hq] using same

private theorem directUse_eq {S : Type} {e f : List Row} (h : summary e = summary f)
    (σ : Subst) (step : S → List Nat → S) (s : S) :
    directUse σ e step s = directUse σ f step s := by
  funext u
  have eq := lookup h u.source
  unfold directUse
  cases he : e[u.source]? <;> cases hf : f[u.source]? <;> simp [he, hf] at eq ⊢
  rename_i p q
  have hfit := (observable_iff p q).mpr eq (u.consumer.map (value σ))
  by_cases hp : accepts p (u.consumer.map (value σ))
  · simp [hp, hfit.mp hp, table_eq eq _ hp]
  · simp [hp, mt hfit.mpr hp]

theorem observe_eq {S : Type} {e f : List Row} (h : summary e = summary f)
    (σ : Subst) (pr : Program) (step : S → List Nat → S) (s : S) :
    observe e σ pr step s = observe f σ pr step s := by
  have eq := extend_congr σ h pr.definitions
  unfold observe
  cases he : extend σ e pr.definitions <;> cases hf : extend σ f pr.definitions <;>
    simp [he, hf] at eq ⊢
  rw [directUse_eq eq]

/-- For necessity even a single literal consumer with a unit accumulator
will do. Missing bindings reject every probe. Every row admits a probe. -/
private theorem single (σ : Subst) (env : List Row) (src : Nat) (c : Literal) :
    (observe env σ ⟨[], [⟨src, c.map Dim.constant⟩]⟩
      (fun _ _ => ()) ()).isSome = env[src]?.any (fun p => accepts p c) := by
  simp only [observe, extend, Option.bind_eq_bind, Option.bind_some,
    List.mapM_cons, List.mapM_nil, directUse, List.map_map, Function.comp_def, value,
    show c.map (fun x => x) = c from List.map_id c]
  cases env[src]? with
  | none => rfl
  | some p =>
    simp only [Option.bind_some, Option.any_some]
    cases accepts p c <;> rfl

/-- Exact observational equivalence of closed stores. All finite programs,
with arbitrarily many additional identity declarations and arbitrary
stateful contraction steps, observe precisely the list of row signatures. -/
theorem contextual (σ : Subst) (e f : List Row) :
    (∀ (S : Type) (pr : Program) (step : S → List Nat → S) (s : S),
      observe e σ pr step s = observe f σ pr step s) ↔ summary e = summary f := by
  refine ⟨?_, fun h _ _ _ _ => observe_eq h ..⟩
  intro h
  apply List.ext_getElem?
  intro i
  have test (c : Literal) :
      e[i]?.any (fun p => accepts p c) = f[i]?.any (fun p => accepts p c) := by
    rw [← single σ, ← single σ, h]
  rw [summary, summary, List.getElem?_map, List.getElem?_map]
  cases he : e[i]? <;> cases hf : f[i]? <;> simp [he, hf] at test ⊢
  · rename_i q
    have hq := accepts_fill q 0 two
    simp [test] at hq
  · rename_i p
    have hp := accepts_fill p 0 two
    simp [test] at hp
  · exact (observable_iff _ _).mp fun c => by rw [test c]

/-- Put the previously computed bindings in scope for a new client.
All exports remain available in their original order. -/
def client (ds : List Binding) (pr : Program) : Program :=
  ⟨pr.definitions ++ ds, pr.uses⟩

private theorem replay_append (σ : Subst) (ds : List Binding) (env : List Row)
    (h : replay σ ds = some env) (more : List Binding) :
    replay σ (more ++ ds) = extend σ env more := by
  induction more with
  | nil => exact h
  | cons d more ih => rw [List.cons_append, replay, extend, ih]

private theorem client_eq {S : Type} (σ : Subst) (ds : List Binding) (env : List Row)
    (h : replay σ ds = some env) (pr : Program) (step : S → List Nat → S) (s : S) :
    (compile σ (client ds pr)).map (List.map fun t => t.execute step s) =
      observe env σ pr step s := by
  rw [execution, interpret, observe]
  simp only [client, replay_append σ ds env h]

/-- Two checked libraries of row bindings can replace each other in
*every* compiled client exactly when their exported signatures agree.
This compares client behavior only. The old uses certify the exports and
are not themselves replayed. The width substitution is fixed throughout. -/
theorem clients (σ : Subst) (p q : Program) (e f : List Row)
    (hp : close σ p = some e) (hq : close σ q = some f) :
    (∀ (S : Type) (pr : Program) (step : S → List Nat → S) (s : S),
      (compile σ (client p.definitions pr)).map (List.map fun t => t.execute step s) =
      (compile σ (client q.definitions pr)).map (List.map fun t => t.execute step s)) ↔
      summary e = summary f := by
  have he := ((close_iff _ _ _).mp hp).1
  have hf := ((close_iff _ _ _).mp hq).1
  simp only [client_eq σ _ _ he, client_eq σ _ _ hf, contextual]

namespace SharedControls

private def five : Width := ⟨5, by decide⟩
private def nine : Width := ⟨9, by decide⟩
private def σ : Subst := fun _ => three

-- In chronological order x, middle(x), y = whole(middle(x)), left(y).
-- The first width of the original operand is a shared named hole.
private def bindings : List Binding :=
  [.identity 0 0 2, .identity 0 0 0, .identity 0 1 1,
   .literal [some (.var 0), some (.constant five)]]

private def atRow (i : Nat) (ds : Literal) : Use := ⟨i, ds.map Dim.constant⟩

private def batch : Program :=
  ⟨bindings, [atRow 1 [three, three, five], atRow 1 [three, two, three, five],
              atRow 0 [three, three, five]]⟩

-- First output of each contraction in test_marker_composition.ml.
private def dot (acc : Nat) : List Nat → Nat
  | [i,j,k,u,v] => acc + ((i*3+j)*5+k) * (u*5+v)
  | [i,j,k,l,u,v] => acc + (((i*2+j)*3+k)*5+l) * (u*5+v)
  | _ => acc

#guard (compile σ batch).map (List.map fun t => t.execute dot 0) == some [9270,37215,7770]
#guard interpret σ batch dot 0 == some [9270,37215,7770]
#guard (compile (fun _ => two) batch).isNone
#guard (compile σ ⟨bindings, [atRow 1 [three,nine,five]]⟩).isSome
#guard (compile σ ⟨bindings, [atRow 1 [three,nine,five], atRow 1 [nine,three,five]]⟩).isNone
#guard (compile σ ⟨bindings, [atRow 1 [three,nine,five], atRow 0 [nine,three,five]]⟩).isSome

-- A declaration crossing an explicit broadcast top is indistinguishable
-- from keeping the marker on the other side, including after further views.
private def side (a b : Nat) : Program :=
  ⟨[.identity 0 a b, .literal [some (.var 0), none, some (.constant five)]], []⟩

#guard (close σ (side 1 2)).isSome
#guard close σ (side 1 2) != close σ (side 2 1)
#guard (close σ (side 1 2)).map summary == (close σ (side 2 1)).map summary

end SharedControls

#print axioms permute_congr
#print axioms from_empty
#print axioms contextual
#print axioms clients

end Shape.Surface.Program
