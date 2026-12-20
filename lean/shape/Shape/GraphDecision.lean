import Shape.Generation
import Shape.SmallModel

/-!
# From user rank limits to a complete search

Operation-local labels are existential. Giving them the same budget
as a visible row variable would be unsound for negative answers. A
label can cover an entire port, including its explicit flanks.
-/

namespace Shape.GraphDecision
open Binding Generation
variable {A D R : Type}

private def portsUsed : Op → List Vertex
  | .spec c _ args => c :: args.map Prod.fst
  | _ => []

private def maxRank (s : Layout A D R) (n : R → Nat) (x : Vertex) (k : Port) :=
  let t := s x k
  t.left.length + (t.hole.map n).getD 0 + t.right.length

/-- A sum would also work. Use the largest port rank, since a single
label occurrence cannot cover parts of two ports. -/
def localBudget (s : Layout A D R) (n : R → Nat) (ops : List Op) :=
  ((ops.flatMap portsUsed).flatMap fun x => ports.map (maxRank s n x)).max?.getD 0

private theorem ceiling (s : Layout A D R) (n : R → Nat) (ops : List Op)
    {g : Val A D R} (lim : ∀ x, (g.row x).flat.length ≤ n x)
    (x : Vertex) (mem : x ∈ ops.flatMap portsUsed) (k : Port) :
    (read s g x k).flat.length ≤ localBudget s n ops := by
  apply Nat.le_trans (m := maxRank s n x k)
  · unfold Generation.read maxRank
    cases h : (s x k).hole with
    | none => simp [Term.eval, Row.flat, h]
    | some y =>
      have yb := lim y
      simp [Term.eval, Row.flat, h] at *
      omega
  · have p : k ∈ ports := by cases k <;> simp [ports]
    let ls := (ops.flatMap portsUsed).flatMap fun j => ports.map (maxRank s n j)
    have e : maxRank s n x k ∈ ls :=
      List.mem_flatMap.mpr ⟨x,mem,List.mem_map.mpr ⟨k,p,rfl⟩⟩
    have h := List.le_max_of_mem e
    have t : ls ≠ [] := List.ne_nil_of_mem e
    change maxRank s n x k ≤ ls.max?.getD 0
    rw [List.max?_eq_some_max t]
    exact h

private def trim (b : Nat) (ℓ : Labels A) : Labels A :=
  ⟨ℓ.dim, fun r => if (ℓ.row r).flat.length ≤ b then ℓ.row r else ⟨[], []⟩⟩

private theorem trim_word {b : Nat} (ℓ : Labels A) (p : Pattern)
    (h : (word ℓ p).length ≤ b) : word (trim b ℓ) p = word ℓ p := by
  cases gap : p.gap with
  | none => simp [word, trim, gap]
  | some y =>
    have le : (ℓ.row y).flat.length ≤ b := by
      simp [word, gap] at h
      omega
    simp [word, trim, gap, le]

private theorem trim_valid {s : Layout A D R} {n : R → Nat} {ops : List Op}
    {g : Val A D R} (lim : ∀ x, (g.row x).flat.length ≤ n x) (op : Op) (mem : op ∈ ops)
    (ℓ : Labels A) (h : valid (read s g) ℓ op) :
    valid (read s g) (trim (localBudget s n ops) ℓ) op := by
  cases op with
  | spec c lhs args =>
    rw [valid] at h ⊢
    have le (x : Vertex) (hx : x ∈ c :: args.map Prod.fst) :=
      ceiling s n ops lim x (List.mem_flatMap.mpr ⟨.spec c lhs args, mem, hx⟩)
    constructor
    · intro k
      rw [h.1 k, trim_word ℓ _ (by rw [← h.1 k]; exact le c (by simp) k)]
    · intro x hx k
      rw [← h.2 x hx k, trim_word ℓ _ (by
        rw [h.2 x hx k]
        exact le x.1 (List.mem_cons_of_mem _ (List.mem_map.mpr ⟨x,hx,rfl⟩)) k)]
  | _ => exact h

private theorem trim_all (s : Layout A D R) (n : R → Nat) (ops : List Op)
    {g : Val A D R} (lim : ∀ x, (g.row x).flat.length ≤ n x)
    (f : Nat → Labels A) (i : Nat) (rest : List Op) (sub : rest ⊆ ops)
    (ok : Models (pack g f) (generate s i rest)) :
    Models (pack g (trim (localBudget s n ops) ∘ f)) (generate s i rest) := by
  induction rest generalizing i with
  | nil => simp [generate, Models]
  | cons op rest ih =>
    simp only [generated_cons, pull_pack, labels_pack, Function.comp_apply] at ok ⊢
    exact ⟨trim_valid lim op (sub List.mem_cons_self) _ ok.1,
      ih _ (fun _ h => sub (List.mem_cons_of_mem _ h)) ok.2⟩

variable [DecidableEq A] [DecidableEq D] [DecidableEq R]

def infer (s : Layout A D R) (n : R → Nat) (ops : List Op) :=
  Decision.solveWith (Sum.elim n (fun _ => localBudget s n ops)) (generate s 0 ops)

theorem infer_iff (s : Layout A D R) (n : R → Nat) (ops : List Op) :
    (infer s n ops).isSome = true ↔
      ∃ g, acceptsGraph (read s g) ops ∧ ∀ x, (g.row x).flat.length ≤ n x := by
  unfold infer
  rw [Decision.solveWith_iff]
  constructor
  · rintro ⟨v, ok, lim⟩
    refine ⟨external.pull v, sound s 0 v ops ok, fun x => ?_⟩
    simpa [Sub.pull, external] using lim (.inl x)
  · rintro ⟨g, ok, lim⟩
    obtain ⟨f, h⟩ := complete s 0 g ops ok
    refine ⟨_, trim_all s n ops lim f 0 ops (by exact fun _ a => a) h, ?_⟩
    rintro (x|p)
    · exact lim x
    · simp only [pack, Sum.elim_inr, Function.comp_apply, trim]
      split
      · assumption
      · simp [Row.flat]

#print axioms infer_iff
end Shape.GraphDecision


namespace Shape.GraphDecision
open Binding Generation

-- An entire port can be captured even with a zero visible-hole budget.
private def portExample (d : Nat) : Layout Nat Empty Unit
  | v, .output => ⟨[], none, [.inr (some (if v = 0 then 2 else d))]⟩
  | _, _ => ⟨[], none, []⟩

private def specSlot : Slot
  | .output => ⟨[], some 0, []⟩
  | _ => ⟨[], none, []⟩

private def identity := [Op.spec 1 specSlot [(0, specSlot)]]

example : (infer (portExample 2) (fun _ => 0) identity).isSome = true := by decide
example : (infer (portExample 3) (fun _ => 0) identity).isSome = false := by decide
example : (Decision.solve 0 (generate (portExample 2) 0 identity)).isSome = false := by decide

end Shape.GraphDecision

namespace Shape.SmallModel
open Binding
variable {A D R : Type} [DecidableEq A] [DecidableEq D] [DecidableEq R]

/-- Absolute ranks are not supplied. The inputs certify relative bounds only.
The result is a decision theorem, not a practical search complexity claim. -/
theorem unbounded_iff (rs : List R) (all : ∀ r, r ∈ rs)
    {cs : Store A D R} {F K : Nat} (pos : 0 < F) (ok : ∀ c ∈ cs, Within F c)
    (paths : ∀ x y, ∃ n ≤ K, Path cs x y n) :
    (Decision.solve (bound F K rs.length (Decision.alphabet cs).length) cs).isSome = true ↔
      ∃ v, Models v cs :=
  (Decision.solve_iff _ _).trans (small_model_path rs all pos ok paths).symm

#print axioms unbounded_iff
end Shape.SmallModel
