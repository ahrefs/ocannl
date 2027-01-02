# Syntax extensions (%op / %cd)

What the two quotations mean, and where their scoping surprises.

Part of the agent notes; the [index](../agent-notes.md) carries the scope discipline and the other
files.

## Recognizers, delimiters and operator specs

- Each surface form has one recognizer (gh-ocannl-2844): `Ppx_cd.recognize_assignment` reads the
  `%cd` assignment forms into an `assignment_form` that `process_assignment` dispatches, and
  `Ppx_shared.recognize_einsum` / `recognize_numeric_literal` read the einsum-operator and
  numeric-literal forms for both PPXs. The recognizers have no effects, since guards call them.
  Their arm order is the forms' priority. Keep two arms that can match one expression apart when
  a guard follows them. OCaml does not retry an or-pattern's later alternative after the guard
  fails on the first one's bindings: `op e1 ("a" "b->c")` reaches `recognize_einsum`'s
  spec-after-operand arm only because the spec-first arm is separate. To check a refactor of
  these, run `tools/ppx-output-diff.sh --expect-source-changes BASE HEAD` (build-and-test.md, the
  ppx expansion goldens bullet): it exits 0 iff `EXPANSION`, `ADDED` and `REMOVED` are 0 and every
  `SOURCE` rendering is one whose own tracked input changed in `git diff BASE HEAD` (boundary:
  inside an edited file, a ppx change is indistinguishable from the edit). Forms the tree never
  writes need an extra check,
  on a clean tree at the commit under review. Run base and head
  `test/ppx/pp.exe --impl F --dump-ast` on a scratch file, then compare
  `ocamlc -stop-after parsing -dparsetree -impl` of the two outputs, locations included. The
  marshalled bytes differ with sharing alone.

- Block-tensor delimiters map array `[|…|]` → batch, list `[…]` → output, tuple `(…)` → input
  axis; canonical nesting is array ⊃ list ⊃ tuple. Function-argument and einsum-operand tuples
  keep their OCaml meaning (distinct ppx arms), so `(a,b) ++^ …` is an operand pair, not a stack.
- `Einsum_parser.{binary,unary}_operators_with_generated_specs` and
  `concat_operator_with_generated_specs` own the unqualified operator spellings whose literal specs
  undergo runtime coefficient substitution. The PPX dispatch tables and source-policy inventory
  consume those same values; extend the shared set rather than copying a spelling into one side.
  They are derived from `Einsum_parser.{binary,unary}_operator_functions`/`concat_operator_function`,
  each operator paired with the named function it applies, and `named_spec_functions` (those
  functions plus `concat_sum` and the operator-less `einsum3`) is where the named forms' spellings
  live (gh-ocannl-2060): a named form's literal first argument is substituted by
  `Ppx_shared.substitute_named_form_spec`, which both PPXs apply to the applications they rebuild
  or pass through, only when the spec reads a runtime value (an identifier, or a plain `+` window's
  `use_padding`) -- otherwise the call is left as written. In `%op`, `~capture_dims` / `?capture_dims` and
  the second positional argument of `concat` / `concat_sum` keep their container meaning
  (gh-ocannl-2172): `[ d ]` is an OCaml capture list and `[| x; y |]` is an operand array of `%op`
  expressions. Literal operand arrays translate each element, including numeric literals, einsum
  operators and inline declarations, in the enclosing scope; computed arrays stay ordinary OCaml.
  Direct and piped calls share this rule. Existing `[%oc ...]` escapes still work, including nested
  capture escapes. Other arguments get the ordinary `%op` translation.

## Inline initializers

- `%op` inline-record init expressions (`{ w = kaiming normal1 () }`) are bound under the
  generated `open TDSL.O`, including when there is no unit parameter (gh-511). The no-unit-param
  form is not generative: `let%op f x = ...` closes over ONE shared param created at definition
  time. Use `let%op mk_f () x = ...` and apply `mk_f ()` when each model instance needs fresh
  parameters; the `()` idiom makes that construction point explicit. Einsum dimension captures
  (`[ "h"; "w" ]`) are NOT lifted with them: tagged `ocannl.capture` in `Ppx_shared`, they are
  bound by `bind_captures` at the top of the innermost enclosing function body, in `%op` and `%cd`
  alike, because a shared `delayed_var_ref` pins the first call's solution and a second size then
  fails inference (gh-ocannl-1507). A lifted initializer cannot name one; a capture that would
  shadow a lifted name is a clash, found through the `ocannl.bound_capture` marker `let_opt` checks.
- Inline initializer qualification drops the generated `?label:None` for every operator in
  `Ppx_shared.operators` and named heads recognized by `Ppx_shared.is_op_primitive`
  (gh-ocannl-2237), retaining the full `Tensor.op_fun` that `param`
  labels. Binary tensor/tensor and tensor/literal initializers are pinned by
  `test_initializer_heads` (expansion and compilation) and `op_initializer_heads` (cc values).
  `op_initializer_heads` also holds the values of the einsum operators and of block tensors
  (gh-ocannl-3252). A block tensor needs a `let` or another form around it there: an array or list
  that is the whole initializer goes to `make_vb_nd`, which reads its leaves as floats.
  The symbol table has no ternary operator; named `fma` is covered alongside `add` and `relu`.
  The named-head negative control fails at `00229bff` (`20261116T210932Z-2276423`).
  Restoring both ppx sources to `bd88ebdc` makes the
  expansion diff and compilation fail (negative control: `20261116T205411Z-1824622`).
  A root head the table does not rename is qualified as spelled, so an `O` binding absent from
  `Make_DSL` expands to an unbound name: `mul`, `div` and `<=` are mapped (ahrefs/ocannl#2758).
  `>` and `>=` stay unmapped -- they swap operands into `lt`/`le` and would need `@|`'s
  evaluation-order rewrite -- and fail to compile at an initializer root: write `a > b` as
  `b < a` and `a >= b` as `b <= a`, binding effectful operands first to keep their order.
  The mapping wins over a user's `%extend_dsls` binding named `mul`, `div` or `<=`, as it
  already did for `*.` and `<`: an initializer that means the extension qualifies its head
  (`{ w = NTDSL.mul a b }`), which qualification leaves as written. Likewise `O.exp2` (added with
  them) shadows an enclosing OCaml `exp2` inside `%op`'s `open! TDSL.O`; call such a function
  qualified (`M.exp2 x`).
- A type constraint around an inline initializer (`{ w = (a *. b : _) }`), or along its operator's
  head (`{ w = (add a : _) b }`), stays in place and the DSL operator under it is qualified
  (gh-ocannl-3167, `process_initializer` in `Ppx_shared.add_module_qualifier_to_applied_function`,
  after translation). A constrained primitive applied in one step (`(add a b : _)`) is qualified
  earlier, on the source, so that `make_p`'s late-binding guard does not take its head for a later
  parameter named `add`. Both read the initializer itself only: `%op`'s `open! TDSL.O` makes the head the
  DSL's there, while a constrained call under a `let`, an `open` or a function may be the user's own
  function or return a tensor, and is not qualified. A head that is no primitive is the DSL's when
  `Make_DSL.O` binds it (`Ppx_shared.dsl_function_names`, which `ppx_dsl_operators` pins as what
  the operator tables leave of `O`): `open! TDSL.O` shadows an outer function of that name, so
  `{ w = (uniform () : _) }` is qualified (gh-ocannl-3200). A parameter before `()` shadows the
  open in turn (`Ppx_op_late.Before_unit`) and is left alone. Any other head is left as written:
  `{ w = (my_init () : _) }` calls the `my_init` in scope. The PPX cannot tell an extension's
  function from it, so `(kaiming uniform () : _)` still fails; write `NTDSL.kaiming`. A constraint on the head of `**.` or
  `@|`, or between their operands, fails too: it types the infix order, and their named forms swap
  the operands. Put it around the whole call. `%extend_dsls` sees through no
  constraint, as its closures may return tensors. Pinned by `test_initializer_heads` and
  `op_initializer_heads`.
- A name that an initializer binds itself is not the DSL's (gh-ocannl-3200): in
  `{ w = (let add a b = NTDSL.sub a b in add a b) }` the call used to become `NTDSL.add`, which
  type-checked and gave the sum. `Ppx_shared.mark_own_names` marks such a name on the source, where it
  heads the initializer's result, as `[%oc add]` with an attribute: the escape makes `translate` leave the
  call alone (no `?label:None`, no uncurried tuple, no `pointpow` for a local `**.`), and the
  attribute makes the qualifier skip it. Marking after `translate` would be too late for the last two.
  The binders are a closed list: `let`, `let rec`, binding operators, parameters, `match`,
  `function` and `try` patterns. The result forms followed are those of `Ppx_shared.map_results`, and
  the function of an application or a `|>`. An `open` binds nothing the PPX knows, so a name under it is still qualified;
  the user-facing rule is in `docs/syntax_extensions.md`. Operands and right-hand sides are not
  marked by it, as they are never qualified.
  The cases that type-check either way are in `test_initializer_own_names`, by value; the others are
  in `test_initializer_heads`.
- A name that the definition binds *around* the initializer is refused where the qualifier would prefix it
  (gh-ocannl-3219): `let%op m uniform () x = { w = uniform () } * x` used to ignore the parameter.
  `mark_own_names ~refuse_shadowed` attaches the error (`Ppx_op_late.refuse_shadowed_head`, from
  `late`) to the head as an attribute, also to a bare primitive (`{ w = relu }`), which `translate`
  applies to a label, and `qualify_ident` returns it instead of the
  qualified name, so the refusal is tested before anything else there. The two steps are needed: only
  the source tells whether the user applied the name, and only the qualifier tells which heads it
  prefixes (in an arm of a `match` it leaves a bound name). `guard_late` runs between them and gives the same error for a name bound too
  late. A `replaced_operator` such as `**.` gets no mark, as it is called as written. Pinned by the
  `shadowed_` and `unshadowed_` cases of `test_param_errors`.
- `%extend_dsls` marks its definitions the same way (gh-ocannl-3212), parameters included: `let f a b =
  let add a b = NTDSL.sub a b in add a b` used to compute the sum. Three things differ from an
  initializer, because there the qualifier runs before `translate`. It removes the user's own
  `[%oc ...]` from a definition's result and `translate` then reads what was inside, so a marked name
  gets its `[%oc]` under the user's escape too, and `unmark_own_names`, run last, drops one that nothing
  consumed. It meets applications that `translate` has not read yet, and leaves one of a marked name whole:
  flattening `(add 2.0) ()` would put the `2.0` before the `()`. `mark_own_names` marks a `|>` itself
  where every result of its function is an own name (gh-ocannl-3218), with the attribute alone, as
  under an `[%oc]` `translate` would not expand it. A `|>` of any other function still becomes
  `TDSL.( |> )`, which does not exist. Leaving every pipeline to `translate`
  is wrong: `a |> (let open! M in relu)` would silently call `M.relu`, where `relu a` under the same
  `open` is the DSL's. Its `match` arms are left as written; only an initializer's are qualified.
  And `let exception`, which neither pass enters, leaves a local `!%` as written. Values are in `test_extend_dsls_own_names`,
  the forms that never compiled before in `test_initializer_heads` (`Extended_own`).
- In an operand, `translate` used to call the DSL's operator whatever its name was bound to, where it
  matches the operator by name and replaces it: `!.`, `!..`, `**.`, `|>`, `++^` and the einsum forms
  (`Ppx_shared.replaced_operator`). A local `**.` was ignored, with wrong values and no error
  (gh-ocannl-3223). The first arm of `translate` for an application now tests the name against `late`,
  which already lists every name bound around the expression, and marks the head with
  `mark_own_name`; the call then expands as one of any other local function, its literals becoming
  tensors. A new arm that replaces an operator must be added to `replaced_operator`. The remaining
  operators and primitives keep their name in the expansion, so OCaml finds the local function; it
  gets a `?label`, a compile error if it takes none. `unmark_own_names` runs once, at the end of
  `Ppx_op.translate`, for all marks. The mark also stops the qualifier for `{ w = a **. 2.0 }` where
  `**.` is a parameter before `()`; one that the body binds is refused by `guard_late`, which saw
  only the DSL's name before. `non_tensor_evidence` discounts the operand of an own operator, in the
  operator's scope (`Ppx_op_late.scoped_iter`, which `guard_late` shares).
  `tensor_operand_evidence` does so for the number embeddings only: a labelled non-tensor passed as
  the left operand of an own `**.` is taken for a tensor and fails to type-check; annotate it
  (`~(n : float)`). An own operator over
  tensors is the likelier one, and without the evidence such a parameter would lose its scheme and
  its part of the result's label. A named einsum form that the definition binds is marked the same way
  (`mark_own_form`, gh-ocannl-3218), before anything asks `is_named_spec_function` about it. Under a
  syntactic open of a DSL's `O` the names that `O` binds (`Ppx_shared.bound_by_dsl_o`) are the DSL's
  again. Four walks follow that rule and must agree: `mark_own_names` and the qualifier's
  `shadows_dsl`, `scoped_iter` (`is_reopened`: the lift guards and `non_tensor_evidence`), and
  `translate`. The last must not drop the names from `late`: a declaration is lifted out of the
  `open`, back to where a parameter before the `()` has the name, and `{ w = NTDSL.neg (stretch a) }`
  under `NTDSL.O` silently called that parameter. So `late_under_open` adds a `Dsl_open` entry in
  front of the bindings: `is_own` reads the first entry, `guard_dsl_open` the bindings behind it. It
  runs after the qualifier, as a qualified result needs no `open`. In `%cd`, `own` just loses the
  names. Values are in `test_operand_own_names`, refusals in `test_param_errors` (`opened_`).
- Which heads of an initializer's result are qualified (gh-ocannl-3218). An operator with no entry in
  `Ppx_shared.operators` is qualified as spelled, so that one of `O`'s (`>`, `>=`: `unmapped_operators`)
  or an unknown one is an unbound name. Bare it could be `TDSL.O`'s. The exceptions are
  `ocaml_operators`: `|>`, `@@` and `!`, the operators of `Stdlib` whose result has any type and that
  `O` does not bind, which `ppx_dsl_operators` derives from both interfaces. Where a result can sit is
  one function, `Ppx_shared.map_results`, for `mark_own_names`, the qualifier and
  `Ppx_op.refuse_bits_initializer`: it names every form of expression without a wildcard, as the
  three lists used to differ. The qualifier's `enter` turns the form into what is qualified there: any
  head, a name of the DSL (arms, `let module`, `let exception`, constraints), or nothing (functions in
  those, which may return a tensor, the body of a binding operator, as a user's `let*` may make the
  initializer of it, and an arm or such a form under an `open` that is not of a DSL's `O`:
  `let open M in match k with 0 -> uniform () | ...` calls `M.uniform`). A name of the DSL that this
  misses is a type error, as it returns a tensor. In arms and the like programs call their own
  functions without an escape, and their own operators too: do not make an operator that no DSL has
  fail there. That was tried, and leaked through a new shape in each review: `let*`, `( |> ) a f b`, and
  `(( mod ) a) b`, which `translate` wraps in a thunk before the qualifier runs.
  `test_initializer_result_forms` is the table of forms by heads.
- `%cd` refuses such an operator instead of calling it (gh-ocannl-3227): most of those it replaces
  select an assignment's operation over tensor nodes and are no calls, and one rule covers all.
  `Ppx_cd.replaced_in_assignment` and `replaced_in_application` name what an expression replaces;
  `translate` tests it against `own`, the names that the enclosing parameters and patterns bind.
  A new operator in a table is covered, but a new arm that matches an operator by name must be added
  to `replaced_in_application`. `own` is not `bad_pun_hints`: a pattern's variable is in the first only,
  as it may label a tensor. An `open` of a DSL's `O` takes the names that `O` binds out of `own`.
  The refusal is an exception that ends the translation: its error replaces the whole definition,
  as an error node in an operand would draw errors about projections in front of it.
  `test_cd_own_operators` reads the operators from the tables.
- The names that an expansion generates for an operator are qualified by the active DSL's `O`
  (`Ppx_shared.dsl_o_op`, gh-ocannl-3226), as a bare `einsum1` for `++` or `stack` for `[a; b]` was
  captured by a local function of that name. An arm that generates a new one must do the same. In an
  initializer `qualify_ident` turns the head into the named operation (`generated_dsl_function`, told
  from a user's `TDSL.O.einsum1` by its ghost location). A bare name also followed an `open` of
  another DSL, which `Nn_blocks.softmax` relies on: `NTDSL.O.(x @^^ spec)` cuts the gradient.
  `retarget_opened_dsl` keeps that for a syntactic open of a `TDSL`'s or `NTDSL`'s `O`, and makes the
  open an `open!`, which its qualified heads leave unused. It takes every head of `dsl_o_op`, so
  `**.` follows too, in `%cd` as well (gh-ocannl-3253). Where the body can bind a module name (`let module`, another
  `open`, an unpacking pattern), the heads go through an alias bound in front of the `open`,
  `Ocannl_opened_dsl` (a fresh name): a path copied to the operator would follow the inner binding. The result of an
  `%extend_dsls` definition follows it as well (gh-ocannl-3272): the qualifier runs before `translate`
  and prefixes the module being extended, marking the head (`named_operation`, `mark_extended_result`),
  and `retarget_opened_dsl` replaces the prefix of a marked head. The mark is an attribute and no ghost
  location, which the `TDSL.param` of a declaration may have too. An initializer's head has no mark
  and stays `NTDSL`'s. In the expansion the extended `TDSL` has a private name until the extended
  `NTDSL` is complete: definitions are not recursive, so a `TDSL` in either copy of them, written or
  retargeted, is the module from before the extension. With the two in sequence, `let sub a b =
  TDSL.O.(b - a)` called itself in the `NTDSL` copy and swapped twice.
  `max_pool` used the capture on purpose, to pass `~nonoverlapping`; the named form with `~label` and
  hand-made capture references does that now. The one bare name left is `use_padding` in a `+` window
  spec, which is a variable of the program by design, like a stride. Values are in
  `test_operand_own_names`.
- Unary minus in an inline initializer qualifies to `NTDSL.neg` (gh-ocannl-2201), leaving
  its final `()` for parameter construction. Qualification drops the translated operator's
  generated `?label:None`, so the initializer retains the full `Tensor.op_fun` label argument.
  `%extend_dsls` qualifies before translation and shares the same `~-` → `neg` mapping.
  `op_neg_initializer` anchors the original values to nonzero literals before checking their
  negation: forcing both parameter readbacks to zero must fail that anchor, even though the
  relative negation still passes.
- A power in an inline initializer (`{ w = source **. 2 }`, gh-ocannl-2274) uses the head
  `translate` emits already qualified, as `Ppx_shared.power_head` (the active DSL's `O.( **. )`,
  base then exponent, so a literal exponent stays a float). The qualifier recognizes that head and emits
  `NTDSL.pointpow exponent base`: the named form takes the exponent FIRST, so requalifying the
  head alone would compute `exponent ** source`. The swap binds the exponent ahead of an
  effectful base (`in_source_order`), keeping the infix right-to-left evaluation, and the head's
  ghost location tells it from a `TDSL.O.( **. )` the user wrote, which keeps its qualifier.
  Pinned by `test_initializer_heads` and
  `op_initializer_heads` (`source **. 2` from `[2; -4; 8; -16]` is `[4; 16; 64; 256]`; the
  swapped order gives fractions). `%extend_dsls` qualifies before translation, so there the
  qualifier meets the bare `**.` head (gh-ocannl-2320) and gives it the same swap, wrapping the
  exponent, an integer literal converted, in `[%oc]` (an `` `Extension `` target) so the `translate`
  run afterwards neither makes a tensor of it nor rewrites an operator inside it (`!counter`
  would become `(!) ?label:None counter`).
  Pinned by `test_extend_dsls` (values, both DSLs) and the `test_extend_dsls_power` expansion; a
  TDSL helper is shape-schemed and runs its body under a trace too, so an effectful base's
  ordering is checked on the NTDSL one. A non-tail power in `%extend_dsls` uses the active DSL's
  infix head (gh-ocannl-2363), so NTDSL keeps the power gradient-free even on a differentiable
  input. The infix arm accepts a whole-exponent `[%oc ...]` by the ordinary single-layer escape
  rule. The initializer rewrite keeps the translated exponent intact, including an escaped integer
  that must reach OCaml's float type check.
  On the base, `test_extend_dsls` observed a gradient in the NTDSL helper (run
  `20261119T152810Z-84687`), and the compiler rejected the escape in `test_ppx_op` (run
  `20261119T152835Z-94436`).
- A first-field initializer of `!. e` or `!.. e` (`{ w = !. x }`) is a constant, like `{ w = 5.0 }`:
  `Ppx_op.constant_param_value` sends literals and both embeddings down `param`'s `?value:` route,
  a constant fill of inferred shape. `translate`'s own `TDSL.O.( !. )` arm is a `Tensor.t`, never
  the `Tensor.op_fun` an initializer must be, and no named NTDSL form is one either (`number` is a
  `Tensor.t` too), so `**.`'s requalification has nothing to rewrite to. A nested `source + !. x`
  keeps `TDSL.O.( !. )` as an operand. Since a value can name a variable, `make_p` passes it
  through `Ppx_op_late.guard_late` like `param_init` and the extra fields (`late_number` in
  `test_param_errors`). Pinned by `test_initializer_heads` and `op_initializer_heads` (cc values).
- `!% e` (gh-ocannl-3172) keeps its `int64` operand as OCaml, with its `[%oc ...]` escapes stripped
  (since gh-ocannl-3197 `!.` and `!..` strip them too: `!.[%oc s]` was an uninterpreted extension),
  and still passes the result's label; `test_ppx_hygiene` checks the values. As an initializer's
  result it is refused (`Ppx_op.refuse_bits_initializer`, `test_param_errors`): it is a `Tensor.t`,
  and `param` has no constant fill of raw bits. As an operand of the result it stays valid.
- `Ppx_shared.recognize_number_embedding` (gh-ocannl-3197) is the one place that says what a number
  embedding is: prefix, piped (`Int64.(n + n) |> ( !% )`) or qualified (`TDSL.O.( !.. ) n`), and not
  an operator that the definition binds. `translate`, `tensor_operand_evidence` and
  `non_tensor_evidence` all read it; when the last two had lists of their own, a piped `~n` was a
  tensor to one and a number to the other. Its `own` must be the scope of the very expression it is
  given: `tail_function` returns it with the body of the function behind a `()`, whose operators a
  `let`, a parameter or an open of a DSL's `O` on the way can change. It does not see through a
  constraint on the operator. An
  initializer's result is read by `constant_param_value` and `refuse_bits_initializer`, which know
  the prefix form only: a piped or qualified one there is a type error, `Tensor.t` for an
  initializer.

## Labels, refusals and primitive names

- Label sources: only a toplevel `%op` function WITHOUT `()` reads its tensor parameters' labels
  into the result's (the no-unit arm of `translate`); with `()`, no tensor parameter is one.
  Without `()`, an unlabelled parameter is read as `p.Tensor.value.Ir.Tnode.label`, so an unlabelled non-tensor is
  a type error at the parameter ("not a record type", or the mismatch at its first use), never a
  ppx message; optional ones are skipped (gh-ocannl-1787) since `?x` is an option and a default
  marks configuration; a labelled one is a source on `Ppx_op_scheme.tensor_params`' evidence only -- a
  `Tensor.t` annotation, or an operand use with no rebinding (gh-ocannl-1885) -- so a
  forwarded-only labelled tensor contributes no label unless annotated, and `~hid_dim`/`~label`
  type-check. Before `()`, `find_label_param` takes `~label`, `?(label = ..)` (as `Some label`)
  and `?label` (the option itself) for the inline declarations' `?more_label`; before
  gh-ocannl-1885 an optional one was silently ignored, so `Demo_models.lenet`'s `w_logits` and
  `b_logits` lacked the `lenet` label. Without `()` the declarations are lifted to definition
  and cannot take it, so there the non-tensor parameter labelled `label` (any of the three forms)
  is itself a label source of the RESULT, at its position (gh-ocannl-1987; it was accepted and
  ignored); with `()` it also enriches the result after the binding's name (gh-ocannl-2059).
  An omitted `?label` adds nothing, a defaulted one adds its default, and inline declarations
  keep their labels. The result list is captured at the unit stage, under a name absent from the
  source, before a body binder or a parameter after `()` can shadow `label`. The result uses the
  same tensor-evidence exclusion as the no-unit arm; an explicitly ignored `~label:_` adds nothing.
  `test/ppx/test_label_param.ml` runs and pins these cases.
  A `~binding_label` parameter (gh-ocannl-2802) replaces the binding's name in the result list
  (`binding_label_param`, both arms, under `is_label_list`'s tensor-evidence exclusion; with
  `()` it is captured at the unit stage like `label`, without `()` on the body's entry; after
  `()` (the function a unit body returns, through `Ppx_op_scheme.mark_tail`'s forms, included), or rebound by
  a later parameter before its capture, it is refused; a body operand is no tensor evidence for a
  name a later parameter binds again). It reaches only the RESULT: a `let x = ...` inside the
  body labels its right-hand side `x`, so the binding's name (or its stand-in) is on the tail
  tensor alone.
  `test/operations/nn_block_cores` pins `Nn_blocks`' shared cores (`attention`, `max_pool`)
  against the blocks' graphs as they were before the cores.
- Refusals that name the fix (gh-ocannl-1987, `test/ppx/test_param_errors.ml`, expansion only):
  `translate` threads `late`, the names bound after the lift point (every parameter of a
  no-unit toplevel function, and of any function below the toplevel one; and, gh-ocannl-2058,
  every binder of the body: `let` (a `let rec` in its right-hand sides too), `match` and
  `function` cases, `for` loops -- `Ppx_op_late.late_binder`), and `Ppx_op_late.guard_late` replaces an inline
  declaration's field, initializer or constant value with an error node when it contains a free
  reference to one of those names. The reference used to yield OCaml's "Unbound value", or silently
  capture an outer value of the same name (a body `let n` shadowing a `~n` bound before `()` read
  the parameter). Every binder `translate` reaches is below the lift
  point: only the toplevel function's `()` is one, and `let%op f = let n = .. in fun () ..` makes
  that function non-toplevel. Inside a guarded expression, a binder exempts only the uses in its
  lexical scope (gh-ocannl-2355). A non-recursive `let` binds in its body, so
  `!..(let n = Int.succ n in n)` still reads the late-bound `n` on the right-hand side. An
  initializer's own `let n = 3 in n` is valid, as is a method using its object's self name.
  The compiled `test_initializer_heads` pins both. An object's declared instance variables
  bind in subsequent methods and initializer clauses (gh-ocannl-2377). The compiled fixture
  checks both reads after an instance field shadows the enclosing name.
  An explicit `inherit ... as parent` also binds its alias in subsequent methods and
  initializer clauses (gh-ocannl-2421). The compiled fixture checks that the alias calls the
  parent's implementation even when the object overrides that method.
  Earlier methods and initializer clauses can read the enclosing name. The object's `val`
  right-hand sides, inherited class expressions and expressions outside the object keep the
  enclosing scope. Inherited variables remain unresolved by the PPX, so a use matching a late
  name is still refused.
  The `test_param_errors` golden pins these refusals, optional defaults that see preceding
  parameters, and case guards that see their case pattern.
  An open or include does not establish that an unqualified identifier is local.
  The `try` body and handlers, `lazy` body, constructor/variant
  arguments and `let*`/`and*` binding expressions and body are traversed too (gh-ocannl-2166).
  Handler patterns and all
  binding-operator patterns are late binders in their bodies; binding-operator right-hand sides
  keep the outer scope. Dimension captures bind inside the binding-operator callback, so an
  operator invoking it more than once gets fresh references for each invocation. Inline
  declarations still lift out of these wrappers, including `lazy`. Constructor/variant payloads
  preserve tuple grouping while translating their elements, including literals and inline records;
  use `[%oc ...]` for payloads that must keep their ordinary OCaml meaning. Binding-operator
  right-hand sides carry their pattern's label, like ordinary `let` bindings.
  An unlabelled, unannotated parameter with `Ppx_op_scheme.non_tensor_evidence` (a stride/dilation identifier of
  a literal spec through `Ppx_shared.einsum_spec_identifiers` -- an operator's, or a named
  form's first positional argument (`Ppx_shared.named_form_spec`, gh-ocannl-2060) -- the operand
  of `!.`/`!..`, the exponent of `**.`, the argument of `Float.of_int`/`float_of_int`/
  `Int.to_float` spelled exactly; never when the body rebinds the name) replaces the whole function with an
  error: without `()` always, after `()` only where the function gets a scheme, since an
  unschemed one (`[@@ocannl.no_scheme]`) takes an unlabelled int fine. Refusing rather than
  reclassifying keeps "unlabelled = tensor" a rule one can read code by, and can be relaxed
  later. The whole function is replaced because the type checker reports the first error it
  meets, and the mistyped use may come before an error node placed in the body. A change to what
  `%op` accepts also reaches the arm
  `tools/test-typecheck-scan-cases.sh` plants to be rejected through the ppx (its `#project` legs,
  CI's main shard 1), which `affected --harnesses` names for a change to any `tensor/ppx_*.ml`.
- Primitive-name handling in `%op` uses `Ppx_shared.is_op_primitive`, the subset of the shared
  primitive tables that `Make_DSL.O` binds (gh-ocannl-2057); `%cd` retains the full tables.
  Other alphabetic names keep their OCaml calls, without tensor labels or tuple-call sugar.
  A regression probe must put its call in a translated position: `let%op chosen = max x y`
  reaches the translator, but the body of `[%op let max = Int.max in ...]` stays ordinary OCaml.
  `test/operations/op_binary_names.ml` executes curried, tuple and piped local calls.
  Driver-only expansion fixtures such as `test/ppx/test_param_errors_expected.ml` are outside
  `ppx-output-diff.sh`'s registered preprocessing corpus; rerun their `runtest-*-ppx` aliases too.

## Evaluation order, application sites and constraints

- Evaluation order (gh-ocannl-1869): where `%op` gives a literal a meaning of its own -- a block
  tensor's components, a concat's operand tuple or array, an einsum's capture list -- the expansion runs
  the members in source order (`Ppx_shared.in_source_order` let-binds each one that is not a
  variable or a constant, but the last; `collect_capture_labels` keeps the written order), so
  ids and capture uids ascend left to right (`test/ppx/test_eval_order.ml`, both compiled and
  run). A `%oc` escape around a variable is unwrapped before this decision. A field read needs the
  binding because a later component can mutate that field before the array or tuple reads it.
  `test_eval_order` checks the earlier read is still part of the resulting graph. Where the ppx
  keeps OCaml's meaning, evaluation runs right to left: the operands of an
  operator or function application (`f x + g y` creates `g y` first, as `TDSL.O.(f x + g y)`
  does outside the ppx) and an argument tuple `f (a, b)`. That is the maintainer's decision
  (gh-ocannl-1986), not a gap to close: no value depends on it, and wrapping the operator and
  einsum arms in `in_source_order` would shift ids across most goldens. The uncurried primitive
  forms `op (a, b)` / `op (a, b, c)` expand to the curried call with the operator alone as head
  (gh-ocannl-1986; they used the whole application as the head and never type-checked), so their
  operands are created right to left too (`test/ppx/test_ppx_op.ml`, `_uncurried_*`). Inline
  declarations are not affected by either: they are lifted and bound in source order ahead of the
  expression. A new builder that splices several effectful expressions into one literal or
  argument list owes `in_source_order`.
- Application sites (gh-ocannl-2007): the generic application arm of `translate` (and the `|>`
  arm) wraps every application but a DSL operator's (`is_primitive_op`/`is_operator` heads, and
  the named einsum forms of `Einsum_parser.named_spec_functions`, which spell them) as
  `Tensor.Scheme.For_ppx.at_site Stdlib.__POS__ (fun () -> app)`, which a scheme check inside it
  reads to name `<file>:<line>`. `__POS__` is filled in by the compiler at the application's
  location, so the `test/ppx/*_expected.ml` goldens spell no line. A contradiction while
  tracing a closure at its `()` application takes the same site from `Tensor.Scheme.trace_slot`
  through `trace_core` to `Shape.Scheme.trace` (gh-ocannl-2164); `check_definition` preserves it
  under its own context. A failed trace rewind also names the active application through
  `rewind_or_reraise`; ordinary fallback warnings stay site-independent so their per-function and
  reason deduplication holds across application sites. The `scheme_application_site` test pins
  the contradiction and rewind refusal against the application's line. Ordinary partial
  pipelines deliberately have two wrappers: in `x |> f y`, the inner one records `f y` while
  constructing the partial application; after it returns, `at_site` restores the outer pipeline's
  site for the final call on `x`. Multiline pipelines distinguish these locations. A deferred
  binary function such as `_direct_add` traces only at the final call, so its error names the
  outer site, just as the single wrapper in `f y x` names that full application. This deliberately
  treats a pipeline as one application starting at `x`: placing a single wrapper at `f y` around
  the whole call would instead conflate the final call with partial-application construction.
  A closure trace raised by `f y` instead names the inner site. Removing either wrapper loses one of these sites;
  the same executed test pins both stages. Keep the pipeline's argument binding and separate
  applications: they preserve evaluation order and optional-argument inference. An arm that reads the
  applied function of a translated expression syntactically must undo the wrapper with `Ppx_op_scheme.strip_at_site`:
  the inline-declaration initializer does (`add_module_qualifier_to_applied_function` qualifies
  its head with `NTDSL`; wrapped, `{ w = uniform () }` resolved `TDSL.O.uniform` and failed to
  type-check). Otherwise the thunk only types the application without its position's expected
  type and takes it out of tail position; no other `%op` code in the repository noticed.
- Type constraints in `%op` (gh-ocannl-2175) preserve translation of their expression, including
  result labels, application sites, inline declarations, scheme opt-outs and block-element context.
  Numeric-literal and tensor-container annotations keep their axis-basis meaning; `[%oc ...]`
  still opts out explicitly.
- Classification through expression constraints (gh-ocannl-2200): `Ppx_op_scheme.mark_tail` reaches a
  constrained returned function, DSL-head classification reaches constrained heads (including
  partial pipelines), and tuple grouping reaches constrained tuples. Uncurried binary/ternary
  calls recognize constrained identifier heads too (gh-ocannl-2237; `test_initializer_heads`),
  preserving the head annotations, and keep the tuple's type check by destructuring the translated
  constrained tuple once before the curried call. The head and tuple are bound together so the
  generated component binders cannot capture a renamed result-label parameter. Constraint-level
  `[@ocannl.no_scheme]` stops tail marking before translation propagates the opt-out. Only tuple
  classification looks through constraints in grouping; numeric and array/list axis annotations
  retain their existing precedence. `test/ppx/test_classification_constraints` pins the expansions
  and `test/operations/op_classification_constraints` executes cc value parity and scheme
  trace/check events. The negative control restored `3ac86187`'s `ppx_op.ml` (the original control
  revision, before later rebases) and made the new expansion golden fail in all three regions:
  missing scheme, extra site wrappers, untranslated tuple elements and uncurried calls.

## Assignment composition and operand wrappers

- `%cd` composition seams verified by ppx expansion (gh-465, `Train.sgd_one`/`grad_update`): an
  OCaml variable of `Asgns.comp` type in statement position splices verbatim (so a
  programmatically built fragment can sit inside a `%cd` body); an inline declaration `{ x }`
  hoists its let-binding to the top of the quotation, so declaring inside ONE `match` arm and
  referencing plain `x` from the other arms typechecks — but declaring the same name in two arms
  is a ppx-level "name clash" error. Gradients (`p.grad`) are readable only as DIRECT operands of
  an assignment: nested `(p.grad * s) + t` expands to `Option.map p.diff ... * s`, which does not
  typecheck — give the scaled read its own statement into an intermediate. A hand-written step
  meant to last wraps its `%cd` comp in `Asgns.persisting [ p.value ]` (gh-ocannl-2027; no syntax
  of its own); `Context.compile` refuses a routine re-establishing a node it marks
  (`Asgns.persists_undone`).
- `%cd` operand wrappers and non-capturing temporaries (gh-ocannl-2918): `if`, `match`, `let open`
  and `let module` around `.value`, `.grad`, `.merge` or `.grad.merge` operands (as well as direct
  non-identifier forms like `(if c then a else b).value`) rebuild the underlying tensor expression
  as `Expr` in `tensor_ref` and bind it once in `setup_array`. Only `.value` emits
  `fwd_code_or_noop` (embedding forward code for the selected branch only); `.grad`, `.merge` and
  `.grad.merge` emit no forward code, matching their bare forms. `.value` and `.grad` work on both
  `~projections` and `Tensor.raw_accum` paths on RHS and LHS; `.merge` and `.grad.merge` remain
  RHS-only. Branches of `if`/`match` whose tags disagree (e.g. `.value` vs `.grad`, tensor vs array)
  are refused at the wrapper with a located error naming the form; `Code`/`Function`/`Tensor` still
  combine with `Unknown` (needed for `Asgns.empty_comp`, `[%oc ...]` escapes and plain tensor
  identifiers). Under implicit projections, `project_p_slot`/`project_p_dims` refuse
  `Conflicting_slots` (gh-ocannl-3131). Alternatives in `if`/`match` and applied `function`
  cases must agree, even on unknown slots. For calls, `application_slot`
  ignores an unknown head. An unknown argument beats a scalar, but a named part vouches for
  the result's slot (the power gradient's constant `p_t` beside `t1`, gh-ocannl-3142).
  Filter before flattening so an inner branch conflict survives. `as_written_slot` looks
  through constraints and arbitrary calls without translating OCaml data such as label lists
  or registering bindings. Keep `own` separate from `bound` there (gh-ocannl-3266). A parameter
  `t1` still names a slot, while an inner pattern's `t1` hides it. Either binder's operator is an
  ordinary call, including `|>` and `@@` in `call_slot`. Only the built-in application operators
  can complete a partial einsum. Escapes stay opaque. Both einsum operators and direct named
  einsums need matching parsed axes for each named operand. Qualified calls use the same
  slot check, even though only unqualified names trigger spec substitution. Applying
  metadata first, as in `(NTDSL.einsum1 ~label) spec t1 ()`, preserves the name and
  the earlier arguments' slots. For a partial
  positional call, keep the spec and supplied slots until the remaining operands arrive
  (also via `@@` and `|>`). The final
  `()` outside `O` supplies no operand. A `~spec` or `?spec` label on any function instead
  stays unknown through partial application until a named operand makes it `Reindexed`,
  even for an identity spec. Only a spec written in the call is checked. Propagate `Reindexed` through
  enclosing calls and branches. Defer refusal until projection selection so
  explicit `~projections` and `raw_accum` still work. Generated per-slot
  temporaries (`__cd_lhs`/`__cd_rhs1..3`/`__cd_tensor`) use `make_fresh_ident` (collecting AST
  identifiers via `collect_idents_visitor` plus identifier-shaped tokens in string literals so
  einsum spec coefficients cannot collide), and `process_assign`'s `Option.map` callback binders
  (`lhs`/`rhs`/`rhs1..3`) are chosen via `fresh_in_set` directly against their translated scope
  sets (including string-literal tokens inside unexpanded nested quotations), so neither user
  bindings nor einsum coefficients are captured. Pinned by
  `test/ppx/test_cd_wrapped_operand.ml` (expansion and cc execution) and
  `test/ppx/test_cd_wrapped_operand_err.ml` (refusal expansions). Non-identifier explicit
  `~projections` expressions in `process_assign` bind once to a fresh `__cd_projections` temporary
  inside the assignment callback (identifiers stay unwrapped), and the remaining capturing fixed
  binders across `%cd` and `%op` —
  `~~(e1 e2; block)`'s `__comment_block`, `%op` `|>`'s `__x`, and `Ppx_op_scheme.wrap_schemed`'s
  `__ocannl_body`/`__ocannl_scheme` — share `Ppx_shared.make_fresh_ident` and `fresh_in_set`, and
  `Ppx_shared.in_source_order` avoids identifiers and string tokens in both `exprs` and `f exprs`
  so component temporaries do not capture result-label parameters (gh-ocannl-2956; pinned by
  `test/ppx/test_ppx_hygiene.ml`).

## Automatic shape schemes

- Automatic shape schemes (gh-ocannl-1751, `Tensor.Scheme.For_ppx`): `Ppx_op_scheme` marks the function a
  `()` stage returns (or a unit body's tail `fun`) with an internal `ocannl.scheme` attribute
  before translating, and the non-toplevel function arm wraps it; the no-unit toplevel arm wraps
  with `deferred`. Parameter classification is syntactic (`Ppx_op_scheme.tensor_params`): unlabelled variables
  by convention, labelled ones only with direct-operand evidence. The trace adapter ignores the
  result, so results are never classified. Two traps: a body that builds a closure whose `{ w }`
  takes the default random initialization makes the enclosing trace refused (an RNG lazy in the
  window), so the enclosing function degrades to unschemed (with a stderr warning, once per
  function and reason, gh-ocannl-1791 -- an inline `%expect` block captures fd 2, so the warning
  lands in its expectation); and a body's OCaml side effects run once more per
  closure, so a test counting body runs opts out with `[@@ocannl.no_scheme]`.
- Option-valued tensors in schemes (gh-ocannl-1792): only an annotation classifies them
  (`~(p : Tensor.t option)`, `?(p : Tensor.t option)`; `?(p : Tensor.t)` is an OCaml type error), and
  `(x : Tensor.t)` is evidence for a forwarded labelled tensor. The handle keeps one slot per
  presence pattern, `[_variants]` entry points, all-required expansions byte-identical. The stacks
  scheme like the blocks: a checked application's body skips its nested applications, so a stack is
  one check (gh-ocannl-1814, shape-inference.md).
  A caller's `Some !@step_n` that nothing reads (dropout rate 0, batch norm) is an unconsumed forward
  root and shifts later printed ids by one.

## Literal specs and captures

- A dimension capture needs a literal spec containing `=>`; this example captures the reduced axis.
  Doc-check `note_dimension_capture`: `let sum_last x = let open Ocannl.Nn_blocks.DSL_modules in [%op x ++ "ab => a" ["b"]]`.

- Literal einsum operator captures are checked before substitution (gh-ocannl-2163, gh-ocannl-2714):
  `collect_capture_labels` shares the check between `%op` and `%cd`, refuses `"_"` and any label
  that is not a valid OCaml value identifier before building a binder or reference (using
  `Ppxlib.Keyword.is_keyword` plus `"effect"` for OCaml >= 5.3), names the user's spec at the
  capture literal, and offers multichar mode in a single-char spec when the label has more than
  one character and the lexer can read it as a multichar identifier (gh-ocannl-2756).
  Rows, affine over/kernel labels, concat components and result-only labels are capturable;
  coefficient identifiers and fixed indices are not. `test/ppx/test_capture_errors.ml` pins the
  errors and accepted expansions; direct operation calls retain Shape's runtime fallback.

- A spec reading no runtime value reaches Shape as the literal the user wrote, so Shape parses
  exactly what a direct call would and its refusals quote the source (gh-ocannl-2163). Only a spec
  with a stride/dilation identifier or a padding-less `+` window is rebuilt at run time (as a
  comma-separated multichar string; dynamic substitutions retain an affine marker, so its mode
  survives); `Ppx_shared.with_spec_source` then adds `~spec_source:"<literal>"`, which rides in
  `Shape.einsum_spec`'s `source` (messages read `Shape.spec_text`; parsing, captures and the
  runtime capture hint read `exec` only). Under `%cd` a local wrapper shadowing a named form must accept
  `?spec_source`, or a runtime spec fails to typecheck ("applied to too many arguments"); `%op` calls
  one that the definition binds as written, its string unread (gh-ocannl-3218).
  `test/operations/spec_source_refusals` executes each route; `capture_multichar_hint` pins the
  `"ab, => ab,"` repair's captured dimension and rank.
  Before rebuilding, the PPX checks that a parsed stride or dilation name is an OCaml value
  identifier (gh-ocannl-2756). The operator and named forms report invalid names at the spec
  literal. `test/ppx/test_capture_errors.ml` pins these errors and the lexer-gated hint.
- Runtime einsum reconstruction names library functions by full path (`Stdlib.String.concat`,
  `Stdlib.Int.to_string`) so expansions do not depend on `open Base` or user bindings in scope
  (gh-ocannl-3028); generated code should follow the same rule.
