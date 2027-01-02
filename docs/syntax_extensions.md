# Syntax extensions %cd and %op

- Table of contents
  - [Preliminaries](#preliminaries)
  - [Primitive operations](#primitive-operations)
  - [The syntax for %op](#the-syntax-for-op)
  - [The syntax for %cd](#the-syntax-for-cd)
    - [Projection slot detection by naming convention](#projection-slot-detection-by-naming-convention)
  - [Numeric and N-dimensional array literals](#numeric-and-n-dimensional-array-literals)
  - [Wildcard bindings](#wildcard-bindings)
  - [Inline declarations](#inline-declarations)
  - [Using OCANNL's generalized einsum notation](#using-ocannls-generalized-einsum-notation)
    - [Syntax of the generalized einsum notation](#syntax-of-the-generalized-einsum-notation)
    - [Axis concatenation with the ^ operator](#axis-concatenation-with-the--operator)
    - [Block tensor syntax](#block-tensor-syntax)
  - [Further features of the syntax extension %cd](#further-features-of-the-syntax-extension-cd)
    - [Referencing arrays: tensor value, tensor gradient, merge buffer of a tensor node](#referencing-arrays-tensor-value-tensor-gradient-merge-buffer-of-a-tensor-node)
    - [Block comments](#block-comments)
  - [Further features of the syntax extension %op](#further-features-of-the-syntax-extension-op)
    - [Name from binding](#name-from-binding)
    - [Label from function argument](#label-from-function-argument)
    - [The `label` parameter](#the-label-parameter)
    - [The `binding_label` parameter: a core shared by several functions](#the-binding_label-parameter-a-core-shared-by-several-functions)
    - [Parameters that need a unit parameter, or a label](#parameters-that-need-a-unit-parameter-or-a-label)
    - [Configuring inline declarations: inline output dimensions, initial values](#configuring-inline-declarations-inline-output-dimensions-initial-values)
    - [Need to lift the applications of configuration arguments (up to the unit parameter)](#need-to-lift-the-applications-of-configuration-arguments-up-to-the-unit-parameter)
  - [The syntax extension %%extend_dsls](#the-syntax-extension-extend_dsls)
  - [Implementation details](#implementation-details)
    - [The hard-coded to-the-power-of operator](#the-hard-coded-to-the-power-of-operator)
    - [Intricacies of the syntax extension %cd](#intricacies-of-the-syntax-extension-cd)
- In a nutshell
  - Syntax extension `%cd` stands for "code", to express assignments and computations: `Assignments.comp`.
  - Syntax extension `%op` stands for "operation", to express tensors: `Tensor.t`.
  - Both extensions use record syntax `{ tensor_name }` or `{ tensor_name = init_expr }` for inline tensor declarations.
  - Anti-quotation `%oc` escapes expressions to preserve them as pure OCaml without transformation.

## Preliminaries

A self-contained dimension-capture example (compiled by the documentation check):

```ocaml doc-check=dimension_capture
open Ocannl.Nn_blocks.DSL_modules

let%op sum_last x = x ++ "ab => a" ["b"]
```


OCANNL, and arrayjit specifically, is built around a fixed number of numeric operations, declared in `arrayjit/ops.ml`. We assign lexical operators to the binary operations, inventing novel operators if needed. For example, Rectified Linear Unit `Relu` operation, which computes `f(x) = max(0,x)`, is called `relu`, while the ReLU-Gate `Relu_gate` operation, which computes `f(x,y) = if x > 0.0 then y else 0.0`, gets the operator `-?/` in addition to name `relu_gate`. These built-in numeric operations are used to construct assignments (`Assignments.t` packaged as `Assignments.comp`). The syntax `%cd` is needed to build assignments concisely, and the assignment operators always start with `=` (unlike in C where they end with `=`). On the other hand, while the syntax `%op` helps build tensors (`Tensor.t`), they can be expressed concisely in pure OCaml. Unlike for assignments, the building blocks for tensor expressions are easy to extend. The meaningful basic ones are provided in `tensor/operation.ml`.

In OCANNL, we call a tensor that is prohibited from propagating gradients, does not have a gradient node nor backprop code, a _non-differentiable tensor_. Accordingly we can call the "plain" tensors with a gradient node _differentiable tensors_. Expressions in the `%cd` syntax will sometimes build new non-differentiable tensors as components of assignments (they will never build new differentiable tensors). The syntax extensions make the following assumption:

- `%cd` assumes that any extension point will be in the scope of a module `NTDSL` that provides at least the functionality of `Operation.NTDSL`.
- `%op` assumes that any extension point will be in the scope of a module `TDSL` that provides at least the functionality of `Operation.TDSL`.
- Both extensions assume `Tensor` and `Shape` (from the `Ocannl` wrapper) are in scope.
- `%cd` also assumes the `Ir` that the `DSL_modules` export, which adds `Assignments` to arrayjit's `Ir`. Opening either `DSL_modules` provides all of these names; code that binds them one by one, without an open, needs:

  ```ocaml doc-check=cd_minimal_scope
  module Tensor = Ocannl.Tensor
  module Shape = Ocannl.Shape
  module NTDSL = Ocannl.Operation.DSL_modules.NTDSL
  module Ir = Ocannl.Operation.DSL_modules.Ir

  let%cd accumulate a b = a =+ b
  ```

Functions inside `Operation.NTDSL` use `~grad_spec:Prohibit_grad` when calling into `Tensor`, making the resulting tensors non-differentiable. Functions inside `Operation.TDSL` use `~grad_spec:If_needed`, which will make the tensors non-differentiable when the gradient is not needed -- except for `TDSL.param`, which makes the final parameter tensor differentiable after evaluating its initializer as forward-only code. A `Prohibit_grad` operation cuts the gradient at that operation whatever its operands are: `Tensor.op` builds no gradient node and composes no backpropagation code for it, so applying an `NTDSL` operation to a differentiable operand -- `NTDSL.O.(x @^^ spec)` inside a `%op` body, as `Nn_blocks.softmax` does for its row max -- detaches the result without a copy. `Operation.stop_gradient` is the identity instance of the same mechanism.

The extension points open `NTDSL.O`, resp. `TDSL.O`, for the scope of the extension point, to expose the corresponding operators.

### The %oc anti-quotation and the unit-parameter heuristic

Within `%op` and `%cd` contexts, expressions typically undergo transformation to build tensors or assignments. However, OCANNL uses two mechanisms to preserve pure OCaml expressions:

#### Unit-parameter heuristic (automatic in %op)

In the `%op` syntax, when a function application contains a unit `()` argument, all arguments appearing **before** the unit are automatically preserved as pure OCaml expressions. This aligns with OCANNL's design pattern where configuration happens before the unit parameter:

```ocaml
(* Arguments before () are automatically preserved as OCaml *)
let%op my_fn ~label x = 
  other_fn ~label:(("prefix_" ^ name) :: label) ~config:value () x
  (* label and config are preserved; x after () is transformed *)
```

An `[%oc ...]` in such an argument is redundant, and allowed.

#### Explicit %oc anti-quotation

For cases where you need explicit control or the heuristic doesn't apply, the `%oc` (mnemonic: "OCaml") anti-quotation escapes from the transformation context:

```ocaml
(* Force preservation even after () or in edge cases *)
let%op special = process_data data [%oc complex_ocaml_expr]
```

The `%oc` extension expects a single expression and returns it unchanged. Use cases:
- Overriding the unit-parameter heuristic when needed
- Preserving expressions in contexts without a unit parameter
- Escaping from the DSL in `%cd` contexts (which don't use the unit heuristic)

## Primitive operations

To accommodate stylistic preferences, OCANNL supports both curried and uncurried syntaxes for primitive operation application. Binary operators have infix and alphabetic identifiers. The infix forms stem from the following restriction: in the `%cd` syntax, the assignment is always an infix operator, and it needs to pick the accumulation operation. In `%op`, alphabetic names are available for the binary operations its `O` module provides: `add`, `sub`, `mul`, `div`, `lt`, `le`, `eq`, and `ne` (`mul` and `div` are pointwise). The remaining binary primitive names in the table below are `%cd`-only; in `%op`, those identifiers retain their ordinary OCaml meaning.

In `%op`, the uncurried form `op (a, b)` or `op (a, b, c)` of a binary or ternary primitive operation is the curried call `op a b` or `op a b c`: `where (c, x, y)` is `where c x y`, and `( + ) (x, y)` is `x + y`. The operands are `%op` expressions, so they can hold inline declarations. The identifier must be one the DSL's `O` module binds, as for the curried form.

The unary primitive operations:

| Identifier | Default projection | Constructor in `Ir.Ops` |
|------------|--------------------|-------------|
| `id` | pointwise | `Identity` |
| `relu` | pointwise | `Relu` |
| `sat01` | pointwise | `Satur01` |
| `exp` | pointwise | `Exp` |
| `log` | pointwise | `Log` |
| `exp2` | pointwise | `Exp2` |
| `log2` | pointwise | `Log2` |
| `sin` | pointwise | `Sin` |
| `cos` | pointwise | `Cos` |
| `sqrt` | pointwise | `Sqrt` |
| `recip` | pointwise | `Recip` |
| `recip_sqrt` | pointwise | `Recip_sqrt` |
| `neg` | pointwise | `Neg` |
| `tanh` | pointwise | `Tanh_approx` |
| `not` | pointwise | `Not` |
| `uint4x32_to_prec_uniform` | dedicated | `Uint4x32_to_prec_uniform` |

The binary primitive operations:

| Identifier | Infix operator | Default projection | Constructor in `Ir.Ops` | Assignments |
|------------|----------------|--------------------|-------------|-------------|
| `fst` | `-@>` | pointwise | `Arg1` | none |
| `snd` | `-/>` | pointwise | `Arg2` | `=:` |
| `add` | `+` | pointwise | `Add` | `=+`, `=:+` |
| `sub` | `-` | pointwise | `Sub` | `=-`, `=:-` |
| `mul` | `*` | none | `Mul` | `=*`, `=:*` |
| `div` | `/` | none | `Div` | `=/`, `=:/` |
| `pow` | `**` | pointwise | `ToPowOf` | `=**`, `=:**` |
| `relu_gate` | `-?/` | pointwise | `Relu_gate` | `=?/`, `=:?/` |
| `sat01_gate` | `-?^` | pointwise | `Satur01_gate` | `=?^`, `=:?^` |
| `lt` | `<` | pointwise | `Cmplt` | none |
| `le` | `<=` | pointwise | `Cmple` | none |
| `eq` | `=` | pointwise | `Cmpeq` | none |
| `ne` | `<>` | pointwise | `Cmpne` | none |
| `or_` | `\|\|` | pointwise | `Or` | `=\|\|`, `=:\|\|` |
| `and_` | `&&` | pointwise | `And` | `=&&`, `=:&&` |
| `mod_` | `%` | pointwise | `Mod` | none |
| `max` | `@^` | pointwise | `Max` | `=@^`, `=:@^` |
| `min` | `@-` | pointwise | `Min` | `=@-`, `=:@-` |
| `threefry4x32_crypto` | `^^^^` | pointwise | `Threefry4x32_crypto` | none |
| `threefry4x32_light` | `^^` | pointwise | `Threefry4x32_light` | none |

The ternary primitive operations:

| Identifier | Default projection | Constructor in `Ir.Ops` |
|------------|--------------------|-------------|
| `where` | pointwise | `Where` |
| `fma` | compose-accumulate | `FMA` |

The interpretation functions also state the semantics:

```ocaml
let interpret_unop op v =
  let open Float in
  match op with
  | Identity -> v
  | Relu when v >= 0. -> v
  | Relu -> 0.
  | Satur01 when v <= 0. -> 0.
  | Satur01 when v >= 1. -> 1.
  | Satur01 -> v
  | Exp -> exp v
  | Log -> log v
  | Exp2 -> 2. ** v
  | Log2 -> log v / log 2.
  | Sin -> sin v
  | Cos -> cos v
  | Sqrt -> sqrt v
  | Recip -> 1. / v
  | Recip_sqrt -> 1. / sqrt v
  | Neg -> ~-.v
  | Tanh_approx -> tanh v
  | Not -> if v = 0. then 1. else 0.
  | Uint4x32_to_prec_uniform -> failwith "NOT IMPLEMENTED"

let interpret_binop op v1 v2 =
  let integer_power base exponent =
    let open Float in
    let rec loop base magnitude result =
      if magnitude = 0. then result
      else
        let result = if Stdlib.Float.rem magnitude 2. = 1. then result * base else result in
        let magnitude = Stdlib.Float.floor (magnitude / 2.) in
        if magnitude = 0. then result else loop (base * base) magnitude result
    in
    let result = loop base (Float.abs exponent) 1. in
    if exponent < 0. then 1. / result else result
  in
  let open Float in
  match op with
  | Arg1 -> v1
  | Arg2 -> v2
  | Add -> v1 + v2
  | Sub -> v1 - v2
  | Mul -> v1 * v2
  | Div -> v1 / v2
  | ToPowOf when is_finite v2 && is_integer v2 -> integer_power v1 v2
  | ToPowOf -> v1 ** v2
  | Relu_gate -> if v1 > 0.0 then v2 else 0.0
  | Satur01_gate -> if v1 > 0.0 && v1 < 1.0 then v2 else 0.0
  | Max -> max v1 v2
  | Min -> min v1 v2
  | Mod -> v1 % v2
  | Cmplt -> if v1 < v2 then 1. else 0.
  | Cmple -> if v1 <= v2 then 1. else 0.
  | Cmpeq -> if v1 = v2 then 1. else 0.
  | Cmpne -> if v1 <> v2 then 1. else 0.
  | Or -> if v1 <> 0. || v2 <> 0. then 1. else 0.
  | And -> if v1 <> 0. && v2 <> 0. then 1. else 0.
  | Threefry4x32 -> ...

let interpret_ternop op v1 v2 v3 =
  let open Float in
  match op with Where -> if v1 <> 0. then v2 else v3 | FMA -> (v1 * v2) + v3
```

Known finite integral powers use multiplication and squaring, followed by a reciprocal for negative
exponents. The exponent retains its host-float value without conversion to a machine `int`.
Exponent zero returns 1 even for zero or NaN bases; nonzero NaN powers propagate NaN, and odd zero
and infinity powers preserve their sign. Generated arithmetic rounds at f32 for single and narrow
storage, and at f64 for double storage; this multiplication policy includes its overflow and
underflow behavior. Host interpretation uses f64, so constant integer powers remain in the IR for
target-precision code generation, including bases that simplify to constants. Fractional and dynamic
exponents use the backend's floating-power operation. Optional unrolling applies only to small
nonnegative exponents and does not duplicate scoped computations.

## The syntax for %op

 The `%op` syntax is simpler than the `%cd` syntax since it relies more on regular OCaml expressions. For example, we can write without syntax extensions:

```ocaml
  let hid_dim = 8 in
  let w = TDSL.param "w" in
  let b = TDSL.param ~output_dims:[ hid_dim ] "b" in
  let layer x = TDSL.O.( relu(w * x + b) ) in
  ...
```

Since `TDSL.O` is opened for the scope of an extension point `%op`:

```ocaml
  let hid_dim = 8 in
  let w = TDSL.param "w" in
  let b = TDSL.param ~output_dims:[ hid_dim ] "b" in
  let%op layer x = relu(w * x + b) in
  ...
```

Using [inline declarations](#inline-declarations), this becomes more concise:

```ocaml
  let hid_dim = 8 in
  let%op mlp_layer x = relu({ w } * x + { b; o = [ hid_dim ] }) in
  ...
```

When there is a function directly under the `%op` extension point, like in the example above, or directly under a function taking a unit parameter `()`, the function parameter (to the right of `()`) should be a tensor. That's because automatic shape schemes take such an unlabelled parameter to be a tensor (see [Automatic shape schemes](#automatic-shape-schemes)), and because, in a function without `()`, `%op` uses this tensor's (value's) label to enrich the label of the resulting tensor (see [Label from function argument](#label-from-function-argument)). A labelled or optional parameter may be anything, with or without `()`: without `()`, a labelled one is read as a tensor only on evidence that it is one (see [Label from function argument](#label-from-function-argument)).

When the declaration is followed by a literal float, the float provides the initial value to initialize the tensor. Otherwise, the tensor value cells are initialized with the default parameter initialization: a centered, scaled packed `uniform ()` over `[-0.25, 0.25)` (`Operation.centered_uniform_param_init` with `scale = 0.5`), configurable by setting the reference `TDSL.default_param_init`.

### Operators that the definition binds itself

Where a definition binds an operator or a function under a name that the DSL has, its calls below that binding are the definition's own, in the result and in operands. This holds for `%op` and for `%%extend_dsls`.

- `**.`, `!.`, `!..`, `|>`, and the einsum operators (`++`, `@^^`, `+*`, `@^+`, `+++`, `++^`) where their right operand reads as a spec: such a call is made as written, like a call of a function with any other name (gh-ocannl-3223). In `let ( **. ) b _ = relu b in neg (a **. 2.0)` the operand is `relu a`. So is your `!.` or `!..` at the end of a pipeline, `x |> ( !. )` (gh-ocannl-3197). A literal argument is therefore a tensor, as everywhere in `%op`: if your `**.` takes an OCaml float, write `a **. [%oc 2.0]`.
- Any other operator, and any function named like a primitive operation (`+`, `!%`, `add`, `relu`): the call goes to your function too, but outside a result that would be prefixed (see [initializers](#implementation-strategy-for-the-initialization-syntax) and [`%%extend_dsls`](#the-syntax-extension-extend_dsls)) an operand passes `?label`, so the function must accept `?label`, or the program does not compile. (The result of a function without `()` passes `?node_label` instead, see [Label from function argument](#label-from-function-argument).) It also must take its operands curried: `add (a, b)` is read as `add a b`.

- A function named like an einsum form (`einsum1`, `einsum`, `concat`, ...): the call is made as written, so its string is not read as a spec (gh-ocannl-3218). In `let einsum1 s x = neg x in einsum1 "stride*i => i" a` nothing named `stride` is looked up.

The binders are `let`, `let rec`, binding operators such as `let*`, function parameters, and `match`, `function` and `try` patterns, each in its usual OCaml scope. An `open` is not among them: `%op` cannot see which names it brings in, so in `let open M in neg (a **. 2.0)` the power is the DSL's, whatever `M` binds. Write `M.( **. ) a 2.0`. The exception is the `O` module of a `TDSL` or `NTDSL`, spelled so: in `NTDSL.O.(x **. 2.0)` the power is the DSL's also where the definition binds `**.` outside. If the definition also binds `**.` outside the `open`, the call is left as written and OCaml resolves it. A name bound outside the definition is hidden, because the DSL's operators are opened around the definition.

The names that an expansion only stands for are the DSL's, whatever is bound under them (gh-ocannl-3226): `++` applies the DSL's `einsum1`, not a local function `einsum1`, and so do the other einsum operators with their functions, and block tensors such as `[a; b]` with `stack`, in `%op`, `%cd` and `%%extend_dsls`. An `open` of the `O` module of a `TDSL` or `NTDSL` is the one that chooses: `NTDSL.O.(x ++ "i => ")` inside `%op` is the operation without a gradient. Pointwise power follows the same rule: `x *. NTDSL.O.(x **. 2.0)` inside `%op` takes no gradient through the power. The PPX recognizes such an `open` by its spelling only. Under an alias (`module Frozen = NTDSL.O`, then `let open! Frozen in x ++ "i => "`) the operator is that of the enclosing DSL, so inside `%op` it has a gradient: write `NTDSL.O` in the `open`.

To pass an option that an operator has no syntax for, call the function by its name instead of the operator. This pool passes `~nonoverlapping`, which is right only where the windows do not overlap:

```ocaml
let%op pool ~stride ~window_size () x =
  let w = Shape.get_variable_ref "w" in
  Shape.set_dim w window_size;
  tropical ~nonoverlapping:(Int.( >= ) stride window_size) ~capture_dims:[ w ]
    "stride*o<+w; w => o" x (stretch 0.0)
```

Such a call passes no result label by itself: give it a `~label` where the name matters.

An inline declaration is created outside the body of the definition, so its initializer cannot call an operator that the body binds: `%op` refuses it with an error that names the operator. A parameter before the `()` is in scope there, and `{ w = a **. 2.0 }` calls it. An `open` around the declaration is not in effect there either. Under `let open NTDSL.O in`, a declaration that uses a name of `O` which is also a parameter before the `()` is refused (gh-ocannl-3218), unless it is a function of the initializer's result, which is prefixed. Open the module inside the declaration: `{ w = NTDSL.neg NTDSL.O.(stretch a) }`.

## The syntax for %cd

The basic building blocks of the `%cd` syntax are individual assignments, separated by semicolons. The assignments, represented via `Assignments.Accum_binop` and `Assignments.Accum_unop`, are in full generality accumulating:

```ocaml
type Assignments.t =
   ...
  | Accum_binop of {
      initialize_neutral : bool;
      accum : Ops.binop;
      op : Ops.binop;
      lhs : Tnode.t;
      rhs1 : buffer;
      rhs2 : buffer;
      projections : Indexing.projections Lazy.t;
    }
  | Accum_unop of {
      initialize_neutral : bool;
      accum : Ops.binop;
      op : Ops.unop;
      lhs : Tnode.t;
      rhs : buffer;
      projections : Indexing.projections Lazy.t;
    }
```

For example the binary case in pseudocode: `if initialize_neutral then lhs = 0; lhs = lhs accum (rhs1 op rhs2)` (assuming the neutral element of `accum` is 0). The value does not depend on how often a cell is written: `x =:- w` is `0 - w` also where nothing is reduced, `x =:/ w` is `1 / w`, and `x =:|| w` is a truth value (0 or 1) whatever `w` holds. The representation also has a field `projections` which determines which loops should be run and how the tensor nodes should be indexed to perform the computation.

The basic `%cd` syntax for assignments has the form: `<lhs> <asgn-op> <primitive-op-application[rhs1, rhs2?, rhs3?]>`. See [Primitive operations](#primitive-operations) for the syntax of primitive operation application, where `<rhs1>`, `<rhs2>` (for binary and ternary ops), `<rhs3>` (for ternary ops) are subexpressions. `<asgn-op>` starts with `=`, followed by `:` only if `initialize_neutral` is true, then followed by the operator syntax variant of a binary primitive operation. The fields `<lhs>`, `<rhs1>`, `<rhs2>`, `<rhs3>` will often be either special-purpose identifiers (specifically `v`, `t`, `t1`, `t2`, `t3`, `g`, `g1`, `g2`, `g3`) or identifiers bound to tensors. `<rhs1>`, `<rsh2>`, `<rsh3>` will also often be (non-differentiable) tensor expressions. The notation `<tensor>.grad` stands for the gradient node of the given tensor. For more about "slot fillers", and to learn about the operators `+*` and `++`, see the section [further features of the syntax extension %cd](#further-features-of-the-syntax-extension-cd).

How is the `projections` field determined? `projections` can be given explicitly as a labeled argument `~projections`. If they aren't but `%cd` realizes there is a `~projections` parameter in scope, it uses it -- see `tensor/operation.ml` where this option is used to define tensor operations. If instead of `~projections` a `~logic` labeled argument is given, the string passed is used to determine projections. `~logic:"."` means a pointwise operation. `~logic:"@"` means an "output axes of rhs2 match input axes of rhs1" operation (matrix multiplication is a special case). `~logic:"T"` means transpose of input and output axes. The string passed to `~logic` can also use OCANNL's generalization of the einsum notation, allowing arbitrary permutations and reductions of axes. If no information is given, the default depends on the primitive operation, but it is almost always a pointwise operation.

**Restriction**: Using `~logic:"@"` with `/` (`div`) or `**` (`pow`) is a compile-time error: those combinations read like matrix inverse or matrix power but compute neither (e.g. `sum_k a[i,k] / b[k,j]`). Use `~logic:"."` for pointwise division/power, or an explicit einsum string for a custom contraction. Other binary ops with `~logic:"@"` (including `*`, `+`, `max`, etc.) remain accepted — semiring-style contraction over non-multiply ops is intentional (cf. the tropical `@^+` operator).

Here we see an example of tensor multiplication -- extending matrix multiplication to arbitrary number of axes -- multiplying `a` by `b` to get `c`. In `=:+`, `=` is required to separate the assigned-to part from the computation, `:` clears-out `c` before the computation, `+` selects addition to accumulate the results.

```ocaml
c =:+ a * b ~logic:"@"
```

Compare the following two ways of updating a parameter `p`:

```ocaml
p =+ learning_rate * p.grad ~logic:"."
```

and:

```ocaml
p =+ learning_rate *. p.grad
```

In the first case, we have a binary assignment calculated pointwise. The resulting representation is `Accum_binop` where `accum` is `Add` and `op` is `Mul` (multiplication). In the second case, `*.` is not recognized as one of the built-in operators. This leaves the expression `learning_rate *. p.grad` un-transformed. Since `(*.)` is bound in `NTDSL.O` to pointwise tensor multiplication, this creates an intermediate tensor, that is then added onto p. The resulting representation is `Accum_unop` where `accum` is `Add` and `op` is `Identity`. Both variants end up with the same result, and even with the same computation, because the second variant's computation will get optimized (unless configured not to).

**Reading the lhs, and state that persists across runs.** Only the `=:`-prefixed accumulating operators (`=:+`, `=:*`, `=:@^`, ...) clear the lhs first, once, before the reduction starts, also when an operand reads the lhs; plain `=:` is an assignment that does not, and `=+`, `=-`, `=*`, ... accumulate onto whatever the lhs holds. So an assignment whose right-hand side names its own lhs under `=:`, and every non-clearing accumulation, reads the lhs's previous value: what an earlier statement of the same routine wrote, or else what the previous run of the routine left. A node read that way is read-before-write, and the compiler keeps it in a device buffer that persists between runs — never virtual, never inlined. This is how optimizer state is declared, with no annotation marking it persistent: `Train.sgd_update ~momentum` writes `{ sgd_momentum; zero_valid = true } =: (!.momentum *. sgd_momentum) + sgd_delta` (the first step reads allocation's zero, which `zero_valid` declares correct; see *`%cd` state that starts from zero* below), and the buffer carries the velocity from one step to the next. Forcing such a node virtual with `~requests:[ (tn, Require_virtual) ]` is refused at compilation.

Plain `=:` permits pointwise updates such as `x =: x + x`. It takes no snapshot. The compiler refuses a direct operand that could read a cell another iteration of the assignment writes. For example, to transpose `m`, assign to another tensor with `dst =: id m ~logic:"ij => ji"`. Writing the transpose back into `m` in the same statement could overwrite an element before its old value is read. Matching indices alone do not suffice. In `x =: x + y ~logic:"i; ij => i"`, every iteration over `j` reads and writes the same `x[i]`. Use `x =+ id y ~logic:"ij => i"` to accumulate onto `x`.

This rule includes `@|` views that share storage. Two row indices may coincide at run time, so a pointwise copy between rows is fine, but a transpose between those views is refused even if you intend to bind them to distinct rows. Reads the compiler can prove disjoint from the writes are allowed. The compiler does not check non-clearing accumulations such as `=+` and `=-` for this overlap. If another iteration could overwrite an operand, use a separate tensor.

Under a clearing operator, an operand that is the lhs, or another `@|` view of the same row, therefore never sees the old contents: `x =:+ x * y ~logic:"."` gives zeros. Write `x =: x * y ~logic:"."` for a pointwise update. A position that the reduction has not assigned yet reads as the neutral element. The order in which a reduction reads and assigns positions is unspecified, so a read of a position that the same statement also assigns elsewhere, or more than once, may give the neutral element or what has been accumulated so far. An intermediate that an earlier statement computes from the lhs is a separate node, and is recomputed where it is read if it is inlined (see [Recompute-at-read](lowering_and_inlining.md#recompute-at-read-the-semantics-of-virtual-gh-617)).

Persistence between steps does not grant host access. To save a hand-written moment with `Checkpoint.save`, request `Observe` on its producing computation. The [optimizer examples](migration_guide.md#writing-your-own-training-functions) bind each moment outside `%cd` so its node is available for the request. Library SGD supplies this request for its momentum buffer.

Advanced note: when a `~projections` parameter is in scope but no assignment-specific `~projections` argument is given -- the typical case in `tensor/operation.ml` -- the actual projections field for an assignment is computed by transforming the projections parameter according to hints regarding how tensor nodes relate to the given projections. Specifically, the identifiers `rhs1`, `t1`, `v1`, `g1` are "slot RHS1" of the projections, `rhs2`, `t2`, `v2`, `g2` are "slot RHS2", `lhs`, `t`, `v`, `g` are "slot LHS". Scalar constants are provided the projection directly, to make the automated derivation more expressive; this is supported both for literals, and (heuristically) for `!.` and `!..` embedding operators.

### Operators that a `%cd` definition binds itself

`%cd` replaces the operators below by its own operations, whatever their names are bound to. If the definition binds such a name, `%cd` refuses the use with an error that names it (gh-ocannl-3227). In `let%cd f ~pow:( **. ) dst a = dst =: a **. 2.0`, the caller's operator would otherwise be ignored without a word.

- every assignment operator: `=:`, `=+`, `=:+`, and the others;
- the [primitive operation](#primitive-operations) that an assignment applies to its operands, in infix or alphabetic form: `+` in `v =: v1 + v2`, `relu` in `v =: relu v1`, and also `pow`, `max` or `id`;
- anywhere in the code that `%cd` translates, `**.`, `!.`, `!..` and the einsum operators (`++`, `@^^`, `+*`, `@^+`, `+++`) where their right operand reads as a spec;
- `~~` in front of a [block comment](#block-comments).

`%op` calls such an operator instead (see [above](#operators-that-the-definition-binds-itself)). In `%cd` most of these are not calls: they select the operation of an assignment, and their operands can be tensor nodes rather than tensors. To call your own, rename it: in `let%cd f ~power dst a = dst =: power a 2.0` the right-hand side is a tensor expression, whose result is assigned to `dst`. Its number is a tensor, so write `[%oc 2.0]` for a function that takes an OCaml float. Or escape the call: `dst =: [%oc a **. 2.0]`.

Any other use of the name is OCaml's to resolve, and goes to your own: in `dst =: relu (add a b)` the assignment applies `relu`, and `add` is the parameter.

Where the call is left as written, an operator the definition binds gets the same projection check as an ordinary function (gh-ocannl-3266). In `let%cd f ~pow:( **. ) ~t ~t1 ~t2 ~projections = v =: (t1 **. t2 : Tensor.t)`, the type constraint leaves the call intact. Both arguments count, so the slots conflict just as in `power t1 t2`. This also applies to a locally bound `|>` or `@@`, whose two arguments both count as operands.

The binders are function parameters and the patterns of `match` and `function` cases, as `%cd` has no local `let`. After an `open` of the `O` module of a `TDSL` or `NTDSL`, the names that `O` binds are the DSL's again: `NTDSL.O.(dst =: a **. 2.0)` is the DSL's power, whatever `**.` is outside. `%cd` cannot see which names any other `open` brings in: there it still refuses the names that the definition binds, and takes the others for its own operators. The special identifiers, such as `v` and `t1`, are not operators: their meaning in `%cd` holds also for parameters.

### Projection slot detection by naming convention

In addition to the special identifiers (`t`, `t1`, `t2`, `lhs`, `rhs1`, etc.), the `%cd` syntax can detect projection slots from identifier and inline tensor definition names using prefix/suffix patterns. This is essential when defining backpropagation code that needs intermediate tensors with specific projections and shapes.

The naming convention patterns:

| Prefix/Suffix | Detected Slot | Shape Source |
|--------------|---------------|--------------|
| `lhs_*` or `*_lhs` | LHS | output shape (from `t`) |
| `rhs_*` or `*_rhs` | RHS1 | first input shape (from `t1`) |
| `rhs1_*` or `*_rhs1` | RHS1 | first input shape (from `t1`) |
| `rhs2_*` or `*_rhs2` | RHS2 | second input shape (from `t2`) |
| `rhs3_*` or `*_rhs3` | RHS3 | third input shape (from `t3`) |
| `pspace_*` or `*_pspace` | product space | the operation's projections (see below) |

An inline declaration such as `{ part_rhs1 }` selects RHS1 and equates its shape with
`t1`'s. The corresponding shape for `*_pspace` is the operation's product-space proxy
described below. Leave explicit dimensions off that declaration. A name on a tensor
built elsewhere, such as `part_rhs1`, asserts its slot without adding a shape constraint.

**One projection per operand.** When an assignment uses the enclosing `projections`
implicitly, each operand needs a single slot. All named slots within an application
must agree. The check looks through type constraints and calls of any arity, including
labelled arguments. For example, `t1 *. (t2 : Tensor.t)` combines RHS1 and RHS2 and is
refused. Alternatives in `if`, `match` and `function` must agree even on unknown slots.

A helper's name and scalar factors supply no named slot. The check reads `f @@ x`
and `x |> f` like `f x`. Both `f (2 *. t1)` and
`p_t *. t1` use RHS1. **You assert that this projection fits the result**, even when
the role of another argument such as `p_t` is unknown. This works when `p_t` is a
constant. Without a named part, `2 *. x` is as unknown as `x` alone. For a scalar
float use `2 *. !.c`. Ordinary OCaml arguments such as `~label:["d"]` stay untouched.

**Einsum operands.** A recognized einsum operator or a named einsum with a positional
spec can inherit a slot only when a literal keeps the same ordered axes for every
operand naming a slot. The check uses the last component of the function name,
so `NTDSL.einsum1 "ij => ij" t1 ()` and `t1 ++ "ij => ij"` both keep RHS1.
The same comparison applies when an operand arrives later through partial application,
`@@` or `|>`. A computed spec, `t1 ++ "ij => ji"` or `t1 +* "ij; jk => ik" t1` needs a separate
assignment to a slot-named intermediate or explicit projections. The check compares
parsed labels, axis kinds and row variables. It cannot establish identity through
placeholders, fixed indices, affine or concatenated axes.

A call with `~spec` or `?spec` and an operand naming a slot always needs a slot-named
intermediate or explicit `~projections`. This includes partial applications and identity
specs such as `NTDSL.cast ~spec:"ij => ij" t1 ()`. The check does not interpret labelled
specs or assume which arguments they describe.

**Limit of the check.** The axis check covers only specs written in the call. An
operation can change axes without a visible spec, for example a matrix product, a
helper or an alias. The extension cannot detect that change. It does not look inside
containers of OCaml data or `[%oc ...]`. An unrecognized expression has an unknown role.

For example, `g2 =+ g * (-1 *. t1 /. (t2 **. 2))` asks for one projection for the
parenthesized expression. It combines RHS1 and RHS2, which can index different cells
under broadcasting, so `%cd` refuses it. Compute a part separately into a named
intermediate such as `{ part_rhs1 } =: ...`, or keep the operands separate as in
`pointdiv`'s `g2 =- mul3 v1 inverse_square_rhs2 g`. Each argument of `mul3` gets
its own projection. You can also supply the assignment's `~projections` explicitly.
Assignments that infer their own projections (including `~logic`) do not use this slot check.

**The product-space slot** (`*_pspace`): the tensor is laid out over the operation's full product space — the result's axes followed by the reduced-over (contracted) axes — and is indexed by the identity projection over the product iterators. This is the index space in which per-(result, reduced position) facts live. The inline-declared tensor's shape is unified with the operation's product-space proxy shape (`Shape.product_space_shape`): the result's rows with the contracted axes appended (fixed-index axes pinned to dimension 1 — their projections are pinned, so they are never product axes). At most one whole row variable may be reduced over (it becomes the row variable of the appended flank); otherwise, or for a non-einsum operation, a shape-inference error is raised. The identity projection (`Ir.Indexing.prod_project_for`) skips dimension-1 axes and pairs the rest with product components by extent (first-fit, so the layout order may deviate from the product order); a leftover on either side raises at lowering.

**Why this matters for gradient computation**: In operations like max pooling or tropical convolution, the gradient must flow back to exactly the (window, position) pairs that achieved the argmax. A gate materialized over an operand's index space is lossy whenever reduction windows overlap (stride < window): several windows write conflicting bits through a non-accumulating assignment and the last write wins, silently corrupting gradients (gh-ocannl-512). The product-space gate has one cell per (result position, reduced position) pair, where the equality check is single-writer and therefore exact.

Example from the `tropical` operation's gradient computation:

```ocaml
let%cd grad_asn ~t ~g ~t1 ~t2 ~projections =
  (* Product-space intermediates: one cell per (output, kernel-position) pair. *)
  { sum_pspace } =:@^ add (t1, t2);      (* the candidate value of each pair *)
  { cond_pspace } =: eq (t, sum_pspace); (* true where the pair achieved the argmax *)
  { valid_pspace } =:|| eq (t1, t1);     (* false only for clamped-out (padded) accesses *)
  cond_pspace =&& valid_pspace;
  g1 =+ where cond_pspace g 0;           (* gradient flows to argmax input positions *)
  g2 =+ where cond_pspace g 0            (* gradient flows to argmax kernel positions *)
in
```

(The initializing max-accumulation `=:@^` gives pairs whose `t1` access is clamped out of range by a padded window spec the max-neutral `-inf`; the `=:||` validity mask handles the corner where `t` itself is `-inf` — an out-of-range read substitutes the statement's accumulation neutral, which for `Or` is 0 where an in-range read contributes 1.)

## Numeric and N-dimensional array literals

Both `%cd` and `%op` extensions use a shared syntax for N-dimensional array literals. `%cd` uses `NTDSL.number` and `NTDSL.ndarray` functions, while `%op` uses `TDSL.number` and `TDSL.ndarray` functions. (This is just for consistency: `TDSL.ndarray` invokes `Tensor.ndarray ~grad_spec:If_needed`, which will figure out the gradient is not needed and will make the tensor non-differentiable.)

Numbers are a special case: an array of (output) dimension 1.

N-dimensional array literals combine the list, tuple and array syntaxes to strictly distinguish between output, input and batch axes:

- The tuple syntax translates to an input axis.
- The list syntax translates to an output axis.
- The array syntax translates to a batch axis.

For example, `[ (1, 2, 3); (4, 5, 6) ]` is a mathematical matrix converting 3D vectors into 2D vectors.

OCANNL supports dimension bases (semantic annotations on dimension *values*, a multi-character tag such as `rgb` or `heads`). You label an axis by writing an OCaml type-annotation on the axis *container* inside a tensor literal — the annotation names that axis's basis:

- `([ 1.; 2.; 3. ] : rgb)` labels the **output** (list) axis as `rgb`.
- `((1., 2., 3.) : features)` labels the **input** (tuple) axis as `features`.
- `([| ...; ... |] : examples)` labels the **batch** (array) axis as `examples`.

Annotations compose with nesting: in `[ ((1., 2.) : feat) ]` the inner tuple labels the input axis `feat` while the enclosing output list is unannotated. Only a bare type-constructor name is read as the basis (qualified, parameterised, tuple, arrow and variant types are ignored). These bases then propagate to specify bases of other dimensions in other tensors, via shape inference.

Outside literal axis-basis syntax, `(relu x : Tensor.t)` preserves the type annotation and translates the application inside it as usual.

As a convenience, the same annotation on a bare numeric literal labels the size-1 output axis of the resulting scalar: `(2.0 : q)` is shorthand for `([ 2.0 ] : q)`.

(This replaces an older `'q' 2.0` char-literal form, which could not carry multi-character tags.) Unannotated axes carry the reserved `default` basis (an atom that does not fuse with a named basis, so an unlabelled axis will not silently merge with a labelled one), and the reserved `bcast_if_1` basis is the claim-free broadcast top that a size-1 axis stretches from — write it explicitly (e.g. `([ 1. ] : bcast_if_1)`) when you *want* a size-1 axis to broadcast. Example: `let%op y = ({ hey } * ([ 2.0 ] : q)) + ([ 1.0 ] : p) in ...`.

## Wildcard bindings

When an extension is over a wildcard (ignore result) binding: `let%cd _ = ...` and `let%op _ = ...`, the generated code is wrapped in `Tensor.with_unchanged_roots`, to prevent it from upsetting rootness checks. The use-case for writing `%op` and `%cd` notations with ignored result is to generate additional shape inference constraints.

## Inline declarations

Both `%cd` and `%op` syntaxes support inline declarations of tensors. For `%op` these are differentiable, for `%cd` non-differentiable tensors.

A declaration site uses the record syntax. The key difference between the two extensions:

- **`%op`**: `{ tensor_name = init_expr }` allows initialization expressions, or `{ tensor_name }` for default initialization (centered scaled packed `uniform ()` over `[-0.25, 0.25)`, configurable via `TDSL.default_param_init`)
- **`%cd`**: `{ tensor_name }` requires self-referential syntax (the field name must match the field value identifier), no separate initialization expressions are allowed

Both syntaxes support additional record fields that map directly to labeled arguments of the tensor creation functions (see `Tensor` module signatures):

- `output_dims` or shorthand `o`: specifies output dimensions
- `input_dims` or shorthand `i`: specifies input dimensions  
- `batch_dims` or shorthand `b`: specifies batch dimensions
- Any other labeled argument accepted by `TDSL.param` (for `%op`) or `NTDSL.term` (for `%cd`)

Note: for `%op` inline parameter declarations, initialization expressions are forward-only. If the root operation is not qualified with a module name, it is qualified with `NTDSL`; `TDSL.param` then makes only the final parameter tensor differentiable. There are also special cases for literal constants so the resulting tensor is initialized with those constants and the final parameter remains differentiable.

Examples:

- `%op`: `{ x = 5.0 }`, `{ w; o = [hidden_dim] }`, `{ weights = [1.0; 2.0] }`
- `%cd`: `{ temp }`, `{ result; output_dims = [3; 4] }`, `{ x; o = [10] }`

The tensor name is bound to the newly created tensor, and the record expression itself evaluates to the tensor. The scope of the binding is the full scope of the extension point, even if the declaring record appeared in the body of a function that's inside the extension point scope (except for `%op` there is a special case of functions taking a unit parameter `()` discussed below -- inline definitions are introduced once `()` is applied). The first element of the label of the created tensor is the name that introduced it.

For `%cd`, inline declarations are allowed both in the assigned-to position (left-hand side) of assignments and in standalone tensor expressions. When used in assignments, one of the tensors on the right-hand-side is picked to provide additional label information if possible. In particular, tensors that are function parameters inside the scope of the extension point, cannot be picked to provide label information, as they would escape their scope at the point the tensor is created. Inline declarations are still prohibited within the right-hand side of assignments to discourage over-use in locations with less label information. Example showing two tensor nodes declared inline, both of them include the label of the param `p` in their labels:

```ocaml
let sgd_one ~learning_rate ?(momentum = 0.0) ?(weight_decay = 0.0) ?(nesterov = false) p =
  [%cd
    { sgd_delta } =: p.grad + (!.weight_decay *. p);
    if Float.(momentum > 0.0) then (
      { sgd_momentum; zero_valid = true } =: (!.momentum *. sgd_momentum) + sgd_delta;
      if nesterov then sgd_delta =+ !.momentum *. sgd_momentum else sgd_delta =: sgd_momentum);
    p =- learning_rate *. sgd_delta]
```

Because the scope of an inline declaration is the whole extension point, `%cd` **hoists inline declarations above an enclosing `match` or `if`**: the `Pexp_match` arm (via `handle_cases`) and the `if ... then ... else` arm of `tensor/ppx_cd.ml` both collect their branches' bindings with `reduce_vbss` and lift them out of the branch. So an arm that declares `{ x }` and an arm that only reads `x` name the same tensor, and branches need not be duplicated just to share one.

The declaration may appear in only **one** arm, though: a second `{ x }` for the same name is rejected with `ppx_ocannl %cd: duplicate inline declaration of no-gradient tensor x` (raised by `assignment` in `tensor/ppx_cd.ml`). Declare the tensor in whichever arm reads most naturally -- typically the one whose right-hand side carries the best label information -- and refer to it by bare name in the others.

- **`%cd` state that starts from zero**: `{ tensor_name; zero_valid = true }` declares that allocation's zero is a correct value of the tensor (`Tensor.zero_valid_term ~zero_valid:true`), for a routine that reads it before writing it. The rest of its behavior is unchanged, and without the declaration the routine still runs from that zero, but the `debug_fill_fresh_outputs` configuration key, on in the test suite, starts an undeclared tensor from NaN so that a dropped initialization shows. An accumulation opening with `=+`, `=-` or `=||` needs no declaration: zero is its neutral element, so the operator states the start. A statement reading the tensor any other way, such as `{ x } =: (0.9 *. x) + y`, does. `{ sgd_momentum; zero_valid = true }` in `Train.sgd_one` is the pattern. The field goes with the other inline-declaration fields (`o`, `i`, `b`), at the one declaration site.

`Train.sgd_one` in `lib/train.ml` is the worked example: its `%cd` payload is written once, with `{ sgd_delta }` and `{ sgd_momentum }` each declared in a single arm of the `grad_scale` / `update_gate` matches and read by name everywhere else, so the arms differ only where the gating actually changes the emitted assignment. (The momentum block was duplicated across the gate branches until gh-ocannl-772, on the mistaken assumption that hoisting past a `match` did not work.)

Inline declarations can also be used outside of assignments for creating non-differentiable tensors, to mimic the behavior of `%op` but without the burden of initialization that a parameter would introduce:

```ocaml
  let%cd mlp_result = mlp { point } in
  let _, result_routine =
    Train.to_routine sgd_routine.Context.context IDX.empty
      [%cd ~~("mlp infer"; mlp_result.forward)]
  in
  let callback (x, y) =
    (* Context-mediated value access (gh-ocannl-333): write the input on-device, then read the
       result through the context with the [At] accessors taking a [(context, tensor)] pair. *)
    ignore (Context.set_values ctx point [| x; y |] : Context.t);
    Train.run ctx result_routine;
    Float.((ctx, mlp_result).@[0] >= 0.)
  in
```

For `%op`, the declaration is allowed anywhere. If there is a unit `()` parameter in the function, the scope of inline-declared tensors is delimited at that parameter. The tensors are defined right after the unit parameter. If there is a labeled or optional parameter with label `label` before the unit parameter (`~label`, `?label`, `?(label = [ "net" ])`), the inline-declared tensors will use that parameter (which should be of type `string list`; an omitted `?label` adds nothing) to enrich their labels. Example showing two param tensors declared inline, with scope delimited by `()` and labels enriched by the `label` parameter:

```ocaml
let%op mlp_layer ~label ~hid_dim () x = relu ({ w } * x + { b; o = [ hid_dim ] })
```

### Implementation strategy for the initialization syntax

To maintain the familiar concise syntax, yet allow for configurability during initialization, the `%op` syntax substitutes the operator function applied at the root of the initialization expression by prefixing the function identifier with `NTDSL`. Only unqualified identifiers get prefixed, and `%oc` is an escape hatch to prevent prefixing even for unqualified identifiers.

A name that the initializer binds itself is not prefixed: where it heads the initializer's result, it is called as written, with or without a type constraint (gh-ocannl-3200). In `{ w = (let add a b = NTDSL.sub a b in add a b) }` the result is the difference. The binders are `let`, `let rec`, binding operators such as `let*`, function parameters, and `match`, `function` and `try` patterns, each in its usual OCaml scope: a non-recursive `let` does not bind in its own right-hand side, nor one case's pattern in the next case. "As written" includes the arguments' grouping, so `add (a, b)` passes the local `add` a pair.

The initializer's result is followed through these forms: a type constraint, a coercion, the bodies of functions, `let`, `let open`, `let module`, `let exception` and binding operators, the last expression of a sequence, the branches of `if`, the cases of `match`, `function` and `try` (and the body of `try`), `[%oc ...]`, and the function of an application or of a `|>` outside an escape.

What is prefixed there depends on the form (gh-ocannl-3218):

- Directly, and in `let`, a sequence, `if`, `[%oc ...]` within a larger initializer, and the body of a function: every function or operator that is applied, whatever its name. An application that parentheses split, as in `(my_init a) b`, may be called as written.
- In an arm, that is a case of a `match`, a `try` (with its body) or an applied `function`; in the body of `let module` or `let exception`; and under a type constraint or coercion: a name that the DSL has. In `{ w = (match k with 0 -> uniform () | _ -> my_init ()) }` the first arm calls `NTDSL.uniform` and the second the `my_init` in scope.
- In the body of a binding operator such as `let*`, in the body of a function that is in one of the forms of the previous item, and in such a form inside a function: nothing. The value there need not be the initializer: your `let*` may take a tensor from its body, `{ w = (let* x = a in relu x) }`, and return the initializer. Where it returns what its body does, write `NTDSL.relu x`.

**Where your own functions need no escape, neither do your own operators.** With `let ( <+> ) a b = NTDSL.sub a b` in front of the definition, `[%oc a <+> b]` in an arm calls it. That escape is not about the prefix: elsewhere `%op` passes an operator made of symbols a `?label`, which yours does not take. One that is a word, such as `mod`, works without it. Applied directly it is `NTDSL.( <+> )`, an unbound name unless an extension of the DSL adds it: qualify yours with its module.

Nothing is prefixed in these places either:

- Under an `open` in an arm, and in an arm or another form of the second item under an `open`, as `%op` cannot see what the module brings in. The `O` module of a `TDSL` or `NTDSL`, spelled so, is no such module.
- In an operand or an argument, as in `my_init [%oc n mod 2]`. In an escape that includes the function of a `|>` or a `@@`.
- In an initializer that is escaped as a whole, `{ w = [%oc ...] }`: that turns the prefixing off.

OCaml's own `|>`, `@@` and `!` are never prefixed, so inside a nested escape they mean what they do in OCaml: `{ w = (let x = b in [%oc a |> NTDSL.sub x]) }`. The DSL has no named form of `>` and `>=`, so as an initializer's result they are compile errors: write `b < a` for `a > b`.

A name that the definition binds outside the initializer is refused where it would be prefixed (gh-ocannl-3219). In `let%op layer uniform () x = { w = uniform () } * x` the prefix would ignore the caller's `uniform` without a word, so `%op` stops with an error that names the binding. To call the parameter, escape the whole initializer: `{ w = [%oc uniform ()] }`. Nothing in the escape is translated, so in a larger initializer prefix the DSL's functions with `NTDSL`, embed numbers, and build a spec with runtime sizes as a string: `{ w = [%oc if own then uniform () else NTDSL.uniform1 ()] }`, `{ w = [%oc add a !.1.0] }`. To call the DSL's function, rename the parameter. The same holds for:

- every function and operator that would be prefixed, not only `uniform`: `{ w = add a b }` where `add` is bound, `{ w = a - b }` where `( - )` is, and a name that the DSL lacks, such as `make_init`. The [operators that are called as written](#operators-that-the-definition-binds-itself), such as `**.`, are not prefixed, so they are not refused (except in an `[%oc ...]` that is only a part of the initializer, where all but `|>` are prefixed). Nor is a function that is only named, `{ w = init }`, unless it is a primitive or an operator, which are prefixed there too: `{ w = relu }`;
- every binding of the definition around the initializer: a parameter before or after the `()`, a parameter of a nested function, a `let`, a `match` or `function` case, a `for` loop. One that is not a parameter before the `()` must also move there, because the declaration is created at the `()`.

Not refused, because these calls are not prefixed and reach the parameter: a call that is not the initializer's result (`{ w = kaiming uniform () }` passes the parameter `uniform`), and a call in one of the forms above that prefix only what the DSL has: an arm, the body of `let module`, `let exception` or a binding operator, a function in one of these, and under a constraint.

Not covered:

- A function bound outside the `%op` definition. `%op` cannot see that binding, so its call is prefixed like any other: escape the whole initializer, `{ w = [%oc make_init ()] }`. That does not reach a function with a name that the DSL has, because the DSL's functions are opened around the definition: rename it, or qualify it with its module.
- An `open` inside the initializer. `%op` cannot see which names it brings in, so an unqualified function directly under it is still prefixed with `NTDSL`: in `{ w = (let open M in add a b) }` the call is `NTDSL.add`, whatever `M` binds. Write `M.add a b`. If the initializer also binds `add` outside the `open`, the call is left as written and OCaml resolves it. An `open` of the `O` module of a `TDSL` or `NTDSL`, spelled so, is covered: there the names of `O` are the DSL's again, prefixed and not refused, whatever binds them outside the `open`.
- Calls that are not the initializer's result, such as an operand or the right-hand side of a binding. They are never prefixed, but follow [the rule for the rest of a `%op` body](#operators-that-the-definition-binds-itself): a local function named like a primitive operation (`add`, `relu`) must accept `?label` there.
- An application written with `@@` outside an `[%oc ...]`, which is a compile error: apply the function directly, or with `|>`.

A type constraint does not stop the prefixing of a function that `TDSL.O` binds: `{ w = (uniform () : _) }` is `NTDSL.uniform ()`, unless `uniform` is a parameter before the `()`, which the call then uses. The call of any other function under a constraint is left as written, because it may be your own: `{ w = (my_init () : _) }` calls the `my_init` in scope. That includes the initializers that `Nn_blocks` adds, which need their qualifier under a constraint: `{ w = (NTDSL.kaiming uniform () : _) }`.

## Using OCANNL's generalized einsum notation

> **For einops users**: If you're familiar with [einops](https://einops.rocks/), see [einops_comparison.md](einops_comparison.md) for a side-by-side mapping of einops operations to OCANNL's notation.

As we mentioned above, in the `%cd` syntax you can set up an arbitrary assignment with projections derived from a generalized einsum specification, by passing the specification as a string with the `~logic` label. However, both the `%cd` and `%op` syntaxes support built-in operators that take an einsum specification: `+*` binding to `NTDSL.einsum` resp. `TDSL.einsum`, and `++` binding to `NTDSL.einsum1` resp. `TDSL.einsum1`. `+*` is a "ternary" operator, binary wrt. tensor arguments, and `++` is a binary operator, unary postfix wrt. tensor arguments. There are even more einsum operators: binary `@^+` binding to `tropical` and `+++` binding to `outer_sum`; unary `@^^` binding to `einmax1` (the operator-to-function tables are `einsum_binary_ops`/`einsum_unary_ops` in `tensor/ppx_shared.ml`). The ternary einsum has no operator: write the named form `einsum3 "ij; jk; km => im" a b c` (outside the syntax extensions, `TDSL.einsum3 spec a b c ()` or `NTDSL.einsum3 spec a b c ()`, as for the other named forms). When the einsum specification is a literal string, we support two syntax patterns: the string can either directly follow the operator (infix-style notation), or the string can follow the second argument (mixfix-style notation). When the spec string is an identifier, it must directly follow the operator.

`+*`, `+++` and `++` use addition for the accumulation operation; `@^+` and `@^^` use maximum. The pairwise operation combined with the accumulation: `+*` multiplies (the classic einsum contraction), `+++` and `@^+` add (so `@^+` is max-reduce with add — the tropical semiring), and the unary `++`/`@^^` reduce their argument directly (add-reduce resp. max-reduce). You can verify that looking at the definitions of `Operation.einsum`, `Operation.einsum1`, etc. You can find examples of `+*` and `++` behavior in the test suite [einsum_trivia.ml](../test/einsum/einsum_trivia.ml) and in [nn_blocks.ml](../lib/nn_blocks.ml). A frequent use-case for `++` is to sum out all axes of a tensor:

```ocaml
  let%op scalar_loss = (margin_loss ++ "...|... => |->0") /. !..batch_size in
  ...
```

where `(!..)` converts an integer into a constant tensor. Note the `|->0` result spec: the bare
separators close the result's batch and input rows, so the batch axes are reduced rather than
broadcast through (see below).

### Syntax of the generalized einsum notation

The specification syntax has two modes:

- if there is a comma anywhere in a spec, it is the _multichar mode_: axis identifiers are comma-separated and can have multiple characters. The convolution and concatenation syntax also selects it: any of `*`, `+`, `^`, `<`, `&`, or an `=` that does not begin `=>`;
- otherwise, it is the _single-char mode_: each alphanumeric character corresponds to an axis.

A literal operator capture list is checked by the ppx: every captured name must be a valid OCaml
value identifier (lowercase or `_`-prefixed, not `_` or an OCaml keyword, since the capture binds
an OCaml variable of that name) and must occur as a label or a named row variable in the spec.
For example, `"ab => a" ["ab"]` is refused at the
capture literal: that spec names axes `a` and `b`. To name one axis `ab`, use multichar mode,
e.g. `"ab, => ab," ["ab"]`. Writing `"a, b => a"` still names two separate axes.

Whitespace never separates axes. In single-char mode it is ignored (`s a` is the two axes `sa`); in multichar mode axes need commas between them, so `s a; s b => s a^b` is a parse error (the `^` selected multichar mode) whose message names the fix, `s, a; s, b => s, a^b`.

The syntax of a generalized einsum spec has two variants:

- unary: "\<rhs\> shape spec `=>` \<lhs\> shape spec", specifies a unary assignment `<lhs> <asgn-op> <rhs>` (see [syntax for `%cd`](#the-syntax-for-cd)),
- binary: "\<rhs1\> shape spec `;` \<rhs2\> shape spec `=>` \<lhs\> shape spec", specifies a binary assignment `<lhs> <asgn-op> <rhs1> <op> <rhs2>` (see [syntax for `%cd`](#the-syntax-for-cd)).

Recall that a tensor _shape_ is composed of three _rows_, i.e. sequences of axes: batch, input and output axes. Correspondingly, a shape spec in the notation can be:

- the output row at the end of the spec, or just the output row,
- the input row to the left of `->`, if given,
- the batch row to the left of `|`, if given.

A row whose kind separator is omitted altogether reads as the context ellipsis: `x` is equivalent to `...|...->x`, so batch and input axes broadcast through terse specs by default. To require an empty row, write the separator with an empty row spec: `| ->x` means no batch and no input axes, `|x` no batch axes, `->x` no input axes.

A row has a **marker** where a later pointwise operation or composition can insert axes.
The default applies separately to each explicitly written row, even if another row contains an ellipsis.

| Written row | Closed interpretation | Alignment when broadcasting |
|---|---|---|
| Batch `bt` | `bt~` | Match the first two batch axes |
| Input or output `ij` | `~ij` | Match the last two axes of that kind |
| Any kind `i~j` | `i~j` | Match the first and last axes |

Write one `~` anywhere in a row to fix a **closed** split. In multichar mode
write e.g. `batch, ~, head | channel`. The marker takes no axis and binds no variable.
An einsum slot still matches exactly as many axes as it lists. A row variable
(`...` or `..name..`) instead matches a sequence of unknown length and carries
its own split. Use at most one marker or row variable per row.

For example, these reductions of `x` with shape `bth|c` each give a value that
can be subtracted from `x` directly.

| Expression | Varies with | Broadcasts over |
|---|---|---|
| `x ++ "bth|c => bt|c"` | batch and time | heads |
| `x ++ "bth|c => ~th|c"` | time and head | examples |
| `x ++ "bth|c => b~h|c"` | example and head | time |

**Migration.** Earlier versions matched plain batch rows from the right.
When extents coincide the same program can still typecheck and read different cells.
Write `~b|c` on the result to keep suffix alignment. For an existing one-batch-axis
tensor use `x ++ "b|c => ~b|c"`. The operand slot alone cannot change the
marker's position on an already closed tensor. Omitting the batch row still
passes the implicit row through.

For a literal causal mask use the constructor option
``NTDSL.init ~batch_alignment:`Suffix ~b:[ seq ] ~i:[ seq ] ...``.
The mask row then selects the query position even when the scores have
batch axes `[examples; seq]`. The same option works on `ndarray`, `wrap`, `wrap_padded`
and `reshape` with a declared batch. For a bare terminal use
``Tensor.term_with_batch_alignment ~batch_alignment:`Suffix``.
A per-example weight uses the default prefix alignment. The library's
`multi_head_attention` preserves the query's batch axes, including sequence
length. A mask cannot add a batch axis to the self-attention result.

The syntax of a row variable:

- `..`variable_id`..`: variable_id stands for the row variable identifier,
- ellipsis `...` is context dependent: it stands for a reserved row variable specific to the kind of the row it appears in (batch, input or output), shared by every `...` of that kind within one spec. The reserved variables cannot be named, so `batch`, `input`, `output` remain available as ordinary labels and `..batch..` is an ordinary user row variable. Its three-dot misspelling `...batch..` is a parse error whose message names the fix; `dune exec tools/einsum_check.exe -- '<spec>'` checks a spec without a program around it.

The syntax of an axis spec:

- Depending on the mode, either a alphabetic character or an alphanumeric identifier provides an axis variable.
- The underscore `_` is a placeholder to align other axes, but does not specify anything for the given axis (it is not a variable): each `_` is an axis of its own, which no other axis of the spec names, so `x ++ "__ => 0"` sums a 2x3 `x`, and a result-side `_` is not an operand's `_`. A placeholder cannot be captured (gh-ocannl-2637).
- A number specifies the particular dimension within the axis,
- A `+` sign specifies a convolution input axis with the output on the left of `+` and the kernel on the right of `+`.
  - In both the output part and the kernel part you can prefix the axis variable by a constant coefficient with the `*` sign.
  - The coefficient can directly only be an integer, e.g. `"2*i+3*k"`, but under the `%op` and `%cd` syntax extensions, it can also be an identifier of an integer value, e.g. `let stride = 2 and dilation = 3 in [%op "input" +* "stride * a + dilation * b; b=>a," "kernel"]`. The same holds for the literal spec of the named forms -- `einsum`, `einsum1`, `einsum3`, `outer_sum`, `tropical`, `einmax1`, `concat`, `concat_sum` (its first argument, unqualified; gh-ocannl-2060): `einsum "stride*o<+dilation*k; k => o" x w`. A named-form spec that reads no identifier is passed on as written. Under the extensions a spec that reads a runtime value is rebuilt at run time from its parse, and the translator also passes the literal as `~spec_source`: Shape parses the evaluated spec and its refusals quote the source (with `stride = 0`: ``affine axis `0*o<+k` in einsum spec "stride*o<+k; k => o" has stride 0``; gh-ocannl-2163). Every other literal reaches Shape as written, and a spec held in a variable, or passed to the functions directly, is quoted as passed. A function that a `%op` definition binds under the name of a named form is called as written: its string is not read as a spec and it receives no `~spec_source` (gh-ocannl-3218). Under `%cd` the string is still read, so there such a function receives `~spec_source` where it is called with a literal runtime spec, and must take `?spec_source`.
  - Note the comma above: `*` and `+` select the multichar mode, so a spec with a stride or a window always separates its axes by commas, e.g. `let s = 2 and d = 3 in [%op "input" +* "i, s*a+d*b, c; b => i, a, c" "kernel"]`. Without the commas the spec still parses, as something else: `"is*a+d*bc;b=>iac"` is ONE affine axis with the stride identifier `is` and the kernel `bc`, and a result axis named `iac`.
- The use_padding modifier before `+` specifies whether padding is used:
  - `=+` for padded convolution (use_padding=true): `stride*output=+dilation*kernel`
  - `<+` for valid convolution (use_padding=false): `stride*output<+dilation*kernel`
  - Plain `+` (unspecified): reads the `use_padding` variable from scope (only under `%op` and `%cd` syntax extensions)

Examples:

- `...|...->... => |->0`: reduce all axes of the argument into a single number. Useful e.g. for reducing losses to a single number. The bare separators `|->` close the result's batch and input rows; with a plain `0` result the batch and input axes would broadcast through instead (they are shared with the argument's ellipses).
- `... => |->0` does the same: a row whose kind separator is omitted reads as the context ellipsis, so `... => |->0` is equivalent to `...|...->... => |->0`.
- `...|...->... => ...|...->...`: fully pointwise unary operation.
- `... => ...`, or the same operation written out: `...->... => ...->...`, `...|... => ...|...`: fully pointwise — omitted rows read as the context ellipsis shared between argument and result, so all axes broadcast through.
- `...|...->... ; ...|...->... => ...|...->...`: fully pointwise binary operation. Note that omitted rows of the same kind share one row variable across operands, forcing those rows equal: in `ij;jk=>ik` the two operands' batch rows must match (close a row, e.g. `ij;|jk=>ik`, when one operand must stay batch-free). This exact pairing is einsum's long-standing semantics for shared row variables (explicit `...` behaves the same); it differs from operations built on the broadcasting shape logics (`Pointwise_*`, `Compose` — see `tensor/operation.ml`, which user code can extend with further such operations), which have subtyping rather than equivalence semantics: `*` relates each operand's batch row to the result independently, so `w * x` distributes an unbatched matrix over batched inputs where the terse einsum spelling requires the explicit `|`. This is also why the broadcasting shape logics are not reducible to einsum specs.
- `...|...->... => |...->...`: reduce the batch axes into the result (the leading `|` closes the result's batch row; with an omitted batch row the batch axes would pass through).
- `2...|...->... => ...|...->...`: slice the tensor at dimension 2 of the leftmost batch axis. Note that the tensor operation `@|` implements slicing at the leftmost batch axis for arbitrary dimension.
- `...|... => ...|...2`: expand the tensor by putting the argument at leftmost output dimension 2 of the result (input axes, if any, broadcast through). `rhs ++ "...|... => ...|...2"` will fill the other cells of the new tensor with zeroes; `[%cd lhs =:* rhs ~logic:"...|... => ...|...2"]` will fill the other cells of `lhs` with ones since it's the neutral element of the assignment (reduction) operator, here with ones.
- `ijk => kji`: reverse the three output axes (exactly three output axes required; batch and input axes broadcast through). Write `|->kji` as the result (and/or `|->ijk` as the argument) to require no batch and no input axes.
- `ijk => ki`: as above but also reduce the second-leftmost output axis.
- `..v..|...ijk => ..v..kji`: reverse the three rightmost output axes, reduce any other output axes, pointwise for batch axes, pairing the batch axes with the leftmost output axes of the result. Input axes broadcast through.
- `2..v..|... => ..v..`: slice the tensor at dimension 2 of the leftmost batch axis, reduce all its output axes, preserve its other batch axes as output axes. Input axes broadcast through.

#### Affine indexing for convolutions and pooling

The affine axis syntax enables convolution and pooling operations directly in einsum notation. The semantics:

- **Input index formula**: `input_index = stride * output_position + dilation * kernel_position`
- **Padded convolution** (`=+`): `input_size = stride * output_size`, so `output_size = input_size / stride` exactly. The operand is zero-padded by `left = (effective_kernel_span - 1) / 2` cells on the left and `right = (effective_kernel_span + 1) / 2` on the right (the span is below), and a padded window reads `input[stride * output_position + offset + dilation * kernel_position - left]`, a position outside the operand reading the padding value (0 for the add family; a max-family window is clamped to the operand instead). The split is PyTorch's `padding='same'`, `left = dilation * (kernel_size - 1) // 2`. So with stride 1 an odd kernel's window is centered, dilated or not: `o=+2*k` over a kernel of 3 reads `o - 2`, `o`, `o + 2` (gh-ocannl-1657). An even span puts its extra tap on the right: `o=+k` over a kernel of 4 reads `o - 1` through `o + 2`, and the 2/2 pool `2*o=+k` over a window of 2 reads `2*o`, `2*o + 1`, tiling the operand as TF's `SAME` pool does (gh-ocannl-1692). The anchor does not depend on the stride: an odd kernel at `stride > 1` keeps PyTorch's explicit `padding=kernel_size//2`, the torchvision ResNet convention, not TF's stride-aware `(span - stride) // 2`, so `2*o=+k` over a kernel of 3 reads `2*o - 1`, `2*o`, `2*o + 1`.
- **Stride and dilation are at least 1**: a coefficient of 0 (written as a literal, or the runtime value of an identifier under `%op`/`%cd`) is refused with a message naming the axis (gh-ocannl-1657).
- **Valid convolution** (`<+`): No padding. The dimension relationship is:
  ```
  input_size = stride * (output_size - 1) + effective_kernel_span
  ```
  where `effective_kernel_span = 1 + (kernel_size - 1) * dilation`.
- **Padded windows are operand-only**: a padded window in the result slot (after `=>`), e.g. `"s, i; k => s, i=+k"`, would be a padded transposed convolution, which is not implemented in one step; shape inference refuses it with a message naming the window (gh-ocannl-1550). Result-side unpadded and stride-only (`=> s, 2*i`) axes are supported, and so is the gradient of an operand-side padded window (it reuses the forward projections).
- **The padded transposed convolution in two steps** (PyTorch's `ConvTranspose` with `padding` and `output_padding`; gh-ocannl-1619): in a transposed convolution, `padding` only trims the edges of the full output. So compute the full transposed convolution with an unpadded result-side window (`=> s, 2*i<+k`), whose result extent is `stride * (operand_size - 1) + effective_kernel_span`, then crop `padding` cells at its start and `padding - output_padding` at its end. The crop is a slice of a concatenated axis (see [Axis concatenation](#axis-concatenation-with-the--operator) below): `"s, p^o^q => s, o"` with `p = padding` and `q = padding - output_padding`, written as integer components when they are literals:
  ```ocaml doc-check=padded_conv_transpose
  open Ocannl.Nn_blocks.DSL_modules

  (* ConvTranspose1d with stride 2, kernel 3, padding 1, output_padding 1 (2x upsampling):
     the full result has extent 2n + 1, and the crop drops 1 cell at the start, none at the end. *)
  let%op upsample x w = (x +* "s, i; k => s, 2*i<+k" w) ++ "s, 1^o => s, o"
  ```
  When `output_padding > padding` (allowed while `output_padding` stays below the stride or the dilation), the end grows instead of shrinking: slice only the start (`"s, p^o => s, o"`; nothing at `padding = 0`), then append the `output_padding - padding` missing cells, which no kernel tap reaches and so are zero, by a replacement form: `"s, a => s, a^r"` with `r = output_padding - padding`. The slice needs the full extent to exceed `padding`; a full transposed convolution of at most `padding` cells (possible only here, e.g. one input cell, kernel extent 1, stride 5, padding 2, output_padding 4) puts no tap inside the result, which would be all zeros, and the slice refuses it with a shape error. An operand-side valid window over a one-hot kernel (`"s, o<+c; c => s, o"`, `c` of extent `2 * padding - output_padding + 1` holding its 1 at position `padding`) computes the same crop by multiplication, so a non-finite border value would reach its result as NaN; the slice copies.
  With stride 1, dilation 1 and an odd kernel size there is a one-step form: the padded window on an operand with the kernel reversed, `"s, o=+k; k => s, o"`. The recipe and the reversed-kernel form are executed against oracles in `test/einsum/result_side_affine_forms.ml` and `test/einsum/result_side_padded_window.ml`.
- **A window needs no kernel tensor**: in a one-operand spec the kernel label is captured and set, `x ++ "s, 2*o=+1+k => s, o" ["k"]` then `Shape.set_dim k 3` is a padded sum pool and `x @^^ "s, 2*o=+1+k => s, o" ["k"]` a padded max pool, gradients included; unpadded (`<+`) windows work the same way (gh-ocannl-1691). A padded window's extents do not determine its kernel, so a padded kernel nothing sizes (not captured, or never set) is refused with a shape error naming it: an uncaptured one where the operation is built, naming the spec as well, the rest at the closure. So is one only an axis of the result carries, `x ++ "s, 2*o=+k => s, o, k"`, unless that axis is sized: a capture and `Shape.set_dim`, or an einsum consumer, but not a broadcast, which leaves the axis at 1 and cannot widen it (gh-ocannl-1983). An unpadded window's kernel is solved from its extents like any other dimension. Solved, not refused, even when only the input size is known: one equation in two unknowns, so the solver's least-commitment guess closes the output at 1 and the kernel takes the rest -- an uncaptured `x ++ "s, 2*o<+k => s, o"` over an input of 8 resolves to `o = 1`, `k = 8`, a full reduction rather than a pool. Size the kernel (capture `k` and `Shape.set_dim` it, or give the window a kernel operand of known extent) or the output (gh-ocannl-1741; pinned in the same test). The pooling layers' constant kernel operand (`stretch 0.0` in `Nn_blocks.max_pool2d`) is the two-operand form of the same window. Executed in `test/einsum/padded_operand_offset_windows.ml`.
- **Offsets stay inside the axis**: shape inference sizes an affine axis without its constant offset, so an offset must be smaller than the stride on an axis without a window (`2*i+1`, the odd half of `interleave`, is fine; `2*i+2` and `1*i+1` are not), and an unpadded window takes none (`2*o<+1+k`). Shape inference refuses such a spec, in either slot, with a message naming the axis (gh-ocannl-1618). A padded window keeps its offset, at or past the stride too: it shifts the window against the margins, and a tap it moves past them reads the padding value (`o=+1+k` over a kernel of 3 reads `o`, `o + 1`, `o + 2`, zero past the end). Padded operand windows with offsets, forward and gradient, are executed against an oracle in `test/einsum/padded_operand_offset_windows.ml`.
- **Result-side forms** (writing through the index): stride-only and stride-and-offset axes scatter with gaps; unpadded windows, strided, dilated or both, several in one result, or with both terms bound by one operand (`ij => i<+3*j`), are transposed convolutions; their gradients read the result's gradient through the same index. Each form is executed against an oracle in `test/einsum/result_side_affine_forms.ml`.

**Stride divisibility**. For a padded window, `input_size` must be a multiple of `stride`. For a valid window, `(input_size - effective_kernel_span)` must be divisible by `stride`. Shape inference reports "incompatible stride" when the corresponding divisibility rule fails.

**General rule (`use_padding = false` case)**: `(input_size - effective_kernel_span) mod stride = 0`

For example, with `stride=2`, `kernel_size=2`, `dilation=1`:
- `effective_kernel_span = 1 + (2-1) * 1 = 2`
- A 4x4 input gives output_size: `4 = 2 * (output - 1) + 2` → `output = 2` ✓
- A 5x5 input would fail: `(5 - 2) mod 2 = 1 ≠ 0` → shape inference error

With `stride=2`, `kernel_size=3`, `dilation=1`:
- `effective_kernel_span = 1 + (3-1) * 1 = 3`
- A 9x9 input works: `(9 - 3) mod 2 = 0` → `output = 4` ✓
- A 10x10 input fails: `(10 - 3) mod 2 = 1 ≠ 0` → shape inference error

**Examples**:

- Max pooling 2x2 with stride 2: `input @^+ "...|2*oh<+wh, 2*ow<+ww, ..c..; wh, ww => ...|oh, ow, ..c.." window`
  - Uses `@^+` (max-reduce) to take maximum over the kernel window
  - `2*oh<+wh` means: for each output position `oh`, access input at `2*oh + kernel_offset`
  - Valid convolution (`<+`) so no padding; output is half the input size

- 2D convolution with stride 1: `input +* "...|oh<+wh, ow<+ww, ..ic..; wh, ww, ic => ...|oh, ow, ..oc.." kernel`
  - Sum-reduces over kernel height, kernel width, and input channels
  - Output channels come from the output shape (typically inferred for the kernel)

### Axis concatenation with the `^` operator

The `^` operator in einsum specifications creates a concatenated axis from multiple components. This enables:

- **Tensor concatenation**: Combine tensors along an axis
- **Block tensor construction**: Build structured tensors from components
- **Axis slicing**: Extract or assign to parts of an axis

The syntax `a^b` (or `a^b^c` etc.) creates a single axis of iteration that first iterates over component `a`, then over component `b`, etc. The components are axis labels. Since `^` selects multichar mode, they are identifiers and the spec's axes are comma-separated: `sa; sb => sa^b` reads as the single axes `sa`, `sb` and `sa^b`; concatenating `a` and `b` under a shared leading axis `s` is written `s, a; s, b => s, a^b`.

**Examples of concatenation patterns** (using vector notation for simplicity):

| Pattern | Description |
|---------|-------------|
| `a; b => a^b` | Concatenate vectors: result contains all of `a` then all of `b` |
| `a^b => a` | Extract prefix: take the first part of a vector |
| `a^b => b` | Extract suffix: take the last part of a vector |
| `a => a^b` | Replace prefix: assign to first part, leaving suffix unchanged |
| `b => a^b` | Replace suffix: assign to last part, leaving prefix unchanged |
| `a^b^c => b` | Extract middle: requires knowing sizes of `a` and `c` |
| `b => a^b^c` | Replace middle: requires knowing sizes of `a` and `c` |
| `a^b^c => a^c` | Drop a segment: the result is `a` then `c` |
| `a^c => a^b^c` | Write around a segment: `b` is left unwritten (zero in a fresh result) |
| `a^b^c => c^b^a`, `a^b^c => c^a` | Reorder segments, dropping or not |

**Integer constants in concatenation**: an integer component specifies the size of that segment, rather than indexing into a fixed dimension. For example:
- `3^a => a`: skip 3 elements at the beginning of the input
- `a => a^3`: assign to all but the last 3 elements of the result
- `3^a^5 => a`: extract the middle portion, skipping 3 at the start and 5 at the end

No other slot names an integer component, so it is skipped: an extraction does not read it, a replacement does not write it. An integer component must be positive.

**Integer components carry the `default` basis** (a short-term rule, gh-ocannl-2093): an integer is a size with no basis of its own, so a concatenation of integers alone sums to an unannotated axis, which does not fuse with a named one. On an operand `x` whose axis is `rgb` of size 5, `x ++ "2^a => a"` is accepted, the variable `a` taking the `rgb` claim (its binding records it, so it cannot take a second named basis later); `x ++ "2^3 => "` is refused with `solved dimensions for axis: different bases`. A fixed claim-free tag for integers would be unsound: a solved size that meets another records no basis, so a claim-free `5` could meet `rgb 5` and later `hsv 5`, merging the two silently. Workaround: name a segment, as in `2^a`. The principled answer, an integer component taking a slice of its partner's basis, is the algebra of concatenation bases of gh-ocannl-2095. Pinned in `test/einsum/concat_integer_components.ml` and `test/operations/test_concat_dim_solver.ml`.

**Sizing the components**: every component must have a size. A component another slot names gets it from that tensor; the others take an integer, or a captured variable set with `Shape.set_dim` (`x ++ "p^o^q => o" ["p"; "q"]`, then `Shape.set_dim p 2` and `Shape.set_dim q 1`). An extraction's result closes down to its operand, so it cannot size `o` from a use site: in `p^o => o` either `p` or the result is sized explicitly, and a middle form needs two of its three components. Shape inference never guesses an unsized component to 1, as it would close an unconstrained axis: it refuses with a message naming the component. (A block spec's component no operand supplies may still be inferred empty.)

**Extraction and replacement**: a concatenated axis exactly one of whose components the other side names is a slice: its index is the named component's index shifted by the sizes of the components before it, and the other components are iterated by nothing. `++` and `++^` results are zero-initialized, so a replacement into a fresh result zero-pads it (`a => 2^a^1`); a `%cd` assignment `target =: source ~logic:"a => a^b"` writes the segment and leaves the rest of `target` unchanged. The gradient of an extraction flows into the selected segment only. These forms are executed against oracles in `test/einsum/concat_extraction.ml`.

**Segments correspond by name**: when two slots both concatenate components of one axis, each component is matched by its label, and each slot places it at its own offset. A segment one slot does not list is one that slot takes no part in, so the two sides may differ in order and in what they list: `a^b^c => c^b^a` reverses the segments, `a^b^c => a^c` drops `b`, `a^b^c => c^a` does both, and `a^c => a^b^c` writes `a` and `c` around a `b` no operand fills -- zero under `++`, its prior contents under `%cd` `=:`. An integer component is matched by nothing, as everywhere: `a^2^c => a^c` drops two cells, `a^c => a^2^c` leaves two unwritten. Gradients follow the segments back, and a dropped segment gets none. These forms, binary ones (`a^b^c; a^c => a^c`) among them, are executed in `test/einsum/concat_segment_correspondence.ml` (gh-ocannl-2087).

**What a concatenated axis cannot say**: a concatenated axis is one axis of alternatives, so a position lies in one segment. Six forms therefore have no meaning, and are refused with a shape error when the operation is built, whatever the sizes (gh-ocannl-2017):

- One tensor's axes needing two components of the same concatenation: `p^q => p, q`, `a, b => a^b`, `a, b; c => a^b^c`. No position has both. Name one component per tensor.
- One tensor's axes needing two alternatives of a fused product component: `a^b; a^c => b, c`. Concatenations sharing labels, even transitively across tensors, form one connected set of alternatives (`a`, `b`, `c` here). No position has both `b` and `c`. Name one alternative per tensor; `a^b; a^c => a` stays valid (gh-ocannl-2198).
- A result concatenation no component of which an operand names: `a => 2^3`, `c => a^b`, `p^q => r^s`, `2^3 => 2^3`. Nothing says what the segments hold, and integers are segments the spec skips. Name the segment to write part of the axis (`a => 2^a^3`); to repeat the reduced operand in every cell, use a plain axis and size it (`x ++ "a => b" ["b"]`, then `Shape.set_dim b 5`).
- A `++^` concatenation with its operands out of the order of the segments they fill: `(x, y) ++^ "b; a => a^b"`. Write `(y, x) ++^ "a; b => a^b"`.
- A concatenation listing one component twice: `a => a^a`, `a^b => a^b^a`, `a^b^a => a^b`, `a; a => a^a`. A segment is one range of positions with one index, so only one copy would be read or written (it was, silently, gh-ocannl-2087). To repeat a tensor along an axis, pass it once per copy under distinct components: `(x, x) ++^ "a; b => a^b"`. Integer components may repeat (`2^a^2 => a`): each is its own skipped segment.
- One tensor's concatenated axes sharing a component, unless they are the same concatenation: `a^b, a^c => a`, `a^b, b^a => a^b`, `a^b, a^b^c => a^b`, `2^a, 3^a => a`, `a => a^b, a^c`. The shared component fuses the two concatenations into one set of alternatives, so only the blocks where both axes are in its segment would be reached, their diagonal, and the others silently dropped (they were, gh-ocannl-2167). The same concatenation on two axes is that axis's diagonal, like `aa => a`, and stays legal (`a^b, a^b => a^b`, `2^a, 2^a => a`), as does a component shared with a plain axis (`a^b, b => b`, the diagonal of a slice) or with another tensor (`a^b; a^c => a`). For the diagonal of two segments, extract them under distinct labels first: `x ++ "a^b, d^c => a, d"`, then `++ "aa => a"`. These are pinned in `test/einsum/concat_axis_consumers.ml`.

The same forms on an operand are defined where every cell has a reading: an operand concatenation no component of which the result names is a reduction over all its cells (`2^3 =>`, `p^q => c`), and every other access to that operand sees a plain axis of the summed size. When compiling, an operand that no segment reaches is refused too: in `a; b => a^b, b` the result's plain `b` rules out the segment `a` that the first operand fills, and in `a^b, b => a` the result and the operand need different segments. The forms are executed in `test/einsum/concat_axis_consumers.ml`.

**N-ary einsum for multiple tensors**: The einsum parser supports any number of RHS tensors separated by semicolons. This enables operations like:
```ocaml
(* Concatenate 3 output-axes-only tensors along the first axis *)
(a, b, c) ++^ "x, ...; y, ...; z, ... => x^y^z, ..."
```

**Syntax for `%op` vs `%cd`**: In the `%op` extension, use the `++^` operator for concatenation
and block specs. For `%cd`, single-argument concatenation (slicing, partial updates) works with the
existing `~logic:"..."` syntax:

```ocaml
(* Assign to prefix of target, leaving suffix unchanged *)
let%cd update_prefix ~target ~source =
  target =: source ~logic:"a => a^b"
```

Multi-argument syntax for `%cd` (needed for tensor concatenation with multiple sources) is still being designed. The natural choice `[rhs1; rhs2]` conflicts with the block tensor syntax (implemented in `%op`).

### Block tensor syntax

The tensor literal syntax is generalized to support block tensor construction: when a list, tuple, or array literal inside `%op` contains tensor expressions (rather than numeric literals), it desugars into a call to the DSL's `stack` operation (which composes `einsum1` unsqueeze + `concat` along a fresh leading axis). The result has rank = operand rank + 1 (true stacking, a new axis).

**Axis mapping by syntax form:**

| Syntax | Axis kind | Example |
|--------|-----------|---------|
| `( , )` | Input | `(ta, tb)` stacks along a new input axis (top-level `%op` expressions only) |
| `[ ; ]` | Output | `[ta; tb]` stacks along a new output axis |
| `[| ; |]` | Batch | `[|ta; tb|]` stacks along a new batch axis |

For example, `[ta; tb]` desugars to ``stack `Output [| ta; tb |]``, which generates:
1. An unsqueeze einsum spec introducing a new size-1 output axis per component: `...|...->... => ...|...->0,...`, applied to each operand via `einsum1`.
2. A concat spec joining the expanded operands along that axis: `...|...-> bt0,...; ...|...-> bt1,... => ...|...-> bt0^bt1,...`, applied via `concat`.

**Disambiguation rule:** if the first leaf of the nested literal is a numeric constant (int or float, descending through type annotations like `(2.0 : rgb)`), the expression is treated as an ndarray constant (existing behavior). Otherwise it is a block tensor. To include scalar constants alongside tensors, wrap them with `!.` or `!..` (e.g., `[!.1.0; ta]`).

**Notes:**

- All components must have the same trailing shape (stacking requires shape compatibility).
- Single-element block tensors like `[ta]` act as unsqueeze (add a size-1 leading axis).
- A tuple introduces an input axis at the top level of a `%op` expression *and* in block-tensor element position (nested inside a list, array, or another tuple), e.g. `(ta, tb)` or the inner tuples of `[ (ta, tb); (tc, td) ]`. Tuples used as function arguments (e.g., `f (ta, tb)`) are still preserved as regular OCaml tuples, since those are applications rather than bare tuples.
- The named operation is also callable directly: ``TDSL.O.stack `Output [| ta; tb |]`` (and the `NTDSL` variant).
- The components of a block tensor are evaluated in source order, left to right, as are the operands of a concatenation `(ta, tb) ++^ spec` and the captures of a capture list: a component that creates a tensor gets an id below those of the components after it. (OCaml itself evaluates the elements of a list, array or tuple right to left; the expansion binds the components with `let` first.) This holds only for these literals. The operands of an operator or a function application keep OCaml's order: `f x + g y` creates `g y` first, inside `%op` as outside it. This is a decision, not an omission (gh-ocannl-1986): the order changes no value, and creating operands left to right would shift tensor ids throughout existing code.
- Nested block tensors are supported at arbitrary depth, including three-way across all axis kinds: a nested literal reproduces the shape the corresponding nested ndarray literal would have. The delimiters nest in the canonical memory order `batch @ output @ input` — array (batch) outermost, list (output) middle, tuple (input) innermost. For example `[[ta; tb]; [tc; td]]` stacks two output-axis levels (rank+2); `[ (ta, tb); (tc, td) ]` introduces an output axis over an input axis; and `[| [ (ta, tb); (tc, td) ]; [ (te, tf); (tg, th) ] |]` introduces all three (batch over output over input). Mixed-rank rows like `[[ta; tb]; tc]` are well-formed: shape inference forces the under-specified sibling (`tc`) to acquire the matching stacked rank rather than erroring.

### Capturing the dimensions of selected axes for further computation or to add shape constraints

The einsum operators (`+*`, `@^+`, `+++`, `++`, `@^^`) and the concatenation operator `++^`
accept an optional list of strings argument after the specification string. When passed, the
strings should be some of the identifiers used in the specification. Both dimension variable and
row variable labels are supported. This will introduce bindings for `Shape.delayed_var_ref`
objects (made by `Shape.get_variable_ref`) per call: at the top of the innermost function body enclosing the operation, or, outside
of any function, at the same point as the inline parameter definition bindings. The ppx passes
these objects with the `~capture_dims` argument to `einsum`, `einsum1`, resp. `concat`. The bound
objects can be used to add shape constraints via `Shape.set_dim` and `Shape.set_equal`, or with
`Operation.embed_dim` or its alias `Operation.TDSL.O.dim` to embed the solved dimension of the
corresponding variable (as a number) into a tensor expression. For a row variable, the number
will be the product of the dimensions it resolved into.

`%cd` assignments also accept a trailing capture list on a literal `~logic` specification,
for unary, binary and ternary assignments. For example,
`let%cd comp = tgt =: id x ~logic:"a^c => a^b^c" ["a"; "b"] in`
binds `a` and `b` with the same per-call scope and label checks as operator captures.
Captures apply to einsum specs only: the shortcuts `"."`, `"T"` and `"@"` reject nonempty
capture lists, but accept `[]`.
Shortcut spellings take precedence over einsum parsing: `"."` accepts unary, binary and ternary
assignments, `"T"` only unary, and `"@"` only binary or ternary; other arities are expansion errors
with or without `[]` (use an explicit einsum spec such as `"T => T"` for an axis named `T`).
`Shape.set_dim a 2; Shape.set_dim b 1` sizes those concat segments before compilation.
This assignment writes the `a` and `c` segments; the existing `b` cells of `tgt` retain their
prior values. The capture references are passed in the assignment's shape logic.

The ppx never shares a capture between calls, but a reference made by hand with
`Shape.get_variable_ref` can be passed through `~capture_dims` to several operations. It then
names one dimension, whichever order shape inference solves them in (gh-ocannl-1545): until
inference closes, their dimension variables are equated, as are their row variables, and a
dimension with a row has the row's product. Across a closure (say a `Train.forward_once` between
the operations) the reference carries its solved value: a dimension's size, and a row variable's
axes (gh-ocannl-1689) together with their product. A row captured again after the closure is the
same row -- after `2, 3`, an operand of `3, 2` or `6` is refused -- and a dimension captured again
has the row's product. A reference whose last binding before the closure was a dimension carries
only the number, so a row captured from it later is tied by product, as within one inference. The
number keeps its basis (gh-ocannl-2033): a dimension of an `rgb` axis is captured again as `rgb`,
and a free one, closed to the broadcast top `1_(bcast_if_1)`, as that top.
That tie is not transitive (gh-ocannl-1969): row, dimension, row leaves two rows of one product, not
one row, and identifying them takes an explicit `set_equal` of two row references.

`Shape.set_equal` on two row references equates the rows themselves, not their products, whatever
either reference has been solved to so far (gh-ocannl-1617): rows `2, 3` and `6` do not unify.
Product equality is what relates a dimension to a row (`set_equal` on a dimension and a row
reference, or `Shape.set_dim` on a row reference). A row reference bound before a closure takes
part in a Row-Row pair with the row it carried, and two such references are compared at the call:
different rows raise there, naming both. A row holding a symbolic extent has no numeric
product: after its closure it can be captured again as a row, or `set_equal`-ed with a row
reference, but a capture as a dimension, `set_dim` or a dimension `set_equal` is refused, naming
the closure (gh-ocannl-1655). And a reference made by `Shape.get_variable_ref` that `set_equal` relates to a
row reference before it is bound is a number, the row's product: binding it to a row afterwards is
refused, since the rows would be tied by product only; pass it to `~capture_dims` first.

Capturing requires the specification to be a **literal string**: every capture pattern in
`tensor/ppx_op.ml` and `tensor/ppx_cd.ml` matches on a string constant, so
`x ++ "ab => a" ["b"]` works while `let s = "ab => a" in x ++ s ["b"]` does not expand as a
capture.

### Einsum gotchas and idioms

Recurring stumbling points, each verified against the sources:

- **Unary sum-reduction is `++` (einsum1), not `+++`.** `+++` is the *binary* `outer_sum`
  (add-reduce with add); writing `a +++ "i => 0"` where `a ++ "i => 0"` was meant is a common
  error, including in older docs and proposals. The operator table lives in
  `tensor/ppx_shared.ml`.
- **`einsum1` extracts diagonals and traces**: `m ++ "ii => i"` is a working `diag`, and
  `"i => ii"` embeds a vector on the diagonal (see `Operation.einsum1`'s docstring and
  `test/einsum/surjectivity.ml`).
- **The `%op` operator scope has the full comparison set**: `<`, `<=`, `>`, `>=`, `=`, `<>` (plus
  `not` and `where`); `%cd` additionally accepts `<=`/`le` for `Cmple`. `>` and `>=` are operand
  swaps of `<` and `<=`. Do NOT rewrite `a <= b` as `not (b < a)` — that negation is wrong for NaN
  operands (it yields 1 where `<=` yields 0), which is why `Cmple` is a primitive. Note that `>`
  denotes tensor comparison inside `%op`, so compare integers there with `Int.( > )`.
- **A number in an einsum axis spec is a fixed-index placement** (an axis of size `k+1` with the
  value placed at slot `k`), *not* a reference to "axis N". This gives a per-axis index-grid
  idiom: `range n ++ "i => i0"` yields shape `[n, 1]` and `range n ++ "j => 0j"` yields `[1, n]`;
  comparing them broadcasts to an `[n, n]` grid — the building block for `eye`, `triu`, and
  similar masks. Note `range_of_shape` gives row-major *flattened* offsets, not per-axis indices.
- **Only numeric literals auto-lift to tensors in `%op`.** A `let`-bound float needs explicit
  embedding: `r *. !.step`, not `r *. step`. The embeddings are `!.` (a float), `!..` (an `int`)
  and `!%` (an `int64`, as raw bits). Their operand is OCaml code, so `!..Int.(n + n)` adds
  integers. A pipeline and the operator qualified by the `O` of `TDSL` or `NTDSL` mean the same:
  `Int.(n + n) |> ( !.. )`, `TDSL.O.( !.. ) Int.(n + n)` (gh-ocannl-3197). With a type constraint on
  the operator the operand is translated as a tensor expression: escape its arithmetic with
  `[%oc ...]`. The result of an [inline initializer](#implementation-strategy-for-the-initialization-syntax)
  takes the prefix form only, `{ w = !.step }`.
- **An operation result's shape closes down to its arguments'; `stretch` opts into use-site
  resolution** (gh-ocannl-544). A use site can broadcast an operation result in, but cannot widen
  it: `relu w` read by a batched matmul keeps `w`'s shape rather than materializing per-batch
  copies. When a result *should* acquire axes from its consumer — e.g. a shape-inferred constant
  used as a pooling kernel so projections see the window axes — wrap it: `stretch 0.0` (the
  pre-544 idiom for this was `0.5 + 0.5`, which relied on implicit use-site widening). Leaf
  tensors, parameters, and parameter-initialization expressions resolve at their use sites
  automatically.
- **Inline declarations without a unit parameter are shared.** In
  `let%op f x = ... { w = kaiming normal1 () } ...`, `w` is created once when `f` is defined and
  shared by every application of `f`. To create a fresh parameter for each model instance, make
  the construction point explicit with `let%op mk_f () x = ...` and apply `mk_f ()` once per
  instance. Initializers may use labeled arguments, for example
  `kaiming ~scale_sq:2.0 normal1 ()`.
- **Dimension captures do not follow that rule: they are bound per call** (gh-ocannl-1507). A
  capture names a dimension of one application's shape, so its binding sits at the top of the
  innermost function body enclosing the operation. In
  `let%op mk () x = { proj } * (x ++ "... | h, w, ..c.. => ... | ..c.." ["h"; "w"])`, `proj` is
  created once per `mk ()` while `h` and `w` are fresh for every input, so one instance pools
  inputs of any spatial size. A capture is therefore not in scope outside its function, nor in an inline
  declaration's initializer that is lifted out of it; naming a capture like an inline declaration
  it would shadow is a name-clash error.

## Further features of the syntax extension %cd

### Referencing arrays: tensor value, tensor gradient, merge buffer of a tensor node

The `%cd` syntax uses record-style notation to point to:

- the value tensor node of a tensor `<tensor>.value`,
- the gradient tensor node of a tensor `<tensor>.grad`,
- the merge buffer of a tensor node `<tensor-node>.merge`; `<tensor>.merge` is a shorthand for `<tensor>.value.merge`,
- the forward code of a tensor `<tensor>.forward`,
- the backprop code of a tensor `<tensor>.backprop`,
- the zeroing gradients code of a tensor `<tensor>.zero_grads`.

The accessor `.value` can (almost?) always be dropped: by default, tensors in the `%cd` syntax refer to their value nodes. The forward and backprop code accesses manage roots (via the `Tensor.consume_forward_code` and `Tensor.consume_backprop_code` functions).

A `.value`, `.grad`, `.merge` or `.grad.merge` operand may be wrapped in `if ... then ... else ...`, `match ... with ...`, `let open M in ...` or `let module M = ... in ...` (and nestings of those), or applied directly to a non-identifier tensor expression such as `(if c then a else b).value`: `%cd` evaluates the underlying tensor expression once and binds it to a fresh temporary that cannot capture user variables. Wrapped and non-identifier `.value` operands embed forward code for the runtime-selected tensor only (matching bare `t.value`), whereas `.grad`, `.merge` and `.grad.merge` do not embed forward code (matching their bare forms). `.value` and `.grad` are accepted on both RHS and LHS; `.merge` and `.grad.merge` are RHS-only (merge buffers cannot be assigned to). All branches of an `if` or `match` must agree on their operand kind; mixing incompatible branches (for example `.value` and `.grad`, or a tensor and an array) is a compile-time error naming the form.

For example, in a data-parallel computation, gradients of the same param `p` can be merged across devices using the code `p.grad =+ p.grad.merge`, combined with an explicit device-to-device transfer.

### Block comments

The `%cd` syntax uses the prefix operator `(~~)` in a semicolon sequence to introduce block comments:

```ocaml
type Assignments.t =
  ...
  | Block_comment of string * t
  ...
```

 Schematic example: `~~("space" "separated" "comment" "tensor p label:" p; <scope of the comment>)`. The content of the comment uses application syntax, must be composed of strings, `<tensor>`, `<tensor>.value` (equivalent to `<tensor>`), `<tensor>.grad` components, where `<tensor>` is any tensor expression or tensor identifier. A tensor component renders through `Ir.Tnode.pp_label_name` (with `.grad` appended for a `.grad` component), so the comment does not depend on which code names a renderer minted first.

This syntax used to be very important, because comments in assignments are used to derive file names for generated code. Now, the `%cd` syntax automatically introduces block comments for code at let-binding points, using the identifier. Currently the comment does not yet incorporate any tensor node labels -- and for that reason we are not yet adding comments around function bodies if a function is annotated with `%cd`. Moreover, we only automatically add comments for code, not for tensors -- so the `~~` syntax is still helpful when the comment needs to be more precise for debugging or naming purposes, or when `%cd` is not used with a let binding, or when we want to pass a forward code directly instead of let-binding it. If an explicit comment is provided at the let-binding level, the automatic one is omitted.

## Further features of the syntax extension %op

### Name from binding

When an extension point is applied to a let-binding, e.g. `let%op mlp_layer ~label ~hid_dim () x = relu ({ w } * x + { b; o = [ hid_dim ] })`, it uses the name of the binding (`mlp_layer` in the example) for the label of the primary tensor created by the extension, if any. This is why the resulting layer tensor in the example has its label starting with `"mlp_layer"`. If the extension is over a semicolon-separated sequence of expressions, the primary tensor can only be in the last component of the sequence, other syntax constructs are handled analogously.

The example `let%op mlp_layer ~label ~hid_dim () x = relu ({ w } * x + { b; o = [ hid_dim ] })` also illustrates providing an additional string list to populate labels: `label` must be of type `string list` (see [The `label` parameter](#the-label-parameter) for which tensors take it).

### Label from function argument

When the function directly under `%op` has no unit parameter `()`, the resulting (primary) tensor's label also incorporates the labels of its arguments: in `let%op scaled ~gamma x = gamma *. x`, the result's label includes the labels of the applied `gamma` and `x` via `?node_label:Ir.Tnode.Label.t` (which `Tensor.op_fun` carries immediately after `?label:string list`). Because `?node_label` is optional, code that merely *applies* an operation or `Tensor.op_fun` is unaffected. Code that *implements* the full `Tensor.op_fun` signature by hand -- such as a custom initializer passed to `TDSL.param ~param_init` or `Tensor.param ~t` (e.g., `fun ?label ?node_label ?top_down_prec ... () -> NTDSL.sub scaled one ?label ?node_label ... ()`), or a hand-written operator shadow used inside a no-`()` `%op` function -- must accept `?node_label` immediately after `?label` and forward it to the underlying constructor (or ignore it with `?node_label:_` when returning an already-constructed tensor). An unlabelled parameter is always such a label source. A labelled one is when `%op` sees evidence that it is a tensor: it is a direct operand of a tensor operator in the body (`gamma *. x`), or it is annotated (`~(gamma : Tensor.t)`, for a tensor the body only passes on). Any other labelled parameter is left alone and may be anything, e.g. `let%op scaled ~scale x = x *. !.scale` with a float `scale` (gh-ocannl-1885); so a labelled tensor that the body only hands to another function contributes its label only when annotated. An optional parameter (`?scale`, `?(stride = 2)`) is not a label source and may be anything (gh-ocannl-1787). If the function has a unit parameter `()`, like `mlp_layer` above, no tensor parameter is a label source: the label comes from the binding's name, followed by the `label` parameter before `()`, if present.

### The `label` parameter

A parameter with the label `label` -- `~label`, `?label` or `?(label = [ ... ])` -- is a `string list` that `%op` puts into the labels of the tensors the function creates per application (gh-ocannl-1987):

- Before a unit parameter, as in `let%op mlp_layer ~label ~hid_dim () x = ...`, it enriches the inline declarations, which are created at the `()` application: `mlp_layer ~label:[ "L1" ] ~hid_dim:3 ()` creates `w` and `b` labelled with `L1`. It also enriches the result's label after the binding's name: a result of `mlp_layer ~label:[ "L1" ] ~hid_dim:3 () x` has label `[ "relu"; "mlp_layer"; "L1" ]`. Tensor parameters contribute no labels. An omitted `?label` contributes nothing; `?(label = [ ... ])` contributes its default when omitted. A non-tensor `label` now expects a string-list argument even when there are no inline declarations; use `~label:_` to opt out of result labeling.
- Without a unit parameter, as in `let%op scaled ~label x = { gamma } *. x`, the inline declarations are created once, when the function is defined, where `label` is not bound; instead it enriches the result's label, at its position among the label sources of the previous section: the binding's name, then `label` and the tensor parameters' labels in parameter order. An omitted `?label` contributes nothing.

`label` is not otherwise reserved: a `~label` that is a tensor by the evidence of the previous section (an operand use, a `Tensor.t` annotation) is a tensor, and an optional one with that evidence (`?(label = fallback)` used as an operand) is left alone like any other optional parameter.

### The `binding_label` parameter: a core shared by several functions

The binding's name heads the result's label, so moving the body of two `%op` functions into one shared `%op` function would relabel their results with the shared function's name. A parameter labelled `binding_label` (a `string list`, `~binding_label` or `~(binding_label : string list)`) stands for the binding's name: the result's label is `binding_label` followed by the `label` parameter, where the binding's name would have been. Each caller passes its own name, so its results keep the labels they had (gh-ocannl-2802):

```ocaml
let%op pool_core ~binding_label ~stride () x = ... [@@ocannl.no_scheme]

let%op max_pool ~stride () =
  let pool = pool_core ~binding_label:[ "max_pool" ] ~stride () in
  fun x -> pool x
```

Only the result's label changes. Inline declarations never take the binding's name, so a core's `{ w }` is labelled by its `label` parameter alone, as in the function it came from. With a unit parameter, `binding_label` must come before `()`, where the result's label is fixed; after it (in the function the unit stage returns, too), `%op` refuses it, as it refuses a later parameter rebinding its name. Like `label`, it is not otherwise reserved: a `~binding_label` that is a tensor by the evidence of [Label from function argument](#label-from-function-argument) stays a tensor. Without a unit parameter, it heads the label sources of [Label from function argument](#label-from-function-argument) in the binding name's place. Mark such a core `[@@ocannl.no_scheme]` (see [Automatic shape schemes](#automatic-shape-schemes)): each caller's scheme already traces it, and its own would be a second trace of the same body. `Nn_blocks`' attention and max-pool blocks share their cores this way.

### Parameters that need a unit parameter, or a label

Two uses of a parameter cannot work where a new user is likely to write them, and `%op` refuses them with an error naming the fix (gh-ocannl-1987):

- An inline declaration field that names a parameter bound after the declaration is created: `let%op layer ~hid_dim x = ({ w } * x) + { b; o = [ hid_dim ] }` creates `b` once, at definition, where `hid_dim` is not bound. Give the function a unit parameter, with the configuration before it: `let%op layer ~hid_dim () x = ...`. The same holds for a parameter after the `()`, for the parameters of a function nested in the body, and for any name the body binds -- a `let`, a `match` or `function` case, a `for` loop (gh-ocannl-2058): `let%op layer ~dims () x = let n = List.length dims in x + { b; o = [ n ] }` creates `b` above the `let`. Bind the name before the unit parameter, or outside `%op`. A body binding that shadows a parameter bound before the `()` (`let n = [%oc n + 1] in ... { b; o = [ n ] }`) is refused too: the lifted declaration would silently read the parameter.
- An unlabelled parameter that the body uses as an integer or a float -- a stride or dilation in a literal einsum spec (`"stride*o+k"`) of an operator or of a named form (`einsum "stride*o<+k; k => o" x w`, gh-ocannl-2060), the operand of a [number embedding](#einsum-gotchas-and-idioms) `!.`, `!..` or `!%`, the exponent of `**.`, the argument of `Float.of_int`, `float_of_int` or `Int.to_float` (spelled so): an unlabelled parameter is taken for a tensor, both as a label source and as an argument of the function's [shape scheme](#automatic-shape-schemes). Label it (`~stride`) or bind it before a unit parameter. An operator that the definition binds itself does not count. Other non-tensor uses of an unlabelled parameter are not detected and remain type errors at the use.

### Configuring inline declarations: inline output dimensions, initial values

In the `%op` syntax, inline declarations use record syntax with additional fields to configure the tensor:

- **Basic declaration with default initialization**: `{ tensor_name }` uses OCaml's punning syntax and defaults to uniform random initialization
- **Declaration with value initialization**: `{ tensor_name = value }` where value can be:
  - A scalar: `{ x = 5.0 }` or `{ y = 42 }`, or one computed in OCaml, embedded with `!.` (a float) or `!..` (an integer): `{ x = !. scale }`, `{ y = !.. n }`
  - A list/array: `{ weights = [1.0; 2.0; 3.0] }`
  - An initialization function: `{ z = uniform () }`
- **Declaration with dimensions**: Additional fields specify tensor dimensions:
  - `output_dims` or shorthand `o`: `{ b; output_dims = [ hid_dim ] }` or `{ b; o = [ hid_dim ] }`
  - `input_dims` or shorthand `i`: `{ w; i = [ 3 ]; o = [ 4 ] }`
  - `batch_dims` or shorthand `b`: for batch dimensions (rarely used in `%op`)

A very simple example from [micrograd_demo: Micrograd README basic example](../test/operations/micrograd_demo_logging.ml):

```ocaml
  let%op c = { a = [ -4 ] } + { b = [ 2 ] } in
  ...
```

How does it relate to `let%op c = { a = -4 } + { b = 2 } in ...`? Without brackets, the number is used to initialize all cells of the tensor value, and shape inference decides the shape of the tensor. With brackets, the bracketing specifies both all the cells and the exact shape of the tensor.

### Need to lift the applications of configuration arguments (up to the unit parameter)

If you recall, inline declared param tensors get lifted out of functions to be defined at the point of a unit `()` parameter. Our example `let%op mlp_layer ~label ~hid_dim () x = relu ({ w } * x + { b; o = [ hid_dim ] })` translates as:

```ocaml
let mlp_layer ~label ~hid_dim () =
  let w = TDSL.param ~more_label:label "w" () 
  and b = TDSL.param ~more_label:label ~output_dims:[ hid_dim ] "b" () in
  fun x -> TDSL.O.(relu (w * x + b))
```

For this to work properly, when employing such network blocks, their params also need to be introduced at the right moment. At one point, we tried to do this automatically by the `%op` syntax, but that was confusing to use. So you need to ensure scoping manually. Consider:

```ocaml
(* FIXME: this is wrong! Doesn't bind the parameters at the right place. *)
let%op three_layer_perceptron ~label ~dim1 ~dim2 ~dim3 () x =
  mlp_layer ~label:[ "L3" ] ~hid_dim:dim3 ()
    (mlp_layer ~label:[ "L2" ] ~hid_dim:dim2 ()
       (mlp_layer ~label:[ "L1" ] ~hid_dim:dim1 () x))
```

This example would work if we used direct inline definitions, but it does not work when the definitions are indirectly in the functions called. We need to write instead:

```ocaml
let three_layer_perceptron ~label ~dim1 ~dim2 ~dim3 () =
  let layer3 = mlp_layer ~label:[ "L3" ] ~hid_dim:dim3 ()
  and layer2 = mlp_layer ~label:[ "L2" ] ~hid_dim:dim2 ()
  and layer1 = mlp_layer ~label:[ "L1" ] ~hid_dim:dim1 () in
  fun x -> layer3 (layer2 (layer1 x))
```

The manual approach naturally extends to programmatic network architectures:

```ocaml
let mlp ~label ~hid_dims () =
  let layers =
    List.mapi hid_dims ~f:(fun i hid_dim ->
        mlp_layer ~label:[ "L" ^ Int.to_string i ] ~hid_dim ())
  in
  fun x -> List.fold layers ~init:x ~f:(fun x layer -> layer x)
```

### Automatic shape schemes

A `%op` function gets a *shape scheme* automatically (gh-ocannl-1751), on top of the explicit layer `Tensor.Scheme` (gh-ocannl-404, see [shape inference](shape_inference.md#shape-schemes)), in *checking mode*:

- **When it is traced.** The closure built at the `()` application traces the scheme of the function it returns, after the closure's inline `{ w }` parameters exist, so their dimensions are fixed in the scheme and everything the function creates is fresh per application. `block conf ()` gets one scheme per closure: a later `block conf' ()` traces its own. A function without a `()` stage (`let%op gelu x = ...`) is traced at its first application instead: tracing it at the definition would run at module initialization.
- **What an application does.** It checks the scheme against its arguments' shapes, in a window that is always rewound, then runs the body, which builds and registers the graph as it always has. The scheme only checks; it never replaces the body's own registration, which would not be cheaper ([shape inference](shape_inference.md#what-schemes-buy-measured)). Because the body always runs, automatic schemes are unaffected by explicit `Tensor.Scheme.instantiate` skipping projection-time refusals: they get the body's inline verdict at closure (gh-ocannl-2020, [shape inference](shape_inference.md#shape-schemes)).
- **What it reports.** A shape error that does not depend on the arguments raises when the closure is built, as `tracing the shape scheme <function>: ...`, or `tracing the shape scheme <function> in the %op application at <file>:<line>: ...` when constructed inside a `%op` application (gh-ocannl-2164). A function without `()` reports its trace error at its first application in the same form. One that does raises at the application, before the body runs, as `applying the shape scheme <function> to <arguments>: ...`. Where the application is evaluated inside a function application written in `%op` code, the message names the innermost such: `applying the shape scheme <function> to <arguments> in the %op application at <file>:<line>: ...` (gh-ocannl-2007). The expansion runs each such application (any but the DSL's operators and the named einsum forms that spell them, such as `einsum1`) under `Tensor.Scheme.For_ppx.at_site Stdlib.__POS__`, so in the usual `let%op logits = model x` the line is the application's own; an application reached from it through a function written outside `%op` names the `%op` application it is inside. An application written in plain OCaml, outside any `%op` application, names no site: OCaml gives a function no caller location. An explicit `Tensor.Scheme.instantiate ~here:[%here]` names `at <file>:<line>`; [`scheme_application_site.ml`](../test/operations/scheme_application_site.ml) pins each case. Printed (`Printexc.to_string`, as the toplevel prints it), the error lists the conflicting sizes, the failed constraint and the tensors it relates, with their axis kinds; the variables, and the tensors of the trace, are named by first appearance rather than by their reserved-range ids (`Shape.error_to_string_hum`; `shape_error_full_sexp=true` prints the raw constraint sexp).

To see the scheme a closure uses, build it under `Tensor.Scheme.traced_by`, which returns the schemes the closures built while it ran traced -- the ones their applications are checked against -- and print one with `Tensor.Scheme.to_string` (gh-ocannl-1801). A scheme's results are what the traced body returns: a tensor it made (or a copy of its record) or one of its arguments, or a tuple of them; any other value leaves the scheme without results, printed `_`. The checks relate the arguments only. `Tensor.Scheme.check_definition` returns the schemes of its trial the same way, and [`nn_blocks_definitions.expected`](../test/operations/nn_blocks_definitions.expected) prints those of every schemed `Nn_blocks` block, an inventory of the library's block signatures. `Tensor.Scheme.trace` traces a function explicitly, again. The newcomer tutorial [Reusable Tensor Programs](tensors_and_contexts.md#reusable-tensor-programs) prints one, shows both kinds of report, and recovers a REPL session from a failed construction.

**Which functions qualify.** The returned function -- right after `()`, or the function a unit body ends in, through `let`, `;` and `let open`, as in `Nn_blocks.mlp` -- must take only tensors, or optional tensors. The ppx has no types, so it decides syntactically:

- an unlabelled variable parameter is a tensor (the convention above);
- a parameter annotated `(x : Tensor.t)`, labelled or not, is a tensor;
- a labelled `~x` is a tensor also when `x` occurs directly as an operand of a tensor operation (an einsum or concatenation, `+`, `*`, `*.`, `relu`, ...) and is never rebound in the body;
- a parameter annotated `~(x : Tensor.t option)`, `?(x : Tensor.t option)` or `(x : Tensor.t option)` is an *option-valued* tensor (gh-ocannl-1792);
- any other optional or defaulted parameter, and any other pattern, is not.

The annotations are type-checked: by OCaml at the parameter, and again by the expansion, which passes the arguments to the scheme as `Tensor.t` values. A parameter that is only passed on (`fun ~train_step x -> bn ~train_step x`) gives the ppx no evidence, so annotate it.

**Option-valued tensors: one scheme per presence pattern.** A function with option-valued tensor parameters gets one scheme per *presence pattern*, meaning which of them are `Some`: at most 2^k for k such parameters. Each is traced, checked and refused on its own, under the label `<function> [p, no q]`. This is how `nn_blocks` schemes the train/eval switch. `~(train_step : Tensor.t option)` is the training step counter as a tensor (`Some !@step_n` trains, `None` evaluates), so `dropout`, `multi_head_attention ... () ~train_step ?mask x`, the transformer blocks and the batch norms get a training scheme and an evaluation scheme (four for attention, with and without a mask). The closure built at `()` traces every pattern, so an error in a variant that does not depend on the arguments -- a training-only one too -- raises when the closure is built, naming the variant. A function without a `()` stage traces every pattern at its first application. After a session reset each pattern re-traces at its own next application. The traces cost 2^k body runs per closure; opt out if that is too many.

A function with a parameter that is not a tensor -- `fun ~train_step x` with `train_step` unannotated, a callback, a configuration value -- stays unschemed, and expands exactly as before: its parameter's value does not exist yet when the closure is built, and the body may branch on it. So do `let%op rec` and `function`-case bodies. An unlabelled parameter that is not a tensor, against the convention, is a compile error; opt out.

**Nested applications.** A checked application vouches for the applications in its body (gh-ocannl-1814): its scheme holds their constraints, so they run without a check of their own, and an argument error in one is reported by the outer check, naming the outer function. A function's first application still traces its other presence patterns, which that scheme does not hold. Under an opted-out or refused function, nothing vouches for them and they are checked as usual. That is why the `nn_blocks` stacks (`transformer_encoder`, `transformer_decoder`, `decoder_only`) are schemed like their layers: an application is one check, whose scheme gives the whole model's signature, for [a trace per presence pattern, each a fraction of one build](shape_inference.md#what-schemes-buy-measured). `sokoban_cnn` and `mobile_cnn` are schemed the same way.

**Refused traces degrade, with a warning.** A function whose trace a scheme cannot carry -- `Shape.set_dim` or the like on a capture reference made outside it, forcing dims or projections, a body that cannot run on tracers -- stays unschemed, once the trace's rewind succeeded. It is a valid function, and its applications report what they always reported. The refusal is printed to stderr once per function and reason in a session (`OCANNL warning: the shape scheme of <function> was refused ...`, reset by `Tensor.unsafe_reinitialize`), with the reason rendered as a shape error is. Opting out, `op_shape_schemes=off`, and a closure built inside another function's trace (built again, and traced, when that function is applied) print nothing.

A capture reference made outside the function -- at its `()` stage, say, and passed to an operation's `~capture_dims` in the returned function -- is no refusal (gh-ocannl-1791): it is an input of the scheme, related at each application to what earlier applications bound it to, so an application conflicting with them is refused at that application, before the body runs.

Random draws in the body are no refusal either (gh-ocannl-1890), default-initialized `{ w }` declarations included: the scheme checks the shapes around a draw, and the body's own registration sizes it. Only the explicit `Tensor.Scheme.instantiate`, which has no body to run, refuses a scheme with draws.

**Side effects.** The trace runs the body once more per closure (once per presence pattern with option-valued tensors). Under the rewind it leaves no shape state, no tensor and no session id behind (traces and checks allocate tensor ids and shape-variable ids from reserved ranges, so printed ids and shapes, compilation choices, generated code and random draws are the same with or without schemes; node uids come from the one session counter, so the trace's discarded nodes shift later uids, which nothing but node identity and a few uid-spelled identifiers -- MMA fragment registers, `recompute_<uid>` routine names -- reads, gh-ocannl-2053), but OCaml side effects of the body (a counter, a print) happen.

**Opting out.** `[@@ocannl.no_scheme]` on the binding, or `[@ocannl.no_scheme]` on a `fun` expression, leaves a function unschemed: for a body whose constraints depend on something other than its closure and its arguments' shapes (mutable state, say), or whose side effects must run exactly once per application. The configuration key `op_shape_schemes=off` switches the schemes off for the whole process.

#### Checking a definition early

A block's `()` trace reports an argument-independent error only when the closure is built. To catch it at the definition, apply the definition to a trial or default configuration with `Tensor.Scheme.check_definition`, which runs the trial in a window that is always rewound and allocates no session id, and names the definition in its error:

```ocaml doc-check=op_schemes_check_definition
open Ocannl.Nn_blocks.DSL_modules

let%op block ~hid_dim () x = relu (({ w } * x) + { b = 0.; o = [ hid_dim ] })
let () = ignore (Tensor.Scheme.check_definition ~name:"block" (fun () -> ignore (block ~hid_dim:8 ())))
```

It catches the errors that hold for every configuration, and the configuration-dependent ones of the trial configuration only; it costs one trace (and the trial's construction) at program start. Prefer it to a bare `let _ = block conf ()`, which leaves the trial's parameters registered in the session. It traces every presence pattern of the closures the trial builds at `()`, so a training-only error is caught too. It does not reach the functions that stay unschemed, beyond the sub-blocks their trial builds, nor a function without a `()` stage that the trial only builds (that one traces at its first application). `lib/nn_blocks.ml` does not run it at load time; `test/operations/nn_blocks_definitions` runs it over every schemed block.

## The syntax extension %%extend_dsls

This syntax extension creates a module `DSL_modules` with the same submodules as `Operation.DSL_modules`. It removes the boilerplate associated with introducing new operators into the modules `TDSL`, `NTDSL` and their `O` submodules. The payload (i.e. content) of `%%extend_dsls` must be non-recursive let-bindings. They are parsed using a slight variant of the `%op` syntax, and are inserted into the DSL modules. The identifiers of the root operator functions of the definitions, if unqualified, are prefixed with the appropriate module, similarly to the behavior of inline definitions. (A name that the definition binds itself is not prefixed, see below.) Initialization expressions remain forward-only. Each generated `O` wrapper accepts `?label` and `?node_label` (immediately after `?label`, matching `Tensor.op_fun`) and forwards both to the outer `TDSL`/`NTDSL` binding; a binding inside `%%extend_dsls` that explicitly returns a `fun ?label ... () -> ...` closure must therefore also take `?node_label` after `?label`.

A name that the definition binds itself is not prefixed: where it heads the definition's result, it is called as written, with or without a type constraint (gh-ocannl-3212). In `let f a b = let add a b = NTDSL.sub a b in add a b` the result is the difference, and in `let g ~add a b = add a b` it is what the argument `~add` computes. The binders and the forms that the result is followed through are those of an [inline initializer](#implementation-strategy-for-the-initialization-syntax), with the definition's own parameters among the binders. A definition is not recursive, so it does not bind its own name: in `let mul a b = mul a b` the call is the DSL's `mul`. Nor is another definition of the same `%%extend_dsls` in scope: `TDSL` and `NTDSL` are the modules from before the extension throughout.

An `open` of the `O` module of a `TDSL` or `NTDSL` around the result, spelled so, gives the prefix in place of the module being extended, and the innermost one decides, as in `%op` (gh-ocannl-3272). In `let f x = NTDSL.O.(x **. 2.0)` the extended `TDSL`'s `f` takes no gradient either, and with `TDSL.O` the extended `NTDSL`'s `f` takes one. A function that the opened DSL lacks is an unbound name there, also where the extended DSL has it. An inline initializer is always prefixed with `NTDSL`, as it is forward-only.

Not covered, as for an initializer:

- Any other `open` inside the definition. The names it brings in are not visible to the syntax extension, so a function that would be prefixed without the `open` still is: write `M.add a b`. If the definition also binds `add` outside the `open`, the call is left as written and OCaml resolves it.
- Calls that are not the definition's result, such as an operand or the right-hand side of a binding. They are never prefixed, but follow [the rule for the rest of a `%op` body](#operators-that-the-definition-binds-itself): a local `**.` is called as written, and a local function named like a primitive operation (`add`, `relu`) must accept `?label` there.
- An application written with `@@`, which is a compile error: apply the function directly. So is one with `|>`, unless each result of its function is a name that the definition binds, bare or applied: `a |> sub b`, or `a |> if flag then sub b else add b` where both are bound (gh-ocannl-3218).
- The arms of a `match` or `try`: unlike those of an initializer they are not prefixed, so write `NTDSL.uniform ()` there.
- The symbols of the einsum operators, `a ++ "i => i"`, as the definition's result, which are compile errors: call the function, `einsum1 "i => i" a`.

The DSL modules expose the value `grad_spec` that can be useful for defining operators via a "scheme" function. See the example using the `box_muller` helper at the beginning of `lib/nn_blocks.ml`. The definitions there use the `%oc` escape extension to avoid the prefixing mentioned above.

## Implementation details

### The hard-coded to-the-power-of operator

OCANNL has a built-in numerical binary operation to-power-of: `Ops.ToPowOf`. As part of assignments, the corresponding operator is `**`. Here is the full definition of the to-power-of tensor operation from [Operation](../tensor/operation.ml):

```ocaml
let rec pointpow ?(label : string list = []) ~grad_spec p t1 : Tensor.t =
  let module NTDSL = struct
    include Initial_NTDSL

    module O = struct
      include NDO_without_pow

      let ( **. ) ?label base exp = pointpow ?label ~grad_spec:Tensor.Prohibit_grad exp base
    end
  end in
  let p_t = NTDSL.number p in
  let%cd op_asn ~t ~t1 ~t2 ~projections = v =: v1 ** v2 ~projections in
  let%cd grad_asn =
    if Tensor.is_prohibit_grad grad_spec then fun ~v:_ ~g:_ ~t1:_ ~t2:_ ~projections:_ -> Asgns.Noop
    else if Float.equal p 2.0 then fun ~v:_ ~g ~t1 ~t2:_ ~projections -> g1 =+ p_t *. t1 * g
    else if Float.equal p 1.0 then fun ~v:_ ~g ~t1 ~t2:_ ~projections -> g1 =+ g
    else fun ~v:_ ~g ~t1 ~t2:_ ~projections -> g1 =+ p_t *. (t1 **. (p -. 1.)) * g
  in
  Tensor.binop ~label:("**." :: label) ~compose_op:Pointwise_bin ~op_asn ~grad_asn ~grad_spec t1 p_t
```

On the `Tensor` level, this is implemented as a binary tensor operation, but it is exposed as a unary tensor operation! To avoid the complexities of propagating gradient into the exponent, `Operation.pointpow` is implemented as a function of only one tensor, the exponent is a number. The `%cd` syntax uses `NTDSL.O.( **. )`, and pointwise power in `%op` uses the active DSL; both follow an `open` of a DSL's `O`, as the einsum operators do. A `%op` definition can also [bind `**.` itself](#operators-that-the-definition-binds-itself). In `%extend_dsls`, the NTDSL variant therefore produces powers without gradients. An exponent is an OCaml float expression, and a bare integer literal is converted to a float. A whole-exponent escape such as `x **. [%oc Float.of_int !n]` also supplies an OCaml float.

### Intricacies of the syntax extension %cd

The syntax `%cd` translator needs to accomplish more than a context-free conversion of a concise notation to an `Assignments.comp` data-type. In particular:

- It needs to keep track if `~projections` is in scope, and it needs to collect the information about an assignment to properly transofm the projections from the scope into the projections valid for the particular assignment.
- Whenever the parsed notation uses tensors whose value nodes have not been computed yet, the translator needs to include the "forward" code of the tensors among the generated assignments. Typically this is required for embedded tensor expressions, which create new tensors. The translator puts the forward code in sequence just prior to the assignment that made use of the created tensor. The translator includes the forward code of tensors that are "forward roots" at the time the assigments are constructed (using `Tensor.is_fwd_root`). A sequence of statements is constructed in source order, so the first statement that uses a forward-root tensor carries its forward code, and the statements after it read the computed value; an explicit `t.forward` should come before the statements that use `t`.
- For inline declarations of tensors, the translator needs to pick the right other tensor, if any, to enrich the label information of the created tensor. Mechanisms:
  - Prefer tensors from identifiers (or field dereferences), since labels of tensor expressions (creating new tensors) will typically be overly verbose.
  - Filter out escaping variables (identifiers coming from nested function parameters).
  - Filter out the declared tensor itself (gh-ocannl-2056). `{ x } =: x + 1` reads the tensor it declares, which the declaration's non-recursive `let` has not bound yet where the label is computed, so `x` labels by its name alone; in `{ x } =: x + y`, `y` provides the label.
  - Filter out embedded tensor expressions. In principle we could use them -- we already introduce local bindings to avoid recomputing the expressions -- but this would need pulling out these bindings together with the inline definition and does not seem worth the benefit.
  - When one inline declaration uses another inline declaration on its right-hand-side, recall the other declaration's label-enriching-tensor and use it directly.
- The argument slots in `Assignments.Accum_binop` and `Assignments.Accum_unop` can be either regular tensor nodes, or merge buffers of tensor nodes. The translator needs to determine that.
- When a tensor expression is used to create a new tensor, the translator lifts the expression into a let-binding, to be able to refer to the (same) tensor more than once. The created tensor is referred to at least twice: at its use site, and to include its forward code among the assignments.

### Embedded nodes

In fact, the syntax `%cd` produces `Assignments.comp` values:

```ocaml
type comp = {
  asgns : t;
  embedded_nodes : Set.M(Tnode).t;
}
```

The tensor nodes that are in `asgns` but not in `embedded_nodes`, and are on-device, must already be present in contexts with which the computation is linked. Such non-embedded nodes can be seen as inputs to the computation -- except that for `backprop` code of a tensor, they are actually the outputs! Embedded nodes are closely related to _rootness_ -- when a node has not been used in the code of another tensor, it is a root (a forward root for value nodes and a backprop root for grad nodes). `embedded_nodes` were roots the first time they were used in `asgns`. Parameters, as created by `Tensor.param`, are not embedded in the code that uses them and thus will not be in `embedded_nodes` of the forward and backprop code over the parameters; however, they will constitute the `embedded_nodes` of the `Tensor.init_params` code.
