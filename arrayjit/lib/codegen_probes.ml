open Base
open C_syntax_intf
open C_identifiers

(* The names a blend binds its arms to, in its own block, so an inner blend shadows an outer one's
   and no arm can mention them. *)
let blend_local_a = "ocannl_sel_a__"

(** The two [Blend_over_locals] renderings, shared by [C_syntax.pp_scalar_op] and
    {!operand_conditionality_violations} so the checked text is the emitted one: an
    immediately-invoked lambda capturing by reference ([[&]() { ... }()]) that binds the arms to
    [decl] locals, in order, then returns the dialect's own short-circuiting spelling over the
    names. A [Where] binds both arms, a gate ([Relu_gate], [Satur01_gate]) its gated operand -- its
    other arm is the spelling's own constant. The first binding's declaration shares the opening
    line, as cc's blend does, so a reader of the emitted text finds a blend's block by its opening
    line. *)
module Over_locals = struct
  let blend_local_b = "ocannl_sel_b__"

  let wrap ~wrap ~decl bindings body =
    let open PPrint in
    let binding (name, value) =
      string decl ^^ space ^^ string name ^^ string " =" ^^ nest 2 (break 1 ^^ value) ^^ string ";"
    in
    let open_tok, ret_tok, close_tok =
      match wrap with
      | `Stmt_expr -> ("({ ", "", "; })")
      | `Lambda -> ("[&]() { ", "return ", "; }()")
    in
    group
      (string open_tok
      ^^ separate (break 1) (List.map bindings ~f:binding)
      ^^ break 1 ^^ string ret_tok ^^ body ^^ string close_tok)

  let blend_where ~wrap:wrapper ~decl ~ternop_syntax prec cond a b =
    let open PPrint in
    wrap ~wrap:wrapper ~decl
      [ (blend_local_a, a); (blend_local_b, b) ]
      (ternop_syntax prec Ops.Where cond (string blend_local_a) (string blend_local_b))

  let blend_gate ~wrap:wrapper ~decl ~binop_syntax prec op cond v =
    wrap ~wrap:wrapper ~decl
      [ (blend_local_a, v) ]
      (binop_syntax prec op cond (PPrint.string blend_local_a))
end

(** What a backend's operator renderings actually emit, checked against the operand-evaluation
    contract they are supposed to implement ({!Ops.binop_conditionality} /
    {!Ops.ternop_conditionality}) -- returns one message per disagreement, [[]] when they agree
    (gh-ocannl-582).

    The classifier is what {!Low_level.affine_accesses} and both {!Cost_model} walks consume, and
    the renderers are the ground truth it describes; checking rather than consulting is deliberate,
    since a renderer cannot ask "am I allowed to short-circuit here" -- it either emits a
    conditional or it does not. Each operator is rendered over distinguishable placeholder operands
    at every precision, and the emitted text is read for the only C-family constructs that can skip
    an operand: [?:], [&&] and [||]. The check counts first-operand tokens in the emitted expression
    only. It does not expand macros or inline helper bodies. So:

    - a projection ([Only_first] / [Only_second]) must not mention its discarded operand -- every
      backend rejects one outright, which satisfies this trivially, and
      {!C_syntax.C_syntax.pp_scalar} emits the selected operand alone before [binop_syntax] is ever
      reached;
    - [Both_operands] / [Gated_second] must render their first operand exactly once;
    - [Gated_second] must place one of those constructs before its second operand;
    - [Both_operands] / [All_three] must emit none of them anywhere -- an [Ops.Max] spelled
      [(a > b ? a : b)] would evaluate [a] twice and [b] conditionally, and the cost model's floor
      would keep charging both;
    - [Cond_and_one_arm] must put its arms on the two sides of a [?:] alternative, which is what
      rules out MSL's [select] (a call: it evaluates both arms, so a range guard lowered to [Where]
      would still perform its out-of-range read).

    The operator sweep is [Ops]' derived enumeration, so an operator added to {!Ops.binop} or
    {!Ops.ternop} is checked here without anyone remembering to list it. A (precision, operator)
    pair the backend refuses ({!dialect_probe}) contributes nothing. *)
let operand_conditionality_violations ~ternop_syntax ~binop_syntax ~select_blend_syntax =
  let violations = ref [] in
  let report what msg = violations := Printf.sprintf "%s: %s" what msg :: !violations in
  let a1 = PPrint.string "$1" and a2 = PPrint.string "$2" and a3 = PPrint.string "$3" in
  let render f =
    dialect_probe (fun () ->
        let buf = Buffer.create 256 in
        (* A width no rendering reaches keeps the placeholders off line boundaries. *)
        PPrint.ToBuffer.pretty 1.0 1_000_000 buf (f ());
        Buffer.contents buf)
  in
  let at s ph = String.substr_index s ~pattern:ph in
  let gated_in s =
    String.exists s ~f:(Char.equal '?')
    || String.is_substring s ~substring:"&&"
    || String.is_substring s ~substring:"||"
  in
  let gated_before s pos = gated_in (String.prefix s pos) in
  List.iter all_precs ~f:(fun prec ->
      let at_prec op_name = Printf.sprintf "%s at %s" op_name (Ops.prec_string prec) in
      List.iter Ops.all_of_binop ~f:(fun op ->
          match render (fun () -> binop_syntax prec op a1 a2) with
          | None -> ()
          | Some s -> (
              let what = at_prec (Ops.binop_cd_fallback_syntax op) in
              let i1 = at s "$1" and i2 = at s "$2" in
              match Ops.binop_conditionality op with
              | Ops.Only_first ->
                  if Option.is_some i2 then
                    report what
                      "classified as a projection onto the first operand, but the rendering \
                       mentions the second"
              | Ops.Only_second ->
                  if Option.is_some i1 then
                    report what
                      "classified as a projection onto the second operand, but the rendering \
                       mentions the first"
              | (Ops.Both_operands | Ops.Gated_second) as cond -> (
                  (if Option.is_none i1 then report what "the first operand is not rendered"
                   else
                     let uses =
                       List.length (String.substr_index_all s ~may_overlap:false ~pattern:"$1")
                     in
                     if uses <> 1 then
                       report what
                         (Printf.sprintf "first operand occurs %d times, expected one" uses));
                  match (cond, i2) with
                  | _, None -> report what "the second operand is not rendered"
                  | Ops.Gated_second, Some i2 ->
                      if not (gated_before s i2) then
                        report what
                          "classified as gating its second operand, but the rendering reaches it \
                           without a [?], [&&] or [||]"
                  | _, Some _ ->
                      if gated_in s then
                        report what
                          "classified as always evaluating both operands, but the rendering \
                           short-circuits ([?], [&&] or [||])")));
      List.iter Ops.all_of_ternop ~f:(fun op ->
          match render (fun () -> ternop_syntax prec op a1 a2 a3) with
          | None -> ()
          | Some s -> (
              let what = at_prec (Ops.ternop_cd_syntax op) in
              match (at s "$1", at s "$2", at s "$3") with
              | None, _, _ | _, None, _ | _, _, None -> report what "not every operand is rendered"
              | Some _, Some i2, Some i3 -> (
                  match Ops.ternop_conditionality op with
                  | Ops.All_three ->
                      if gated_in s then
                        report what
                          "classified as always evaluating all three operands, but the rendering \
                           short-circuits ([?], [&&] or [||])"
                  | Ops.Cond_and_one_arm ->
                      if not (gated_before s i2) then
                        report what
                          "classified as evaluating one arm, but the rendering reaches the first \
                           arm without a [?]";
                      if
                        i3 <= i2
                        || not
                             (String.is_substring
                                (String.sub s ~pos:i2 ~len:(i3 - i2))
                                ~substring:":")
                      then
                        report what
                          "classified as evaluating one arm, but its arms are not the two sides of \
                           a [?:] alternative -- a call form (MSL's [select]) evaluates both")));
      (* gh-ocannl-1622: the blend is the one rendering that must evaluate both arms
         unconditionally: each arm is rendered before any construct that could skip it. (The
         selection itself may be a [?:] -- over values already computed, it skips nothing.) *)
      let check_blend what f ~arms =
        match render f with
        | None -> ()
        | Some s -> (
            match (at s "$1", List.map arms ~f:(at s)) with
            | None, _ -> report what "not every operand is rendered"
            | Some _, positions when List.exists positions ~f:Option.is_none ->
                report what "not every operand is rendered"
            | Some _, positions ->
                let last =
                  List.fold positions ~init:0 ~f:(fun m p -> Int.max m (Option.value_exn p))
                in
                if gated_before s last then
                  report what
                    "must evaluate both arms unconditionally, but the rendering reaches an arm \
                     after a [?], [&&] or [||]")
      in
      match select_blend_syntax prec with
      | None -> ()
      | Some (Blend_truth blend) ->
          check_blend (at_prec "select blend") (fun () -> blend a1 a2 a3) ~arms:[ "$2"; "$3" ]
      | Some (Blend_over_locals { decl; wrap }) ->
          check_blend
            (at_prec "select blend over a where")
            (fun () -> Over_locals.blend_where ~wrap ~decl ~ternop_syntax prec a1 a2 a3)
            ~arms:[ "$2"; "$3" ];
          List.iter [ Ops.Relu_gate; Ops.Satur01_gate ] ~f:(fun op ->
              check_blend
                (at_prec ("select blend over " ^ Ops.binop_cd_fallback_syntax op))
                (fun () -> Over_locals.blend_gate ~wrap ~decl ~binop_syntax prec op a1 a2)
                ~arms:[ "$2" ]));
  List.rev !violations

(** Builtin parameter guards (gh-ocannl-1768): a check that every builtin call a kernel makes passes
    each argument at a type the parameter holds without narrowing, enabled by the test seam
    {!Param_guards.with_guards}.

    A builtin's parameter type and the C type of the operand its call site passes were never
    compared: the call converts implicitly, and a conversion that changes the value rather than the
    representation is silent. That is how [half] reached [half_to_uint4x32] by VALUE on cc and Metal
    (gh-ocannl-1704: 1.5 became counter 1), while every test of the table fed it raw bits on both
    sides. Under the seam each function a kernel calls is shadowed, after every definition and
    before the kernel, by a function-like macro that passes each argument through a guard naming the
    parameter type read off the function's own definition. The guard is the C++ narrowing rule --
    the one MSL's own compiler applies to a braced initialization: floating to integer, integer to
    floating, a narrower floating type, or an integer type whose range does not hold the operand's
    all fail, while a type the parameter holds exactly (a promotion, a wider type) passes. In C it
    is a [_Static_assert] over [__typeof__] of the argument, which evaluates the argument once, and
    in the C++ dialects the braced initialization at the call site itself (preserving a literal's
    constant-expression exemption), plus a class-to-integer refusal for CUDA/HIP floating wrappers.
    The C guard remains type-based and has no constant exemption. A failing guard fails the kernel's
    compile, which is what [test/operations/op_table_compile] claims never happens to an in-domain
    arm.

    A definition the guard cannot read is left unguarded, with the reason {!parameter_types} gives:
    a macro (no parameter types), a template or an overload set (the compiler picks the parameter
    type per call), a definition with no function, or a parameter passed by pointer, reference or
    array. *)
module Param_guards = struct
  let is_ident c = Char.is_alphanum c || Char.equal c '_'

  (* The definition with its comments blanked out, so neither a commented-out signature nor a
     parenthesis in prose is read. *)
  let strip_comments s =
    let b = Bytes.of_string s in
    let n = String.length s in
    let blank i = if not (Char.equal s.[i] '\n') then Bytes.set b i ' ' in
    let rec go i =
      if i + 1 >= n then ()
      else if Char.equal s.[i] '/' && Char.equal s.[i + 1] '*' then block i
      else if Char.equal s.[i] '/' && Char.equal s.[i + 1] '/' then line i
      else go (i + 1)
    and block i =
      if i >= n then ()
      else if i + 1 < n && Char.equal s.[i] '*' && Char.equal s.[i + 1] '/' then (
        blank i;
        blank (i + 1);
        go (i + 2))
      else (
        blank i;
        block (i + 1))
    and line i =
      if i >= n || Char.equal s.[i] '\n' then go i
      else (
        blank i;
        line (i + 1))
    in
    go 0;
    Bytes.to_string b

  let words s =
    String.split_on_chars s ~on:[ ' '; '\t'; '\n'; '\r' ]
    |> List.filter ~f:(fun w -> not (String.is_empty w))

  let normalize s = String.concat ~sep:" " (words s)

  (* The text of the line holding position [i], up to [i]. *)
  let line_prefix s i =
    let start =
      match String.rindex_from s (max 0 (i - 1)) '\n' with Some j when i > 0 -> j + 1 | _ -> 0
    in
    String.sub s ~pos:start ~len:(i - start)

  (* The position just past the parenthesis closing the one at [i], if any. *)
  let close_paren s i =
    let n = String.length s in
    let rec go j depth =
      if j >= n then None
      else
        match s.[j] with
        | '(' -> go (j + 1) (depth + 1)
        | ')' -> if depth = 1 then Some (j + 1) else go (j + 1) (depth - 1)
        | _ -> go (j + 1) depth
    in
    go i 0

  let split_top_commas s =
    let parts = ref [] and depth = ref 0 and start = ref 0 in
    String.iteri s ~f:(fun i c ->
        match c with
        | '(' | '<' | '[' | '{' -> Int.incr depth
        | ')' | '>' | ']' | '}' -> Int.decr depth
        | ',' when !depth = 0 ->
            parts := String.sub s ~pos:!start ~len:(i - !start) :: !parts;
            start := i + 1
        | _ -> ());
    List.rev (String.sub s ~pos:!start ~len:(String.length s - !start) :: !parts)

  let param_type param =
    let p = normalize param in
    if
      String.exists p ~f:(fun c -> Char.equal c '*' || Char.equal c '&' || Char.equal c '[')
      || String.is_substring p ~substring:"..."
    then Error "a parameter passed by pointer, reference or array"
    else
      match words p with
      | [] -> Error "an empty parameter"
      | [ ty ] -> Ok ty
      | ws -> Ok (String.concat ~sep:" " (List.drop_last_exn ws))

  let a_macro = "a macro"
  let not_a_function = "no function definition"

  let parameter_types ~key definition =
    let s = strip_comments definition in
    let n = String.length s and k = String.length key in
    let tokens = words (String.map s ~f:(fun c -> if is_ident c then c else ' ')) in
    if List.mem tokens "template" ~equal:String.equal then Error "a template"
    else
      let other = ref false in
      let rec scan i ~macro ~signatures =
        match String.substr_index s ~pattern:key ~pos:i with
        | None -> (macro, List.rev signatures)
        | Some j -> (
            let whole =
              (j = 0 || not (is_ident s.[j - 1])) && (j + k >= n || not (is_ident s.[j + k]))
            in
            let rec skip_ws p = if p < n && Char.is_whitespace s.[p] then skip_ws (p + 1) else p in
            let after = skip_ws (j + k) in
            if (not whole) || after >= n || not (Char.equal s.[after] '(') then
              scan (j + k) ~macro ~signatures
            else if String.is_prefix (String.lstrip (line_prefix s j)) ~prefix:"#" then
              scan (j + k) ~macro:true ~signatures
            else
              match close_paren s after with
              | None ->
                  other := true;
                  scan (j + k) ~macro ~signatures
              | Some past ->
                  let body = skip_ws past in
                  if body < n && Char.equal s.[body] '{' then
                    let params = String.sub s ~pos:(after + 1) ~len:(past - after - 2) in
                    scan past ~macro ~signatures:(normalize params :: signatures)
                  else (
                    other := true;
                    scan past ~macro ~signatures))
      in
      let macro, signatures = scan 0 ~macro:false ~signatures:[] in
      match List.dedup_and_sort signatures ~compare:String.compare with
      | [] when macro -> Error a_macro
      | [] when !other -> Error "a call or a declaration, but no definition the guard can read"
      | [] -> Error not_a_function
      | _ :: _ :: _ -> Error "an overload set, or definitions differing in their parameters"
      | [ params ] ->
          if String.equal params "" || String.equal params "void" then Ok []
          else
            let types = List.map (split_top_commas params) ~f:param_type in
            Result.all types

  (* The C types whose guard is the scalar narrowing rule; any other parameter type (a struct, a
     vector) must be the operand's type exactly. *)
  let scalar_words =
    [
      "const";
      "volatile";
      "signed";
      "unsigned";
      "char";
      "short";
      "int";
      "long";
      "float";
      "double";
      "_Float16";
      "_Bool";
      "bool";
      "HALF_T";
      "int8_t";
      "uint8_t";
      "int16_t";
      "uint16_t";
      "int32_t";
      "uint32_t";
      "int64_t";
      "uint64_t";
      "size_t";
    ]

  let is_scalar ty = List.for_all (words ty) ~f:(List.mem scalar_words ~equal:String.equal)

  let prelude = function
    | C_guards ->
        {|/* gh-ocannl-1768: builtin parameter guards. An argument passes when its type IS the
   parameter's, or when the parameter holds every value of it: C++'s narrowing rule. */
#define ocannl_pg_flt__(T) (__builtin_classify_type((T)0) == 8)
#define ocannl_pg_sgn__(T) ((T)-1 < (T)0)
#define ocannl_pg_holds__(A, P) \
  __builtin_choose_expr(ocannl_pg_flt__(A), ocannl_pg_flt__(P) && sizeof(A) <= sizeof(P), \
    __builtin_choose_expr(ocannl_pg_flt__(P), 0, \
      ocannl_pg_sgn__(A) == ocannl_pg_sgn__(P) ? sizeof(A) <= sizeof(P) \
        : !ocannl_pg_sgn__(A) && sizeof(A) < sizeof(P)))
#define ocannl_pg_scalar__(P, x, msg) ({ _Static_assert( \
  __builtin_types_compatible_p(__typeof__(x), P) || ocannl_pg_holds__(__typeof__(x), P), msg); (x); })
#define ocannl_pg_exact__(P, x, msg) ({ _Static_assert( \
  __builtin_types_compatible_p(__typeof__(x), P), msg); (x); })|}
    | Cxx_guards ->
        {|/* gh-ocannl-1768: builtin parameter guards. A braced initialization rejects a narrowing. */
#if defined(__METAL_VERSION__)
// MSL has native floating types, explicit reference address spaces and no inheritance.
// Its narrowing rule needs only the original expression at the initialization site.
template <typename P> using ocannl_param_metal_type__ = P;
#define ocannl_pg_cxx__(P, x) ocannl_param_metal_type__<P>{(x)}
#else
template <typename T> struct ocannl_pg_plain__ { using type = T; };
template <typename T> struct ocannl_pg_plain__<T&> : ocannl_pg_plain__<T> {};
template <typename T> struct ocannl_pg_plain__<T&&> : ocannl_pg_plain__<T> {};
template <typename T> struct ocannl_pg_integer__ { static constexpr bool value = false; };
#define ocannl_pg_integer_decl__(T) \
  template <> struct ocannl_pg_integer__<T> { static constexpr bool value = true; };
ocannl_pg_integer_decl__(bool)
ocannl_pg_integer_decl__(char)
ocannl_pg_integer_decl__(signed char)
ocannl_pg_integer_decl__(unsigned char)
ocannl_pg_integer_decl__(short)
ocannl_pg_integer_decl__(unsigned short)
ocannl_pg_integer_decl__(int)
ocannl_pg_integer_decl__(unsigned int)
ocannl_pg_integer_decl__(long)
ocannl_pg_integer_decl__(unsigned long)
ocannl_pg_integer_decl__(long long)
ocannl_pg_integer_decl__(unsigned long long)
#undef ocannl_pg_integer_decl__
template <typename T> struct ocannl_pg_integer__<const T> : ocannl_pg_integer__<T> {};
template <typename P, typename A> struct ocannl_pg_check__ {
  // Vendor float classes have integer conversion operators: list initialization alone accepts
  // half-by-VALUE into an integer. Require an explicit conversion for that boundary too.
  static_assert(!ocannl_pg_integer__<P>::value ||
                !__is_class(typename ocannl_pg_plain__<A>::type),
                "gh-ocannl-1768: a class operand converts by value to an integer parameter");
  using type = P;
};
template <typename P, typename A> using ocannl_param_type__ = typename ocannl_pg_check__<P, A>::type;
#define ocannl_pg_cxx__(P, x) ocannl_param_type__<P, decltype((x))>{(x)}
#endif|}

  let guard dialect ~key types =
    let args = List.mapi types ~f:(fun i _ -> Printf.sprintf "ocannl_pg_a%d__" i) in
    let guarded =
      List.mapi (List.zip_exn types args) ~f:(fun i (ty, a) ->
          match dialect with
          | C_guards ->
              Printf.sprintf
                "%s(%s, %s, \"gh-ocannl-1768: %s's parameter %d (%s) narrows its operand\")"
                (if is_scalar ty then "ocannl_pg_scalar__" else "ocannl_pg_exact__")
                ty a key (i + 1) ty
          | Cxx_guards -> Printf.sprintf "ocannl_pg_cxx__(%s, %s)" ty a)
    in
    Printf.sprintf "#define %s(%s) (%s)(%s)" key (String.concat ~sep:", " args) key
      (String.concat ~sep:", " guarded)

  let state : (bool * (string * string) list) option ref = ref None
  let count = Atomic.make 0

  let with_guards ?(guard = true) ?(overrides = []) f =
    let saved = !state in
    state := Some (guard, overrides);
    Exn.protect ~f ~finally:(fun () -> state := saved)

  let active () = !state
  let note_emitted k = ignore (Atomic.fetch_and_add count k : int)
  let emitted () = Atomic.get count
end

(* gh-ocannl-2117: scope collapse assumes that where [Low_level.typed_at ~prec v] holds, the text
   rendered for [v] at [prec] already has the type a local of [prec] is declared with, so the local
   converts nothing and dropping it is exact. Nothing but a compiler can see a rendered type (an
   overload, a literal's suffix, a [bool] from [!]), so under the seam every probed node asserts it
   at compile time. A probe evaluates its operand once and never converts it: in C the statement
   expression's local takes the initializer's own type, in C++ the template deduces it. *)
module Result_type_probes = struct
  type claim = prec:Ops.prec -> Low_level.scalar_t -> bool

  let call = "ocannl_result_type__"
  let marker = "gh-ocannl-2117 result type"

  let prelude = function
    | C_probes ->
        Printf.sprintf
          {|/* %s probes: evaluate x once; fail the compile unless its type is T. */
#define %s(T, msg, x) ({ __auto_type ocannl_rt_v__ = (x); _Static_assert( \
  __builtin_types_compatible_p(__typeof__(ocannl_rt_v__), T), msg); ocannl_rt_v__; })|}
          marker call
    | Cxx_probes qualifier ->
        Printf.sprintf
          {|/* %s probes: return x unconverted; fail the compile unless its type is T. */
template <typename A, typename B> struct ocannl_rt_same__ { enum { value = 0 }; };
template <typename A> struct ocannl_rt_same__<A, A> { enum { value = 1 }; };
template <typename T, typename A> %s A %s(A x) {
  static_assert(ocannl_rt_same__<T, A>::value, "%s: the value's type is not T");
  return x;
}|}
          marker qualifier call marker

  let wrap dialect ~typ ~what doc =
    let open PPrint in
    match dialect with
    | C_probes ->
        string
          (Printf.sprintf "%s(%s, \"%s: %s is not %s\", " call typ marker
             (String.substr_replace_all what ~pattern:"\"" ~with_:"'")
             typ)
        ^^ doc ^^ rparen
    | Cxx_probes _ -> string (Printf.sprintf "%s<%s>(" call typ) ^^ doc ^^ rparen

  let describe ~prec (v : Low_level.scalar_t) =
    let node =
      match v with
      | Unop (op, _) -> "unop " ^ Sexp.to_string (Ops.sexp_of_unop op)
      | Binop (op, _, _) -> "binop " ^ Sexp.to_string (Ops.sexp_of_binop op)
      | Ternop (op, _, _, _) -> "ternop " ^ Sexp.to_string (Ops.sexp_of_ternop op)
      | Local_scope _ -> "a scope"
      | Get_local _ -> "a scope read"
      | Get_merge_buffer _ -> "a merge-buffer read"
      | Round_read _ -> "unop Round_prec"
      | Get _ -> "a read"
      | Get_dynamic _ -> "a dynamic read"
      | Constant _ -> "a constant"
      | Constant_bits _ -> "a constant's bits"
      | Embed_index _ -> "an embedded index"
    in
    node ^ " at " ^ Ops.prec_string prec

  let state : (claim * (Ops.prec -> Ops.prec)) option ref = ref None
  let count = Atomic.make 0

  let with_probes ?(claim = fun ~prec v -> Low_level.typed_at ~prec v) ?(asserted = Fn.id) f =
    let saved = !state in
    state := Some (claim, asserted);
    Exn.protect ~f ~finally:(fun () -> state := saved)

  let active () = Option.map !state ~f:fst
  let asserted_prec prec = match !state with Some (_, asserted) -> asserted prec | None -> prec
  let note_emitted () = Atomic.incr count
  let emitted () = Atomic.get count
end

(** {2 Name-caused compile failures (gh-ocannl-707)}

    The reserved-name tables of {!C_identifiers} are a floor, not a proof: a vendor SDK can declare
    a name after the table was harvested. What must hold regardless is that a failure the routine's
    NAME caused says so -- gh-ocannl-686's complaint was a compile error reported as "a bug in
    OCANNL" while the cause, the name, appeared nowhere in it. *)

(** [diagnostic_scopes report] pairs each line of [report], a compiler's failure output, with the
    severity of the diagnostic it belongs to: [`Error] or [`Other] (a warning, note or remark) for a
    diagnostic's header line and the lines after it up to the next header -- the source lines and
    carets the compiler echoes for it -- and [`Unscoped] for lines before the first header. A header
    is a line carrying [<severity>:] (or EDG's numbered [<severity> #<n>:]) at its start or after a
    [": "]: gcc's and clang's [file:line:col: error:] (cc, hiprtc, Metal's [program_source:]),
    nvrtc's [file(line): error:], [fatal error:] and EDG's [catastrophic error:] included. A
    point-in-time reading of those formats: an unrecognized one leaves the whole report [`Unscoped].
*)
let diagnostic_scopes report =
  let severities =
    [
      ("fatal error", `Error);
      ("catastrophic error", `Error);
      ("error", `Error);
      ("warning", `Other);
      ("note", `Other);
      ("remark", `Other);
    ]
  in
  let header_severity line =
    let lower = String.lowercase line in
    let len = String.length lower in
    let severity_at pos (word, severity) =
      let after = pos + String.length word in
      if
        after < len
        && String.is_substring_at lower ~pos ~substring:word
        && (Char.equal lower.[after] ':' || String.is_substring_at lower ~pos:after ~substring:" #")
      then Some severity
      else None
    in
    0 :: List.map (String.substr_index_all lower ~may_overlap:false ~pattern:": ") ~f:(( + ) 2)
    |> List.find_map ~f:(fun pos -> List.find_map severities ~f:(severity_at pos))
  in
  List.folding_map (String.split_lines report) ~init:`Unscoped ~f:(fun scope line ->
      let scope = Option.value (header_severity line) ~default:scope in
      (scope, (scope, line)))

(** [routine_name_in_diagnostics ~routine_names report] is the first of [routine_names] (emitted
    spellings) that [report], a compiler's failure output, attributes the failure to, if any. Two
    shapes count, both of them the compiler pointing at the routine's own declaration rather than at
    anything in its body:

    - the report quotes the declaration line, [void <name>(] -- gcc, clang (cc, Metal, hiprtc) and
      nvrtc echo the offending source line, and the emitted header puts the parameters on the lines
      after it, so a quoted [void <name>(] is the name's line and nothing else;
    - an error line names it in quotes (['name'], ["name"], [‘name’]) AND says the name conflicts
      with a declaration ("redefinition of", "conflicting types for", "has already been declared",
      "redeclaration", "different kind of symbol") -- the shape of the declaration's own diagnostic
      when the compiler does not echo the line.

    Both shapes are read in ERROR diagnostics only ({!diagnostic_scopes}): a quoted line belongs to
    the diagnostic whose header precedes it, and one under a note, warning or remark does not count.
    clang's ["note: to match this '('"] quotes [void <name>(] for an error anywhere in the parameter
    list -- a node identifier a macro expands, gh-ocannl-1338's [__LINE__] -- and its
    ["note: previous definition is here"] quotes the first of two colliding declarations, whose
    error quotes the second.

    Deliberately not counted: a quoted name on any other error line --
    ["use of undeclared identifier 'name'"] is about the routine's BODY, where a node or local may
    share the routine's spelling, and blaming the name would both mislead the user and turn a
    schedule decline into a fatal error (PR review) -- nor gcc's ["In function 'name':"] context
    line, which precedes ANY error in the body. *)
let routine_name_in_diagnostics ~routine_names report =
  let scoped = diagnostic_scopes report in
  (* Lines an error diagnostic owns; a line before any recognized header is read as before, so a
     report in a format with no recognized header attributes as it always did. *)
  let in_error = function `Error | `Unscoped -> true | `Other -> false in
  let lines =
    List.filter_map scoped ~f:(fun (scope, line) -> if in_error scope then Some line else None)
  in
  let is_ident_char c = Char.is_alphanum c || Char.equal c '_' in
  let quotes_declaration name =
    let pattern = "void " ^ name ^ "(" in
    List.exists lines ~f:(fun line ->
        List.exists (String.substr_index_all line ~may_overlap:false ~pattern) ~f:(fun i ->
            i = 0 || not (is_ident_char line.[i - 1])))
  in
  let error_line_quotes name =
    let quoted = [ "'" ^ name ^ "'"; "\"" ^ name ^ "\""; "\u{2018}" ^ name ^ "\u{2019}" ] in
    let conflict_phrases =
      [
        "redefinition";
        "conflicting types";
        "conflicting declaration";
        "already been declared";
        "already declared";
        "redeclaration";
        "redeclared";
        "different kind of symbol";
      ]
    in
    List.exists lines ~f:(fun line ->
        let lower = String.lowercase line in
        String.is_substring lower ~substring:"error"
        && List.exists conflict_phrases ~f:(fun substring -> String.is_substring lower ~substring)
        && List.exists quoted ~f:(fun substring -> String.is_substring line ~substring))
  in
  List.find routine_names ~f:(fun name ->
      (not (String.is_empty name)) && (quotes_declaration name || error_line_quotes name))

(** The opening of the sentence a backend's compile-failure report blames OCANNL's codegen with.
    {!codegen_bug_claim} is the only producer, and {!attribute_routine_name_failure} the only
    reader: a report it hands to the user as the routine NAME's failure must not go on to call
    itself "a bug in OCANNL". *)
let codegen_bug_claim_prefix = "This is a bug in OCANNL. Please file an issue with "

(** [codegen_bug_claim ~artifact] is that sentence, asking for [artifact] (the generated source the
    issue should carry). One line, so {!attribute_routine_name_failure} removes exactly it. *)
let codegen_bug_claim ~artifact = codegen_bug_claim_prefix ^ artifact

(** The cause of a kernel declined because [compiler] rejected the code [backend] generated, with
    [output], the compiler's report. [?kernel] names the kernel, [?status] the compiler's exit or
    result code, [?invocation] is a line saying how it was called; [artifact] is
    {!codegen_bug_claim}'s. The caller has ruled out the failures that are not this code's
    ({!missing_include}). *)
let compiler_rejection ~backend ?kernel ?status ~artifact ?invocation ~compiler output =
  let given value ~f = Option.value_map value ~default:"" ~f in
  Schedule_outcome.Backend_rejected
    {
      backend;
      stage = Schedule_outcome.compiler_stage;
      severity = Schedule_outcome.Compiler_bug;
      detail =
        Printf.sprintf
          "OCANNL %s backend: generated code%s failed to compile%s.\n%s\n%s%s output:\n%s" backend
          (given kernel ~f:(fun name -> " for " ^ name))
          (given status ~f:(fun status -> " (" ^ status ^ ")"))
          (codegen_bug_claim ~artifact)
          (given invocation ~f:(fun line -> line ^ "\n"))
          compiler output;
    }

(** [missing_include report] is whether a failed compile's [report] says a header could not be
    opened. Every backend reports that under the same status as a rejection of the generated code
    (nvrtc's and hiprtc's [*_ERROR_COMPILATION], a non-zero cc exit, Metal's [program_source]
    diagnostic), but it is the toolchain's fault — a missing or incomplete SDK, rocWMMA or system
    header tree — and fails every kernel alike. So the backends that type a compile rejection as a
    decline ({!Schedule_outcome.Backend_rejected} at {!Schedule_outcome.compiler_stage}) leave such
    a failure untyped: declining it would turn a broken installation into a silent "nothing
    compiled" (ahrefs/ocannl#1387). The phrasings: clang's (cc, hiprtc, Metal)
    ["'x.h' file not found"], gcc's ["x.h: No such file or directory"], nvrtc's
    ["cannot open source file \"x.h\""]. *)
let missing_include report =
  List.exists [ "file not found"; "No such file or directory"; "cannot open source file" ]
    ~f:(fun substring -> String.is_substring report ~substring)

(** [attribute_routine_name_failure ~routine_names exn backtrace] re-raises a failed compile's
    exception: as a [Utils.User_error] naming the routine when {!routine_name_in_diagnostics}
    attributes the failure to a routine's name, unchanged otherwise. [routine_names] pairs each
    emitted spelling with the name the caller asked for. A user error, not a schedule decline: the
    name is shared by every candidate of a search, so the failure would repeat identically, and
    nothing about it is OCANNL's codegen. [?report] overrides the report read off [exn] for a
    backend whose exception embeds more than the compiler's output -- Metal's carries the whole
    source, in which every routine's declaration appears. The attributed message quotes the report
    less every line opening with {!codegen_bug_claim_prefix}, keeping the rest -- the compiler's own
    output in particular -- verbatim: cc's report carries that claim for the unattributed case, and
    here it would contradict the message quoting it (the unattributed re-raise keeps it). *)
let attribute_routine_name_failure ?report ~routine_names exn backtrace =
  match exn with
  | Schedule_outcome.Cause_at
      ( _,
        Schedule_outcome.Backend_rejected
          { severity = Schedule_outcome.(Configuration | Environment); _ } ) ->
      (* A toolchain configuration that compiles no trivial kernel either (gh-ocannl-1350) is not
         the routine name's failure, however the compiler's output echoes its declaration -- a
         configuration-wide [-Werror] does. Nor is a host's refusal of the built library
         (gh-ocannl-1717), whose report names the library's path, which is named after the
         routine. *)
      Stdlib.Printexc.raise_with_backtrace exn backtrace
  | _ -> (
      let report =
        match (report, exn) with
        | Some report, _ -> report
        (* The compiler's report as each backend raises it: a [Failure] (Metal), a
           {!Schedule_outcome.Cause_at} detail (cc), or a toolchain exception whose registered
           printer renders the log (nvrtc, hiprtc). *)
        | None, (Failure report | Invalid_argument report | Utils.User_error report) -> report
        | None, Schedule_outcome.Cause_at (_, cause) -> Schedule_outcome.detail_of_cause cause
        | None, exn -> Stdlib.Printexc.to_string exn
      in
      match routine_name_in_diagnostics ~routine_names:(List.map routine_names ~f:fst) report with
      | None -> Stdlib.Printexc.raise_with_backtrace exn backtrace
      | Some emitted ->
          let given =
            List.Assoc.find routine_names ~equal:String.equal emitted
            |> Option.value ~default:emitted
          in
          let quoted =
            String.split report ~on:'\n'
            |> List.filter ~f:(fun line ->
                not (String.is_prefix line ~prefix:codegen_bug_claim_prefix))
            |> String.concat ~sep:"\n"
          in
          let spelled =
            if String.equal given emitted then Printf.sprintf "%S" given
            else Printf.sprintf "%S (emitted as %S)" given emitted
          in
          Stdlib.Printexc.raise_with_backtrace
            (Utils.User_error
               (Printf.sprintf
                  "The routine name %s does not compile: the compiler's error points at that \
                   routine's declaration, so the name most likely collides with an identifier the \
                   backend's toolchain headers declare, or with another routine of the same batch \
                   (gh-ocannl-707). Rename the routine (the [~name] argument, or the \
                   [Block_comment] label it was derived from). If a fresh name fails the same way, \
                   this is a bug in OCANNL. The compiler's report follows.\n\
                   %s"
                  spelled quoted))
            backtrace)

(** Keep the vendor exception constructor/status while attaching the actual option vector. The
    mapper returns [None] for unrelated exceptions, which retain their original backtrace. *)
let with_compiler_options ~compiler ~options ~enrich compile =
  try compile ()
  with exn ->
    let backtrace = Stdlib.Printexc.get_raw_backtrace () in
    let suffix = "\n" ^ compiler ^ " options: " ^ Compiler_options.render options in
    let exn = Option.value (enrich exn ~suffix) ~default:exn in
    Stdlib.Printexc.raise_with_backtrace exn backtrace
