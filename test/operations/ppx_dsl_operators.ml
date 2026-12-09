(** Pins the PPX operator tables against their owners: [Operation.Make_DSL.O], [Operation.Make_DSL],
    [Einsum_parser] and [Ir.Ops] (ahrefs/ocannl#2666 row D10 / TNS-9; supersedes the
    [named_spec_functions] and [is_op_primitive] pin items of ahrefs/ocannl#2171).

    Why the tables exist separately: [ppx_ocannl] preprocesses [ocannl_tensor] (so it cannot link
    [Operation.Make_DSL.O]) and stays free of [arrayjit.ir] / [arrayjit.utils] (so expansion rules
    in [test/ppx] depend on no [ocannl_config]). This test is where all four libraries meet.

    WHAT IS ENFORCED BY OCAML TYPES AT COMPILE TIME ([dune build @check]):
    - Bidirectional module-type equivalence between [Operation.DSL_modules.TDSL.O] and
      [Operation.DSL_modules.NTDSL.O], and between [TDSL] and [NTDSL].
    - Structural subtyping proving [Nn_blocks.DSL_modules.{TDSL,NTDSL}.O] preserve every binding and
      type of [Operation.DSL_modules.TDSL.O].

    RECOGNISED FORMS OF THE AST READER ([extract_make_dsl], closed):
    - Parses [tensor/operation.ml] with [Ppxlib.Parse.implementation].
    - Locates top-level [Pstr_module] named ["Make_DSL"], descending only through [Pmod_functor] and
      [Pmod_constraint] to [Pmod_structure].
    - Collects top-level [Pstr_value] bindings whose pattern (under optional [Ppat_constraint]) is
      [Ppat_var], and inside nested [Pstr_module] named ["O"] collects the same plus each binding's
      first [Nolabel] [Pparam_val] variable name across nested [Pexp_function] bodies.
    - Fails closed if [Make_DSL] or [Make_DSL.O] is missing, or if its parsed binding set disagrees
      with the compiled [ocannl_tensor__Operation.cmi] exports (see {!Ppx_dsl_cmi}'s closed boundary
      header).

    All checks compare sorted lists (never bare counts or sets) so duplicates on either side fail.
    Every stated exception list carries a staleness check so resolving a TNS-10 drift item fails
    this pin until the exception is removed. *)

open Base
open Stdio
open Verdict.Claims
module Ppx = Ppx_ocannl.For_testing
module Ops = Ir.Ops

(* {1 Compile-time module-type checks} *)

module _ : module type of Ocannl.Operation.DSL_modules.TDSL.O = Ocannl.Operation.DSL_modules.NTDSL.O
module _ : module type of Ocannl.Operation.DSL_modules.NTDSL.O = Ocannl.Operation.DSL_modules.TDSL.O
module _ : module type of Ocannl.Operation.DSL_modules.TDSL.O = Ocannl.Nn_blocks.DSL_modules.TDSL.O
module _ : module type of Ocannl.Operation.DSL_modules.TDSL.O = Ocannl.Nn_blocks.DSL_modules.NTDSL.O
module _ : module type of Ocannl.Operation.DSL_modules.TDSL = Ocannl.Operation.DSL_modules.NTDSL
module _ : module type of Ocannl.Operation.DSL_modules.NTDSL = Ocannl.Operation.DSL_modules.TDSL

(* {1 AST reader for Operation.Make_DSL and Operation.Make_DSL.O} *)

type ast_o_binding = { o_name : string; first_pos_param : string option }

type ast_make_dsl = {
  dsl_names : string list;
  includes_grad_spec : bool;
  o_bindings : ast_o_binding list;
}

let rec pat_var_name (pat : Ppxlib.pattern) =
  match pat.ppat_desc with
  | Ppat_var { txt; _ } -> Some txt
  | Ppat_constraint (inner, _) -> pat_var_name inner
  | _ -> None

let rec first_positional_param (expr : Ppxlib.expression) =
  match expr.pexp_desc with
  | Pexp_function (params, _, body) -> (
      match
        List.find_map params ~f:(function
          | { pparam_desc = Pparam_val (Nolabel, _, pat); _ } -> Some (pat_var_name pat)
          | _ -> None)
      with
      | Some name -> name
      | None -> (
          match body with Pfunction_body inner -> first_positional_param inner | _ -> None))
  | Pexp_constraint (inner, _) -> first_positional_param inner
  | _ -> None

let rec structure_of_mod_expr (me : Ppxlib.module_expr) =
  match me.pmod_desc with
  | Pmod_structure items -> Some items
  | Pmod_functor (_, body) | Pmod_constraint (body, _) -> structure_of_mod_expr body
  | _ -> None

let direct_value_bindings (items : Ppxlib.structure) =
  List.concat_map items ~f:(fun item ->
      match item.pstr_desc with
      | Pstr_value (_, vbs) ->
          List.filter_map vbs ~f:(fun vb ->
              Option.map (pat_var_name vb.pvb_pat) ~f:(fun name -> (name, vb.pvb_expr)))
      | _ -> [])

let extract_make_dsl (source : string) : (ast_make_dsl, string) Result.t =
  let structure = Ppxlib.Parse.implementation (Lexing.from_string source) in
  let find_mod items target =
    List.find_map items ~f:(fun (item : Ppxlib.structure_item) ->
        match item.pstr_desc with
        | Pstr_module { pmb_name = { txt = Some name; _ }; pmb_expr; _ }
          when String.equal name target ->
            structure_of_mod_expr pmb_expr
        | _ -> None)
  in
  match find_mod structure "Make_DSL" with
  | None -> Error "module Make_DSL not found"
  | Some dsl_items -> (
      match find_mod dsl_items "O" with
      | None -> Error "module Make_DSL.O not found"
      | Some o_items ->
          let dsl_names = List.map (direct_value_bindings dsl_items) ~f:fst in
          let includes_grad_spec =
            List.exists dsl_items ~f:(fun item ->
                match item.pstr_desc with
                | Pstr_include
                    { pincl_mod = { pmod_desc = Pmod_ident { txt = Lident "Grad_spec"; _ }; _ }; _ }
                  ->
                    true
                | _ -> false)
          in
          let o_bindings =
            List.map (direct_value_bindings o_items) ~f:(fun (o_name, expr) ->
                { o_name; first_pos_param = first_positional_param expr })
          in
          Ok { dsl_names; includes_grad_spec; o_bindings })

(* {1 Pure pin checkers (shared by live checks and synthetic negative controls)} *)

let sorted l = List.sort l ~compare:String.compare
let mem l x = List.mem l x ~equal:String.equal

let duplicates l =
  let rec go acc = function
    | a :: (b :: _ as rest) ->
        let acc = if String.equal a b then a :: acc else acc in
        go acc rest
    | _ -> List.dedup_and_sort acc ~compare:String.compare
  in
  go [] (sorted l)

let check_no_duplicates ~what names =
  List.map (duplicates names) ~f:(fun d -> Printf.sprintf "%s lists duplicate %S" what d)

let check_operators ~o_names ~dsl_names ~is_operator ~operators ~unmapped_exceptions =
  let op_keys = List.map operators ~f:fst in
  let dup_errs =
    check_no_duplicates ~what:"Ppx_shared.operators" op_keys
    @ check_no_duplicates ~what:"unmapped_o_operators" unmapped_exceptions
  in
  let unbound_key_errs =
    List.filter_map operators ~f:(fun (op, _) ->
        if mem o_names op then None
        else Some (Printf.sprintf "Ppx_shared.operators key %S is not bound in Make_DSL.O" op))
  in
  let unbound_val_errs =
    List.filter_map operators ~f:(fun (op, fn) ->
        if mem dsl_names fn then None
        else
          Some
            (Printf.sprintf "Ppx_shared.operators target %S (for %S) is not bound in Make_DSL" fn op))
  in
  let needs_mapping =
    List.filter o_names ~f:(fun name -> is_operator name || not (mem dsl_names name))
  in
  let missing_errs =
    List.filter_map needs_mapping ~f:(fun name ->
        if mem op_keys name || mem unmapped_exceptions name then None
        else
          Some
            (Printf.sprintf
               "Make_DSL.O binding %S (symbolic or absent from Make_DSL) is missing from \
                Ppx_shared.operators"
               name))
  in
  let stale_errs =
    List.filter_map unmapped_exceptions ~f:(fun name ->
        if not (mem needs_mapping name) then
          Some
            (Printf.sprintf
               "unmapped_o_operators exception %S no longer needs mapping in Make_DSL.O" name)
        else if mem op_keys name then
          Some
            (Printf.sprintf
               "unmapped_o_operators exception %S is now mapped in Ppx_shared.operators" name)
        else None)
  in
  dup_errs @ unbound_key_errs @ unbound_val_errs @ missing_errs @ stale_errs

let check_op_primitives ~o_names ~shared_primitives ~op_primitive_names ~is_op_primitive =
  let dup_errs = check_no_duplicates ~what:"Ppx_op.op_primitive_names" op_primitive_names in
  let expected = sorted (List.filter shared_primitives ~f:(mem o_names)) in
  let actual = sorted op_primitive_names in
  let missing =
    List.filter_map expected ~f:(fun n ->
        if mem actual n then None
        else
          Some
            (Printf.sprintf
               "shared primitive %S is bound in Make_DSL.O but absent from is_op_primitive" n))
  in
  let extra =
    List.filter_map actual ~f:(fun n ->
        if mem expected n then None
        else
          Some
            (Printf.sprintf
               "is_op_primitive lists %S which is not in (shared_primitives ∩ Make_DSL.O)" n))
  in
  let universe =
    List.dedup_and_sort (shared_primitives @ o_names @ op_primitive_names) ~compare:String.compare
  in
  let pred_mismatch =
    List.filter_map universe ~f:(fun n ->
        if Bool.equal (is_op_primitive n) (mem op_primitive_names n) then None
        else
          Some
            (Printf.sprintf "Ppx_op.is_op_primitive %S = %b disagrees with op_primitive_names" n
               (is_op_primitive n)))
  in
  dup_errs @ missing @ extra @ pred_mismatch

let check_tensor_operand_ops ~o_names ~all_tensor_o_names ~tensor_operand_op_names ~extra_exceptions
    ~unlisted_o_exceptions =
  let dup_errs =
    check_no_duplicates ~what:"Ppx_op.tensor_operand_op_names" tensor_operand_op_names
    @ check_no_duplicates ~what:"extra_tensor_operand_ops" extra_exceptions
    @ check_no_duplicates ~what:"unlisted_all_tensor_o_ops" unlisted_o_exceptions
  in
  let forward_errs =
    List.filter_map tensor_operand_op_names ~f:(fun name ->
        if mem all_tensor_o_names name || mem extra_exceptions name then None
        else if mem o_names name then
          Some
            (Printf.sprintf
               "tensor_operand_ops lists %S which is in Make_DSL.O but not all-tensor-operand" name)
        else
          Some (Printf.sprintf "tensor_operand_ops lists %S which is not bound in Make_DSL.O" name))
  in
  let stale_extra =
    List.filter_map extra_exceptions ~f:(fun name ->
        if not (mem tensor_operand_op_names name) then
          Some
            (Printf.sprintf
               "extra_tensor_operand_ops exception %S is no longer in tensor_operand_ops" name)
        else if mem o_names name then
          Some
            (Printf.sprintf "extra_tensor_operand_ops exception %S is now bound in Make_DSL.O" name)
        else None)
  in
  let reverse_errs =
    List.filter_map all_tensor_o_names ~f:(fun name ->
        if mem tensor_operand_op_names name || mem unlisted_o_exceptions name then None
        else
          Some
            (Printf.sprintf
               "all-tensor-operand Make_DSL.O binding %S is missing from tensor_operand_ops" name))
  in
  let stale_unlisted =
    List.filter_map unlisted_o_exceptions ~f:(fun name ->
        if not (mem all_tensor_o_names name) then
          Some
            (Printf.sprintf
               "unlisted_all_tensor_o_ops exception %S is no longer an all-tensor Make_DSL.O op"
               name)
        else if mem tensor_operand_op_names name then
          Some
            (Printf.sprintf
               "unlisted_all_tensor_o_ops exception %S is now listed in tensor_operand_ops" name)
        else None)
  in
  dup_errs @ forward_errs @ stale_extra @ reverse_errs @ stale_unlisted

let check_named_spec_functions ~o_names ~dsl_names ~o_spec_param_names ~named_spec_functions
    ~operator_functions =
  let dup_errs =
    check_no_duplicates ~what:"Einsum_parser.named_spec_functions" named_spec_functions
  in
  let expected = sorted o_spec_param_names in
  let actual = sorted named_spec_functions in
  let missing =
    List.filter_map expected ~f:(fun n ->
        if mem actual n then None
        else
          Some
            (Printf.sprintf
               "Make_DSL.O binding %S takes `spec` first but is absent from named_spec_functions" n))
  in
  let extra =
    List.filter_map actual ~f:(fun n ->
        if mem expected n then None
        else
          Some
            (Printf.sprintf
               "named_spec_functions lists %S which has no `spec`-first binding in Make_DSL.O" n))
  in
  let op_fn_errs =
    List.concat_map operator_functions ~f:(fun (op, fn) ->
        (if mem named_spec_functions fn then []
         else [ Printf.sprintf "operator %S target %S is not in named_spec_functions" op fn ])
        @ (if mem o_names fn then []
           else [ Printf.sprintf "operator %S target %S is not in Make_DSL.O" op fn ])
        @
        if mem dsl_names fn then []
        else [ Printf.sprintf "operator %S target %S is not in Make_DSL" op fn ])
  in
  dup_errs @ missing @ extra @ op_fn_errs

let ir_ops_ctor_of_expr (expr : Ppxlib.expression) =
  match expr.pexp_desc with
  | Pexp_construct ({ txt = Ldot (Ldot (Lident "Ir", "Ops"), ctor); _ }, None) -> Ok ctor
  | _ -> Error (Ppxlib.Pprintast.string_of_expression expr)

let compare_triples ~what expected actual =
  let fmt (s, b, c) = Printf.sprintf "(%S, %b, %s)" s b c in
  let exp_s = sorted (List.map expected ~f:fmt) in
  let act_s = sorted (List.map actual ~f:fmt) in
  let missing =
    List.filter_map exp_s ~f:(fun x ->
        if mem act_s x then None else Some (Printf.sprintf "%s missing %s" what x))
  in
  let extra =
    List.filter_map act_s ~f:(fun x ->
        if mem exp_s x then None else Some (Printf.sprintf "%s has extra %s" what x))
  in
  let dup = check_no_duplicates ~what act_s in
  dup @ missing @ extra

let compare_pairs ~what expected actual =
  let fmt (s, c) = Printf.sprintf "(%S, %s)" s c in
  let exp_s = sorted (List.map expected ~f:fmt) in
  let act_s = sorted (List.map actual ~f:fmt) in
  let missing =
    List.filter_map exp_s ~f:(fun x ->
        if mem act_s x then None else Some (Printf.sprintf "%s missing %s" what x))
  in
  let extra =
    List.filter_map act_s ~f:(fun x ->
        if mem exp_s x then None else Some (Printf.sprintf "%s has extra %s" what x))
  in
  let dup = check_no_duplicates ~what act_s in
  dup @ missing @ extra

let extract_ocaml_error_strings (expr : Ppxlib.expression) =
  let found = ref [] in
  let iter =
    object
      inherit Ppxlib.Ast_traverse.iter as super

      method! expression e =
        (match e.pexp_desc with
        | Pexp_extension
            ( { txt = "ocaml.error"; _ },
              PStr
                [
                  {
                    pstr_desc =
                      Pstr_eval ({ pexp_desc = Pexp_constant (Pconst_string (msg, _, _)); _ }, _);
                    _;
                  };
                ] ) ->
            found := msg :: !found
        | _ -> ());
        super#expression e
    end
  in
  iter#expression expr;
  List.rev !found

let report_violations ~what errs =
  List.iter errs ~f:(fun e -> eprintf "(not part of the golden) %s: %s\n%!" what e)

(* {1 Stated drift exceptions (TNS-10)} *)

(* Make_DSL.O bindings that are symbolic operators or renamed from Make_DSL and are not yet mapped
   in Ppx_shared.operators. [>] and [>=] swap operands in Make_DSL.O (like [**.]). *)
let unmapped_o_operators = [ "<="; ">"; ">="; "div"; "mul" ]

(* Names in Ppx_op.tensor_operand_ops that Make_DSL.O does not bind (audit finding TNS-10). *)
let extra_tensor_operand_ops = [ "@-"; "@^"; "exp2"; "mul3" ]

(* All-tensor-operand Make_DSL.O bindings not yet listed in Ppx_op.tensor_operand_ops. Adding a new
   all-tensor operator to Make_DSL.O fails the pin unless added to tensor_operand_ops or recorded
   here deliberately. *)
let unlisted_all_tensor_o_ops =
  [
    "<";
    "<=";
    "<>";
    "=";
    ">";
    ">=";
    "deinterleave_even";
    "deinterleave_odd";
    "eq";
    "interleave";
    "le";
    "lt";
    "ne";
    "not";
    "stop_gradient";
    "stretch";
    "threefry4x32";
    "uint4x32_to_prec_uniform";
    "uint4x32_to_prec_uniform1";
    "uniform_at";
    "uniform_at1";
    "~-";
  ]

(* IR-internal or unexposed Ops constructors absent from Ppx_shared's %cd tables. *)
let excluded_cd_binops = [ Ops.Uint4x32_to_prec_uniform_lane ]
let excluded_cd_unops = [ Ops.Round_prec; Ops.Trunc ]

(* {1 Live repository checks} *)

let () =
  if Array.length Stdlib.Sys.argv <> 3 then (
    eprintf "Usage: %s <ocannl_tensor__Operation.cmi> <tensor/operation.ml>\n" Stdlib.Sys.argv.(0);
    Stdlib.exit 1);
  let cmi_path = Stdlib.Sys.argv.(1) in
  let operation_ml_path = Stdlib.Sys.argv.(2) in
  let dsl_cmi =
    match Ppx_dsl_cmi.read_operation_cmi cmi_path with
    | Ok d -> d
    | Error msg ->
        eprintf "(not part of the golden) cmi read failed: %s\n%!" msg;
        Stdlib.exit 1
  in
  let operation_source = In_channel.read_all operation_ml_path in
  let dsl_ast =
    match extract_make_dsl operation_source with
    | Ok d -> d
    | Error msg ->
        eprintf "(not part of the golden) AST read failed: %s\n%!" msg;
        Stdlib.exit 1
  in
  let tdsl_o_names = sorted (List.map dsl_cmi.tdsl_o ~f:(fun v -> v.name)) in
  let ntdsl_o_names = sorted (List.map dsl_cmi.ntdsl_o ~f:(fun v -> v.name)) in
  let tdsl_names = sorted (List.map dsl_cmi.tdsl ~f:(fun v -> v.name)) in
  let ntdsl_names = sorted (List.map dsl_cmi.ntdsl ~f:(fun v -> v.name)) in
  let ast_o_names = sorted (List.map dsl_ast.o_bindings ~f:(fun b -> b.o_name)) in
  let ast_dsl_names =
    sorted ((if dsl_ast.includes_grad_spec then [ "grad_spec" ] else []) @ dsl_ast.dsl_names)
  in
  let ast_spec_names =
    List.filter_map dsl_ast.o_bindings ~f:(fun b ->
        match b.first_pos_param with Some "spec" -> Some b.o_name | _ -> None)
    |> sorted
  in
  let tdsl_o_by_name =
    Map.of_alist_exn (module String) (List.map dsl_cmi.tdsl_o ~f:(fun v -> (v.name, v)))
  in
  let ntdsl_o_by_name =
    Map.of_alist_exn (module String) (List.map dsl_cmi.ntdsl_o ~f:(fun v -> (v.name, v)))
  in
  let all_tensor_o_names =
    List.filter_map dsl_cmi.tdsl_o ~f:(fun v ->
        Option.some_if (Ppx_dsl_cmi.is_all_tensor_op v) v.name)
    |> sorted
  in
  Verdict.case "Operation.Make_DSL.O compiled interface and AST agree" (fun () ->
      p "TDSL.O exports a non-trivial operator set" (List.length tdsl_o_names >= 50);
      p "TDSL exports a non-trivial operation set" (List.length tdsl_names >= 40);
      p "TDSL.O and NTDSL.O export identical value names"
        (List.equal String.equal tdsl_o_names ntdsl_o_names);
      p "TDSL and NTDSL export identical value names"
        (List.equal String.equal tdsl_names ntdsl_names);
      let ast_o_agrees = List.equal String.equal tdsl_o_names ast_o_names in
      if not ast_o_agrees then
        eprintf "(not part of the golden) cmi TDSL.O = [%s]\n  ast Make_DSL.O = [%s]\n%!"
          (String.concat ~sep:"; " tdsl_o_names)
          (String.concat ~sep:"; " ast_o_names);
      p "parsed Make_DSL.O bindings match compiled TDSL.O exports exactly" ast_o_agrees;
      let ast_dsl_agrees = List.equal String.equal tdsl_names ast_dsl_names in
      if not ast_dsl_agrees then
        eprintf "(not part of the golden) cmi TDSL = [%s]\n  ast Make_DSL = [%s]\n%!"
          (String.concat ~sep:"; " tdsl_names)
          (String.concat ~sep:"; " ast_dsl_names);
      p "parsed Make_DSL bindings match compiled TDSL exports exactly" ast_dsl_agrees);
  let operators = Ppx.operators () in
  Verdict.case "Ppx_shared.operators pinned against Make_DSL.O and Make_DSL" (fun () ->
      let errs =
        check_operators ~o_names:tdsl_o_names ~dsl_names:tdsl_names ~is_operator:Ppx.is_operator
          ~operators ~unmapped_exceptions:unmapped_o_operators
      in
      report_violations ~what:"operators" errs;
      p_empty "every operator mapping agrees bidirectionally with Make_DSL.O and Make_DSL"
        ~over:tdsl_o_names errs);
  let shared_primitives =
    List.concat_map [ Ppx.binary_ops (); Ppx.unary_ops (); Ppx.ternary_ops () ] ~f:(List.map ~f:fst)
    |> List.dedup_and_sort ~compare:String.compare
  in
  Verdict.case "Ppx_op.is_op_primitive pinned against (shared primitives ∩ Make_DSL.O)" (fun () ->
      let errs =
        check_op_primitives ~o_names:tdsl_o_names ~shared_primitives
          ~op_primitive_names:Ppx.op_primitive_names ~is_op_primitive:Ppx.is_op_primitive
      in
      report_violations ~what:"is_op_primitive" errs;
      p_empty "is_op_primitive equals the shared-primitives / Make_DSL.O intersection"
        ~over:shared_primitives errs;
      p_all "every is_op_primitive name accepts ?label in both TDSL.O and NTDSL.O"
        Ppx.op_primitive_names ~f:(fun name ->
          match (Map.find tdsl_o_by_name name, Map.find ntdsl_o_by_name name) with
          | Some tv, Some nv -> tv.has_optional_label && nv.has_optional_label
          | _ -> false));
  Verdict.case "Ppx_op.tensor_operand_ops pinned against Make_DSL.O" (fun () ->
      let errs =
        check_tensor_operand_ops ~o_names:tdsl_o_names ~all_tensor_o_names
          ~tensor_operand_op_names:Ppx.tensor_operand_op_names
          ~extra_exceptions:extra_tensor_operand_ops
          ~unlisted_o_exceptions:unlisted_all_tensor_o_ops
      in
      report_violations ~what:"tensor_operand_ops" errs;
      p_empty
        "tensor_operand_ops agrees bidirectionally with all-tensor Make_DSL.O ops (modulo stated \
         drift)"
        ~over:all_tensor_o_names errs);
  Verdict.case "Einsum_parser.named_spec_functions pinned against Make_DSL.O" (fun () ->
      let operator_functions =
        Einsum_parser.concat_operator_function
        :: (Einsum_parser.binary_operator_functions @ Einsum_parser.unary_operator_functions)
      in
      let errs =
        check_named_spec_functions ~o_names:tdsl_o_names ~dsl_names:tdsl_names
          ~o_spec_param_names:ast_spec_names
          ~named_spec_functions:Einsum_parser.named_spec_functions ~operator_functions
      in
      report_violations ~what:"named_spec_functions" errs;
      p_empty "named_spec_functions equals Make_DSL.O bindings with `spec` as first positional arg"
        ~over:Einsum_parser.named_spec_functions errs;
      p_all
        "every named_spec_functions binding takes a string first arg and ?spec_source in TDSL.O \
         and NTDSL.O"
        Einsum_parser.named_spec_functions ~f:(fun name ->
          match (Map.find tdsl_o_by_name name, Map.find ntdsl_o_by_name name) with
          | Some tv, Some nv ->
              Ppx_dsl_cmi.first_positional_is_string tv
              && Ppx_dsl_cmi.first_positional_is_string nv
              && tv.has_optional_spec_source && nv.has_optional_spec_source
          | _ -> false);
      let cmi_spec_source_names =
        List.filter_map dsl_cmi.tdsl_o ~f:(fun v ->
            Option.some_if
              (Ppx_dsl_cmi.first_positional_is_string v && v.has_optional_spec_source)
              v.name)
        |> sorted
      in
      let cmi_spec_agrees =
        List.equal String.equal cmi_spec_source_names (sorted Einsum_parser.named_spec_functions)
      in
      if not cmi_spec_agrees then
        eprintf
          "(not part of the golden) cmi spec_source ops = [%s]\n  named_spec_functions = [%s]\n%!"
          (String.concat ~sep:"; " cmi_spec_source_names)
          (String.concat ~sep:"; " (sorted Einsum_parser.named_spec_functions));
      p "compiled TDSL.O bindings taking (string, ?spec_source) equal named_spec_functions"
        cmi_spec_agrees);
  let ir_assignment_ops =
    List.concat_map Ops.all_of_binop ~f:(fun op ->
        let ctor = Sexp.to_string (Ops.sexp_of_binop op) in
        let try_one initialize_neutral =
          match Ops.assign_op_cd_syntax ~initialize_neutral op with
          | syntax ->
              (* [Arg2] returns ["=:"] for both flags; [assignment_ops] records it once as
                 [initialize_neutral = false]. *)
              if Ops.equal_binop op Ops.Arg2 && initialize_neutral then None
              else Some (syntax, initialize_neutral, ctor)
          | exception Invalid_argument _ -> None
        in
        List.filter_opt [ try_one false; try_one true ])
  in
  let ppx_assignment_ops_or_errs =
    List.partition_map (Ppx.assignment_ops ()) ~f:(fun (syntax, build) ->
        let init_neutral, expr = build Ppxlib.Location.none in
        match ir_ops_ctor_of_expr expr with
        | Ok ctor -> Either.First (syntax, init_neutral, ctor)
        | Error bad -> Either.Second (Printf.sprintf "%S emits non-Ops expr %s" syntax bad))
  in
  Verdict.case "Ppx_shared %cd tables pinned against Ir.Ops" (fun () ->
      let ppx_assign, bad_assign = ppx_assignment_ops_or_errs in
      let assign_errs =
        bad_assign @ compare_triples ~what:"assignment_ops" ir_assignment_ops ppx_assign
      in
      report_violations ~what:"assignment_ops" assign_errs;
      p_empty "Ppx_shared.assignment_ops matches Ir.Ops.assign_op_cd_syntax exactly"
        ~over:ir_assignment_ops assign_errs;
      let ir_binary_ops =
        List.concat_map Ops.all_of_binop ~f:(fun op ->
            if List.mem excluded_cd_binops op ~equal:Ops.equal_binop then []
            else
              let ctor = Sexp.to_string (Ops.sexp_of_binop op) in
              [ (Ops.binop_cd_syntax op, ctor); (Ops.binop_cd_fallback_syntax op, ctor) ])
      in
      let extract_pairs tbl =
        List.partition_map tbl ~f:(fun (syntax, build) ->
            let _, expr = build Ppxlib.Location.none in
            match ir_ops_ctor_of_expr expr with
            | Ok ctor -> Either.First (syntax, ctor)
            | Error bad -> Either.Second (Printf.sprintf "%S emits non-Ops expr %s" syntax bad))
      in
      let ppx_bin, bad_bin = extract_pairs (Ppx.binary_ops ()) in
      let bin_errs = bad_bin @ compare_pairs ~what:"binary_ops" ir_binary_ops ppx_bin in
      report_violations ~what:"binary_ops" bin_errs;
      p_empty "Ppx_shared.binary_ops matches Ir.Ops.binop_cd{,_fallback}_syntax" ~over:ir_binary_ops
        bin_errs;
      let ir_unary_ops =
        List.filter_map Ops.all_of_unop ~f:(fun op ->
            if List.mem excluded_cd_unops op ~equal:Ops.equal_unop then None
            else Some (Ops.unop_cd_syntax op, Sexp.to_string (Ops.sexp_of_unop op)))
      in
      let ppx_un, bad_un = extract_pairs (Ppx.unary_ops ()) in
      let un_errs = bad_un @ compare_pairs ~what:"unary_ops" ir_unary_ops ppx_un in
      report_violations ~what:"unary_ops" un_errs;
      p_empty "Ppx_shared.unary_ops matches Ir.Ops.unop_cd_syntax" ~over:ir_unary_ops un_errs;
      let ir_vec_un =
        List.map Ops.all_of_vec_unop ~f:(fun op ->
            (Ops.vec_unop_cd_syntax op, Sexp.to_string (Ops.sexp_of_vec_unop op)))
      in
      let ppx_vec_un, bad_vec_un = extract_pairs (Ppx.vec_unary_ops ()) in
      let vec_un_errs = bad_vec_un @ compare_pairs ~what:"vec_unary_ops" ir_vec_un ppx_vec_un in
      report_violations ~what:"vec_unary_ops" vec_un_errs;
      p_empty "Ppx_shared.vec_unary_ops matches Ir.Ops.vec_unop_cd_syntax" ~over:ir_vec_un
        vec_un_errs;
      let ir_tern =
        List.map Ops.all_of_ternop ~f:(fun op ->
            (Ops.ternop_cd_syntax op, Sexp.to_string (Ops.sexp_of_ternop op)))
      in
      let ppx_tern, bad_tern = extract_pairs (Ppx.ternary_ops ()) in
      let tern_errs = bad_tern @ compare_pairs ~what:"ternary_ops" ir_tern ppx_tern in
      report_violations ~what:"ternary_ops" tern_errs;
      p_empty "Ppx_shared.ternary_ops matches Ir.Ops.ternop_cd_syntax" ~over:ir_tern tern_errs);
  Verdict.case "%cd unknown-operator error lists are derived from table keys" (fun () ->
      let expand_err src =
        let expr = Ppxlib.Parse.expression (Lexing.from_string src) in
        let expanded = Ppx.cd_expr_expander ~loc:Ppxlib.Location.none ~path:"test" expr in
        extract_ocaml_error_strings expanded
      in
      let expected_csv tbl = String.concat ~sep:", " (sorted (List.map tbl ~f:fst)) in
      let check_err ~src ~prefix ~tbl =
        let want = prefix ^ expected_csv tbl in
        match expand_err src with
        | [ msg ] when String.equal msg want -> true
        | msgs ->
            eprintf "(not part of the golden) for %S expected [%S], got [%s]\n%!" src want
              (String.concat ~sep:"; " (List.map msgs ~f:(Printf.sprintf "%S")));
            false
      in
      p "unknown assignment op lists sorted Ppx_shared.assignment_ops keys"
        (check_err ~src:"t =? t1"
           ~prefix:"ppx_ocannl %cd: expected an assignment operator, one of: "
           ~tbl:(Ppx.assignment_ops ()));
      p "unknown binary op lists sorted Ppx_shared.binary_ops keys"
        (check_err ~src:{|t =: bogus_op (t1, t2) ~logic:"."|}
           ~prefix:"ppx_ocannl %cd: expected a binary operator, one of: " ~tbl:(Ppx.binary_ops ()));
      p "unknown ternary op lists sorted Ppx_shared.ternary_ops keys (including mul3)"
        (check_err ~src:{|t =: bogus_op (t1, t2, t3) ~logic:"."|}
           ~prefix:"ppx_ocannl %cd: expected a ternary operator, one of: " ~tbl:(Ppx.ternary_ops ())));
  (* {1 Synthetic negative controls} *)
  Verdict.case "synthetic negative controls fail on one-sided additions and drift" (fun () ->
      let refused errs = not (List.is_empty errs) in
      p "control: symbolic operator added to Make_DSL.O without Ppx_shared.operators fails"
        (refused
           (check_operators ~o_names:("+++" :: tdsl_o_names) ~dsl_names:tdsl_names
              ~is_operator:Ppx.is_operator ~operators ~unmapped_exceptions:unmapped_o_operators));
      p "control: renamed Make_DSL.O binding absent from Make_DSL and operators fails"
        (refused
           (check_operators ~o_names:("alias_only" :: tdsl_o_names) ~dsl_names:tdsl_names
              ~is_operator:Ppx.is_operator ~operators ~unmapped_exceptions:unmapped_o_operators));
      p "control: Ppx_shared.operators key unbound in Make_DSL.O fails"
        (refused
           (check_operators ~o_names:tdsl_o_names ~dsl_names:tdsl_names ~is_operator:Ppx.is_operator
              ~operators:(("<~>", "add") :: operators) ~unmapped_exceptions:unmapped_o_operators));
      p "control: Ppx_shared.operators target unbound in Make_DSL fails"
        (refused
           (check_operators ~o_names:("+" :: tdsl_o_names) ~dsl_names:tdsl_names
              ~is_operator:Ppx.is_operator
              ~operators:
                (List.map operators ~f:(fun (k, v) ->
                     if String.equal k "+" then (k, "no_such_dsl_fn") else (k, v)))
              ~unmapped_exceptions:unmapped_o_operators));
      p "control: stale unmapped_o_operators exception fails once mapped"
        (refused
           (check_operators ~o_names:tdsl_o_names ~dsl_names:tdsl_names ~is_operator:Ppx.is_operator
              ~operators:(("<=", "le") :: operators) ~unmapped_exceptions:unmapped_o_operators));
      p "control: shared primitive added to Make_DSL.O without is_op_primitive fails"
        (refused
           (check_op_primitives ~o_names:("exp2" :: tdsl_o_names) ~shared_primitives
              ~op_primitive_names:Ppx.op_primitive_names ~is_op_primitive:Ppx.is_op_primitive));
      p "control: name listed in is_op_primitive but unbound in Make_DSL.O fails"
        (refused
           (check_op_primitives ~o_names:tdsl_o_names ~shared_primitives
              ~op_primitive_names:("exp2" :: Ppx.op_primitive_names) ~is_op_primitive:(fun n ->
                String.equal n "exp2" || Ppx.is_op_primitive n)));
      p "control: duplicate in is_op_primitive fails"
        (refused
           (check_op_primitives ~o_names:tdsl_o_names ~shared_primitives
              ~op_primitive_names:("add" :: Ppx.op_primitive_names)
              ~is_op_primitive:Ppx.is_op_primitive));
      p "control: all-tensor op added to Make_DSL.O without tensor_operand_ops fails"
        (refused
           (check_tensor_operand_ops ~o_names:("gelu" :: tdsl_o_names)
              ~all_tensor_o_names:("gelu" :: all_tensor_o_names)
              ~tensor_operand_op_names:Ppx.tensor_operand_op_names
              ~extra_exceptions:extra_tensor_operand_ops
              ~unlisted_o_exceptions:unlisted_all_tensor_o_ops));
      p "control: unbound name added to tensor_operand_ops outside stated drift fails"
        (refused
           (check_tensor_operand_ops ~o_names:tdsl_o_names ~all_tensor_o_names
              ~tensor_operand_op_names:("ghost_op" :: Ppx.tensor_operand_op_names)
              ~extra_exceptions:extra_tensor_operand_ops
              ~unlisted_o_exceptions:unlisted_all_tensor_o_ops));
      p "control: non-tensor Make_DSL.O binding listed in tensor_operand_ops fails"
        (refused
           (check_tensor_operand_ops ~o_names:tdsl_o_names ~all_tensor_o_names
              ~tensor_operand_op_names:("einsum" :: Ppx.tensor_operand_op_names)
              ~extra_exceptions:extra_tensor_operand_ops
              ~unlisted_o_exceptions:unlisted_all_tensor_o_ops));
      p "control: stale extra_tensor_operand_ops exception fails once bound in Make_DSL.O"
        (refused
           (check_tensor_operand_ops ~o_names:("exp2" :: tdsl_o_names)
              ~all_tensor_o_names:("exp2" :: all_tensor_o_names)
              ~tensor_operand_op_names:Ppx.tensor_operand_op_names
              ~extra_exceptions:extra_tensor_operand_ops
              ~unlisted_o_exceptions:unlisted_all_tensor_o_ops));
      p "control: stale unlisted_all_tensor_o_ops exception fails once added to tensor_operand_ops"
        (refused
           (check_tensor_operand_ops ~o_names:tdsl_o_names ~all_tensor_o_names
              ~tensor_operand_op_names:("not" :: Ppx.tensor_operand_op_names)
              ~extra_exceptions:extra_tensor_operand_ops
              ~unlisted_o_exceptions:unlisted_all_tensor_o_ops));
      p "control: duplicate in tensor_operand_ops fails"
        (refused
           (check_tensor_operand_ops ~o_names:tdsl_o_names ~all_tensor_o_names
              ~tensor_operand_op_names:("+" :: Ppx.tensor_operand_op_names)
              ~extra_exceptions:extra_tensor_operand_ops
              ~unlisted_o_exceptions:unlisted_all_tensor_o_ops));
      p "control: Make_DSL.O binding with `spec` first arg absent from named_spec_functions fails"
        (refused
           (check_named_spec_functions ~o_names:("einsum4" :: tdsl_o_names)
              ~dsl_names:("einsum4" :: tdsl_names) ~o_spec_param_names:("einsum4" :: ast_spec_names)
              ~named_spec_functions:Einsum_parser.named_spec_functions ~operator_functions:[]));
      p "control: named_spec_functions entry unbound in Make_DSL.O fails"
        (refused
           (check_named_spec_functions ~o_names:tdsl_o_names ~dsl_names:tdsl_names
              ~o_spec_param_names:ast_spec_names
              ~named_spec_functions:("no_such_spec_fn" :: Einsum_parser.named_spec_functions)
              ~operator_functions:[]));
      p "control: duplicate in named_spec_functions fails"
        (refused
           (check_named_spec_functions ~o_names:tdsl_o_names ~dsl_names:tdsl_names
              ~o_spec_param_names:ast_spec_names
              ~named_spec_functions:("einsum" :: Einsum_parser.named_spec_functions)
              ~operator_functions:[]));
      p "control: extract_make_dsl picks up a synthetic `spec`-first binding in Make_DSL.O"
        (match
           extract_make_dsl
             {|
               module Make_DSL (G : sig val grad_spec : int end) = struct
                 let f x = x
                 module O = struct
                   let custom_ein ?label spec x = (label, spec, x)
                   let plain x = x
                 end
               end
             |}
         with
        | Ok { o_bindings = [ { o_name = "custom_ein"; first_pos_param = Some "spec" }; _ ]; _ } ->
            true
        | _ -> false);
      p "control: extract_make_dsl fails closed when Make_DSL.O is absent"
        (Result.is_error (extract_make_dsl "module Make_DSL (G : sig end) = struct end"));
      p "control: stale assignment_ops entry like =^^^^ fails against Ir.Ops"
        (let ppx_assign, _ = ppx_assignment_ops_or_errs in
         refused
           (compare_triples ~what:"assignment_ops" ir_assignment_ops
              (("=^^^^", false, "Threefry4x32") :: ppx_assign)));
      p "control: flipped initialize_neutral in assignment_ops fails against Ir.Ops"
        (let ppx_assign, _ = ppx_assignment_ops_or_errs in
         refused
           (compare_triples ~what:"assignment_ops" ir_assignment_ops
              (List.map ppx_assign ~f:(fun (s, b, c) ->
                   if String.equal s "=+" then (s, not b, c) else (s, b, c)))));
      p "control: mismatched Ir.Ops constructor in %cd table fails"
        (refused (compare_pairs ~what:"ternary_ops" [ ("where", "Where") ] [ ("where", "FMA") ])))
