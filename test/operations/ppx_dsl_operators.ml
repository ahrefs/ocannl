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

    WHAT IS DERIVED FROM COMPILED INTERFACES ({!Ppx_dsl_cmi}, closed boundary stated there):
    - Exported value names and inferred parameter types of [DSL_modules.{TDSL,NTDSL}] and
      [DSL_modules.{TDSL,NTDSL}.O] from [ocannl_tensor__Operation.cmi], with no source-text AST
      coupling to local parameter names.
    - Operand-order agreement between [Make_DSL.O] and [Make_DSL] for every mapped operator in
      [Ppx_shared.operators], plus optional payload types ([?label:string list],
      [?spec_source:string]).

    All checks compare sorted lists with multiplicity (never bare counts or sets) so duplicates on
    either side fail. Every stated exception list carries a staleness check so resolving a TNS-10
    drift item fails this pin until the exception is removed. *)

open Base
open Stdio
open Verdict.Claims
module Ppx = Ppx_ocannl.For_testing
module Ops = Ir.Ops
module Cmi = Ppx_dsl_cmi

(* {1 Compile-time module-type checks} *)

module _ : module type of Ocannl.Operation.DSL_modules.TDSL.O = Ocannl.Operation.DSL_modules.NTDSL.O
module _ : module type of Ocannl.Operation.DSL_modules.NTDSL.O = Ocannl.Operation.DSL_modules.TDSL.O
module _ : module type of Ocannl.Operation.DSL_modules.TDSL.O = Ocannl.Nn_blocks.DSL_modules.TDSL.O
module _ : module type of Ocannl.Operation.DSL_modules.TDSL.O = Ocannl.Nn_blocks.DSL_modules.NTDSL.O
module _ : module type of Ocannl.Operation.DSL_modules.TDSL = Ocannl.Operation.DSL_modules.NTDSL
module _ : module type of Ocannl.Operation.DSL_modules.NTDSL = Ocannl.Operation.DSL_modules.TDSL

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

let check_operators ~o_by_name ~dsl_by_name ~is_operator ~operators ~unmapped_exceptions
    ~swapped_exceptions =
  let o_names = Map.keys o_by_name in
  let dsl_names = Map.keys dsl_by_name in
  let op_keys = List.map operators ~f:fst in
  let dup_errs =
    check_no_duplicates ~what:"Ppx_shared.operators" op_keys
    @ check_no_duplicates ~what:"unmapped_o_operators" unmapped_exceptions
    @ check_no_duplicates ~what:"swapped_mapped_operators" swapped_exceptions
  in
  let mapping_errs =
    List.concat_map operators ~f:(fun (op, fn) ->
        match (Map.find o_by_name op, Map.find dsl_by_name fn) with
        | None, _ -> [ Printf.sprintf "Ppx_shared.operators key %S is not bound in Make_DSL.O" op ]
        | _, None ->
            [
              Printf.sprintf "Ppx_shared.operators target %S (for %S) is not bound in Make_DSL" fn
                op;
            ]
        | Some (o_info : Cmi.value_info), Some (dsl_info : Cmi.value_info) ->
            let o_params = o_info.positional_params in
            let dsl_params = Cmi.strip_trailing_unit dsl_info.positional_params in
            let order_matches = List.equal Cmi.equal_param_kind o_params dsl_params in
            if order_matches && mem swapped_exceptions op then
              [
                Printf.sprintf
                  "swapped_mapped_operators exception %S now matches %S positional parameter order"
                  op fn;
              ]
            else if (not order_matches) && not (mem swapped_exceptions op) then
              [
                Printf.sprintf
                  "Ppx_shared.operators maps %S to %S whose positional parameter types differ \
                   (operand-order mismatch)"
                  op fn;
              ]
            else [])
  in
  let stale_swapped =
    List.filter_map swapped_exceptions ~f:(fun op ->
        if mem op_keys op then None
        else
          Some
            (Printf.sprintf "swapped_mapped_operators exception %S is not in Ppx_shared.operators"
               op))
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
  let stale_unmapped =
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
  dup_errs @ mapping_errs @ stale_swapped @ missing_errs @ stale_unmapped

let check_op_primitives ~o_names ~shared_primitives ~op_primitive_names ~is_op_primitive =
  let dup_errs = check_no_duplicates ~what:"Ppx_shared.op_primitive_names" op_primitive_names in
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
            (Printf.sprintf "Ppx_shared.is_op_primitive %S = %b disagrees with op_primitive_names" n
               (is_op_primitive n)))
  in
  dup_errs @ missing @ extra @ pred_mismatch

let compare_sorted_formatted ~what expected actual =
  let exp_s = sorted expected in
  let act_s = sorted actual in
  let dup_exp = check_no_duplicates ~what:(what ^ " (owner side)") exp_s in
  let dup_act = check_no_duplicates ~what:(what ^ " (PPX side)") act_s in
  let missing =
    List.filter_map exp_s ~f:(fun x ->
        if mem act_s x then None else Some (Printf.sprintf "%s missing %s" what x))
  in
  let extra =
    List.filter_map act_s ~f:(fun x ->
        if mem exp_s x then None else Some (Printf.sprintf "%s has extra %s" what x))
  in
  dup_exp @ dup_act @ missing @ extra

(* [operators], [op_primitive_names] and [dsl_function_names] cover Make_DSL.O between them, and the
   last is what the other two leave. *)
let check_dsl_functions ~o_names ~dsl_names ~operators ~op_primitive_names ~unmapped_exceptions
    ~dsl_function_names =
  let covered = List.map operators ~f:fst @ op_primitive_names @ unmapped_exceptions in
  let expected = List.filter o_names ~f:(fun name -> not (mem covered name)) in
  compare_sorted_formatted ~what:"dsl_function_names" expected dsl_function_names
  @ List.filter_map dsl_function_names ~f:(fun name ->
      Option.some_if
        (not (mem dsl_names name))
        (Printf.sprintf "dsl_function_names lists %S, which Make_DSL does not bind" name))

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

let check_named_spec_functions ~o_names ~dsl_names ~o_string_first_names ~named_spec_functions
    ~operator_functions =
  let dup_errs =
    check_no_duplicates ~what:"Einsum_parser.named_spec_functions" named_spec_functions
    @ check_no_duplicates ~what:"TDSL.O string-first ops" o_string_first_names
  in
  let expected = sorted o_string_first_names in
  let actual = sorted named_spec_functions in
  let missing =
    List.filter_map expected ~f:(fun n ->
        if mem actual n then None
        else
          Some
            (Printf.sprintf
               "Make_DSL.O binding %S takes a string first positional arg but is absent from \
                named_spec_functions"
               n))
  in
  let extra =
    List.filter_map actual ~f:(fun n ->
        if mem expected n then None
        else
          Some
            (Printf.sprintf
               "named_spec_functions lists %S which has no string-first binding in Make_DSL.O" n))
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
  compare_sorted_formatted ~what (List.map expected ~f:fmt) (List.map actual ~f:fmt)

let compare_pairs ~what expected actual =
  let fmt (s, c) = Printf.sprintf "(%S, %s)" s c in
  compare_sorted_formatted ~what (List.map expected ~f:fmt) (List.map actual ~f:fmt)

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

(* Make_DSL.O bindings that are symbolic operators or renamed from Make_DSL and are not mapped in
   Ppx_shared.operators. An initializer or [%extend_dsls] root headed by one qualifies to an unbound
   [NTDSL]/[TDSL] name, a compile error. Those of today are [lt] and [le] with swapped operands:
   mapping them needs an evaluation-order rewrite like [@|]'s. *)
let unmapped_o_operators = Ppx.unmapped_operators

(* Mapped operators in Ppx_shared.operators whose Make_DSL.O and Make_DSL targets take operands in
   opposite order. [add_module_qualifier_to_applied_function] swaps [**.] -> [pointpow]
   (gh-ocannl-2274, gh-ocannl-2320) and [@|] -> [slice] (gh-ocannl-2757). *)
let swapped_mapped_operators = [ "**."; "@|" ]

(* Names in Ppx_op.tensor_operand_ops that Make_DSL.O does not bind: the shared [%cd] pointwise
   spellings, whose operands are tensors when a user's [%extend_dsls] extension of [O] binds them.
   Outside scalar arguments the evidence reads these spellings before OCaml resolves them, so a
   local OCaml function of the same name ([mul3] over integers in [op_binary_names]) also has its
   labelled operands read as tensors: a known false positive (ahrefs/ocannl#2758). *)
let extra_tensor_operand_ops =
  [ (* [%cd]'s [Min]. *) "@-"; (* [%cd]'s [Max]. *) "@^"; (* [%cd]'s [Mul3]. *) "mul3" ]

(* All-tensor-operand Make_DSL.O bindings not listed in Ppx_op.tensor_operand_ops. Operand evidence
   makes an unannotated labelled parameter a tensor, a label source and a scheme argument; a missing
   one costs an [~(x : Tensor.t)] annotation, a false one a type error, so these stay out until a
   user asks (ahrefs/ocannl#2758). Adding a new all-tensor operator to Make_DSL.O fails the pin
   unless added to tensor_operand_ops or recorded here deliberately. *)
let unlisted_all_tensor_o_ops =
  [
    (* Comparison spellings are also scalar under opens such as [Base.(n < 0)]. Only the arithmetic
       names shared with [Int] and [Float] are discounted under those opens. *)
    "<";
    (* A comparison spelling, as for [<]. *)
    "<=";
    (* A comparison spelling, as for [<]. *)
    "<>";
    (* A comparison spelling, as for [<]. *)
    "=";
    (* A comparison spelling, as for [<]. *)
    ">";
    (* A comparison spelling, as for [<]. *)
    ">=";
    (* A layout helper: its operand is rearranged, not computed on. *)
    "deinterleave_even";
    (* A layout helper, as for [deinterleave_even]. *)
    "deinterleave_odd";
    (* A named comparison, kept in step with its infix spelling [=]. *)
    "eq";
    (* A layout helper, as for [deinterleave_even]. *)
    "interleave";
    (* A named comparison, kept in step with its infix spelling [<=]. *)
    "le";
    (* A named comparison, kept in step with its infix spelling [<]. *)
    "lt";
    (* A named comparison, kept in step with its infix spelling [<>]. *)
    "ne";
    (* The Boolean spelling: [Base.(not flag)] reuses it over a flag. *)
    "not";
    (* A detach wrapper: its operand's label would be noise in the result's label. *)
    "stop_gradient";
    (* A broadcast wrapper, as for [stop_gradient]. *)
    "stretch";
    (* An RNG helper: its operands are counters and keys, not inputs. *)
    "threefry4x32";
    (* An RNG conversion, as for [threefry4x32]. *)
    "uint4x32_to_prec_uniform";
    (* An RNG conversion, as for [threefry4x32]. *)
    "uint4x32_to_prec_uniform1";
    (* An RNG helper, as for [threefry4x32]. *)
    "uniform_at";
    (* An RNG helper, as for [threefry4x32]. *)
    "uniform_at1";
    (* The negation spelling: [Base.(- n)] reuses it over an integer. *)
    "~-";
  ]

(* IR-internal or unexposed Ops constructors absent from Ppx_shared's %cd tables. *)
let excluded_cd_binops = [ Ops.Uint4x32_to_prec_uniform_lane ]
let excluded_cd_unops = [ Ops.Trunc ]

(* {1 Live repository checks} *)

let () =
  if Array.length Stdlib.Sys.argv <> 2 then (
    eprintf "Usage: %s <ocannl_tensor__Operation.cmi>\n" Stdlib.Sys.argv.(0);
    Stdlib.exit 1);
  let cmi_path = Stdlib.Sys.argv.(1) in
  let dsl_cmi =
    match Cmi.read_operation_cmi cmi_path with
    | Ok d -> d
    | Error msg ->
        eprintf "(not part of the golden) cmi read failed: %s\n%!" msg;
        Stdlib.exit 1
  in
  let tdsl_o_names = sorted (List.map dsl_cmi.tdsl_o ~f:(fun v -> v.name)) in
  let ntdsl_o_names = sorted (List.map dsl_cmi.ntdsl_o ~f:(fun v -> v.name)) in
  let tdsl_names = sorted (List.map dsl_cmi.tdsl ~f:(fun v -> v.name)) in
  let ntdsl_names = sorted (List.map dsl_cmi.ntdsl ~f:(fun v -> v.name)) in
  let tdsl_o_by_name =
    Map.of_alist_exn (module String) (List.map dsl_cmi.tdsl_o ~f:(fun v -> (v.name, v)))
  in
  let ntdsl_o_by_name =
    Map.of_alist_exn (module String) (List.map dsl_cmi.ntdsl_o ~f:(fun v -> (v.name, v)))
  in
  let tdsl_by_name =
    Map.of_alist_exn (module String) (List.map dsl_cmi.tdsl ~f:(fun v -> (v.name, v)))
  in
  let all_tensor_o_names =
    List.filter_map dsl_cmi.tdsl_o ~f:(fun v -> Option.some_if (Cmi.is_all_tensor_op v) v.name)
    |> sorted
  in
  let o_string_first_names =
    List.filter_map dsl_cmi.tdsl_o ~f:(fun v ->
        Option.some_if (Cmi.first_positional_is_string v) v.name)
    |> sorted
  in
  Verdict.case "Operation.Make_DSL compiled interface sanity" (fun () ->
      p "TDSL.O exports a non-trivial operator set" (List.length tdsl_o_names >= 50);
      p "TDSL exports a non-trivial operation set" (List.length tdsl_names >= 40);
      p "TDSL.O and NTDSL.O export identical value names"
        (List.equal String.equal tdsl_o_names ntdsl_o_names);
      p "TDSL and NTDSL export identical value names"
        (List.equal String.equal tdsl_names ntdsl_names));
  let operators = Ppx.operators () in
  Verdict.case "Ppx_shared.operators pinned against Make_DSL.O and Make_DSL" (fun () ->
      let errs =
        check_operators ~o_by_name:tdsl_o_by_name ~dsl_by_name:tdsl_by_name
          ~is_operator:Ppx.is_operator ~operators ~unmapped_exceptions:unmapped_o_operators
          ~swapped_exceptions:swapped_mapped_operators
      in
      report_violations ~what:"operators" errs;
      p_empty "every operator mapping agrees bidirectionally with Make_DSL.O and Make_DSL"
        ~over:tdsl_o_names errs);
  (* An operator that an initializer leaves bare is OCaml's and not the DSL's (gh-ocannl-3218). *)
  Verdict.case "Ppx_shared.ocaml_operators pinned against Stdlib and Make_DSL.O" (fun () ->
      let of_any_result = List.filter (Cmi.stdlib_names_of_any_result ()) ~f:Ppx.is_operator in
      let errs =
        compare_sorted_formatted ~what:"ocaml_operators"
          (List.filter of_any_result ~f:(fun name -> not (mem tdsl_o_names name)))
          Ppx.ocaml_operators
      in
      report_violations ~what:"ocaml_operators" errs;
      p_empty
        "ocaml_operators equals Stdlib's operators of any result that Make_DSL.O does not bind"
        ~over:of_any_result errs;
      p_none "Make_DSL.O binds no operator that an initializer leaves bare" Ppx.ocaml_operators
        ~f:(mem tdsl_o_names));
  (* In an arm of an initializer an operator is qualified and an ordinary function is not
     (gh-ocannl-3218). The names: Stdlib's, OCaml's operators that are words, the binding operators,
     and every one of up to three of these characters. *)
  Verdict.case "Ppx_shared.is_operator_in_ocaml pinned against OCaml's lexer and parser" (fun () ->
      let characters = String.to_list "a1_'!~?*+-=<>&|@^#%/$:." |> List.map ~f:String.of_char in
      let longer names = List.concat_map names ~f:(fun n -> List.map characters ~f:(( ^ ) n)) in
      let names =
        [
          Cmi.stdlib_value_names ();
          [ "mod"; "land"; "lor"; "lxor"; "lsl"; "lsr"; "asr"; "or" ];
          [ "let*"; "and*"; "let+"; "modulo"; "my_init"; "_init"; "___" ];
          characters;
          longer characters;
          longer (longer characters);
        ]
        |> List.concat
      in
      let of_class wanted =
        List.filter names ~f:(fun name -> Poly.equal (Cmi.value_name_class name) wanted)
      in
      p_all "OCaml's operators are operators" (of_class `Operator) ~f:Ppx.is_operator_in_ocaml;
      p_none "its ordinary value names are not" (of_class `Ordinary) ~f:Ppx.is_operator_in_ocaml;
      p_all "the operators include the words that is_operator misses" [ "mod"; "asr"; "or" ]
        ~f:(fun name -> mem (of_class `Operator) name && not (Ppx.is_operator name));
      p "the ordinary names include the one that is_operator takes for an operator"
        (mem (of_class `Ordinary) "__" && Ppx.is_operator "__"));
  Verdict.case "Ppx_op_late.late_under_open keeps one entry a name for each open" (fun () ->
      p_all "binding a name and opening O again adds two entries each time" [ 1; 2; 5; 12 ]
        ~f:(fun times -> Ppx.late_entries_after_reopening ~name:"neg" ~times = 2 * times));
  let shared_primitives =
    List.concat_map [ Ppx.binary_ops (); Ppx.unary_ops (); Ppx.ternary_ops () ] ~f:(List.map ~f:fst)
    |> List.dedup_and_sort ~compare:String.compare
  in
  Verdict.case "Ppx_shared.is_op_primitive pinned against (shared primitives ∩ Make_DSL.O)"
    (fun () ->
      let errs =
        check_op_primitives ~o_names:tdsl_o_names ~shared_primitives
          ~op_primitive_names:Ppx.op_primitive_names ~is_op_primitive:Ppx.is_op_primitive
      in
      report_violations ~what:"is_op_primitive" errs;
      p_empty "is_op_primitive equals the shared-primitives / Make_DSL.O intersection"
        ~over:shared_primitives errs;
      p_all "every is_op_primitive name accepts ?label:string list in both TDSL.O and NTDSL.O"
        Ppx.op_primitive_names ~f:(fun name ->
          match (Map.find tdsl_o_by_name name, Map.find ntdsl_o_by_name name) with
          | Some tv, Some nv ->
              tv.has_optional_label_string_list && nv.has_optional_label_string_list
          | _ -> false);
      p_all
        "every is_op_primitive name accepts ?node_label:Ir.Tnode.Label.t in both TDSL.O and NTDSL.O"
        Ppx.op_primitive_names ~f:(fun name ->
          match (Map.find tdsl_o_by_name name, Map.find ntdsl_o_by_name name) with
          | Some tv, Some nv -> tv.has_optional_node_label && nv.has_optional_node_label
          | _ -> false));
  let check_functions =
    check_dsl_functions ~o_names:tdsl_o_names ~operators ~op_primitive_names:Ppx.op_primitive_names
      ~unmapped_exceptions:unmapped_o_operators
  in
  Verdict.case "Ppx_shared.dsl_function_names pinned against Make_DSL.O and Make_DSL" (fun () ->
      let errs = check_functions ~dsl_names:tdsl_names ~dsl_function_names:Ppx.dsl_function_names in
      report_violations ~what:"dsl_function_names" errs;
      p_empty "dsl_function_names equals the Make_DSL.O bindings no other table covers"
        ~over:tdsl_o_names errs);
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
        check_named_spec_functions ~o_names:tdsl_o_names ~dsl_names:tdsl_names ~o_string_first_names
          ~named_spec_functions:Einsum_parser.named_spec_functions ~operator_functions
      in
      report_violations ~what:"named_spec_functions" errs;
      p_empty "named_spec_functions equals Make_DSL.O bindings taking a string first positional arg"
        ~over:Einsum_parser.named_spec_functions errs;
      p_all
        "every named_spec_functions binding takes a string first arg and ?spec_source:string in \
         TDSL.O and NTDSL.O"
        Einsum_parser.named_spec_functions ~f:(fun name ->
          match (Map.find tdsl_o_by_name name, Map.find ntdsl_o_by_name name) with
          | Some tv, Some nv ->
              Cmi.first_positional_is_string tv && Cmi.first_positional_is_string nv
              && tv.has_optional_spec_source_string && nv.has_optional_spec_source_string
          | _ -> false));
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
      let expected_csv tbl = String.concat ~sep:", " (sorted (List.map tbl ~f:fst)) in
      let check_err_expr ~what ~expr ~prefix ?(suffix = "") ~tbl () =
        let want = prefix ^ expected_csv tbl ^ suffix in
        match extract_ocaml_error_strings expr with
        | [ msg ] when String.equal msg want -> true
        | msgs ->
            eprintf "(not part of the golden) for %s expected [%S], got [%s]\n%!" what want
              (String.concat ~sep:"; " (List.map msgs ~f:(Printf.sprintf "%S")));
            false
      in
      let check_err ~src ~prefix ?suffix ~tbl () =
        let expr = Ppxlib.Parse.expression (Lexing.from_string src) in
        let expanded = Ppx.cd_expr_expander ~loc:Ppxlib.Location.none ~path:"test" expr in
        check_err_expr ~what:src ~expr:expanded ~prefix ?suffix ~tbl ()
      in
      p "unknown assignment op lists sorted Ppx_shared.assignment_ops keys with neutral hint"
        (check_err ~src:"t =? t1"
           ~prefix:"ppx_ocannl %cd: expected an assignment operator, one of: "
           ~suffix:" (`=:`-prefixed forms initialize the target to the neutral element first)"
           ~tbl:(Ppx.assignment_ops ()) ());
      (* [ppx_cd.ml] guards every unary and vec-unary arm on [Hashtbl.mem] so ordinary OCaml calls
         like [t =: f t1] stay valid; exercise their defensive error builders directly. *)
      p "unknown unary op lists sorted Ppx_shared.unary_ops keys (including not)"
        (let _, expr = Ppx.cd_lookup_unary_op ~loc:Ppxlib.Location.none "bogus_op" in
         check_err_expr ~what:"lookup_unary_op" ~expr
           ~prefix:"ppx_ocannl %cd: expected a unary operator, one of: " ~tbl:(Ppx.unary_ops ()) ());
      p "unknown vector unary op lists sorted Ppx_shared.vec_unary_ops keys"
        (let _, expr = Ppx.cd_lookup_vec_unary_op ~loc:Ppxlib.Location.none "bogus_op" in
         check_err_expr ~what:"lookup_vec_unary_op" ~expr
           ~prefix:"ppx_ocannl %cd: expected a vector unary operator, one of: "
           ~suffix:"; found: bogus_op" ~tbl:(Ppx.vec_unary_ops ()) ());
      p "unknown binary op lists sorted Ppx_shared.binary_ops keys"
        (check_err ~src:{|t =: bogus_op (t1, t2) ~logic:"."|}
           ~prefix:"ppx_ocannl %cd: expected a binary operator, one of: " ~tbl:(Ppx.binary_ops ())
           ());
      p "unknown ternary op lists sorted Ppx_shared.ternary_ops keys (including mul3)"
        (check_err ~src:{|t =: bogus_op (t1, t2, t3) ~logic:"."|}
           ~prefix:"ppx_ocannl %cd: expected a ternary operator, one of: " ~tbl:(Ppx.ternary_ops ())
           ()));
  (* {1 Synthetic negative controls} *)
  Verdict.case "synthetic negative controls fail on one-sided additions and drift" (fun () ->
      let refused errs = not (List.is_empty errs) in
      let synth_info ?(positional_params = [ Cmi.Tensor; Cmi.Tensor ])
          ?(has_optional_label_string_list = true) ?(has_optional_node_label = true)
          ?(has_optional_spec_source_string = false) name : Cmi.value_info =
        {
          name;
          positional_params;
          has_optional_label_string_list;
          has_optional_node_label;
          has_optional_spec_source_string;
        }
      in
      let with_o name info = Map.set tdsl_o_by_name ~key:name ~data:info in
      p "control: symbolic operator added to Make_DSL.O without Ppx_shared.operators fails"
        (refused
           (check_operators
              ~o_by_name:(with_o "+++" (synth_info "+++"))
              ~dsl_by_name:tdsl_by_name ~is_operator:Ppx.is_operator ~operators
              ~unmapped_exceptions:unmapped_o_operators ~swapped_exceptions:swapped_mapped_operators));
      p "control: renamed Make_DSL.O binding absent from Make_DSL and operators fails"
        (refused
           (check_operators
              ~o_by_name:(with_o "alias_only" (synth_info "alias_only"))
              ~dsl_by_name:tdsl_by_name ~is_operator:Ppx.is_operator ~operators
              ~unmapped_exceptions:unmapped_o_operators ~swapped_exceptions:swapped_mapped_operators));
      p "control: Ppx_shared.operators key unbound in Make_DSL.O fails"
        (refused
           (check_operators ~o_by_name:tdsl_o_by_name ~dsl_by_name:tdsl_by_name
              ~is_operator:Ppx.is_operator ~operators:(("<~>", "add") :: operators)
              ~unmapped_exceptions:unmapped_o_operators ~swapped_exceptions:swapped_mapped_operators));
      p "control: Ppx_shared.operators target unbound in Make_DSL fails"
        (refused
           (check_operators ~o_by_name:tdsl_o_by_name ~dsl_by_name:tdsl_by_name
              ~is_operator:Ppx.is_operator
              ~operators:
                (List.map operators ~f:(fun (k, v) ->
                     if String.equal k "+" then (k, "no_such_dsl_fn") else (k, v)))
              ~unmapped_exceptions:unmapped_o_operators ~swapped_exceptions:swapped_mapped_operators));
      p "control: mapped operator with unexempted operand-order mismatch fails"
        (refused
           (check_operators ~o_by_name:tdsl_o_by_name ~dsl_by_name:tdsl_by_name
              ~is_operator:Ppx.is_operator ~operators ~unmapped_exceptions:unmapped_o_operators
              ~swapped_exceptions:[ "**." ]));
      p "control: stale swapped_mapped_operators exception fails when parameter order matches"
        (refused
           (check_operators ~o_by_name:tdsl_o_by_name ~dsl_by_name:tdsl_by_name
              ~is_operator:Ppx.is_operator ~operators ~unmapped_exceptions:unmapped_o_operators
              ~swapped_exceptions:("+" :: swapped_mapped_operators)));
      p "control: stale unmapped_o_operators exception fails once mapped"
        (refused
           (check_operators ~o_by_name:tdsl_o_by_name ~dsl_by_name:tdsl_by_name
              ~is_operator:Ppx.is_operator ~operators
              ~unmapped_exceptions:("mul" :: unmapped_o_operators)
              ~swapped_exceptions:swapped_mapped_operators));
      p "control: shared primitive added to Make_DSL.O without is_op_primitive fails"
        (refused
           (let op_primitive_names =
              List.filter Ppx.op_primitive_names ~f:(Fn.non (String.equal "exp2"))
            in
            check_op_primitives ~o_names:tdsl_o_names ~shared_primitives ~op_primitive_names
              ~is_op_primitive:(fun n -> mem op_primitive_names n)));
      p "control: name listed in is_op_primitive but unbound in Make_DSL.O fails"
        (refused
           (check_op_primitives
              ~o_names:(List.filter tdsl_o_names ~f:(Fn.non (String.equal "exp2")))
              ~shared_primitives ~op_primitive_names:Ppx.op_primitive_names
              ~is_op_primitive:Ppx.is_op_primitive));
      p "control: duplicate in is_op_primitive fails"
        (refused
           (check_op_primitives ~o_names:tdsl_o_names ~shared_primitives
              ~op_primitive_names:("add" :: Ppx.op_primitive_names)
              ~is_op_primitive:Ppx.is_op_primitive));
      p_all "control: dropping any name from dsl_function_names fails" Ppx.dsl_function_names
        ~f:(fun name ->
          refused
            (check_functions ~dsl_names:tdsl_names
               ~dsl_function_names:
                 (List.filter Ppx.dsl_function_names ~f:(Fn.non (String.equal name)))));
      p "control: dsl_function_names entry unbound in Make_DSL fails"
        (refused
           (check_functions
              ~dsl_names:(List.filter tdsl_names ~f:(Fn.non (String.equal "uniform")))
              ~dsl_function_names:Ppx.dsl_function_names));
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
           (check_tensor_operand_ops ~o_names:tdsl_o_names ~all_tensor_o_names
              ~tensor_operand_op_names:Ppx.tensor_operand_op_names
              ~extra_exceptions:("exp2" :: extra_tensor_operand_ops)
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
      p "control: string-first Make_DSL.O binding absent from named_spec_functions fails"
        (refused
           (check_named_spec_functions ~o_names:("einsum4" :: tdsl_o_names)
              ~dsl_names:("einsum4" :: tdsl_names)
              ~o_string_first_names:("einsum4" :: o_string_first_names)
              ~named_spec_functions:Einsum_parser.named_spec_functions ~operator_functions:[]));
      p "control: named_spec_functions entry unbound in Make_DSL.O fails"
        (refused
           (check_named_spec_functions ~o_names:tdsl_o_names ~dsl_names:tdsl_names
              ~o_string_first_names
              ~named_spec_functions:("no_such_spec_fn" :: Einsum_parser.named_spec_functions)
              ~operator_functions:[]));
      p "control: duplicate in named_spec_functions fails"
        (refused
           (check_named_spec_functions ~o_names:tdsl_o_names ~dsl_names:tdsl_names
              ~o_string_first_names
              ~named_spec_functions:("einsum" :: Einsum_parser.named_spec_functions)
              ~operator_functions:[]));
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
        (refused (compare_pairs ~what:"ternary_ops" [ ("where", "Where") ] [ ("where", "FMA") ]));
      p "control: duplicate pair on the Ir.Ops side of a %cd table fails"
        (refused
           (compare_pairs ~what:"binary_ops" [ ("add", "Add"); ("add", "Add") ] [ ("add", "Add") ])))
