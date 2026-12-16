(* gh-ocannl-2664: [C_syntax.op_syntax_idents] harvests reserved identifiers from a dialect's
   operator and precision-conversion tables. Unsupported pairs raise [Invalid_argument] or
   [Utils.User_error] and contribute no names; any other exception is a renderer bug and must
   propagate rather than silently dropping identifiers from [ident_blacklist]. *)
open Base
open Verdict.Claims
module Cs = Ir.C_syntax
module Ops = Ir.Ops

exception Injected_renderer_bug of string

module Base_dialect = Cs.Pure_C_config (struct
  let procs = [||]
  let full_printf_support = true
end)

let probe_dialect (module D : Cs.C_syntax_config) =
  let module S = Cs.C_syntax (D) in
  let probe = S.routine_name_probe ~prelude:"" ~compile:(fun _ -> Ok ()) in
  (probe.routine_floor_idents, S.kernel_ident)

let is_reserved (floor_idents, kernel_ident) name =
  List.mem floor_idents name ~equal:String.equal && String.equal (kernel_ident name) (name ^ "__")

let call_doc name args =
  let open PPrint in
  string name ^^ parens (separate (comma ^^ space) args)

let () =
  let custom_ternop = "dialect_ternop_ident" in
  let custom_binop = "dialect_binop_ident" in
  let custom_truth = "dialect_truth_ident" in
  let custom_unop = "dialect_unop_ident" in
  let custom_vec_unop = "dialect_vec_unop_ident" in
  let custom_conv = "dialect_conv_ident" in
  let custom_idents =
    [ custom_ternop; custom_binop; custom_truth; custom_unop; custom_vec_unop; custom_conv ]
  in

  let base_probe = probe_dialect (module Base_dialect) in
  p_none "fresh dialect identifiers are not reserved in Pure_C_config" custom_idents
    ~f:(is_reserved base_probe);

  let module Custom_dialect : Cs.C_syntax_config = struct
    include Base_dialect

    let ternop_syntax prec op v1 v2 v3 =
      match (prec, op) with
      | Ops.Single_prec _, Ops.FMA -> call_doc custom_ternop [ v1; v2; v3 ]
      | _ -> Base_dialect.ternop_syntax prec op v1 v2 v3

    let binop_syntax prec op v1 v2 =
      match (prec, op) with
      | Ops.Single_prec _, Ops.Max -> call_doc custom_binop [ v1; v2 ]
      | _ -> Base_dialect.binop_syntax prec op v1 v2

    let truth_conversion = function
      | Ops.Single_prec _ -> (custom_truth ^ "(", ")")
      | prec -> Base_dialect.truth_conversion prec

    let unop_syntax prec op v =
      match (prec, op) with
      | Ops.Single_prec _, Ops.Exp -> call_doc custom_unop [ v ]
      | _ -> Base_dialect.unop_syntax prec op v

    let vec_unop_syntax prec op v =
      match (prec, op) with
      | Ops.Single_prec _, Ops.Uint4x32_to_prec_uniform -> call_doc custom_vec_unop [ v ]
      | _ -> Base_dialect.vec_unop_syntax prec op v

    let convert_precision ~from ~to_ =
      match (from, to_) with
      | Ops.Single_prec _, Ops.Double_prec _ -> (custom_conv ^ "(", ")")
      | _ -> Base_dialect.convert_precision ~from ~to_
  end
  in
  let custom_probe = probe_dialect (module Custom_dialect) in
  p_all "all six operator-table hooks contribute their identifiers to ident_blacklist" custom_idents
    ~f:(is_reserved custom_probe);

  let raises_expected ~check dialect =
    match probe_dialect dialect with _ -> false | exception exn -> check exn
  in
  let is_injected tag = function Injected_renderer_bug s -> String.equal s tag | _ -> false in
  let is_failure msg = function Failure s -> String.equal s msg | _ -> false in

  let raising_dialects : (string * (unit -> bool)) list =
    [
      ( "ternop_syntax",
        fun () ->
          (* [C_syntax] runs [operand_conditionality_violations] before [op_syntax_idents]. Let the
             first call pass the conditionality check so the injection fires inside
             [op_syntax_idents]. *)
          let passed_conditionality = ref false in
          let module D : Cs.C_syntax_config = struct
            include Base_dialect

            let ternop_syntax prec op v1 v2 v3 =
              match (prec, op) with
              | Ops.Single_prec _, Ops.FMA when !passed_conditionality ->
                  raise (Injected_renderer_bug "ternop")
              | Ops.Single_prec _, Ops.FMA ->
                  passed_conditionality := true;
                  Base_dialect.ternop_syntax prec op v1 v2 v3
              | _ -> Base_dialect.ternop_syntax prec op v1 v2 v3
          end
          in
          raises_expected ~check:(is_injected "ternop") (module D) && !passed_conditionality );
      ( "binop_syntax during selection",
        fun () ->
          let passed_conditionality = ref false in
          let module D : Cs.C_syntax_config = struct
            include Base_dialect

            let binop_syntax prec op =
              match (prec, op) with
              | Ops.Single_prec _, Ops.Max when !passed_conditionality -> failwith "binop-select"
              | Ops.Single_prec _, Ops.Max ->
                  passed_conditionality := true;
                  Base_dialect.binop_syntax prec op
              | _ -> Base_dialect.binop_syntax prec op
          end
          in
          raises_expected ~check:(is_failure "binop-select") (module D) && !passed_conditionality );
      ( "binop_syntax during application",
        fun () ->
          let passed_conditionality = ref false in
          let module D : Cs.C_syntax_config = struct
            include Base_dialect

            let binop_syntax prec op v1 v2 =
              match (prec, op) with
              | Ops.Single_prec _, Ops.Max when !passed_conditionality ->
                  raise (Injected_renderer_bug "binop-apply")
              | Ops.Single_prec _, Ops.Max ->
                  passed_conditionality := true;
                  Base_dialect.binop_syntax prec op v1 v2
              | _ -> Base_dialect.binop_syntax prec op v1 v2
          end
          in
          raises_expected ~check:(is_injected "binop-apply") (module D) && !passed_conditionality );
      ( "truth_conversion",
        fun () ->
          let truth_ops_count =
            List.count Ops.all_of_binop ~f:(fun op ->
                Ops.equal_integer_valuation (Ops.binop_integer_valuation op) Ops.Truth)
          in
          let seen_conditionality = ref 0 in
          let module D : Cs.C_syntax_config = struct
            include Base_dialect

            let truth_conversion = function
              | Ops.Single_prec _ when !seen_conditionality >= truth_ops_count ->
                  raise (Injected_renderer_bug "truth")
              | Ops.Single_prec _ ->
                  Int.incr seen_conditionality;
                  ("", "")
              | prec -> Base_dialect.truth_conversion prec
          end
          in
          raises_expected ~check:(is_injected "truth") (module D)
          && !seen_conditionality = truth_ops_count );
      ( "unop_syntax",
        fun () ->
          let module D : Cs.C_syntax_config = struct
            include Base_dialect

            let unop_syntax prec op v =
              match (prec, op) with
              | Ops.Single_prec _, Ops.Exp -> failwith "unop"
              | _ -> Base_dialect.unop_syntax prec op v
          end
          in
          raises_expected ~check:(is_failure "unop") (module D) );
      ( "vec_unop_syntax",
        fun () ->
          let module D : Cs.C_syntax_config = struct
            include Base_dialect

            let vec_unop_syntax prec op v =
              match (prec, op) with
              | Ops.Single_prec _, Ops.Uint4x32_to_prec_uniform ->
                  raise (Injected_renderer_bug "vec-unop")
              | _ -> Base_dialect.vec_unop_syntax prec op v
          end
          in
          raises_expected ~check:(is_injected "vec-unop") (module D) );
      ( "convert_precision (Failure)",
        fun () ->
          let module D : Cs.C_syntax_config = struct
            include Base_dialect

            let convert_precision ~from ~to_ =
              match (from, to_) with
              | Ops.Single_prec _, Ops.Double_prec _ -> failwith "convert-failure"
              | _ -> Base_dialect.convert_precision ~from ~to_
          end
          in
          raises_expected ~check:(is_failure "convert-failure") (module D) );
      ( "convert_precision (custom exception)",
        fun () ->
          let module D : Cs.C_syntax_config = struct
            include Base_dialect

            let convert_precision ~from ~to_ =
              match (from, to_) with
              | Ops.Single_prec _, Ops.Double_prec _ ->
                  raise (Injected_renderer_bug "convert-custom")
              | _ -> Base_dialect.convert_precision ~from ~to_
          end
          in
          raises_expected ~check:(is_injected "convert-custom") (module D) );
    ]
  in
  p_all ~min:8
    "unexpected exceptions in every operator and conversion hook propagate instead of dropping \
     identifiers"
    raising_dialects ~f:(fun (_label, check_hook) -> check_hook ());

  let kept_ternop = "dialect_kept_ternop" in
  let kept_binop = "dialect_kept_binop" in
  let kept_truth = "dialect_kept_truth" in
  let kept_unop = "dialect_kept_unop" in
  let kept_vec_unop = "dialect_kept_vec_unop" in
  let kept_conv = "dialect_kept_conv" in
  let kept_idents = [ kept_ternop; kept_binop; kept_truth; kept_unop; kept_vec_unop; kept_conv ] in
  let module Refusing_dialect : Cs.C_syntax_config = struct
    include Base_dialect

    let ternop_syntax prec op v1 v2 v3 =
      match (prec, op) with
      | Ops.Double_prec _, Ops.FMA -> invalid_arg "unsupported ternop"
      | Ops.Single_prec _, Ops.FMA -> call_doc kept_ternop [ v1; v2; v3 ]
      | _ -> Base_dialect.ternop_syntax prec op v1 v2 v3

    let binop_syntax prec op =
      match (prec, op) with
      | Ops.Double_prec _, Ops.Max -> raise (Utils.User_error "unsupported binop select")
      | Ops.Half_prec _, Ops.Max -> fun _ _ -> invalid_arg "unsupported binop apply"
      | Ops.Single_prec _, Ops.Max -> fun v1 v2 -> call_doc kept_binop [ v1; v2 ]
      | _ -> Base_dialect.binop_syntax prec op

    let truth_conversion = function
      | Ops.Double_prec _ -> invalid_arg "unsupported truth"
      | Ops.Half_prec _ -> raise (Utils.User_error "unsupported truth")
      | Ops.Single_prec _ -> (kept_truth ^ "(", ")")
      | prec -> Base_dialect.truth_conversion prec

    let unop_syntax prec op v =
      match (prec, op) with
      | Ops.Double_prec _, Ops.Exp -> raise (Utils.User_error "unsupported unop")
      | Ops.Single_prec _, Ops.Exp -> call_doc kept_unop [ v ]
      | _ -> Base_dialect.unop_syntax prec op v

    let vec_unop_syntax prec op v =
      match (prec, op) with
      | Ops.Double_prec _, Ops.Uint4x32_to_prec_uniform -> invalid_arg "unsupported vec_unop"
      | Ops.Single_prec _, Ops.Uint4x32_to_prec_uniform -> call_doc kept_vec_unop [ v ]
      | _ -> Base_dialect.vec_unop_syntax prec op v

    let convert_precision ~from ~to_ =
      match (from, to_) with
      | Ops.Double_prec _, Ops.Half_prec _ -> invalid_arg "unsupported convert"
      | Ops.Half_prec _, Ops.Double_prec _ -> raise (Utils.User_error "unsupported convert")
      | Ops.Single_prec _, Ops.Double_prec _ -> (kept_conv ^ "(", ")")
      | _ -> Base_dialect.convert_precision ~from ~to_
  end
  in
  let refusing_probe = probe_dialect (module Refusing_dialect) in
  p_all "Invalid_argument and Utils.User_error refusals are skipped without dropping supported arms"
    kept_idents ~f:(is_reserved refusing_probe);

  let module Input = struct
    let procs = [||]
  end in
  let module Cuda_dialect =
    Ir.Cuda_like_config.Make
      (struct
        include Ir.Cuda_like_config.Cuda

        let builtins = []
      end)
      (Input)
  in
  let module Hip_dialect =
    Ir.Cuda_like_config.Make
      (struct
        include Ir.Cuda_like_config.Hip

        let builtins = []
      end)
      (Input)
  in
  let cuda_probe = probe_dialect (module Cuda_dialect) in
  let hip_probe = probe_dialect (module Hip_dialect) in
  p
    "CUDA dialect instantiates under narrowed op_syntax_idents and reserves ocannl_pow_f32 and \
     __hadd"
    (is_reserved cuda_probe "ocannl_pow_f32"
    && List.mem (fst cuda_probe) "__hadd" ~equal:String.equal);
  p "HIP dialect instantiates under narrowed op_syntax_idents and reserves ocannl_sinf"
    (is_reserved hip_probe "ocannl_sinf")
