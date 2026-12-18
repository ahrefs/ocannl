(* gh-ocannl-2924: [Low_level.rewrite_one_hot_reductions]'s unrounded [Local_scope] arm keeps the
   accumulator-shaped scope [Set_local (id, 0.); Set_local (id, Get_local id + gather)], matching
   the rounded [Read_local_scope] arm (gh-ocannl-2871) and the materialized reduction loop.

   Unconditionally collapsing [Local_scope { id; body; _ }] to [gather] broke three invariants: 1.
   IEEE signed-zero parity ([+0.0 + (-0.0) = +0.0]): a virtualized one-hot lookup over a table
   containing [-0.0] preserved [-0.0] on strict-IEEE backends where the materialized reduction
   produces [+0.0]. 2. Binder preservation: a sibling [Get_local id] reader beside the scope lost
   its binder, causing [Low_level.validate_local_binders] to refuse the routine. 3. Precision /
   accumulator residency: collapsing a narrowing scope (e.g. f64 table into an f32 scope read by an
   f64 consumer) dropped the scope's narrowing conversion.

   Pinned invariants (executed against materialized twins on the configured backend): - Signed-zero
   bit-level parity ([Int64.bits_of_float]) for bounded [Where], unbounded [Where] (with OOB
   indices), and bounded [Mul] unrounded one-hot reductions. - Sibling [Get_local id] reader beside
   an unrounded [Local_scope] (bounded and unbounded): passes [unbound_local_violation] and
   [validate_local_binders], compiles, and executes bitwise equal to the materialized twin. -
   Narrowing unrounded scope (f64 table -> f32 virtual one-hot -> f64 output, on [supports_f64]
   backends): preserves the f32 narrowing, matching the materialized f32 reduction bitwise. *)

open Base
module LL = Ir.Low_level
module Ops = Ir.Ops
open Verdict.Claims

let n = 8

type node = ?prec:Ops.prec -> ?dims:int array -> string -> Ir.Tnode.t

let node_maker ~first_id : node =
  let next = ref first_id in
  fun ?(prec = Ops.single) ?(dims = [| n |]) label ->
    let id = !next in
    next := id + 1;
    Ll_test.node_factory ~prec ~first_id:id ~dims () label

let with_pinned_virtualize_settings f =
  Ll_test.with_virtualize_settings
    {
      (Ll_test.virtualize_settings_snapshot ()) with
      max_visits = 2;
      max_inline_reduction = 16;
      max_inline_fanin = 8;
    }
    f

let backend = Context.backend_name (Context.auto ())

(* HIP's default [-ffast-math] implies [-fno-signed-zeros] (sum_signed_zero.ml): bit-level sign of
   zero is only pinned where signed zeros are kept (cc, Metal, CUDA, and HIP with
   [hip_fast_math=false]). *)
let signs_kept =
  not (String.equal (String.lowercase backend) "hip" && Ir.Cuda_like_config.hip_fast_math ())

let sign_leg = Verdict.leg ~when_:signs_kept ~on:"hip under its fast-math umbrella" ()

let f64_leg =
  Verdict.leg ~when_:(Context.codegen_capabilities (Context.auto ())).supports_f64 ~on:backend ()

let same_bits a b = Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b)

let hex_array arr =
  Array.to_list arr |> List.map ~f:(Printf.sprintf "%h") |> String.concat ~sep:", "

type ir_counts = { vocab_loops : int; gathers : int; wheres : int; rounds : int }

let inspect_ir (llc : LL.t) : ir_counts =
  let vocab_loops = ref 0 and gathers = ref 0 and wheres = ref 0 and rounds = ref 0 in
  Ll_test.walk llc
    ~on_stmt:(function
      | LL.For_loop { from_ = 0; to_; body; _ } when to_ = n - 1 ->
          let has_cmpeq = ref false in
          Ll_test.walk body ~on_scalar:(function
            | LL.Binop (Ops.Cmpeq, _, _) -> has_cmpeq := true
            | _ -> ());
          if !has_cmpeq then Int.incr vocab_loops
      | _ -> ())
    ~on_scalar:(function
      | LL.Get_dynamic _ -> Int.incr gathers
      | LL.Ternop (Ops.Where, _, _, _) -> Int.incr wheres
      | LL.Round_read _ -> Int.incr rounds
      | _ -> ());
  { vocab_loops = !vocab_loops; gathers = !gathers; wheres = !wheres; rounds = !rounds }

(* Discriminating table: even indices hold [-0.0], odd indices hold distinct exact dyadic values. *)
let neg_zero_tbl = [| -0.0; 1.5; -0.0; -2.25; -0.0; 3.75; -0.0; -4.5 |]

(* Unbounded index vector hitting [-0.0] rows (0, 2, 4, 6), non-zero rows (1, 5), and OOB (-1,
   n). *)
let unbounded_ids = [| 0.; 1.; 2.; -1.; 4.; 5.; Float.of_int n; 6. |]

let one_hot_contrib ~form ~tbl ~idx_expr ~k ~val_prec =
  let cmpeq = LL.Binop (Ops.Cmpeq, (LL.Embed_index (Ll_test.iter k), Ops.int32), idx_expr) in
  let tbl_read = Ll_test.get tbl [| Ll_test.iter k |] in
  match form with
  | `Where ->
      LL.Ternop (Ops.Where, (cmpeq, Ops.int32), (tbl_read, val_prec), (LL.Constant 0., val_prec))
  | `Mul -> LL.Binop (Ops.Mul, (cmpeq, Ops.int32), (tbl_read, val_prec))

let () =
  (* === Case 1: signed-zero bit-level parity on unrounded Local_scope === *)
  Verdict.case "unrounded Local_scope: signed-zero bit parity against materialized" (fun () ->
      let run_one_hot ~label ~first_id ~virtual_lookup ~bounded ~form =
        let node = node_maker ~first_id in
        let tbl = node "ohls_tbl"
        and ids = node ~prec:Ops.int32 "ohls_ids"
        and lookup = node "ohls_lookup"
        and out = node "ohls_out" in
        if virtual_lookup then Ll_test.virtualize lookup;
        let i1 = Ll_test.sym () and k = Ll_test.sym () and i2 = Ll_test.sym () in
        let idx_expr =
          if bounded then (LL.Embed_index (Ll_test.iter i1), Ops.int32)
          else (Ll_test.get ids [| Ll_test.iter i1 |], Ops.int32)
        in
        let contribution = one_hot_contrib ~form ~tbl ~idx_expr ~k ~val_prec:Ops.single in
        let llc =
          LL.unflat_lines
            [
              LL.Zero_out lookup;
              Ll_test.loop_n i1 n
                (Ll_test.loop_n k n
                   (Ll_test.set_at lookup (Ll_test.iter i1)
                      (Ll_test.add_own (Ll_test.get lookup [| Ll_test.iter i1 |]) contribution)));
              Ll_test.loop_n i2 n
                (Ll_test.set_at out (Ll_test.iter i2) (Ll_test.get lookup [| Ll_test.iter i2 |]));
            ]
        in
        let materialized =
          (if virtual_lookup then [] else [ lookup ])
          @ if bounded then [ tbl; out ] else [ tbl; ids; out ]
        in
        let seed =
          if bounded then [ (tbl, neg_zero_tbl); (out, Ll_test.blank n) ]
          else [ (tbl, neg_zero_tbl); (ids, unbounded_ids); (out, Ll_test.blank n) ]
        in
        let opt, got =
          with_pinned_virtualize_settings (fun () ->
              Ll_test.optimize_and_execute ~materialized ~name:label llc ~seed ~read:[ out ])
        in
        (List.hd_exn got, opt, lookup)
      in
      let want_bounded = Array.map neg_zero_tbl ~f:(fun x -> if Float.(x = 0.) then 0.0 else x) in
      let want_unbounded =
        Array.map unbounded_ids ~f:(fun idf ->
            let idx = Int.of_float idf in
            if idx < 0 || idx >= n then 0.0
            else
              let v = neg_zero_tbl.(idx) in
              if Float.(v = 0.) then 0.0 else v)
      in
      List.iter
        [
          ("bounded Where", true, `Where, want_bounded, 0, 29700);
          ("unbounded Where", false, `Where, want_unbounded, 1, 29720);
          ("bounded Mul", true, `Mul, want_bounded, 0, 29740);
        ]
        ~f:(fun (tag, bounded, form, want, expected_wheres, base_id) ->
          let safe_tag = String.tr ~target:' ' ~replacement:'_' tag in
          let got_mat, _, _ =
            run_one_hot ~label:("ohls_sz_mat_" ^ safe_tag) ~first_id:base_id ~virtual_lookup:false
              ~bounded ~form
          in
          let got_virt, opt_virt, lookup_virt =
            run_one_hot ~label:("ohls_sz_virt_" ^ safe_tag) ~first_id:(base_id + 10)
              ~virtual_lookup:true ~bounded ~form
          in
          let c = inspect_ir opt_virt.LL.llc in
          Stdio.eprintf
            "ohls %s (not part of the golden): mat=[%s] virt=[%s] loops=%d gathers=%d wheres=%d \
             rounds=%d\n"
            tag (hex_array got_mat) (hex_array got_virt) c.vocab_loops c.gathers c.wheres c.rounds;
          pf "%s: virtual lookup stays inlined and rewrites unrounded to Get_dynamic" tag
            (Ll_test.known_virtual opt_virt lookup_virt
            && c.vocab_loops = 0 && c.gathers = 1 && c.wheres = expected_wheres && c.rounds = 0);
          p_all2
            (Printf.sprintf "%s: virtual matches materialized by value" tag)
            got_virt got_mat ~f:Float.equal;
          in_leg ~leg:sign_leg
            (Printf.sprintf "%s: materialized turns -0.0 into +0.0 (by bits)" tag) (fun l ->
              p_all2 l got_mat want ~f:same_bits);
          in_leg ~leg:sign_leg (Printf.sprintf "%s: virtual matches materialized by bits" tag)
            (fun l -> p_all2 l got_virt got_mat ~f:same_bits)));

  (* === Case 2: sibling Get_local id reader beside an unrounded Local_scope === *)
  Verdict.case "unrounded Local_scope: sibling Get_local reader keeps binder and parity" (fun () ->
      let run_sibling ~tag ~bounded ~base_id =
        let safe_tag = String.tr ~target:' ' ~replacement:'_' tag in
        (* Materialized twin: [lookup] is materialized; [out[i] = lookup[i] + lookup[i] * 2.0]. *)
        let mat_node = node_maker ~first_id:base_id in
        let mat_tbl = mat_node "ohs_mtbl"
        and mat_ids = mat_node ~prec:Ops.int32 "ohs_mids"
        and mat_lookup = mat_node "ohs_mlookup"
        and mat_out = mat_node "ohs_mout" in
        let mi1 = Ll_test.sym () and mk = Ll_test.sym () and mi2 = Ll_test.sym () in
        let mat_idx =
          if bounded then (LL.Embed_index (Ll_test.iter mi1), Ops.int32)
          else (Ll_test.get mat_ids [| Ll_test.iter mi1 |], Ops.int32)
        in
        let mat_contrib =
          one_hot_contrib ~form:`Where ~tbl:mat_tbl ~idx_expr:mat_idx ~k:mk ~val_prec:Ops.single
        in
        let mat_llc =
          LL.unflat_lines
            [
              LL.Zero_out mat_lookup;
              Ll_test.loop_n mi1 n
                (Ll_test.loop_n mk n
                   (Ll_test.set_at mat_lookup (Ll_test.iter mi1)
                      (Ll_test.add_own (Ll_test.get mat_lookup [| Ll_test.iter mi1 |]) mat_contrib)));
              Ll_test.loop_n mi2 n
                (Ll_test.set_at mat_out (Ll_test.iter mi2)
                   (Ll_test.add_own
                      (Ll_test.get mat_lookup [| Ll_test.iter mi2 |])
                      (Ll_test.mul_own
                         (Ll_test.get mat_lookup [| Ll_test.iter mi2 |])
                         (Ll_test.c 2.))));
            ]
        in
        let mat_materialized =
          if bounded then [ mat_tbl; mat_lookup; mat_out ]
          else [ mat_tbl; mat_ids; mat_lookup; mat_out ]
        in
        let mat_seed =
          if bounded then [ (mat_tbl, neg_zero_tbl); (mat_out, Ll_test.blank n) ]
          else [ (mat_tbl, neg_zero_tbl); (mat_ids, unbounded_ids); (mat_out, Ll_test.blank n) ]
        in
        let _, got_mat_list =
          with_pinned_virtualize_settings (fun () ->
              Ll_test.optimize_and_execute ~materialized:mat_materialized
                ~name:("ohls_sib_mat_" ^ safe_tag) mat_llc ~seed:mat_seed ~read:[ mat_out ])
        in
        let got_mat = List.hd_exn got_mat_list in

        (* Sibling-reader IR: unrounded [Local_scope id] paired with sibling [Get_local id *
           2.0]. *)
        let sib_node = node_maker ~first_id:(base_id + 10) in
        let sib_tbl = sib_node "ohs_stbl"
        and sib_ids = sib_node ~prec:Ops.int32 "ohs_sids"
        and sib_acc = sib_node "ohs_sacc"
        and sib_out = sib_node "ohs_sout" in
        Ll_test.virtualize sib_acc;
        let sib_id = LL.get_scope sib_acc in
        let si = Ll_test.sym () and sk = Ll_test.sym () in
        let sib_idx =
          if bounded then (LL.Embed_index (Ll_test.iter si), Ops.int32)
          else (Ll_test.get sib_ids [| Ll_test.iter si |], Ops.int32)
        in
        let sib_contrib =
          one_hot_contrib ~form:`Where ~tbl:sib_tbl ~idx_expr:sib_idx ~k:sk ~val_prec:Ops.single
        in
        let sib_scope_body =
          LL.Seq
            ( LL.Set_local (sib_id, LL.Constant 0.),
              Ll_test.loop_n sk n
                (LL.Set_local (sib_id, Ll_test.add_own (LL.Get_local sib_id) sib_contrib)) )
        in
        let sib_llc =
          Ll_test.loop_n si n
            (Ll_test.set_at sib_out (Ll_test.iter si)
               (Ll_test.add_own
                  (Ll_test.scope_of ~orig_indices:[| Ll_test.iter si |] sib_id sib_scope_body)
                  (Ll_test.mul_own (LL.Get_local sib_id) (Ll_test.c 2.))))
        in
        let rewritten = LL.rewrite_one_hot_reductions sib_llc in
        let c_rewritten = inspect_ir rewritten in
        pf "sibling %s: rewrite_one_hot_reductions lowers to Get_dynamic without vocab loop" tag
          (c_rewritten.vocab_loops = 0 && c_rewritten.gathers = 1 && c_rewritten.rounds = 0);
        let violation = LL.unbound_local_violation rewritten in
        Option.iter violation ~f:(fun msg ->
            Stdio.eprintf "sibling %s unbound_local_violation (not part of the golden): %s\n" tag
              msg);
        pf "sibling %s: unbound_local_violation accepts rewritten IR" tag (Option.is_none violation);
        let sib_materialized =
          if bounded then [ sib_tbl; sib_out ] else [ sib_tbl; sib_ids; sib_out ]
        in
        let sib_seed =
          if bounded then [ (sib_tbl, neg_zero_tbl); (sib_out, Ll_test.blank n) ]
          else [ (sib_tbl, neg_zero_tbl); (sib_ids, unbounded_ids); (sib_out, Ll_test.blank n) ]
        in
        let exec_res =
          try
            let _, got =
              with_pinned_virtualize_settings (fun () ->
                  Ll_test.optimize_and_execute ~materialized:sib_materialized
                    ~name:("ohls_sib_exec_" ^ safe_tag) sib_llc ~seed:sib_seed ~read:[ sib_out ])
            in
            Ok (List.hd_exn got)
          with Invalid_argument msg ->
            Stdio.eprintf "sibling %s refused (not part of the golden): %s\n" tag msg;
            Error msg
        in
        pf "sibling %s: full pipeline compiles and executes without validate_local_binders refusal"
          tag (Result.is_ok exec_res);
        let got_sib =
          match exec_res with Ok arr -> arr | Error _ -> Array.create ~len:n Float.nan
        in
        Stdio.eprintf "sibling %s (not part of the golden): mat=[%s] sib=[%s]\n" tag
          (hex_array got_mat) (hex_array got_sib);
        p_all2
          (Printf.sprintf "sibling %s: executed values equal materialized twin" tag)
          got_sib got_mat ~f:Float.equal;
        in_leg ~leg:sign_leg
          (Printf.sprintf "sibling %s: executed values equal materialized twin by bits" tag)
          (fun l -> p_all2 l got_sib got_mat ~f:same_bits)
      in
      run_sibling ~tag:"bounded" ~bounded:true ~base_id:29760;
      run_sibling ~tag:"unbounded" ~bounded:false ~base_id:29780);

  (* === Case 3: narrowing unrounded scope (f64 table -> f32 scope -> f64 output) === *)
  Verdict.case "unrounded Local_scope: narrowing f64 -> f32 -> f64 keeps scope precision" (fun () ->
      let outcome =
        if not (Context.codegen_capabilities (Context.auto ())).supports_f64 then None
        else
          let s i = Float.ldexp (if i % 2 = 0 then 1. else -1.) (i / 2) in
          (* [1 + 2^-25] is distinct from [1] in f64, and rounds to [1] in f32. *)
          let tbl_seed = Array.init n ~f:(fun i -> s i *. (1. +. Float.ldexp 1. (-25))) in
          let want = Array.init n ~f:s in
          let run_narrow ~label ~first_id ~virtual_lookup =
            let node = node_maker ~first_id in
            let tbl = node ~prec:Ops.double "ohn_tbl"
            and lookup = node ~prec:Ops.single "ohn_lookup"
            and out = node ~prec:Ops.double "ohn_out" in
            if virtual_lookup then Ll_test.virtualize lookup;
            let i1 = Ll_test.sym () and k = Ll_test.sym () and i2 = Ll_test.sym () in
            let contrib =
              LL.Ternop
                ( Ops.Where,
                  ( LL.Binop
                      ( Ops.Cmpeq,
                        (LL.Embed_index (Ll_test.iter k), Ops.int32),
                        (LL.Embed_index (Ll_test.iter i1), Ops.int32) ),
                    Ops.int32 ),
                  (Ll_test.get tbl [| Ll_test.iter k |], Ops.double),
                  (LL.Constant 0., Ops.single) )
            in
            let llc =
              LL.unflat_lines
                [
                  LL.Zero_out lookup;
                  Ll_test.loop_n i1 n
                    (Ll_test.loop_n k n
                       (Ll_test.set_at lookup (Ll_test.iter i1)
                          (Ll_test.add_own (Ll_test.get lookup [| Ll_test.iter i1 |]) contrib)));
                  Ll_test.loop_n i2 n
                    (Ll_test.set_at out (Ll_test.iter i2)
                       (Ll_test.get lookup [| Ll_test.iter i2 |]));
                ]
            in
            let materialized = if virtual_lookup then [ tbl; out ] else [ tbl; lookup; out ] in
            let opt, got =
              with_pinned_virtualize_settings (fun () ->
                  Ll_test.optimize_and_execute ~materialized ~name:label llc
                    ~seed:[ (tbl, tbl_seed); (out, Ll_test.blank n) ]
                    ~read:[ out ])
            in
            (List.hd_exn got, opt, lookup)
          in
          let got_mat, _, _ =
            run_narrow ~label:"ohls_narrow_mat" ~first_id:29800 ~virtual_lookup:false
          in
          let got_virt, opt_virt, lookup_virt =
            run_narrow ~label:"ohls_narrow_virt" ~first_id:29810 ~virtual_lookup:true
          in
          let c = inspect_ir opt_virt.LL.llc in
          Stdio.eprintf
            "ohls narrow (not part of the golden): mat=[%s] virt=[%s] loops=%d gathers=%d rounds=%d\n"
            (hex_array got_mat) (hex_array got_virt) c.vocab_loops c.gathers c.rounds;
          Some (got_mat, got_virt, want, Ll_test.known_virtual opt_virt lookup_virt, c)
      in
      in_leg ~leg:f64_leg
        "f64->f32->f64: virtual lookup stays inlined and rewrites unrounded to Get_dynamic"
        (fun l ->
          let _, _, _, is_virt, c = Option.value_exn outcome in
          p l (is_virt && c.vocab_loops = 0 && c.gathers = 1 && c.rounds = 0));
      in_leg ~leg:f64_leg "f64->f32->f64: materialized reduction narrows to f32" (fun l ->
          let got_mat, _, want, _, _ = Option.value_exn outcome in
          p_all2 l got_mat want ~f:same_bits);
      in_leg ~leg:f64_leg "f64->f32->f64: virtual reduction matches materialized f32 narrowing"
        (fun l ->
          let got_mat, got_virt, _, _, _ = Option.value_exn outcome in
          p_all2 l got_virt got_mat ~f:same_bits))
