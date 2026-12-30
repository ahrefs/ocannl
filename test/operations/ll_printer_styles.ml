(** Parity and distinction checks for [Low_level.to_doc] ([%cd] syntax) and the documented
    [Low_level.to_doc_cstyle] debugging surface (C-style operator spellings) across every operator
    family and precision-threading position (ahrefs/ocannl#2936, row G6 / LL-25;
    ahrefs/ocannl#2974). *)

open Base
module Idx = Ir.Indexing
module LL = Ir.Low_level
module Ll = Ll_test
module Ops = Ir.Ops
module Tn = Ir.Tnode
open Verdict.Claims

let make_node ~id ~prec label =
  Tn.Create.node prec ~id ~label:(Tn.Label.of_string label)
    ~unpadded_dims:(lazy [| 4 |])
    ~padding:(lazy None)
    ()

let render doc =
  let b = Buffer.create 256 in
  PPrint.ToBuffer.pretty 1.0 240 b doc;
  String.strip (Buffer.contents b)

let cd llc =
  Utils.with_stated_config
    [ ("ll_ident_style", "heuristic"); ("output_prec_in_ll_files", "false") ]
    (fun () -> render (LL.to_doc () llc))

let cs llc =
  Utils.with_stated_config
    [ ("ll_ident_style", "heuristic"); ("output_prec_in_ll_files", "false") ]
    (fun () -> render (LL.to_doc_cstyle () llc))

let z = [| Ll.fixed 0 |]
let get tn = Ll.get tn z
let arg p s = (s, p)
let set tn llsc = Ll.set tn z llsc

let () =
  let a = make_node ~id:2936001 ~prec:(Tn.Specified Ops.single) "a"
  and b = make_node ~id:2936002 ~prec:(Tn.Specified Ops.single) "b"
  and c = make_node ~id:2936003 ~prec:(Tn.Specified Ops.single) "c"
  and dst_f32 = make_node ~id:2936004 ~prec:(Tn.Specified Ops.single) "dst_f32"
  and dst_f64 = make_node ~id:2936005 ~prec:(Tn.Specified Ops.double) "dst_f64"
  and dst_i32 = make_node ~id:2936006 ~prec:(Tn.Specified Ops.int32) "dst_i32"
  and dst_f16 = make_node ~id:2936007 ~prec:(Tn.Specified Ops.half) "dst_f16"
  and dst_u4 = make_node ~id:2936008 ~prec:(Tn.Specified Ops.uint4x32) "dst_u4"
  and dst_unset = make_node ~id:2936009 ~prec:(Tn.Default Ops.double) "dst_unset"
  and idx_tn = make_node ~id:2936010 ~prec:(Tn.Specified Ops.int32) "idx"
  and tbl_tn = make_node ~id:2936011 ~prec:(Tn.Specified Ops.double) "tbl" in

  (* --- Binop: nice infix vs fallback, projections, and PPrint break point --- *)
  let pow_expr = LL.Binop (Ops.ToPowOf, arg Ops.single (get a), arg Ops.single (get b)) in
  p "binop nice-infix (ToPowOf) in %cd"
    (String.equal (cd (set dst_f32 pow_expr)) "dst_f32[0] := (a[0] ** b[0]);");
  p "binop nice-infix (ToPowOf) in cstyle single"
    (String.equal (cs (set dst_f32 pow_expr)) "dst_f32[0] := powf(a[0], b[0]);");
  p "binop nice-infix (ToPowOf) in cstyle double"
    (String.equal (cs (set dst_f64 pow_expr)) "dst_f64[0] := pow(a[0], b[0]);");

  let rng_expr =
    LL.Binop (Ops.Threefry4x32_light, arg Ops.uint4x32 (get a), arg Ops.uint4x32 (get b))
  in
  p "binop nice-infix (Threefry4x32_light) in %cd"
    (String.equal (cd (set dst_u4 rng_expr)) "dst_u4[0] := (a[0] ^^ b[0]);");
  p "binop nice-infix (Threefry4x32_light) in cstyle"
    (String.equal
       (cs (set dst_u4 rng_expr))
       "dst_u4[0] := arrayjit_threefry4x32_light(a[0], b[0]);");

  let gate_expr = LL.Binop (Ops.Relu_gate, arg Ops.single (get a), arg Ops.single (get b)) in
  p "binop fallback (Relu_gate) in %cd"
    (String.equal (cd (set dst_f32 gate_expr)) "dst_f32[0] := relu_gate(a[0], b[0]);");
  p "binop fallback (Relu_gate) in cstyle single"
    (String.equal (cs (set dst_f32 gate_expr)) "dst_f32[0] := (a[0] > 0.0f ? b[0] : 0.0f);");
  p "binop fallback (Relu_gate) in cstyle int32"
    (String.equal (cs (set dst_i32 gate_expr)) "dst_i32[0] := (a[0] > 0 ? b[0] : 0);");

  let max_expr = LL.Binop (Ops.Max, arg Ops.single (get a), arg Ops.single (get b)) in
  p "binop fallback (Max) in %cd"
    (String.equal (cd (set dst_f32 max_expr)) "dst_f32[0] := max(a[0], b[0]);");
  p "binop fallback (Max) in cstyle single"
    (String.equal (cs (set dst_f32 max_expr)) "dst_f32[0] := fmaxf(a[0], b[0]);");
  p "binop fallback (Max) in cstyle double"
    (String.equal (cs (set dst_f64 max_expr)) "dst_f64[0] := fmax(a[0], b[0]);");

  let arg1_expr = LL.Binop (Ops.Arg1, arg Ops.single (get a), arg Ops.single (get b)) in
  let arg2_expr = LL.Binop (Ops.Arg2, arg Ops.single (get a), arg Ops.single (get b)) in
  p "binop Arg1/Arg2 unwrap in both styles"
    (String.equal (cd (set dst_f32 arg1_expr)) "dst_f32[0] := a[0];"
    && String.equal (cs (set dst_f32 arg1_expr)) "dst_f32[0] := a[0];"
    && String.equal (cd (set dst_f32 arg2_expr)) "dst_f32[0] := b[0];"
    && String.equal (cs (set dst_f32 arg2_expr)) "dst_f32[0] := b[0];");

  let add_expr = LL.Binop (Ops.Add, arg Ops.single (get a), arg Ops.single (get b)) in
  p "binop Add spells infix in both styles"
    (String.equal (cd (set dst_f32 add_expr)) "dst_f32[0] := (a[0] + b[0]);"
    && String.equal (cs (set dst_f32 add_expr)) "dst_f32[0] := (a[0] + b[0]);");

  (* --- Ternop: Where and FMA --- *)
  let where_expr =
    LL.Ternop (Ops.Where, arg Ops.single (get c), arg Ops.single (get a), arg Ops.single (get b))
  in
  p "ternop (Where) in %cd"
    (String.equal (cd (set dst_f32 where_expr)) "dst_f32[0] := where(c[0], a[0], b[0]);");
  p "ternop (Where) in cstyle single"
    (String.equal
       (cs (set dst_f32 where_expr))
       "dst_f32[0] := ((c[0]) != 0.0 ? ( a[0]) : ( b[0]));");
  p "ternop (Where) in cstyle int32"
    (String.equal (cs (set dst_i32 where_expr)) "dst_i32[0] := ((c[0]) != 0 ? ( a[0]) : ( b[0]));");

  let fma_expr =
    LL.Ternop (Ops.FMA, arg Ops.single (get a), arg Ops.single (get b), arg Ops.single (get c))
  in
  p "ternop (FMA) in %cd"
    (String.equal (cd (set dst_f32 fma_expr)) "dst_f32[0] := fma(a[0], b[0], c[0]);");
  p "ternop (FMA) in cstyle single"
    (String.equal (cs (set dst_f32 fma_expr)) "dst_f32[0] := fmaf(a[0], b[0], c[0]);");
  p "ternop (FMA) in cstyle double"
    (String.equal (cs (set dst_f64 fma_expr)) "dst_f64[0] := fma(a[0], b[0], c[0]);");

  (* --- Unop: Identity, Exp, Relu --- *)
  let id_expr = LL.Unop (Ops.Identity, arg Ops.single (get a)) in
  p "unop Identity unwraps in both styles"
    (String.equal (cd (set dst_f32 id_expr)) "dst_f32[0] := a[0];"
    && String.equal (cs (set dst_f32 id_expr)) "dst_f32[0] := a[0];");

  let exp_expr = LL.Unop (Ops.Exp, arg Ops.single (get a)) in
  p "unop (Exp) in %cd" (String.equal (cd (set dst_f32 exp_expr)) "dst_f32[0] := exp(a[0]);");
  p "unop (Exp) in cstyle single"
    (String.equal (cs (set dst_f32 exp_expr)) "dst_f32[0] := expf(a[0]);");
  p "unop (Exp) in cstyle double"
    (String.equal (cs (set dst_f64 exp_expr)) "dst_f64[0] := exp(a[0]);");

  let relu_expr = LL.Unop (Ops.Relu, arg Ops.single (get a)) in
  p "unop (Relu) in %cd" (String.equal (cd (set dst_f32 relu_expr)) "dst_f32[0] := relu(a[0]);");
  p "unop (Relu) in cstyle single"
    (String.equal (cs (set dst_f32 relu_expr)) "dst_f32[0] := fmaxf(0.0, a[0]);");
  p "unop (Relu) in cstyle int32"
    (String.equal (cs (set dst_i32 relu_expr)) "dst_i32[0] := OCANNL_MAX(0, a[0]);");

  (* --- Set_from_vec: settled and unsettled --- *)
  let vec_f16 =
    Ll.set_from_vec ~length:8 ~vec_unop:Ops.Uint4x32_to_prec_uniform dst_f16 z
      (arg Ops.uint4x32 (get dst_u4))
  in
  p "Set_from_vec in %cd"
    (String.equal (cd vec_f16) "dst_f16[0]<8> := uint4x32_to_prec_uniform(dst_u4[0], <8>);");
  p "Set_from_vec in cstyle half"
    (String.equal (cs vec_f16) "dst_f16[0]<8> := uint4x32_to_half_uniform_vec(dst_u4[0]);");

  let vec_unset =
    Ll.set_from_vec ~length:4 ~vec_unop:Ops.Uint4x32_to_prec_uniform dst_unset z
      (arg Ops.uint4x32 (get dst_u4))
  in
  p "Set_from_vec unsettled in cstyle shows single and unsettled note"
    (String.equal (cs vec_unset)
       "dst_unset[0]<4> := uint4x32_to_single_uniform_vec(dst_u4[0]); /* precision unsettled */");

  (* --- Scan_loop: settled and unsettled carry precision threading --- *)
  let s_idx = Ll.sym () in
  let s_name = Idx.symbol_ident s_idx in
  let mk_scan ~tn ~name =
    let cr = Ll.carry ~init:exp_expr tn in
    let prev_s = Printf.sprintf "v%d_%s" cr.prev.scope_id name
    and next_s = Printf.sprintf "v%d_%s" cr.next.scope_id name in
    (Ll.scan ~upto:3 s_idx ~carried:[ cr ] (Ll.set_next cr (Ll.prev cr)), prev_s, next_s)
  in
  let scan_f32, prev_f32, next_f32 = mk_scan ~tn:dst_f32 ~name:"dst_f32" in
  p "Scan_loop settled single in %cd"
    (String.equal (cd scan_f32)
       (Printf.sprintf "scan %s = 0 to 3 carrying [%s <- %s := exp(a[0])] { %s := %s; }" s_name
          prev_f32 next_f32 next_f32 prev_f32));
  p "Scan_loop settled single in cstyle"
    (String.equal (cs scan_f32)
       (Printf.sprintf "scan %s = 0 to 3 carrying [%s <- %s := expf(a[0])] { %s := %s; }" s_name
          prev_f32 next_f32 next_f32 prev_f32));
  let scan_unset, prev_u, next_u = mk_scan ~tn:dst_unset ~name:"dst_unset" in
  p "Scan_loop unsettled in cstyle appends unsettled note on carry and Set_local"
    (String.equal (cs scan_unset)
       (Printf.sprintf
          "scan %s = 0 to 3 carrying [%s <- %s := expf(a[0]) /* precision unsettled */] { %s := \
           %s; /* precision unsettled */ }"
          s_name prev_u next_u next_u prev_u));

  (* --- If: condition precision threading --- *)
  let if_f32 = Ll.if_at Ops.single exp_expr LL.Noop in
  let if_f64 = Ll.if_at Ops.double exp_expr LL.Noop in
  p "If condition in %cd" (String.equal (cd if_f32) "if exp(a[0]) != 0 {  }");
  p "If condition threads cprec in cstyle (single vs double)"
    (String.equal (cs if_f32) "if expf(a[0]) != 0 {  }"
    && String.equal (cs if_f64) "if exp(a[0]) != 0 {  }");

  (* --- Set_dynamic and Get_dynamic: dyn_value precision threading --- *)
  let dyn_idx_expr = LL.Unop (Ops.Relu, arg Ops.int32 (get idx_tn)) in
  let set_dyn_f32 =
    Ll.scatter ~tn:dst_f32 ~idcs:z ~dyn_axis:0 ~dyn_value:(arg Ops.int32 dyn_idx_expr) exp_expr
  in
  let set_dyn_unset =
    Ll.scatter ~tn:dst_unset ~idcs:z ~dyn_axis:0 ~dyn_value:(arg Ops.int32 dyn_idx_expr) exp_expr
  in
  p "Set_dynamic in %cd"
    (String.equal (cd set_dyn_f32) "dst_f32[0]@dyn[0]=(relu(idx[0])) := exp(a[0]);");
  p "Set_dynamic in cstyle threads dyn_value prec and target prec"
    (String.equal (cs set_dyn_f32) "dst_f32[0]@dyn[0]=(OCANNL_MAX(0, idx[0])) := expf(a[0]);");
  p "Set_dynamic unsettled in cstyle appends unsettled note"
    (String.equal (cs set_dyn_unset)
       "dst_unset[0]@dyn[0]=(OCANNL_MAX(0, idx[0])) := expf(a[0]); /* precision unsettled */");

  let get_dyn = Ll.gather ~tn:tbl_tn ~idcs:z ~dyn_axis:0 ~dyn_value:(arg Ops.int32 dyn_idx_expr) in
  p "Get_dynamic in %cd"
    (String.equal (cd (set dst_f64 get_dyn)) "dst_f64[0] := tbl[0]@dyn[0]=(relu(idx[0]));");
  p "Get_dynamic in cstyle threads dyn_value prec"
    (String.equal (cs (set dst_f64 get_dyn)) "dst_f64[0] := tbl[0]@dyn[0]=(OCANNL_MAX(0, idx[0]));");

  (* --- Round_read --- *)
  let rr = LL.Round_read (LL.Read_get (a, Idx.Index_vec.of_array z), Ops.half) in
  p "Round_read in both styles"
    (String.equal (cd (set dst_f64 rr)) "dst_f64[0] := round_half(a[0]);"
    && String.equal (cs (set dst_f64 rr)) "dst_f64[0] := round_half(a[0]);");

  (* --- Set_local and unsettled precision purity --- *)
  let loc_f32 = LL.get_scope dst_f32 in
  let loc_unset = LL.get_scope dst_unset in
  let loc_f32_s = Printf.sprintf "v%d_dst_f32" loc_f32.scope_id in
  let loc_unset_s = Printf.sprintf "v%d_dst_unset" loc_unset.scope_id in
  p "Set_local settled in %cd vs cstyle"
    (String.equal (cd (LL.Set_local (loc_f32, exp_expr))) (loc_f32_s ^ " := exp(a[0]);")
    && String.equal (cs (LL.Set_local (loc_f32, exp_expr))) (loc_f32_s ^ " := expf(a[0]);"));
  p "Set_local unsettled in cstyle appends unsettled note"
    (String.equal
       (cs (LL.Set_local (loc_unset, exp_expr)))
       (loc_unset_s ^ " := expf(a[0]); /* precision unsettled */"));

  (* --- Staged_compilation opacity and unsettled precision left unforced --- *)
  let calls = ref 0 in
  let staged =
    LL.Staged_compilation
      (fun () ->
        Int.incr calls;
        PPrint.string "/* called */")
  in
  p "Staged_compilation stays opaque in both public printers"
    (String.equal (cd staged) "/* staged compilation */"
    && String.equal (cs staged) "/* staged compilation */"
    && !calls = 0);
  let prec_cd, prec_cs =
    Utils.with_stated_config
      [ ("ll_ident_style", "heuristic"); ("output_prec_in_ll_files", "true") ]
      (fun () ->
        let stmt = set dst_unset exp_expr in
        (render (LL.to_doc () stmt), render (LL.to_doc_cstyle () stmt)))
  in
  p "output_prec_in_ll_files prints <unsettled> and <single> in both styles"
    (String.equal prec_cd "dst_unset<unsettled>[0] := exp(a<single>[0]);"
    && String.equal prec_cs
         "dst_unset<unsettled>[0] := expf(a<single>[0]); /* precision unsettled */");
  p "unsettled node remains unforced after both printers"
    (not (Lazy.is_val dst_unset.Tn.storage_prec))
