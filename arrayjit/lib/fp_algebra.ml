(* The licensed floating-point algebra as a member of the raw rewrite tier; the contract is in the
   interface. *)

open Base
module LL = Low_level
module Tn = Tnode

let enabled () = not (LL.Fp_licence.equal (LL.Fp_licence.of_config ()) LL.Fp_licence.exact)

let rewrite (licence : LL.Fp_licence.t) (llc : LL.t) : LL.t =
  let rec scalar ~eval ~preserve_c_type ((llsc, prec) : LL.scalar_t * Ops.prec) : LL.scalar_t =
    let llsc : LL.scalar_t =
      match llsc with
      | Constant _ | Constant_bits _ | Get _ | Get_local _ | Get_merge_buffer _ | Embed_index _ ->
          llsc
      | Get_dynamic ({ dyn_value = v, vprec; _ } as gd) ->
          Get_dynamic
            { gd with dyn_value = (scalar ~eval:vprec ~preserve_c_type:false (v, vprec), vprec) }
      | Local_scope ({ body; _ } as scope) -> Local_scope { scope with body = proc body }
      | Round_read (r, t) -> Round_read (read r, t)
      | Binop (Ops.Arg1, (a, pa), b) ->
          let ps = LL.operand_eval_precisions ~eval (Ops.Binop Ops.Arg1) [| pa; snd b |] in
          Binop (Ops.Arg1, (scalar ~eval:ps.(0) ~preserve_c_type (a, pa), pa), b)
      | Binop (Ops.Arg2, a, (b, pb)) ->
          let ps = LL.operand_eval_precisions ~eval (Ops.Binop Ops.Arg2) [| snd a; pb |] in
          Binop (Ops.Arg2, a, (scalar ~eval:ps.(1) ~preserve_c_type (b, pb), pb))
      | Binop (op, (a, pa), (b, pb)) ->
          let ps = LL.operand_eval_precisions ~eval (Ops.Binop op) [| pa; pb |] in
          let child_preserve = match op with Ops.And | Ops.Or -> false | _ -> true in
          Binop
            ( op,
              (scalar ~eval:ps.(0) ~preserve_c_type:child_preserve (a, pa), pa),
              (scalar ~eval:ps.(1) ~preserve_c_type:child_preserve (b, pb), pb) )
      | Ternop (op, (a, pa), (b, pb), (c, pc)) ->
          let ps = LL.operand_eval_precisions ~eval (Ops.Ternop op) [| pa; pb; pc |] in
          let p1 = match op with Ops.Where -> false | _ -> true in
          Ternop
            ( op,
              (scalar ~eval:ps.(0) ~preserve_c_type:p1 (a, pa), pa),
              (scalar ~eval:ps.(1) ~preserve_c_type:true (b, pb), pb),
              (scalar ~eval:ps.(2) ~preserve_c_type:true (c, pc), pc) )
      | Unop (op, (a, pa)) ->
          let ps = LL.operand_eval_precisions ~eval (Ops.Unop op) [| pa |] in
          let child_preserve =
            match op with
            | Ops.Identity -> preserve_c_type
            | Ops.Not -> not (Ops.is_float eval)
            | _ -> true
          in
          Unop (op, (scalar ~eval:ps.(0) ~preserve_c_type:child_preserve (a, pa), pa))
    in
    (* Floating slots whose annotation already matches [eval] only: integer slots belong to the
       exact canonicalizer ([simplify_llc]), and mixed-annotation operands keep their original
       annotations valid for {!Low_level.validate_operand_precisions} (gh-ocannl-2946). *)
    if not (Ops.is_float eval && Ops.equal_prec prec eval) then llsc
    else
      match LL.fp_algebra_step ~eval ~preserve_c_type licence (llsc, prec) with
      | Some rewritten -> scalar ~eval ~preserve_c_type (fst rewritten, prec)
      | None -> llsc
  and read (r : LL.read) : LL.read =
    match r with
    | Read_constant _ | Read_constant_bits _ | Read_get _ | Read_local _ | Read_merge_buffer _ -> r
    | Read_get_dynamic ({ dyn_value = v, vprec; _ } as gd) ->
        Read_get_dynamic
          { gd with dyn_value = (scalar ~eval:vprec ~preserve_c_type:false (v, vprec), vprec) }
    | Read_local_scope ({ body; _ } as scope) -> Read_local_scope { scope with body = proc body }
    | Read_round (inner, t) -> Read_round (read inner, t)
  and proc (llc : LL.t) : LL.t =
    match llc with
    | Noop | Zero_out _ | Declare_local _ | Comment _ | Staged_compilation _ | Workgroup_barrier ->
        llc
    | Seq (c1, c2) -> Seq (proc c1, proc c2)
    | For_loop ({ body; _ } as fc) -> For_loop { fc with body = proc body }
    | Scan_loop ({ carried; body; _ } as sc) ->
        Scan_loop
          {
            sc with
            carried =
              List.map carried ~f:(fun c ->
                  let eval = Lazy.force c.prev.tn.Tn.storage_prec in
                  { c with init = scalar ~eval ~preserve_c_type:false (c.init, eval) });
            body = proc body;
          }
    | If { cond = c, cprec; body } ->
        If
          { cond = (scalar ~eval:cprec ~preserve_c_type:false (c, cprec), cprec); body = proc body }
    | Tile_mma ({ fallback; _ } as tm) -> Tile_mma { tm with fallback = proc fallback }
    | Set ({ tn; llsc; _ } as set) ->
        let eval = Lazy.force tn.Tn.storage_prec in
        Set { set with llsc = scalar ~eval ~preserve_c_type:false (llsc, eval) }
    | Set_dynamic ({ tn; dyn_value = v, vprec; llsc; _ } as set) ->
        let eval = Lazy.force tn.Tn.storage_prec in
        Set_dynamic
          {
            set with
            dyn_value = (scalar ~eval:vprec ~preserve_c_type:false (v, vprec), vprec);
            llsc = scalar ~eval ~preserve_c_type:false (llsc, eval);
          }
    | Set_from_vec ({ arg = a, aprec; _ } as set) ->
        Set_from_vec
          { set with arg = (scalar ~eval:aprec ~preserve_c_type:false (a, aprec), aprec) }
    | Set_local (id, llsc) ->
        let eval = Lazy.force id.tn.Tn.storage_prec in
        Set_local (id, scalar ~eval ~preserve_c_type:false (llsc, eval))
  in
  proc llc
