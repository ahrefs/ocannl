open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_precision
open Ll_simplify
open Ll_queries
open Ll_queries.For_low_level

let materialize_remedy =
  Printf.sprintf
    "Pass %s to the original producing compile, replacing any Require_virtual request for this \
     node."
    (Tn.requests_phrase [ Materialize ])

(* gh-ocannl-1709: the slots are [elide_unevaluated_operands]'s, i.e. [C_syntax.pp_scalar_op]'s.
   [dest] is the node whose value the slot feeds, [None] under a guard. One walk serves both uses
   (gh-ocannl-1739): [`Refuse] raises on the first annotation that is not descriptive, [`Describe]
   rewrites each such annotation to the slot's evaluation precision. *)
exception Operand_precision_malformed of string

let walk_operand_precisions ~(mode : [ `Refuse | `Describe ]) (llc : t) : t =
  let rec stmt (c : t) : t =
    match c with
    | Noop | Comment _ | Staged_compilation _ | Workgroup_barrier | Declare_local _ | Zero_out _ ->
        c
    | Seq (a, b) ->
        let a = stmt a in
        Seq (a, stmt b)
    | For_loop ({ body; _ } as fl) -> For_loop { fl with body = stmt body }
    | Scan_loop ({ carried; body; _ } as sl) ->
        let carried =
          List.map carried ~f:(fun cr ->
              { cr with init = scalar ~dest:(Some cr.prev.tn) ~prec:(tn_prec cr.prev.tn) cr.init })
        in
        Scan_loop { sl with carried; body = stmt body }
    | Set ({ tn; llsc; _ } as set) ->
        Set { set with llsc = scalar ~dest:(Some tn) ~prec:(tn_prec tn) llsc }
    | Set_dynamic ({ tn; dyn_value; llsc; _ } as set) ->
        let dyn_value = own ~dest:(Some tn) dyn_value in
        Set_dynamic { set with dyn_value; llsc = scalar ~dest:(Some tn) ~prec:(tn_prec tn) llsc }
    | Set_from_vec ({ tn; arg = a; _ } as set) ->
        Set_from_vec { set with arg = own ~dest:(Some tn) a }
    | Set_local (id, v) -> Set_local (id, scalar ~dest:(Some id.tn) ~prec:(tn_prec id.tn) v)
    | If { cond; body } ->
        let cond = own ~dest:None cond in
        If { cond; body = stmt body }
    | Tile_mma ({ fallback; _ } as tm) -> Tile_mma { tm with fallback = stmt fallback }
  (* A heterogeneous slot: evaluated at its own annotation, so the annotation is the semantics. *)
  and own ~dest ((sc, ann) : scalar_arg) : scalar_arg = (scalar ~dest ~prec:ann sc, ann)
  (* A homogeneous slot: evaluated at [prec] whatever it says, so it may only say [prec] or the
     operand's own precision ({!scalar_precision}, which [mk_binop] writes). *)
  and at ~dest ~prec ~what ((sc, ann) : scalar_arg) : scalar_arg =
    (* The operand first: the precision it has is read off its own operands' annotations, which
       describing may rewrite. *)
    let sc = scalar ~dest ~prec sc in
    let natural = scalar_precision sc in
    let ann =
      if Ops.equal_prec ann prec || Ops.equal_prec ann natural then ann
      else
        match mode with
        | `Describe -> prec
        | `Refuse ->
            let ps = Ops.prec_string in
            let descriptive =
              if Ops.equal_prec prec natural then ps prec else ps prec ^ " or " ^ ps natural
            in
            raise
              (Operand_precision_malformed
                 (Printf.sprintf
                    "%s %s is annotated %s, but a homogeneous operator evaluates its operands at \
                     its result precision, here %s, so the annotation would be silently ignored \
                     (the operand's own precision is %s). Annotate the operand %s; to compute at \
                     %s, make the destination (a node, or a local over one) %s"
                    what
                    (match dest with
                    | Some tn ->
                        Stdlib.Format.asprintf "in the value stored to %a" Tn.Debug_name.pp
                          (Tn.debug_name tn)
                    | None -> "in a guard condition")
                    (ps ann) (ps prec) (ps natural) descriptive (ps ann) (ps ann)))
    in
    (sc, ann)
  and scalar ~dest ~prec (sc : scalar_t) : scalar_t =
    let operand i name = Printf.sprintf "Operand %d of %s" i (Sexp.to_string_hum name) in
    match sc with
    | Constant _ | Constant_bits _ | Embed_index _ | Get _ | Get_local _ | Get_merge_buffer _ -> sc
    | Get_dynamic ({ dyn_value; _ } as g) -> Get_dynamic { g with dyn_value = own ~dest dyn_value }
    | Local_scope ({ body; _ } as ls) -> Local_scope { ls with body = stmt body }
    | Ternop (op, a, b, c) when Ops.is_homogeneous_prec_ternop op ->
        let what i = operand i (Ops.sexp_of_ternop op) in
        let a = at ~dest ~prec ~what:(what 1) a in
        let b = at ~dest ~prec ~what:(what 2) b in
        Ternop (op, a, b, at ~dest ~prec ~what:(what 3) c)
    | Ternop (Ops.Where, cond, a, b) ->
        let cond = own ~dest cond in
        let a = at ~dest ~prec ~what:"The then-arm of Where" a in
        Ternop (Ops.Where, cond, a, at ~dest ~prec ~what:"The else-arm of Where" b)
    | Ternop (op, a, b, c) ->
        let a = own ~dest a in
        let b = own ~dest b in
        Ternop (op, a, b, own ~dest c)
    | Binop (op, a, b) when Ops.is_homogeneous_prec_binop op ->
        let what i = operand i (Ops.sexp_of_binop op) in
        let a = at ~dest ~prec ~what:(what 1) a in
        Binop (op, a, at ~dest ~prec ~what:(what 2) b)
    | Binop (op, a, b) ->
        let a = own ~dest a in
        Binop (op, a, own ~dest b)
    | Round_read (r, t) -> Round_read (walk_read ~dest r, t)
    | Unop (op, a) when Ops.is_homogeneous_prec_unop op ->
        Unop
          (op, at ~dest ~prec ~what:("The operand of " ^ Sexp.to_string_hum (Ops.sexp_of_unop op)) a)
    | Unop (op, a) -> Unop (op, own ~dest a)
  and walk_read ~dest (r : read) : read =
    match r with
    | Read_local_scope ({ body; _ } as ls) -> Read_local_scope { ls with body = stmt body }
    | Read_get_dynamic ({ dyn_value; _ } as gd) ->
        Read_get_dynamic { gd with dyn_value = own ~dest dyn_value }
    | Read_round (inner, t) -> Read_round (walk_read ~dest inner, t)
    | Read_local _ | Read_get _ | Read_merge_buffer _ | Read_constant _ | Read_constant_bits _ -> r
  in
  stmt llc

let operand_precision_violation (llc : t) : string option =
  match walk_operand_precisions ~mode:`Refuse llc with
  | _ -> None
  | exception Operand_precision_malformed msg -> Some msg

let describe_operand_precisions (llc : t) : t = walk_operand_precisions ~mode:`Describe llc

let validate_operand_precisions ?(site = "Low_level.validate_operand_precisions") (llc : t) : unit =
  Option.iter (operand_precision_violation llc) ~f:(fun msg -> invalid_arg (site ^ ": " ^ msg))

(* gh-ocannl-2412: static twin of [debug_check_lane_bounds]. Refuses any
   [Uint4x32_to_prec_uniform_lane] whose lane operand has the form [Mod (_, K)] with fixed integer
   [K > Ops.vec_unop_lanes prec] at the precision the call renders at. Deliberately narrow: dynamic
   lanes (buffer reads, variable moduli, non-[Mod] expressions, negative lanes) stay for the
   run-time [debug_check_lane_bounds] check. *)
let lane_bounds_violation ?(comp_prec = Fn.id) (llc : t) : string option =
  let exception Lane_bounds_malformed of string in
  let where_str ~tn ~scope =
    match (tn, scope) with
    | Some tn, None -> Stdlib.Format.asprintf "tensor node %a" Tn.Debug_name.pp (Tn.debug_name tn)
    | Some tn, Some scope ->
        Stdlib.Format.asprintf "tensor node %a (inlined into %a)" Tn.Debug_name.pp
          (Tn.debug_name scope) Tn.Debug_name.pp (Tn.debug_name tn)
    | None, Some scope ->
        Stdlib.Format.asprintf "tensor node %a (in a guard condition)" Tn.Debug_name.pp
          (Tn.debug_name scope)
    | None, None -> "a guard condition"
  in
  let rec unwrap_transparent = function
    | Unop (Ops.Identity, (v, _)) | Binop (Ops.Arg1, (v, _), _) | Binop (Ops.Arg2, _, (v, _)) ->
        unwrap_transparent v
    | sc -> sc
  in
  let convert_int64_above ~lanes ~lane_prec (k64 : int64) : string option =
    match lane_prec with
    | Ops.Byte_prec _ ->
        let v = Int64.to_int_exn (Int64.bit_and k64 0xFFL) in
        Option.some_if (v > lanes) (Int.to_string v)
    | Ops.Uint16_prec _ ->
        let v = Int64.to_int_exn (Int64.bit_and k64 0xFFFFL) in
        Option.some_if (v > lanes) (Int.to_string v)
    | Ops.Int32_prec _ ->
        let v = Int32.to_int64 (Int64.to_int32_trunc k64) in
        Option.some_if Int64.(v > Int64.of_int lanes) (Int64.to_string v)
    | Ops.Uint32_prec _ ->
        let v = Int64.bit_and k64 0xFFFF_FFFFL in
        Option.some_if Int64.(v > Int64.of_int lanes) (Int64.to_string v)
    | Ops.Int64_prec _ -> Option.some_if Int64.(k64 > Int64.of_int lanes) (Int64.to_string k64)
    | Ops.Uint64_prec _ ->
        if Int64.(k64 < 0L) then Some (Printf.sprintf "%Lu" k64)
        else Option.some_if Int64.(k64 > Int64.of_int lanes) (Int64.to_string k64)
    | _ -> Option.some_if Int64.(k64 > Int64.of_int lanes) (Int64.to_string k64)
  in
  let fixed_modulus_above ~lanes ~lane_prec = function
    | Embed_index (Indexing.Fixed_idx k) ->
        let k64 =
          match Ops.index_prec () with
          | Ops.Int32_prec _ -> Int32.to_int64 (Int32.of_int_trunc k)
          | _ -> Int64.of_int k
        in
        convert_int64_above ~lanes ~lane_prec k64
    | Constant c
      when Float.is_finite c && Float.is_integer c
           && ((not (Ops.is_integer lane_prec)) || Ops.integer_constant_converts lane_prec c)
           && Float.(c > Float.of_int lanes) ->
        Some (Printf.sprintf "%.0f" c)
    | Constant_bits k -> convert_int64_above ~lanes ~lane_prec k
    | _ -> None
  in
  let check_lane ~tn ~scope ~prec ~lane_prec lane =
    match prec with
    | Ops.Void_prec | Ops.Uint4x32_prec _ -> ()
    | _ -> (
        let lanes = Ops.vec_unop_lanes prec in
        match unwrap_transparent lane with
        | Binop (Ops.Mod, _, (m, _)) -> (
            match fixed_modulus_above ~lanes ~lane_prec (unwrap_transparent m) with
            | Some k_str ->
                raise
                  (Lane_bounds_malformed
                     (Printf.sprintf
                        "Uint4x32_to_prec_uniform_lane in %s renders at %s (%d lanes), but its \
                         lane operand has fixed modulus %s > %d (first invalid lane is %d). If \
                         this is an inlined uniform draw, try storing the draw. %s"
                        (where_str ~tn ~scope) (Ops.prec_string prec) lanes k_str lanes lanes
                        materialize_remedy))
            | None -> ())
        | _ -> ())
  in
  let rec stmt ~within (c : t) : unit =
    match c with
    | Noop | Comment _ | Staged_compilation _ | Workgroup_barrier | Declare_local _ | Zero_out _ ->
        ()
    | Seq (a, b) ->
        stmt ~within a;
        stmt ~within b
    | For_loop { body; _ } -> stmt ~within body
    | Scan_loop { carried; body; _ } ->
        List.iter carried ~f:(fun cr ->
            scalar ~tn:(Some cr.prev.tn) ~scope:None ~prec:(tn_prec cr.prev.tn) cr.init);
        stmt ~within body
    | Set { tn; llsc; _ } ->
        let prec = rendered_store_prec ~comp_prec ~store_prec:(tn_prec tn) llsc in
        scalar ~tn:(Some tn) ~scope:None ~prec llsc
    | Set_dynamic { tn; dyn_value = v, vp; llsc; _ } ->
        scalar ~tn:(Some tn) ~scope:None ~prec:vp v;
        let prec = rendered_store_prec ~comp_prec ~store_prec:(tn_prec tn) llsc in
        scalar ~tn:(Some tn) ~scope:None ~prec llsc
    | Set_from_vec { tn; vec_unop; arg = a, ap; _ } ->
        let prec = if Ops.is_homogeneous_prec_vec_unop vec_unop then tn_prec tn else ap in
        scalar ~tn:(Some tn) ~scope:None ~prec a
    | Set_local (id, v) ->
        (* The renderer's scope census pins the declaration and assignments to storage wherever an
           RHS mentions a draw. Nested scopes and heterogeneous operands have their own rules. *)
        let prec = tn_prec id.tn in
        let tn, scope =
          match within with Some outer -> (outer, Some id.tn) | None -> (Some id.tn, None)
        in
        scalar ~tn ~scope ~prec v
    | If { cond = c, cp; body } ->
        let tn = Option.join within in
        scalar ~tn ~scope:None ~prec:(comp_prec cp) c;
        stmt ~within body
    | Tile_mma { fallback; _ } -> stmt ~within fallback
  and scalar ~tn ~scope ~prec (sc : scalar_t) : unit =
    match sc with
    | Constant _ | Constant_bits _ | Embed_index _ | Get _ | Get_local _ | Get_merge_buffer _ -> ()
    | Get_dynamic { dyn_value = v, vp; _ } -> scalar ~tn ~scope ~prec:vp v
    | Local_scope { body; _ } ->
        let outer = match tn with Some _ -> tn | None -> scope in
        stmt ~within:(Some outer) body
    | Ternop (op, (v1, p1), (v2, p2), (v3, p3)) ->
        let ps =
          operand_eval_precisions ~eval:prec (Ops.Ternop op)
            [| comp_prec p1; comp_prec p2; comp_prec p3 |]
        in
        scalar ~tn ~scope ~prec:ps.(0) v1;
        scalar ~tn ~scope ~prec:ps.(1) v2;
        scalar ~tn ~scope ~prec:ps.(2) v3
    | Binop (Ops.Uint4x32_to_prec_uniform_lane, (v1, p1), (v2, p2)) ->
        let lane_prec = comp_prec p2 in
        check_lane ~tn ~scope ~prec ~lane_prec v2;
        scalar ~tn ~scope ~prec:(comp_prec p1) v1;
        scalar ~tn ~scope ~prec:lane_prec v2
    | Binop (op, (v1, p1), (v2, p2)) -> (
        match Ops.binop_conditionality op with
        | Ops.Only_first -> scalar ~tn ~scope ~prec v1
        | Ops.Only_second -> scalar ~tn ~scope ~prec v2
        | Ops.Both_operands | Ops.Gated_second ->
            let ps =
              operand_eval_precisions ~eval:prec (Ops.Binop op) [| comp_prec p1; comp_prec p2 |]
            in
            scalar ~tn ~scope ~prec:ps.(0) v1;
            scalar ~tn ~scope ~prec:ps.(1) v2)
    | Round_read (r, t) -> scalar ~tn ~scope ~prec:t (scalar_of_read r)
    | Unop (op, (v, vp)) ->
        let ps = operand_eval_precisions ~eval:prec (Ops.Unop op) [| comp_prec vp |] in
        scalar ~tn ~scope ~prec:ps.(0) v
  in
  match stmt ~within:None llc with () -> None | exception Lane_bounds_malformed msg -> Some msg

let validate_lane_bounds ?(site = "Low_level.validate_lane_bounds") ?comp_prec (llc : t) : unit =
  (* gh-ocannl-2661: this compiler limitation can reject valid tensor code.
     [instantiate_lane_extract] sizes the modulus for the draw's storage precision. Even when
     [rng_collapsible] sees a matching store, a widened [Where] condition has fewer lanes unless the
     draw keeps its own precision. *)
  Option.iter (lane_bounds_violation ?comp_prec llc) ~f:(fun msg ->
      raise (Utils.User_error (site ^ ": " ^ msg)))

(** gh-ocannl-696: the well-formedness contract of {!Ll_ir.t.Scan_loop}, as a message rather than an
    exception so both pipeline gates can phrase it. Checked per scan, at any nesting depth: the
    carried pair names one node DECLARED virtual ([known_virtual], not merely undecided -- an
    undecided node another statement reads as a buffer would otherwise surface as a cleanup
    assertion instead of a verdict here), with ids pairwise distinct across the whole list (the
    renderer declares one C local per id); the [init]s read no carried local and do not mention the
    scan's own index, which the renderer binds only after they have evaluated; every [next] is
    written exactly once, as a top-level statement of the body -- a guarded or nested write would
    make the carried update conditional or repeated -- and is read, at any depth, only by statements
    AFTER that write, since the local is declared without a value; and nothing writes a [prev],
    which only the rotation assigns. *)
let scan_loop_violation ~(is_virtual : Tn.t -> bool) (root : t) : string option =
  let exception Malformed of string in
  let name (id : scope_id) =
    Stdlib.Format.asprintf "%s%a" (scope_local_prefix id.scope_id) Tn.Debug_name.pp
      (Tn.debug_name id.tn)
  in
  let has_staged = has_staged_compilation in
  (* Every scope id a subtree mentions -- binders, reads and writes -- at any depth. *)
  let rec scope_ids_in acc (llc : t) : scope_id list =
    match llc with
    | Scan_loop { carried; body; _ } ->
        let acc =
          List.fold carried ~init:acc ~f:(fun acc c ->
              scalar_scope_ids (c.next :: c.prev :: acc) c.init)
        in
        scope_ids_in acc body
    | _ ->
        let acc =
          match llc with Declare_local { id; _ } | Set_local (id, _) -> id :: acc | _ -> acc
        in
        fold_stmt_children ~stmt:scope_ids_in ~scalar:scalar_scope_ids ~init:acc llc
  and scalar_scope_ids acc (llsc : scalar_t) : scope_id list =
    let acc = match llsc with Get_local id | Local_scope { id; _ } -> id :: acc | _ -> acc in
    fold_scalar_children ~stmt:scope_ids_in ~scalar:scalar_scope_ids ~init:acc llsc
  in
  let routine_scope_ids = lazy (List.rev (scope_ids_in [] root)) in
  (* Every scope id a subtree binds: statement-level [Declare_local]s and [Local_scope] binders in
     scalar positions, at any depth. *)
  let rec binders_in acc (llc : t) : scope_id list =
    match llc with
    | If { body; _ } -> binders_in acc body
    | _ ->
        let acc = match llc with Declare_local { id; _ } -> id :: acc | _ -> acc in
        fold_stmt_children ~stmt:binders_in ~scalar:scalar_binders ~init:acc llc
  and scalar_binders acc (llsc : scalar_t) : scope_id list =
    let acc = match llsc with Local_scope { id; _ } -> id :: acc | _ -> acc in
    fold_scalar_children ~stmt:binders_in ~scalar:scalar_binders ~init:acc llsc
  in
  let count_writes id (llc : t) =
    let rec go acc (llc : t) =
      let acc =
        match llc with Set_local (id', _) when equal_scope_id id id' -> acc + 1 | _ -> acc
      in
      fold_stmt_children ~stmt:go ~scalar:(fun acc _ -> acc) ~init:acc llc
    in
    go 0 llc
  in
  (* Syntactic occurrences of a scope id -- [Get_local], [Set_local], binders -- at any depth. The
     carried ids are declared inside the scan's own block by the renderer, so an occurrence outside
     the scan is an undeclared identifier: the count over the routine must equal the count over the
     scan (its inits and body). *)
  let rec count_refs id acc (llc : t) : int =
    let acc =
      match llc with
      | (Set_local (id', _) | Declare_local { id = id'; _ }) when equal_scope_id id id' -> acc + 1
      | _ -> acc
    in
    fold_stmt_children ~stmt:(count_refs id) ~scalar:(scalar_refs id) ~init:acc llc
  and scalar_refs id acc (llsc : scalar_t) : int =
    let acc =
      match llsc with
      | (Get_local id' | Local_scope { id = id'; _ }) when equal_scope_id id id' -> acc + 1
      | _ -> acc
    in
    fold_scalar_children ~stmt:(count_refs id) ~scalar:(scalar_refs id) ~init:acc llsc
  in
  let rec proc (llc : t) =
    (match llc with
    | Scan_loop { index; from_; to_; carried; body; _ } ->
        let where = "Scan_loop over " ^ Indexing.symbol_ident index in
        let reject what = raise (Malformed (where ^ ": " ^ what)) in
        (* A dead range is refused rather than given a meaning: every walker would otherwise need
           its own "dead scan" convention (renderer, tracer, censuses, footprint, cost, launch
           geometry), and each omission is a divergence. Refusing it here keeps the construct's only
           shape the live one; a producer with an empty range emits [Noop]. *)
        if to_ < from_ then
          reject
            (Printf.sprintf
               "the range %d..%d is empty; a scan over no iterations is malformed -- emit Noop"
               from_ to_);
        if has_staged body || List.exists carried ~f:(fun c -> scalar_has_staged c.init) then
          reject "a Staged_compilation inside the scan emits code the contract cannot inspect";
        let ids = List.concat_map carried ~f:(fun c -> [ c.prev; c.next ]) in
        List.iteri ids ~f:(fun k id ->
            if List.mem (List.take ids k) id ~equal:equal_scope_id then
              reject ("the id " ^ name id ^ " occurs twice among the carried pairs"));
        (* The carried locals live in the scan's block: a reference after (or before) the scan is an
           undeclared identifier in the rendered source, and the contract says the final state is
           not readable after the loop. *)
        List.iter ids ~f:(fun id ->
            let inside =
              List.sum (module Int) carried ~f:(fun c -> scalar_refs id 0 c.init)
              + count_refs id 0 body
            in
            if count_refs id 0 root <> inside then
              reject ("the carried id " ^ name id ^ " is referenced outside its scan"));
        (* The per-local censuses of codegen -- accumulator residency and its volatility plumbing
           among them -- key locals by the integer alone, an invariant the pipeline's scope-id
           counter guarantees and hand-built IR can break. The contract guarantees it for carried
           ids: no other local in the routine may share a carried id's integer over another node, so
           no census can conflate carried state with an unrelated local. *)
        List.iter ids ~f:(fun id ->
            List.iter (Lazy.force routine_scope_ids) ~f:(fun other ->
                if other.scope_id = id.scope_id && not (Tn.equal other.tn id.tn) then
                  reject
                    ("the carried id " ^ name id ^ " shares its integer with the unrelated local "
                   ^ name other ^ "; scope-id integers must be unique in the routine")));
        (* A binder of a carried id inside the scan -- a [Declare_local] or a [Local_scope] over it
           -- would render a shadowing C local, resetting the state every iteration. *)
        List.iter
          (List.rev (binders_in [] body)
          @ List.concat_map carried ~f:(fun c -> List.rev (scalar_binders [] c.init)))
          ~f:(fun id ->
            if List.mem ids id ~equal:equal_scope_id then
              reject ("the carried id " ^ name id ^ " is redeclared inside the scan"));
        List.iter carried ~f:(fun { prev; next; init } ->
            if not (Tn.equal prev.tn next.tn) then
              reject ("the carried pair " ^ name prev ^ " / " ^ name next ^ " names two nodes");
            if not (is_virtual prev.tn) then
              reject
                (Stdlib.Format.asprintf
                   "the state node %a is not declared virtual -- carried state lives in \
                    per-iteration locals, never a buffer"
                   Tn.Debug_name.pp (Tn.debug_name prev.tn));
            (* The node names and types the state; a tensor access to it anywhere in the routine
               would ask placement to give it a buffer, against the virtual declaration. *)
            if code_mentions_tn ~merge_buffer:false prev.tn root then
              reject
                (Stdlib.Format.asprintf
                   "the state node %a is accessed as a tensor buffer in the routine; it only names \
                    carried state"
                   Tn.Debug_name.pp (Tn.debug_name prev.tn));
            if scalar_mentions_symbol index init then
              reject
                ("the init of " ^ name prev ^ " mentions the scan index "
               ^ Indexing.symbol_ident index ^ ", which is bound only after the inits evaluate");
            List.iter carried ~f:(fun c ->
                if scalar_reads_scope ~id:c.prev init || scalar_reads_scope ~id:c.next init then
                  reject ("the init of " ^ name prev ^ " reads carried state")));
        let top = flat_lines [ body ] in
        List.iter carried ~f:(fun { prev; next; _ } ->
            let at_top =
              List.count top ~f:(function
                | Set_local (id, _) -> equal_scope_id id next
                | _ -> false)
            in
            let anywhere = count_writes next body in
            if at_top <> 1 || anywhere <> 1 then
              reject
                (name next
               ^ " must be written exactly once, as a top-level statement of the body; found "
               ^ Int.to_string at_top ^ " top-level and " ^ Int.to_string anywhere ^ " total");
            if count_writes prev body > 0 then
              reject (name prev ^ " is written in the body; only the rotation assigns a prev"));
        (* A [next] is declared without a value, so a read of it -- at any depth, the defining
           statement's own right-hand side included -- is meaningful only after its top-level write;
           the ordered walk over the body's statements is what decides "after". *)
        let defined = ref [] in
        List.iter top ~f:(fun stmt ->
            List.iter carried ~f:(fun c ->
                if
                  (not (List.mem !defined c.next ~equal:equal_scope_id))
                  && code_reads_scope ~id:c.next stmt
                then reject (name c.next ^ " is read before the statement that writes it"));
            match stmt with
            | Set_local (id, _) when List.exists carried ~f:(fun c -> equal_scope_id c.next id) ->
                defined := id :: !defined
            | _ -> ())
    | _ -> ());
    fold_stmt_children ~stmt:(fun () s -> proc s) ~scalar:(fun () s -> scalar s) ~init:() llc
  and scalar (llsc : scalar_t) =
    fold_scalar_children ~stmt:(fun () s -> proc s) ~scalar:(fun () s -> scalar s) ~init:() llsc
  in
  match proc root with () -> None | exception Malformed msg -> Some msg

let validate_scan_loops ~is_virtual (llc : t) : unit =
  Option.iter (scan_loop_violation ~is_virtual llc) ~f:(fun msg ->
      invalid_arg ("Low_level.validate_scan_loops: " ^ msg))

(* gh-ocannl-1402: the loop-binder lint. Two generators broke sibling-binder uniqueness
   independently -- concat segments (gh-ocannl-765) and padding-margin strips (gh-ocannl-1384) --
   and every flat symbol-keyed consumer misread it SILENTLY: [def_loop_ranges] and
   [Schedule.statement_mappings] kept one loop's extent, and the canonical render's shadow check
   declined the routine for both digest caches without a word. A free symbol is the dual defect: an
   index no loop and no static index gives a value to renders as an undeclared identifier, and every
   extent table lacks it. The walk is one pass over the routine with a hash set, cheap next to the
   analysis it gates. *)
let loop_binder_violation (static_indices : Indexing.static_symbol list) (root : t) : string option
    =
  let exception Malformed of string in
  let reject msg = raise (Malformed msg) in
  let ident = Indexing.symbol_ident in
  let statics = Indexing.statics_set static_indices in
  (* Every binder seen so far in the routine, with a description of the loop that bound it. *)
  let bound = Hashtbl.create (module Indexing.Symbol) in
  let bind ~what index ~from_ ~to_ =
    let here = Printf.sprintf "%s %s = %d..%d" what (ident index) from_ to_ in
    if Set.mem statics index then
      reject (here ^ " binds a static index of the routine, which is already bound outside it");
    (match Hashtbl.find bound index with
    | Some first ->
        reject
          (here ^ " rebinds a symbol already bound by " ^ first
         ^ "; every loop must mint its own symbol (one binder per symbol per routine) -- a shared \
            binder is misread by every flat symbol-keyed consumer of the routine")
    | None -> ());
    Hashtbl.set bound ~key:index ~data:here
  in
  let use ~scope ~where s =
    if not (Set.mem scope s) then
      reject
        (Printf.sprintf
           "%s mentions the symbol %s, which no enclosing loop binds and which is not a static \
            index of the routine"
           where (ident s))
  in
  let idx ~scope ~where i = List.iter (Indexing.symbols_of_index i) ~f:(use ~scope ~where) in
  let idcs ~scope ~where tn a =
    Indexing.Index_vec.iter a
      ~f:
        (idx ~scope
           ~where:(Stdlib.Format.asprintf "%s of %a" where Tn.Debug_name.pp (Tn.debug_name tn)))
  in
  let rec proc ~scope (llc : t) =
    match llc with
    | For_loop { index; from_; to_; body; axis } ->
        bind ~what:("the " ^ axis_type_label axis ^ " loop") index ~from_ ~to_;
        proc ~scope:(Set.add scope index) body
    | Scan_loop { index; from_; to_; carried; body; _ } ->
        (* The inits evaluate before the scan's index is bound. *)
        List.iter carried ~f:(fun c -> scalar ~scope c.init);
        bind ~what:"the scan" index ~from_ ~to_;
        proc ~scope:(Set.add scope index) body
    | Set { tn; idcs = a; llsc; _ } ->
        idcs ~scope ~where:"a Set" tn a;
        scalar ~scope llsc
    | Set_dynamic { tn; idcs = a; dyn_value = v, _; llsc; _ } ->
        idcs ~scope ~where:"a Set_dynamic" tn a;
        scalar ~scope v;
        scalar ~scope llsc
    | Set_from_vec { tn; idcs = a; arg = v, _; _ } ->
        idcs ~scope ~where:"a Set_from_vec" tn a;
        scalar ~scope v
    | Tile_mma { d = d_tn, d_idcs; a = a_tn, a_idcs; b = b_tn, b_idcs; lane; fallback; _ } ->
        use ~scope ~where:"a Tile_mma's lane" lane;
        idcs ~scope ~where:"a Tile_mma" d_tn d_idcs;
        idcs ~scope ~where:"a Tile_mma" a_tn a_idcs;
        idcs ~scope ~where:"a Tile_mma" b_tn b_idcs;
        proc ~scope fallback
    | _ ->
        fold_stmt_children
          ~stmt:(fun () s -> proc ~scope s)
          ~scalar:(fun () s -> scalar ~scope s)
          ~idx:(fun () i -> idx ~scope ~where:"a statement index" i)
          ~init:() llc
  and scalar ~scope (llsc : scalar_t) =
    match llsc with
    | Local_scope { id; body; orig_indices; _ } ->
        idcs ~scope ~where:"a Local_scope's call-site indices" id.tn orig_indices;
        proc ~scope body
    | Get (tn, a) -> idcs ~scope ~where:"a Get" tn a
    | Get_merge_buffer (tn, a) -> idcs ~scope ~where:"a Get_merge_buffer" tn a
    | Get_dynamic { tn; idcs = a; dyn_value = v, _; _ } ->
        idcs ~scope ~where:"a Get_dynamic" tn a;
        scalar ~scope v
    | Embed_index i -> idx ~scope ~where:"an Embed_index" i
    | _ ->
        fold_scalar_children
          ~stmt:(fun () s -> proc ~scope s)
          ~scalar:(fun () s -> scalar ~scope s)
          ~idx:(fun () i -> idx ~scope ~where:"a scalar index" i)
          ~init:() llsc
  in
  match proc ~scope:statics root with () -> None | exception Malformed msg -> Some msg

(** gh-ocannl-1402: the loop-binder lint. Each loop symbol is bound by at most one loop ([For_loop]
    or [Scan_loop]) in the whole routine -- sibling loops included, not only nested ones -- and
    never by a loop when it is one of the routine's static indices; every symbol an index mentions
    ([Iterator], [Affine], [Concat], [Embed_index], a [Local_scope]'s call-site indices, a
    [Tile_mma]'s lane) is bound by an enclosing loop or is a static index. Raises [Invalid_argument]
    naming the symbol and the loops involved. Every flat symbol-keyed consumer -- extent tables,
    [Schedule.statement_mappings], the canonical render behind both digest caches -- relies on this,
    and misreads a violation silently: concat segments (gh-ocannl-765) and padding-margin strips
    (gh-ocannl-1384) each broke it once. Applied by {!Low_level.optimize} on the way in, ahead of
    the analysis cache, so lowering's generators are held to it; hand-built IR must mint a fresh
    symbol per loop too. Entry-only by design, unlike {!Ll_scope.validate_scope_bodies}: past
    [optimize], schedule rewrites emit sibling nests that share symbols (the staging transfer
    nests), and the renderer and the post-optimize analyses accept that shape. *)
let validate_loop_binders static_indices (llc : t) : unit =
  Option.iter (loop_binder_violation static_indices llc) ~f:(fun msg ->
      invalid_arg ("Low_level.validate_loop_binders: " ^ msg))

(* gh-ocannl-1485: a slice-alias view ([Tnode.Placements.alias_of], gh-ocannl-293 293a) owns no
   buffer, so lowering redirects every access of one to its parent through
   [Projection_nests.resolve_alias]. A path that forgets the redirect fails silently or far from the
   cause: a [Zero_out] of a view wrote nothing and left the parent's cells as they were
   (gh-ocannl-1475), and the one check that could notice, [C_syntax.compile_proc]'s kernel-parameter
   refusal, fires only where the view becomes a parameter -- loud on the cc path, silent on the
   as-written one. This walk covers every construct that addresses a node's buffer instead. Scope
   ids ([Set_local], [Get_local], [Declare_local], a [Local_scope]'s or a scan's carried id) are not
   checked: a local is a register, and addresses no buffer. *)
let slice_alias_violation ~alias_of (root : t) : string option =
  let exception Malformed of string in
  let check ~what tn =
    match alias_of tn with
    | None -> ()
    | Some (parent, _) ->
        raise
          (Malformed
             (Stdlib.Format.asprintf
                "%s names the slice-alias view %a, which owns no buffer: every access of a view \
                 must be rewritten to its parent %a (Assignments.resolve_alias)"
                what Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name parent)))
  in
  let rec proc (llc : t) =
    (match classify_statement llc with
    | Zero_write tn -> check ~what:"a Zero_out" tn
    | Indexed_write (tn, _) ->
        check ~what:(match llc with Set _ -> "a Set" | _ -> "a Set_from_vec") tn
    | Dynamic_write tn -> check ~what:"a Set_dynamic" tn
    | Cooperative_write { d = d_tn; a = a_tn; b = b_tn } ->
        check ~what:"a Tile_mma's accumulator" d_tn;
        check ~what:"a Tile_mma's left operand" a_tn;
        check ~what:"a Tile_mma's right operand" b_tn
    | Benign | Structural | Local_write | Local_decl | Guard | Scan | Sync_effect | Opaque_effect ->
        ());
    fold_stmt_children ~stmt:(fun () s -> proc s) ~scalar:(fun () s -> scalar s) ~init:() llc
  and scalar (llsc : scalar_t) =
    (match llsc with
    | Get (tn, _) -> check ~what:"a Get" tn
    (* A merge buffer is a transfer of the source node's buffer, which a view does not have:
       [Assignments.to_low_level] deliberately leaves [Merge_buffer] unredirected. *)
    | Get_merge_buffer (tn, _) -> check ~what:"a Get_merge_buffer" tn
    | Get_dynamic { tn; _ } -> check ~what:"a Get_dynamic" tn
    | _ -> ());
    fold_scalar_children ~stmt:(fun () s -> proc s) ~scalar:(fun () s -> scalar s) ~init:() llsc
  in
  match proc root with () -> None | exception Malformed msg -> Some msg

let validate_no_slice_aliases ~alias_of ?(site = "Low_level.validate_no_slice_aliases") (llc : t) :
    unit =
  Option.iter (slice_alias_violation ~alias_of llc) ~f:(fun msg -> invalid_arg (site ^ ": " ^ msg))

module For_low_level = struct
  let materialize_remedy = materialize_remedy
  let validate_loop_binders = validate_loop_binders
end
