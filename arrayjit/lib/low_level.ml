open Base
module Lazy = Utils.Lazy
module Nd = Ndarray
module Tn = Tnode

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_LOW_LEVEL=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_LOW_LEVEL"]

module Scope_id = struct
  type t = { tn : Tn.t; scope_id : int } [@@deriving sexp_of, equal, hash, compare]

  include Comparator.Make (struct
    type nonrec t = t

    let compare = compare
    let sexp_of_t = sexp_of_t
  end)
end

type scope_id = Scope_id.t = { tn : Tn.t; scope_id : int }
[@@deriving sexp_of, equal, hash, compare]

let get_scope =
  let uid = ref 0 in
  fun tn ->
    Int.incr uid;
    { tn; scope_id = !uid }

let scope_local_prefix n = "v" ^ Int.to_string n ^ "_"
let scope_local_name ~node (id : scope_id) = scope_local_prefix id.scope_id ^ node

let in_scope_local_namespace name =
  match String.chop_prefix name ~prefix:"v" with
  | None -> false
  | Some rest -> (
      match String.lsplit2 rest ~on:'_' with
      | Some (digits, _) -> (not (String.is_empty digits)) && String.for_all digits ~f:Char.is_digit
      | None -> false)

type axis_type = Serial | Grid | Workgroup | Workgroup_reduce | Unrolled | Vectorized
[@@deriving sexp, compare, equal, enumerate]

let axis_type_label = function
  | Serial -> "for"
  | Grid -> "for@grid"
  | Workgroup -> "for@workgroup"
  | Workgroup_reduce -> "for@workgroup_reduce"
  | Unrolled -> "for@unrolled"
  | Vectorized -> "for@vectorized"

type scope_mint = Inlined_computation | Schedule_minted [@@deriving sexp, compare, equal]
type scan_direction = Forward | Backward [@@deriving sexp, compare, equal]

type t =
  | Noop
  | Comment of string
  | Staged_compilation of ((unit -> PPrint.document)[@equal.ignore] [@compare.ignore])
  | Seq of t * t
  | For_loop of { index : Indexing.symbol; from_ : int; to_ : int; body : t; axis : axis_type }
  | Scan_loop of {
      index : Indexing.symbol;
      from_ : int;
      to_ : int;
      direction : scan_direction;
      carried : carried list;
      body : t;
    }
  | Zero_out of Tn.t
  | Set of {
      tn : Tn.t;
      idcs : Indexing.Index_vec.t;
      llsc : scalar_t;
      debug : string; [@equal.ignore] [@compare.ignore]
    }
  | Set_dynamic of {
      tn : Tn.t;
      idcs : Indexing.Index_vec.t;
      dyn_axis : int;
      dyn_value : scalar_arg;
      llsc : scalar_t;
      debug : string; [@equal.ignore] [@compare.ignore]
    }
  | Set_from_vec of {
      tn : Tn.t;
      idcs : Indexing.Index_vec.t;
      length : int;
      vec_unop : Ops.vec_unop;
      arg : scalar_arg;
      debug : string; [@equal.ignore] [@compare.ignore]
    }
  | Set_local of scope_id * scalar_t
  | Declare_local of { id : scope_id; needs_init : bool }
  | Workgroup_barrier
  | If of { cond : scalar_arg; body : t }
  | Tile_mma of {
      d : Tn.t * Indexing.Index_vec.t;
      a : Tn.t * Indexing.Index_vec.t;
      b : Tn.t * Indexing.Index_vec.t;
      ta : bool;
      tb : bool;
      m : int;
      n : int;
      k : int;
      ldd : int;
      lda : int;
      ldb : int;
      lane : Indexing.symbol;
      tile : Register_tile.t option;
      fallback : t;
    }
[@@deriving sexp_of, equal]

and scalar_t =
  | Local_scope of {
      id : scope_id;
      body : t;
      orig_indices : Indexing.Index_vec.t;
      mint : scope_mint;
    }
  | Get_local of scope_id
  | Get of Tn.t * Indexing.Index_vec.t
  | Get_dynamic of {
      tn : Tn.t;
      idcs : Indexing.Index_vec.t;
      dyn_axis : int;
      dyn_value : scalar_arg;
    }
  | Get_merge_buffer of Tn.t * Indexing.Index_vec.t
  | Round_read of read * Ops.prec
  | Ternop of Ops.ternop * scalar_arg * scalar_arg * scalar_arg
  | Binop of Ops.binop * scalar_arg * scalar_arg
  | Unop of Ops.unop * scalar_arg
  | Constant of float
  | Constant_bits of int64
  | Embed_index of Indexing.axis_index
[@@deriving sexp_of, equal, compare]

and read =
  | Read_local_scope of {
      id : scope_id;
      body : t;
      orig_indices : Indexing.Index_vec.t;
      mint : scope_mint;
    }
  | Read_local of scope_id
  | Read_get of Tn.t * Indexing.Index_vec.t
  | Read_get_dynamic of {
      tn : Tn.t;
      idcs : Indexing.Index_vec.t;
      dyn_axis : int;
      dyn_value : scalar_arg;
    }
  | Read_merge_buffer of Tn.t * Indexing.Index_vec.t
  | Read_constant of float
  | Read_constant_bits of int64
  | Read_round of read * Ops.prec
[@@deriving sexp_of, equal, compare]

and scalar_arg = scalar_t * Ops.prec [@@deriving sexp_of, equal, compare]

and carried = { prev : scope_id; next : scope_id; init : scalar_t }
[@@deriving sexp_of, equal, compare]

let scalar_of_read : read -> scalar_t = function
  | Read_local_scope { id; body; orig_indices; mint } ->
      Local_scope { id; body; orig_indices; mint }
  | Read_local id -> Get_local id
  | Read_get (tn, idcs) -> Get (tn, idcs)
  | Read_get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
      Get_dynamic { tn; idcs; dyn_axis; dyn_value }
  | Read_merge_buffer (tn, idcs) -> Get_merge_buffer (tn, idcs)
  | Read_constant c -> Constant c
  | Read_constant_bits b -> Constant_bits b
  | Read_round (r, p) -> Round_read (r, p)

let read_of_scalar : scalar_t -> read option = function
  | Local_scope { id; body; orig_indices; mint } ->
      Some (Read_local_scope { id; body; orig_indices; mint })
  | Get_local id -> Some (Read_local id)
  | Get (tn, idcs) -> Some (Read_get (tn, idcs))
  | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
      Some (Read_get_dynamic { tn; idcs; dyn_axis; dyn_value })
  | Get_merge_buffer (tn, idcs) -> Some (Read_merge_buffer (tn, idcs))
  | Constant c -> Some (Read_constant c)
  | Constant_bits b -> Some (Read_constant_bits b)
  | Round_read (r, p) -> Some (Read_round (r, p))
  | Ternop _ | Binop _ | Unop _ | Embed_index _ -> None

module Access_fold = struct
  type visit = Visit | Skip
  type guards = Track | Ignore
  type implicit = Explicit | Scan_init | Scan_rotate
  type placement = Unconditional | Conditional of int
  type emission = { order : t -> scalar_t list -> (int * placement) list }
  type scopes = Visit | Skip | Emitted of emission

  type policy = {
    discarded_operands : visit;
    gated_operands : visit;
    dead_loops : visit;
    local_scopes : scopes;
    guards : guards;
    scan_implicit : visit;
  }

  let structural =
    {
      discarded_operands = Visit;
      gated_operands = Visit;
      dead_loops = Visit;
      local_scopes = Visit;
      guards = Ignore;
      scan_implicit = Skip;
    }

  (* Live-reachable policy: skips projections' discarded operands and statically dead loops while
     visiting gated operands and scope bodies. *)
  let live = { structural with discarded_operands = Skip; dead_loops = Skip }

  type binder = { index : Indexing.symbol; from_ : int; to_ : int; axis : axis_type option }

  type context = {
    live : bool;
    guards : scalar_arg list;
    gated : bool;
    arm : bool;
    scope_depth : int;
    implicit : implicit;
    loops : binder list;
    placement : placement option;
  }

  type 'a descent = Continue of 'a | Prune of 'a

  type 'a hooks = {
    statement : context -> 'a -> t -> 'a descent;
    scalar : context -> 'a -> scalar_t -> 'a descent;
    after_statement : context -> 'a -> t -> 'a;
    after_scalar : context -> 'a -> scalar_t -> 'a;
    branches : context -> 'a -> select:scalar_t -> ('a -> 'a) list -> 'a;
  }

  (* The final arm runs in tail position, so a right-nested [Where] chain folds in bounded stack
     (gh-ocannl-2765); a [List.fold] keeps a frame per arm it calls. *)
  let rec in_order ctx acc ~select arms =
    match arms with
    | [] -> acc
    | [ arm ] -> arm acc
    | arm :: rest -> in_order ctx (arm acc) ~select rest

  let noop_after_statement _ acc _ = acc
  let noop_after_scalar _ acc _ = acc

  let hooks () =
    {
      statement = (fun _ acc _ -> Continue acc);
      scalar = (fun _ acc _ -> Continue acc);
      after_statement = noop_after_statement;
      after_scalar = noop_after_scalar;
      branches = in_order;
    }

  let initial =
    {
      live = true;
      guards = [];
      gated = false;
      arm = false;
      scope_depth = 0;
      implicit = Explicit;
      loops = [];
      placement = None;
    }

  let traversal ~policy ~hooks =
    (match (policy.local_scopes, policy.discarded_operands) with
    | Emitted _, Visit ->
        invalid_arg
          "Access_fold: local_scopes = Emitted refuses discarded_operands = Visit: an operand the \
           renderer never renders has no emission position"
    | _ -> ());
    let emitted = match policy.local_scopes with Emitted e -> Some e | Visit | Skip -> None in
    (* Skip the default post-order wrappers to keep [Unop] chains and right-associated [Seq] and
       [Binop] spines in bounded stack. *)
    let has_after_stmt = not (phys_equal hooks.after_statement noop_after_statement) in
    let has_after_scalar = not (phys_equal hooks.after_scalar noop_after_scalar) in
    let rec stmt ctx acc code =
      match hooks.statement ctx acc code with
      | Prune acc -> acc
      | Continue acc ->
          if has_after_stmt then hooks.after_statement ctx (descend_stmt ctx acc code) code
          else descend_stmt ctx acc code
    and descend_stmt ctx acc code =
      match code with
      | Noop | Comment _ | Staged_compilation _ | Workgroup_barrier | Declare_local _ | Zero_out _
        ->
          acc
      | Seq (a, b) -> stmt ctx (stmt ctx acc a) b
      | For_loop { index; from_; to_; body; axis } ->
          loop ctx acc { index; from_; to_; axis = Some axis } body
      | Scan_loop { index; from_; to_; carried; body; _ } -> (
          let acc =
            List.fold carried ~init:acc ~f:(fun acc c ->
                match policy.scan_implicit with
                | Visit -> stmt { ctx with implicit = Scan_init } acc (Set_local (c.prev, c.init))
                | Skip -> unit ctx acc (Set_local (c.prev, c.init)) [ c.init ])
          in
          let binder = { index; from_; to_; axis = None } in
          let acc = loop ctx acc binder body in
          match policy.scan_implicit with
          | Skip -> acc
          | Visit ->
              (* The rotations run per iteration, inside the scan's binder. *)
              List.fold carried ~init:acc ~f:(fun acc c ->
                  stmt
                    {
                      ctx with
                      implicit = Scan_rotate;
                      live = ctx.live && to_ >= from_;
                      loops = binder :: ctx.loops;
                    }
                    acc
                    (Set_local (c.prev, Get_local c.next))))
      | If { cond; body } ->
          let acc = unit ctx acc code [ fst cond ] in
          let ctx =
            match policy.guards with
            | Track -> { ctx with guards = cond :: ctx.guards }
            | Ignore -> ctx
          in
          stmt ctx acc body
      | Tile_mma { fallback; _ } -> stmt ctx acc fallback
      | Set { llsc; _ } | Set_local (_, llsc) -> unit ctx acc code [ llsc ]
      | Set_from_vec { arg; _ } -> unit ctx acc code [ fst arg ]
      | Set_dynamic { dyn_value; llsc; _ } -> unit ctx acc code [ fst dyn_value; llsc ]
    and loop ctx acc (b : binder) body =
      let skip_dead = match policy.dead_loops with Skip -> true | Visit -> false in
      if b.to_ < b.from_ && skip_dead then acc
      else stmt { ctx with live = ctx.live && b.to_ >= b.from_; loops = b :: ctx.loops } acc body
    (* A rendering unit [code] with scalars [roots]: under [Emitted], its top-level scope
       definitions first, in emission order, then the operands with those scopes as leaves. *)
    and unit ctx acc code roots =
      match emitted with
      | None -> List.fold roots ~init:acc ~f:(scalar ctx)
      | Some e ->
          let scopes = top_level_scopes roots in
          let acc =
            if List.is_empty scopes then acc
            else
              let order = e.order code roots in
              List.iter scopes ~f:(fun (id, _) ->
                  if not (List.exists order ~f:(fun (o, _) -> o = id)) then
                    invalid_arg
                      (Printf.sprintf
                         "Access_fold: the emission order of a statement omits its scope %d -- the \
                          order's derivation and the fold disagree on what the statement renders"
                         id));
              List.fold order ~init:acc ~f:(fun acc (id, placement) ->
                  match List.Assoc.find scopes id ~equal:Int.equal with
                  | None -> acc (* Under a skipped gated operand. *)
                  | Some node -> define ctx acc placement node)
          in
          List.fold roots ~init:acc ~f:(scalar ctx)
    (* A scope definition at its emission position: once, whatever its occurrences. *)
    and define ctx acc placement node =
      let conditional = match placement with Conditional _ -> true | Unconditional -> false in
      let ctx = { ctx with gated = conditional || ctx.arm; arm = conditional || ctx.arm } in
      let ctx = { ctx with placement = Some placement } in
      match hooks.scalar ctx acc node with
      | Prune acc -> acc
      | Continue acc ->
          let acc =
            match node with
            | Local_scope { body; _ } ->
                stmt { ctx with scope_depth = ctx.scope_depth + 1 } acc body
            | _ -> acc
          in
          hooks.after_scalar ctx acc node
    (* The top-level [Local_scope]s of [roots] the walk reaches, by id, first occurrence first: the
       operand walk's own descent, never into a scope body. *)
    and top_level_scopes roots =
      let found = ref [] in
      let rec go (s : scalar_t) =
        match s with
        | Local_scope { id; _ } ->
            if not (List.Assoc.mem !found id.scope_id ~equal:Int.equal) then
              found := (id.scope_id, s) :: !found
        | Constant _ | Constant_bits _ | Embed_index _ | Get_local _ | Get _ | Get_merge_buffer _ ->
            ()
        | Get_dynamic { dyn_value; _ } -> go (fst dyn_value)
        | Round_read (r, _) -> go (scalar_of_read r)
        | Unop (_, a) -> go (fst a)
        | Binop (op, a, b) -> (
            match Ops.binop_conditionality op with
            | Ops.Both_operands ->
                go (fst a);
                go (fst b)
            | Ops.Gated_second -> (
                go (fst a);
                match policy.gated_operands with Skip -> () | Visit -> go (fst b))
            | Ops.Only_first -> go (fst a)
            | Ops.Only_second -> go (fst b))
        | Ternop (op, a, b, c) -> (
            go (fst a);
            match Ops.ternop_conditionality op with
            | Ops.All_three ->
                go (fst b);
                go (fst c)
            | Ops.Cond_and_one_arm -> (
                match policy.gated_operands with
                | Skip -> ()
                | Visit ->
                    go (fst b);
                    go (fst c)))
      in
      List.iter roots ~f:go;
      List.rev !found
    and scalar ctx acc code =
      match (code, emitted) with
      | Local_scope _, Some _ -> acc
      | _ -> (
          match hooks.scalar ctx acc code with
          | Prune acc -> acc
          | Continue acc ->
              if has_after_scalar then hooks.after_scalar ctx (descend_scalar ctx acc code) code
              else descend_scalar ctx acc code)
    and descend_scalar ctx acc code =
      match code with
      | Constant _ | Constant_bits _ | Embed_index _ | Get_local _ | Get _ | Get_merge_buffer _ ->
          acc
      | Get_dynamic { dyn_value; _ } -> scalar ctx acc (fst dyn_value)
      | Local_scope { body; _ } -> (
          match policy.local_scopes with
          | Skip | Emitted _ -> acc
          | Visit ->
              (* Scope definitions are hoisted out of a gate, but remain inside enclosing statement
                 guards and, rendered under its condition, a [Where] arm (gh-ocannl-2145). Discarded
                 operands never reach this point unless the caller explicitly requested structural
                 traversal. *)
              stmt { ctx with scope_depth = ctx.scope_depth + 1; gated = ctx.arm } acc body)
      | Round_read (r, _) -> scalar ctx acc (scalar_of_read r)
      | Unop (_, a) -> scalar ctx acc (fst a)
      | Binop (op, a, b) ->
          let first, second =
            match Ops.binop_conditionality op with
            | Ops.Both_operands -> (`Always, `Always)
            | Ops.Gated_second -> (`Always, `Gated)
            | Ops.Only_first -> (`Always, `Discarded)
            | Ops.Only_second -> (`Discarded, `Always)
          in
          operand ctx (operand ctx acc first a) second b
      | Ternop (op, a, b, c) -> (
          let acc = scalar ctx acc (fst a) in
          match Ops.ternop_conditionality op with
          | Ops.All_three -> operand ctx (operand ctx acc `Always b) `Always c
          | Ops.Cond_and_one_arm -> (
              match policy.gated_operands with
              | Skip -> acc
              | Visit ->
                  let ctx = { ctx with gated = true; arm = true } in
                  hooks.branches ctx acc ~select:code
                    [ (fun acc -> scalar ctx acc (fst b)); (fun acc -> scalar ctx acc (fst c)) ]))
    and operand ctx acc kind arg =
      match kind with
      | `Always -> scalar ctx acc (fst arg)
      | `Discarded -> (
          match policy.discarded_operands with Skip -> acc | Visit -> scalar ctx acc (fst arg))
      | `Gated -> (
          match policy.gated_operands with
          | Skip -> acc
          | Visit -> scalar { ctx with gated = true } acc (fst arg))
    in
    (stmt, scalar)

  let fold ~policy ~hooks ~init code = (fst (traversal ~policy ~hooks)) initial init code

  let fold_scalar ~policy ~hooks ~init sc =
    (match policy.local_scopes with
    | Emitted _ ->
        invalid_arg "Access_fold.fold_scalar: a bare expression is no rendering unit for Emitted"
    | Visit | Skip -> ());
    (snd (traversal ~policy ~hooks)) initial init sc
end

type statement_class =
  | Zero_write of Tn.t
  | Indexed_write of Tn.t * Indexing.Index_vec.t
  | Dynamic_write of Tn.t
  | Cooperative_write of { d : Tn.t; a : Tn.t; b : Tn.t }
  | Benign
  | Structural
  | Local_write
  | Local_decl
  | Guard
  | Scan
  | Sync_effect
  | Opaque_effect

let classify_statement : t -> statement_class = function
  | Zero_out tn -> Zero_write tn
  | Set { tn; idcs; _ } | Set_from_vec { tn; idcs; _ } -> Indexed_write (tn, idcs)
  | Set_dynamic { tn; _ } -> Dynamic_write tn
  | Tile_mma { d = d, _; a = a, _; b = b, _; _ } -> Cooperative_write { d; a; b }
  | Noop | Comment _ -> Benign
  | Seq _ | For_loop _ -> Structural
  | Set_local _ -> Local_write
  | Declare_local _ -> Local_decl
  | If _ -> Guard
  | Scan_loop _ -> Scan
  | Workgroup_barrier -> Sync_effect
  | Staged_compilation _ -> Opaque_effect

let direct_write (stmt : t) : Tn.t option =
  match classify_statement stmt with
  | Zero_write tn | Indexed_write (tn, _) | Dynamic_write tn | Cooperative_write { d = tn; _ } ->
      Some tn
  | Benign | Structural | Local_write | Local_decl | Guard | Scan | Sync_effect | Opaque_effect ->
      None

(* Each child is bound by its own [let] before the result is built, so children map left to right as
   the interface states (row D1 of gh-ocannl-2666): OCaml leaves the evaluation order of constructor
   and record arguments unspecified. *)
let map_stmt_children ~(stmt : t -> t) ~(scalar : scalar_t -> scalar_t) ?idx (c : t) : t =
  let map_idcs i = match idx with None -> i | Some f -> Indexing.Index_vec.map i ~f in
  match c with
  | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Declare_local _ | Workgroup_barrier -> c
  | Seq (a, b) ->
      let a = stmt a in
      let b = stmt b in
      Seq (a, b)
  | For_loop fc -> For_loop { fc with body = stmt fc.body }
  | Scan_loop sc ->
      let carried = List.map sc.carried ~f:(fun c -> { c with init = scalar c.init }) in
      let body = stmt sc.body in
      Scan_loop { sc with carried; body }
  | If { cond = c, cp; body } ->
      let c = scalar c in
      let body = stmt body in
      If { cond = (c, cp); body }
  | Set ({ idcs; llsc; _ } as s) ->
      let idcs = map_idcs idcs in
      let llsc = scalar llsc in
      Set { s with idcs; llsc }
  | Set_dynamic ({ idcs; dyn_value = v, vp; llsc; _ } as sd) ->
      let idcs = map_idcs idcs in
      let v = scalar v in
      let llsc = scalar llsc in
      Set_dynamic { sd with idcs; dyn_value = (v, vp); llsc }
  | Set_from_vec ({ idcs; arg = v, vp; _ } as sv) ->
      let idcs = map_idcs idcs in
      let v = scalar v in
      Set_from_vec { sv with idcs; arg = (v, vp) }
  | Set_local (id, llsc) -> Set_local (id, scalar llsc)
  | Tile_mma ({ fallback; _ } as tm) when Option.is_none idx ->
      Tile_mma { tm with fallback = stmt fallback }
  | Tile_mma ({ d = dt, di; a = at, ai; b = bt, bi; fallback; _ } as tm) ->
      let di = map_idcs di in
      let ai = map_idcs ai in
      let bi = map_idcs bi in
      let fallback = stmt fallback in
      Tile_mma { tm with d = (dt, di); a = (at, ai); b = (bt, bi); fallback }

let map_stmt_bodies ~(stmt : t -> t) (c : t) : t =
  match c with
  | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Declare_local _ | Workgroup_barrier
  | Set _ | Set_dynamic _ | Set_from_vec _ | Set_local _ ->
      c
  | Seq (a, b) ->
      let a = stmt a in
      let b = stmt b in
      Seq (a, b)
  | For_loop fc -> For_loop { fc with body = stmt fc.body }
  | Scan_loop sc -> Scan_loop { sc with body = stmt sc.body }
  | If i -> If { i with body = stmt i.body }
  | Tile_mma tm -> Tile_mma { tm with fallback = stmt tm.fallback }

let map_read_children ~(stmt : t -> t) ~(scalar : scalar_t -> scalar_t) ~(read : read -> read) ?idx
    (r : read) : read =
  let map_idcs i = match idx with None -> i | Some f -> Indexing.Index_vec.map i ~f in
  match r with
  | Read_constant _ | Read_constant_bits _ | Read_local _ -> r
  | Read_get (tn, idcs) -> ( match idx with None -> r | Some _ -> Read_get (tn, map_idcs idcs))
  | Read_get_dynamic ({ idcs; dyn_value = v, vp; _ } as gd) ->
      let idcs = map_idcs idcs in
      let v = scalar v in
      Read_get_dynamic { gd with idcs; dyn_value = (v, vp) }
  | Read_merge_buffer (tn, idcs) -> (
      match idx with None -> r | Some _ -> Read_merge_buffer (tn, map_idcs idcs))
  | Read_local_scope ({ body; orig_indices; _ } as ls) ->
      let body = stmt body in
      let orig_indices = map_idcs orig_indices in
      Read_local_scope { ls with body; orig_indices }
  | Read_round (inner, p) -> Read_round (read inner, p)

let rec descend_read ~(stmt : t -> t) ~(scalar : scalar_t -> scalar_t) ?idx (r : read) : read =
  map_read_children ~stmt ~scalar ~read:(descend_read ~stmt ~scalar ?idx) ?idx r

let map_scalar_children ~(stmt : t -> t) ~(scalar : scalar_t -> scalar_t) ~(read : read -> read)
    ?idx (sc : scalar_t) : scalar_t =
  let map_idcs i = match idx with None -> i | Some f -> Indexing.Index_vec.map i ~f in
  match sc with
  | Constant _ | Constant_bits _ | Get_local _ -> sc
  | Embed_index i -> ( match idx with None -> sc | Some f -> Embed_index (f i))
  | Get (tn, idcs) -> ( match idx with None -> sc | Some _ -> Get (tn, map_idcs idcs))
  | Get_dynamic ({ idcs; dyn_value = v, vp; _ } as gd) ->
      let idcs = map_idcs idcs in
      let v = scalar v in
      Get_dynamic { gd with idcs; dyn_value = (v, vp) }
  | Get_merge_buffer (tn, idcs) -> (
      match idx with None -> sc | Some _ -> Get_merge_buffer (tn, map_idcs idcs))
  | Local_scope ({ body; orig_indices; _ } as ls) ->
      let body = stmt body in
      let orig_indices = map_idcs orig_indices in
      Local_scope { ls with body; orig_indices }
  | Round_read (r, p) -> Round_read (read r, p)
  | Unop (op, (v, vp)) -> Unop (op, (scalar v, vp))
  | Binop (op, (v1, p1), (v2, p2)) ->
      let v1 = scalar v1 in
      let v2 = scalar v2 in
      Binop (op, (v1, p1), (v2, p2))
  | Ternop (op, (v1, p1), (v2, p2), (v3, p3)) ->
      let v1 = scalar v1 in
      let v2 = scalar v2 in
      let v3 = scalar v3 in
      Ternop (op, (v1, p1), (v2, p2), (v3, p3))

let fold_stmt_children ~(stmt : 'a -> t -> 'a) ~(scalar : 'a -> scalar_t -> 'a) ?idx ~(init : 'a)
    (c : t) : 'a =
  let fold_idcs acc i =
    match idx with None -> acc | Some f -> Indexing.Index_vec.fold i ~init:acc ~f
  in
  match c with
  | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Declare_local _ | Workgroup_barrier ->
      init
  | Seq (a, b) -> stmt (stmt init a) b
  | For_loop { body; _ } -> stmt init body
  | Scan_loop { carried; body; _ } ->
      stmt (List.fold carried ~init ~f:(fun acc c -> scalar acc c.init)) body
  | If { cond = c, _; body } -> stmt (scalar init c) body
  | Set { idcs; llsc; _ } -> scalar (fold_idcs init idcs) llsc
  | Set_dynamic { idcs; dyn_value = v, _; llsc; _ } -> scalar (scalar (fold_idcs init idcs) v) llsc
  | Set_from_vec { idcs; arg = v, _; _ } -> scalar (fold_idcs init idcs) v
  | Set_local (_, llsc) -> scalar init llsc
  | Tile_mma { d = _, di; a = _, ai; b = _, bi; fallback; _ } ->
      stmt (fold_idcs (fold_idcs (fold_idcs init di) ai) bi) fallback

let fold_scalar_children ~(stmt : 'a -> t -> 'a) ~(scalar : 'a -> scalar_t -> 'a) ?idx ~(init : 'a)
    (sc : scalar_t) : 'a =
  let fold_idcs acc i =
    match idx with None -> acc | Some f -> Indexing.Index_vec.fold i ~init:acc ~f
  in
  match sc with
  | Constant _ | Constant_bits _ | Get_local _ -> init
  | Embed_index i -> ( match idx with None -> init | Some f -> f init i)
  | Get (_, idcs) | Get_merge_buffer (_, idcs) -> fold_idcs init idcs
  | Get_dynamic { idcs; dyn_value = v, _; _ } -> scalar (fold_idcs init idcs) v
  | Local_scope { body; orig_indices; _ } -> fold_idcs (stmt init body) orig_indices
  | Round_read (r, _) -> scalar init (scalar_of_read r)
  | Unop (_, (v, _)) -> scalar init v
  | Binop (_, (v1, _), (v2, _)) -> scalar (scalar init v1) v2
  | Ternop (_, (v1, _), (v2, _), (v3, _)) -> scalar (scalar (scalar init v1) v2) v3

(* [Base.Array.exists] scans right to left; iterate left to right to match [fold_stmt_children]. *)
let exists_index_vec_ltr a ~f =
  let len = Indexing.Index_vec.length a in
  let rec go k = k < len && (f (Indexing.Index_vec.get a k) || go (k + 1)) in
  go 0

let exists_stmt_children ~(stmt : t -> bool) ~(scalar : scalar_t -> bool)
    ?(idx : (Indexing.axis_index -> bool) option) (c : t) : bool =
  let exists_idcs i = match idx with None -> false | Some f -> exists_index_vec_ltr i ~f in
  match c with
  | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Declare_local _ | Workgroup_barrier ->
      false
  | Seq (a, b) -> stmt a || stmt b
  | For_loop { body; _ } -> stmt body
  | Scan_loop { carried; body; _ } -> List.exists carried ~f:(fun c -> scalar c.init) || stmt body
  | If { cond = c, _; body } -> scalar c || stmt body
  | Set { idcs; llsc; _ } -> exists_idcs idcs || scalar llsc
  | Set_dynamic { idcs; dyn_value = v, _; llsc; _ } -> exists_idcs idcs || scalar v || scalar llsc
  | Set_from_vec { idcs; arg = v, _; _ } -> exists_idcs idcs || scalar v
  | Set_local (_, llsc) -> scalar llsc
  | Tile_mma { d = _, di; a = _, ai; b = _, bi; fallback; _ } ->
      exists_idcs di || exists_idcs ai || exists_idcs bi || stmt fallback

let exists_scalar_children ~(stmt : t -> bool) ~(scalar : scalar_t -> bool)
    ?(idx : (Indexing.axis_index -> bool) option) (sc : scalar_t) : bool =
  let exists_idcs i = match idx with None -> false | Some f -> exists_index_vec_ltr i ~f in
  match sc with
  | Constant _ | Constant_bits _ | Get_local _ -> false
  | Embed_index i -> ( match idx with None -> false | Some f -> f i)
  | Get (_, idcs) | Get_merge_buffer (_, idcs) -> exists_idcs idcs
  | Get_dynamic { idcs; dyn_value = v, _; _ } -> exists_idcs idcs || scalar v
  | Local_scope { body; orig_indices; _ } -> stmt body || exists_idcs orig_indices
  | Round_read (r, _) -> scalar (scalar_of_read r)
  | Unop (_, (v, _)) -> scalar v
  | Binop (_, (v1, _), (v2, _)) -> scalar v1 || scalar v2
  | Ternop (_, (v1, _), (v2, _), (v3, _)) -> scalar v1 || scalar v2 || scalar v3

let rec map_indices ~fidx (c : t) : t =
  map_stmt_children ~stmt:(map_indices ~fidx) ~scalar:(map_scalar_indices ~fidx) ~idx:fidx c

and map_scalar_indices ~fidx (sc : scalar_t) : scalar_t =
  map_scalar_children ~stmt:(map_indices ~fidx) ~scalar:(map_scalar_indices ~fidx)
    ~read:(descend_read ~stmt:(map_indices ~fidx) ~scalar:(map_scalar_indices ~fidx) ~idx:fidx)
    ~idx:fidx sc

(* gh-ocannl-1451: the one statement-position walk -- loops, scans, guards and sequences, in source
   order; never a scalar (so never a [Local_scope] body or a scan's synthetic local assignments),
   never a [Tile_mma]'s fallback (the statement counts atomically: [statement] sees it, its fallback
   is pruned). Scan bodies are entered: their writes are writes like any other (gh-ocannl-1134).
   Dead loops are entered, the walk being structural. [statement] may [Prune] a subtree it handles
   itself. *)
let fold_statement_positions ?(track_guards = false) ~init
    ~(statement : Access_fold.context -> 'a -> t -> 'a Access_fold.descent) (llc : t) : 'a =
  let open Access_fold in
  let policy =
    {
      discarded_operands = Skip;
      gated_operands = Skip;
      dead_loops = Visit;
      local_scopes = Skip;
      guards = (if track_guards then Track else Ignore);
      scan_implicit = Skip;
    }
  in
  let statement ctx acc stmt =
    match (statement ctx acc stmt, stmt) with
    | Continue acc, Tile_mma _ -> Prune acc
    | descent, _ -> descent
  in
  fold ~policy ~hooks:{ (hooks ()) with statement; scalar = (fun _ acc _ -> Prune acc) } ~init llc

type write_demand = { written : Tn.t list; binders : Access_fold.binder list }

let write_demand (llc : t) : write_demand =
  let written, binders =
    fold_statement_positions ~init:([], []) llc ~statement:(fun _ (written, binders) stmt ->
        let written = match direct_write stmt with Some tn -> tn :: written | None -> written in
        let binders =
          match stmt with
          | For_loop { index; from_; to_; axis; _ } ->
              { Access_fold.index; from_; to_; axis = Some axis } :: binders
          | Scan_loop { index; from_; to_; _ } ->
              { Access_fold.index; from_; to_; axis = None } :: binders
          | _ -> binders
        in
        Access_fold.Continue (written, binders))
  in
  { written = List.rev written; binders = List.rev binders }

(* gh-563: the one canonical rendering of lowered code, shared by both digest consumers —
   [analysis_digest] (the analysis cache, consulted inside [optimize]) and
   [Schedule_cache.canonicalize] (schedule replay across sessions). The walk is the same for both:
   index / scalar / statement emission, loop-binder tokens, local-scope alpha renaming, comment
   skipping, opaque-statement handling. What deliberately differs is the {i identity policy} — the
   analysis cache keys tensor nodes and static symbols by identity (a hit reuses the stored code
   verbatim), the schedule cache alpha-renames everything (a hit replays a schedule onto a
   different-but-isomorphic lowering) — and that is exactly what {!Canonical_render.policy}
   parameterizes. Both digests are correctness-critical, so keep the split honest: a new [t] /
   [scalar_t] construct is rendered here and only here (the matches are exhaustive, so it breaks the
   build); a new digest-relevant {i fact} enters here if it belongs to the code itself, or in one
   policy field / one consumer preamble if it is an identity choice or a consumer-specific
   companion. *)
module Canonical_render = struct
  type mma_policy = Opaque_mma | Structural_mma

  type policy = {
    emit_tn : Tn.t -> unit;
    emit_free_sym : Indexing.symbol -> unit;
    on_bind_loop : Indexing.symbol -> id:int -> shadowed:bool -> unit;
    mark_incomplete : unit -> unit;
    mma : mma_policy;
    initial_tokens : (Indexing.symbol * string) list;
  }

  (** Appends the canonical rendering of [llc] to [buf]. Deterministic and allocation-light: the
      caller digests [buf] (usually after its own preamble and companion sections). *)
  let emit ~(buf : Buffer.t) (p : policy) (llc : t) : unit =
    let add = Buffer.add_string buf in
    (* The in-scope rendering token per symbol (shadow-aware: inner binders overwrite, and a loop's
       exit restores what its binder overwrote — gh-ocannl-1403 — so a reference after the loop
       reaches [emit_free_sym] rather than rendering as the exited binder's token). *)
    let tokens = Hashtbl.create (module Indexing.Symbol) in
    List.iter p.initial_tokens ~f:(fun (key, data) -> Hashtbl.set tokens ~key ~data);
    (* Every symbol ever bound in this walk, in scope or not: a binder re-binding one is [shadowed]
       even after the earlier binder exited, since a consumer's symbol resolution (the schedule
       cache's first-binding map) is ambiguous either way. *)
    let ever_bound = Hash_set.create (module Indexing.Symbol) in
    List.iter p.initial_tokens ~f:(fun (key, _) -> Hash_set.add ever_bound key);
    let base_count = ref 0 in
    (* Binds [s] for the extent of [in_scope ()], then restores the token it overwrote. *)
    let with_loop_binder s ~in_scope =
      let id = !base_count in
      Int.incr base_count;
      p.on_bind_loop s ~id ~shadowed:(Hash_set.mem ever_bound s);
      Hash_set.add ever_bound s;
      let outer = Hashtbl.find tokens s in
      let tok = "b" ^ Int.to_string id in
      Hashtbl.set tokens ~key:s ~data:tok;
      in_scope tok;
      match outer with
      | Some data -> Hashtbl.set tokens ~key:s ~data
      | None -> Hashtbl.remove tokens s
    in
    let emit_sym s =
      match Hashtbl.find tokens s with Some tok -> add tok | None -> p.emit_free_sym s
    in
    let emit_tn = p.emit_tn in
    (* Local scope ids come from a process-global counter freshly on each lowering (like loop
       symbols), so render their first-occurrence alpha index, not the raw id — otherwise sibling
       lowerings of one local-heavy routine would never agree on a digest. *)
    let scope_alpha = Hashtbl.create (module Scope_id) in
    let emit_scope (id : scope_id) =
      emit_tn id.tn;
      let a = Hashtbl.find_or_add scope_alpha id ~default:(fun () -> Hashtbl.length scope_alpha) in
      add ("." ^ Int.to_string a)
    in
    let emit_idx = function
      | Indexing.Fixed_idx i -> add ("#" ^ Int.to_string i)
      | Indexing.Iterator s -> emit_sym s
      | Indexing.Affine { symbols; offset } ->
          add "(";
          List.iter symbols ~f:(fun (c, s) ->
              add (Int.to_string c ^ "*");
              emit_sym s;
              add "+");
          add (Int.to_string offset ^ ")")
      | Indexing.Sub_axis -> add "_"
      | Indexing.Concat syms ->
          add "cat(";
          List.iter syms ~f:(fun s ->
              emit_sym s;
              add ",");
          add ")"
    in
    let emit_idcs idcs =
      add "[";
      Indexing.Index_vec.iter idcs ~f:(fun idx ->
          emit_idx idx;
          add ",");
      add "]"
    in
    let rec emit_scalar (sc : scalar_t) =
      match sc with
      | Local_scope { id; body; orig_indices; mint } ->
          (* gh-ocannl-687: the mint is part of the program's identity -- it decides which loops the
             action menu may target -- but only the newer, schedule-minted form takes a marker, so
             digests of the code the optimizer produces are unchanged. *)
          add (match mint with Inlined_computation -> "scope(" | Schedule_minted -> "sscope(");
          emit_scope id;
          add ")";
          emit_idcs orig_indices;
          add "{";
          emit body;
          add "}"
      | Get_local id ->
          add "getl(";
          emit_scope id;
          add ")"
      | Get (tn, idcs) ->
          add "get ";
          emit_tn tn;
          emit_idcs idcs
      | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
          add "getd ";
          emit_tn tn;
          emit_idcs idcs;
          add ("/" ^ Int.to_string dyn_axis ^ ":");
          emit_arg dyn_value
      | Get_merge_buffer (tn, idcs) ->
          add "getm ";
          emit_tn tn;
          emit_idcs idcs
      | Round_read (r, p) ->
          (* Preserve the pre-gh-ocannl-2871 [Round_prec] wire token so canonical digests of
             rounded-read routines stay unchanged; [Ops.Round_prec] is gone, so no [Unop] can emit
             this token. *)
          add "Round_prec(";
          emit_arg (scalar_of_read r, p);
          add ")"
      | Ternop (op, a, b, c) ->
          add (Sexp.to_string (Ops.sexp_of_ternop op));
          add "(";
          emit_arg a;
          add ",";
          emit_arg b;
          add ",";
          emit_arg c;
          add ")"
      | Binop (op, a, b) ->
          add (Sexp.to_string (Ops.sexp_of_binop op));
          add "(";
          emit_arg a;
          add ",";
          emit_arg b;
          add ")"
      | Unop (op, a) ->
          add (Sexp.to_string (Ops.sexp_of_unop op));
          add "(";
          emit_arg a;
          add ")"
      | Constant f -> add (Float.to_string f)
      | Constant_bits b -> add ("bits:" ^ Int64.to_string b)
      | Embed_index idx ->
          add "ix:";
          emit_idx idx
    and emit_arg ((sc, prec) : scalar_arg) =
      emit_scalar sc;
      add ("@" ^ Sexp.to_string (Ops.sexp_of_prec prec))
    and emit (llc : t) =
      match llc with
      | Noop -> add "nop;"
      (* Comment text is presentational (routine names, debug names): identical code under different
         names shares one digest. *)
      | Comment _ -> add "c;"
      | Staged_compilation _ ->
          p.mark_incomplete ();
          add "staged;"
      | Seq (a, b) ->
          emit a;
          emit b
      | For_loop { index; from_; to_; body; axis } ->
          with_loop_binder index ~in_scope:(fun tok ->
              add
                (Printf.sprintf "for %s=%d..%d@%s{" tok from_ to_
                   (Sexp.to_string (sexp_of_axis_type axis)));
              emit body;
              add "}")
      | Scan_loop { index; from_; to_; direction; carried; body } ->
          (* gh-ocannl-696: the inits render before the binder, in the order they evaluate; a
             carried pair renders as [prev<-next], so swapping the two ids changes the digest. *)
          List.iter carried ~f:(fun { prev; next; init } ->
              add "carry ";
              emit_scope prev;
              add "<-";
              emit_scope next;
              add ":=";
              emit_scalar init;
              add ";");
          with_loop_binder index ~in_scope:(fun tok ->
              add
                (Printf.sprintf "scan %s=%d..%d@%s{" tok from_ to_
                   (Sexp.to_string (sexp_of_scan_direction direction)));
              emit body;
              add "}")
      | Zero_out tn ->
          add "zero ";
          emit_tn tn;
          add ";"
      | Set { tn; idcs; llsc; debug = _ } ->
          add "set ";
          emit_tn tn;
          emit_idcs idcs;
          add ":=";
          emit_scalar llsc;
          add ";"
      | Set_dynamic { tn; idcs; dyn_axis; dyn_value; llsc; debug = _ } ->
          add "setdyn ";
          emit_tn tn;
          emit_idcs idcs;
          add ("@" ^ Int.to_string dyn_axis ^ "=");
          emit_arg dyn_value;
          add ":=";
          emit_scalar llsc;
          add ";"
      | Set_from_vec { tn; idcs; length; vec_unop; arg; debug = _ } ->
          add ("setv" ^ Int.to_string length ^ " ");
          emit_tn tn;
          emit_idcs idcs;
          add (":=" ^ Sexp.to_string (Ops.sexp_of_vec_unop vec_unop));
          add "(";
          emit_arg arg;
          add ");"
      | Set_local (id, sc) ->
          add "setl ";
          emit_scope id;
          add ":=";
          emit_scalar sc;
          add ";"
      | Declare_local { id; needs_init } ->
          add "decl ";
          emit_scope id;
          add (if needs_init then "0;" else ";")
      | Workgroup_barrier -> add "bar;"
      | If { cond; body } ->
          add "if(";
          emit_arg cond;
          add "){";
          emit body;
          add "}"
      | Tile_mma { d; a; b; ta; tb; m; n; k; ldd; lda; ldb; lane; tile; fallback } -> (
          match p.mma with
          | Opaque_mma ->
              p.mark_incomplete ();
              add "mma;"
          | Structural_mma ->
              let operand (tn, idcs) =
                emit_tn tn;
                emit_idcs idcs
              in
              add "mma ";
              operand d;
              operand a;
              operand b;
              add (Printf.sprintf " %b %b %d %d %d %d %d %d " ta tb m n k ldd lda ldb);
              (* A requested geometry is part of the statement's identity; the renderer's own choice
                 is not, so [None] renders as before gh-ocannl-619. *)
              Option.iter tile ~f:(fun t ->
                  add (Printf.sprintf "tile{%s} " (Register_tile.to_string t)));
              emit_sym lane;
              add "{";
              emit fallback;
              add "}")
    in
    emit llc
end

let tn_prec (tn : Tn.t) = Lazy.force tn.Tn.storage_prec

let scalar_precision = function
  | Get (tn, _) -> tn_prec tn
  | Get_dynamic { tn; _ } -> tn_prec tn
  | Get_merge_buffer (tn, _) -> tn_prec tn
  | Round_read (_, prec) -> prec
  | Get_local { tn; _ } -> tn_prec tn
  | Local_scope { id; _ } -> tn_prec id.tn
  | Constant _ ->
      (* Single is the most widely supported precision, so we use it as the default. *)
      Ops.single
  | Constant_bits _ -> Ops.int64
  | Embed_index _ -> Ops.index_prec ()
  | Ternop (_, (_, prec), _, _) -> prec
  | Binop (_, (_, prec), _) -> prec
  | Unop (_, (_, prec)) -> prec

let operand_eval_precisions ~eval (op : Ops.op) precs =
  match (op, precs) with
  | Unop op, [| p |] -> [| (if Ops.is_homogeneous_prec_unop op then eval else p) |]
  | Binop op, [| p1; p2 |] ->
      if Ops.is_homogeneous_prec_binop op then [| eval; eval |] else [| p1; p2 |]
  | Ternop op, [| p1; p2; p3 |] -> (
      if Ops.is_homogeneous_prec_ternop op then [| eval; eval; eval |]
      else match op with Ops.Where -> [| p1; eval; eval |] | _ -> [| p1; p2; p3 |])
  | _ -> invalid_arg "Low_level.operand_eval_precisions: invalid number of operands"

let rec float_valued (llsc : scalar_t) =
  match llsc with
  | Unop (op, (v, _)) -> (
      match Ops.unop_integer_valuation op with
      | Real_valued -> true
      | Follows_operands -> float_valued v
      | Truth | Integer_only | Projection | Integer_table -> false)
  | Binop (op, (v1, _), (v2, _)) -> (
      match Ops.binop_integer_valuation op with
      | Real_valued -> true
      | Follows_operands -> float_valued v1 || float_valued v2
      | Projection -> (
          match Ops.binop_conditionality op with
          | Only_first -> float_valued v1
          | Only_second -> float_valued v2
          | Both_operands | Gated_second -> false)
      | Truth | Integer_only | Integer_table -> false)
  | Ternop (op, (v1, _), (v2, _), (v3, _)) -> (
      match (Ops.ternop_integer_valuation op, op) with
      | Follows_operands, Ops.Where -> float_valued v2 || float_valued v3
      | Follows_operands, _ -> float_valued v1 || float_valued v2 || float_valued v3
      | Real_valued, _ -> true
      | (Truth | Integer_only | Projection | Integer_table), _ -> false)
  | Local_scope _ | Get _ | Get_local _ | Get_dynamic _ | Get_merge_buffer _ | Round_read _
  | Constant _ | Constant_bits _ | Embed_index _ ->
      false

(* The RNG lane conversions pick both their result type and which of the 128 random bits they
   consume from the precision they are rendered at ([uint4x32_to_fp8_uniform_lane] is a different
   generator from [uint4x32_to_single_uniform_lane], not a rounding of it), so an expression
   carrying one renders at its target's storage precision. Anywhere in the expression, not just at
   its root: a narrow uniform is routinely consumed by further arithmetic. Not descended into
   [Local_scope], whose body renders at its own scope precision. Shared by [C_syntax]'s storage pin
   and [Schedule.Privatize]'s tile precision ({!accum_update_widens}). *)
let is_rng_conversion (llsc : scalar_t) =
  match llsc with
  | Binop (Ops.Uint4x32_to_prec_uniform_lane, _, _) | Unop (Ops.Uint4x32_to_prec_uniform1, _) ->
      true
  | _ -> false

let rec mentions_rng_conversion (llsc : scalar_t) =
  is_rng_conversion llsc
  ||
  match llsc with
  | Local_scope _ | Get_dynamic _ -> false
  | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:mentions_rng_conversion llsc

(* gh-ocannl-1739: the operand an arm that is never evaluated becomes -- a decided [Where]'s dead
   arm, a shut gate's gated operand. Annotated at the [Constant]'s own precision, which describes it
   in every slot (the renderer evaluates a homogeneous slot at the slot's precision, whatever the
   annotation says), so the elisions need no knowledge of the slot and all write one form. *)
let elided_operand : scalar_arg =
  let c = Constant 0. in
  (c, scalar_precision c)

(* The renderer can skip the second operand of these three homogeneous operators. A floating
   judgment must hold even under a backend that widens the evaluation precision. *)
let gate_shut ~decided ~prec op ((value, _) as gate) =
  match op with
  | Ops.And -> Option.equal Bool.equal (decided (value, prec)) (Some false)
  | Ops.Or -> Option.equal Bool.equal (decided (value, prec)) (Some true)
  | Ops.Relu_gate ->
      Option.equal Bool.equal
        (decided (Binop (Ops.Cmplt, (Constant 0., prec), gate), prec))
        (Some false)
  | _ -> false

(* Whether float constant [c] rounds strictly inside [(0, 1)] at evaluation precision [prec] and
   every float precision [prec] can widen to through [compute_prec] / [accum_prec]. Needed for
   [Satur01_gate] because [Interval.at_prec] intentionally widens non-integral floats to [top].

   At f32-range precisions ([Single_prec] and [Bfloat16_prec], which CUDA compares widened to f32),
   the rounded value must also be normal ([>= 0x1p-126]) because Metal's float ALU and CUDA's
   [--use_fast_math] ([--ftz=true]) flush f32-range subnormals to zero. [Half_prec] and [Fp8_prec]
   subnormals are preserved natively and are normal when widened to f32. *)
let const_in_open_unit (prec : Ops.prec) c =
  let open_at_prec (p : Ops.prec) =
    match p with
    | Ops.Fp8_prec _ | Ops.Half_prec _ ->
        let r = Ops.round_to_prec p c in
        Float.(r > 0. && r < 1.)
    | Ops.Bfloat16_prec _ ->
        let r = Ops.round_to_prec p c in
        Float.(r >= 0x1p-126 && r < 1.)
    | Ops.Single_prec _ ->
        let r = Int32.float_of_bits (Int32.bits_of_float c) in
        Float.(r >= 0x1p-126 && r < 1.)
    | Ops.Double_prec _ -> Float.(c > 0. && c < 1.)
    | Ops.Void_prec | Ops.Byte_prec _ | Ops.Uint16_prec _ | Ops.Int32_prec _ | Ops.Uint32_prec _
    | Ops.Int64_prec _ | Ops.Uint64_prec _ | Ops.Uint4x32_prec _ ->
        false
  in
  Float.is_finite c && open_at_prec prec
  && ((not (Ops.is_narrow_float prec)) || open_at_prec Ops.single)

let gate_open ~decided ~prec op ((value, _) as gate) =
  match op with
  | Ops.And -> Option.equal Bool.equal (decided (value, prec)) (Some true)
  | Ops.Or -> Option.equal Bool.equal (decided (value, prec)) (Some false)
  | Ops.Relu_gate ->
      Option.equal Bool.equal
        (decided (Binop (Ops.Cmplt, (Constant 0., prec), gate), prec))
        (Some true)
  | Ops.Satur01_gate ->
      (match value with Constant c -> const_in_open_unit prec c | _ -> false)
      || Option.equal Bool.equal
           (decided (Binop (Ops.Cmplt, (Constant 0., prec), gate), prec))
           (Some true)
         && Option.equal Bool.equal
              (decided (Binop (Ops.Cmplt, gate, (Constant 1., prec)), prec))
              (Some true)
  | _ -> false

(* Whether the rendering at [prec] is no wider than [prec]'s C type: {!typed_at} but for
   {!int_typed}. *)
let rec renders_no_wider ~prec (value : scalar_t) =
  let fits ((v, _) : scalar_arg) = renders_no_wider ~prec v in
  let double = match prec with Ops.Double_prec _ -> true | _ -> false in
  match value with
  (* C99 [INFINITY], [(-INFINITY)], and [NAN] macros have type [float], not [double]
     ([C_syntax.c_float_literal]). *)
  | Constant c -> (not double) || Float.is_finite c
  | Constant_bits _ | Embed_index _ | Get _ | Get_dynamic _ | Get_merge_buffer _ | Get_local _
  | Local_scope _ | Round_read _ ->
      true
  | Unop ((Identity | Neg), a) -> fits a
  | Unop
      ( ( Relu | Satur01 | Exp | Log | Exp2 | Log2 | Sin | Cos | Sqrt | Trunc | Recip | Recip_sqrt
        | Not | Uint4x32_to_prec_uniform1 ),
        _ ) ->
      true
  | Unop (Tanh_approx, _) -> not double
  | Binop (Arg1, a, _) | Binop (Arg2, _, a) -> fits a
  | Binop ((Add | Sub | Mul | Div), a, b) -> fits a && fits b
  | Binop
      ( ( ToPowOf | Max | Min | Mod | Cmplt | Cmple | Cmpeq | Cmpne | Or | And | Relu_gate
        | Satur01_gate | Uint4x32_to_prec_uniform_lane ),
        _,
        _ ) ->
      true
  | Binop ((Threefry4x32_crypto | Threefry4x32_light), _, _) -> false
  | Ternop (Where, _, a, b) -> fits a && fits b
  | Ternop (Mul3, a, b, c) -> fits a && fits b && fits c
  | Ternop (FMA, _, _, _) -> true

(* C [int] (CUDA and HIP [bool]) whatever the precision it renders at: a truth, and arithmetic over
   nothing else. Metal renders a truth at a float precision as that precision's type
   (gh-ocannl-2729), so on Metal this is conservative there. Exact in every float, so rounding it is
   the identity, but C divides two of them as integers. *)
let rec int_typed = function
  | Binop ((Cmplt | Cmple | Cmpeq | Cmpne | Or | And), _, _) -> true
  | Unop ((Identity | Neg), (a, _)) | Binop (Arg1, (a, _), _) | Binop (Arg2, _, (a, _)) ->
      int_typed a
  | Binop ((Add | Sub | Mul | Div), (a, _), (b, _)) | Ternop (Where, _, (a, _), (b, _)) ->
      int_typed a && int_typed b
  | Ternop (Mul3, (a, _), (b, _), (c, _)) -> int_typed a && int_typed b && int_typed c
  | _ -> false

let typed_at ~prec value = renders_no_wider ~prec value && not (int_typed value)

(* Like {!int_typed}, extended for integer-precision operators whose C rendering stays [int] unless
   [C_syntax.integer_op] converts a float-valued operand back to [prec]: [Not] renders [(a == 0)],
   [Trunc]/[Relu]/[Satur01]/[Mod]/[Max]/[Min] preserve [int] operands, and
   [Relu_gate]/[Satur01_gate] pair their second operand with an [int] [0] on cc and Metal (while
   CUDA and HIP emit [0u]/[0ULL]/[0LL] for unsigned and 64-bit precisions). When [strict = false]
   ("may be C [int]"), those gates are included; when [strict = true] ("must be C [int] on every
   backend"), they are excluded so a cross-backend gate is never assumed to be C [int]. *)
let rec c_int_typed ~strict ~prec = function
  | Binop ((Cmplt | Cmple | Cmpeq | Cmpne | Or | And), (a, _), (b, _)) ->
      not (Ops.is_integer prec && (float_valued a || float_valued b))
  | Unop (Not, (a, _)) when Ops.is_integer prec -> not (float_valued a)
  | Unop ((Identity | Neg), (a, _)) | Binop (Arg1, (a, _), _) | Binop (Arg2, _, (a, _)) ->
      c_int_typed ~strict ~prec a
  | Unop ((Trunc | Relu | Satur01), (a, _)) when Ops.is_integer prec -> c_int_typed ~strict ~prec a
  | Binop ((Relu_gate | Satur01_gate), (a, _), (b, _)) when (not strict) && Ops.is_integer prec ->
      (not (float_valued a)) && c_int_typed ~strict ~prec b
  | Binop ((Add | Sub | Mul | Div), (a, _), (b, _)) | Ternop (Where, _, (a, _), (b, _)) ->
      c_int_typed ~strict ~prec a && c_int_typed ~strict ~prec b
  | Binop ((Mod | Max | Min), (a, _), (b, _)) when Ops.is_integer prec ->
      c_int_typed ~strict ~prec a && c_int_typed ~strict ~prec b
  | Ternop (Mul3, (a, _), (b, _), (c, _)) ->
      c_int_typed ~strict ~prec a && c_int_typed ~strict ~prec b && c_int_typed ~strict ~prec c
  | _ -> false

(* [C_syntax.integer_op] renders real-valued integer arithmetic at [int_math_prec] ([double] on f64
   backends), where [Tanh_approx] still renders as [tanhf] ([float]) on cc. Check [renders_no_wider]
   at [double] there so a [Where] promoting [Tanh_approx] to [double] is not collapsed. *)
let renders_no_wider_at_slot ~prec value =
  let eff_prec = if Ops.is_integer prec && float_valued value then Ops.double else prec in
  renders_no_wider ~prec:eff_prec value

let typed_at_slot ~prec value =
  renders_no_wider_at_slot ~prec value && not (c_int_typed ~strict:false ~prec value)

(* An erased operand -- a shut gate's second operand or a decided [Where]'s dead arm -- can still
   type enclosing integer arithmetic (when [prec] is an integer slot and the operand is
   [float_valued]), keep an expression's C type narrower than [prec] (since [elided_operand] is
   [Constant 0.], which renders typed at [prec] and would promote a C-[int] or [tanhf]-typed [Where]
   or integer [Relu_gate]/[Satur01_gate] to [prec]), or pin an enclosing store to its storage width
   ([mentions_rng_conversion], which descends into heterogeneous sub-expressions such as a [Where]
   condition and so is checked regardless of [prec]). Visit the operand normally when erasing it
   would lose any of these properties. *)
let preserves_elision_types ~prec ?(extra_rng = false) ?(where_arm = false) ?gate_op
    ((kept, _) : scalar_arg) ((dropped, _) : scalar_arg) =
  let preserves_int_float_prom =
    (not (Ops.is_integer prec)) || (not (float_valued dropped)) || float_valued kept
  in
  let preserves_rng =
    (not (mentions_rng_conversion dropped)) || extra_rng || mentions_rng_conversion kept
  in
  let preserves_c_type =
    if where_arm then typed_at_slot ~prec kept
    else
      match gate_op with
      | Some (Ops.Relu_gate | Ops.Satur01_gate) when Ops.is_integer prec && not (float_valued kept)
        ->
          not (c_int_typed ~strict:false ~prec dropped)
      | _ -> true
  in
  preserves_int_float_prom && preserves_rng && preserves_c_type

let walk_scalar_operands ?walk_conditional ~decided ~prec ~walk (value : scalar_t) =
  let walk_cond = Option.value walk_conditional ~default:walk in
  let at prec (value, ann) = (walk ~prec value, ann) in
  let at_cond prec (value, ann) = (walk_cond ~prec value, ann) in
  match value with
  | Ternop (op, ((_, pa) as a), ((_, pb) as b), ((_, pc) as c)) ->
      let slots = operand_eval_precisions ~eval:prec (Ops.Ternop op) [| pa; pb; pc |] in
      let a = at slots.(0) a in
      let selection = match op with Ops.Where -> decided (fst a, slots.(0)) | _ -> None in
      let b, c =
        match selection with
        | Some true ->
            let b = at slots.(1) b in
            let c =
              if
                preserves_elision_types ~prec:slots.(2) ~where_arm:true
                  ~extra_rng:(mentions_rng_conversion (fst a))
                  b c
              then elided_operand
              else at_cond slots.(2) c
            in
            (b, c)
        | Some false ->
            if
              preserves_elision_types ~prec:slots.(1) ~where_arm:true
                ~extra_rng:(mentions_rng_conversion (fst a))
                c b
            then (elided_operand, at slots.(2) c)
            else
              let b = at_cond slots.(1) b in
              (b, at slots.(2) c)
        | None -> (
            match Ops.ternop_conditionality op with
            | Ops.All_three ->
                let b = at slots.(1) b in
                (b, at slots.(2) c)
            | Ops.Cond_and_one_arm ->
                let b = at_cond slots.(1) b in
                (b, at_cond slots.(2) c))
      in
      Ternop (op, a, b, c)
  | Binop (op, ((_, pa) as a), ((_, pb) as b)) ->
      let slots = operand_eval_precisions ~eval:prec (Ops.Binop op) [| pa; pb |] in
      let a = at slots.(0) a in
      let b =
        if
          gate_shut ~decided ~prec:slots.(0) op a
          && preserves_elision_types ~prec:slots.(0) ~gate_op:op a b
        then elided_operand
        else
          match Ops.binop_conditionality op with
          | Ops.Gated_second -> at_cond slots.(1) b
          | Ops.Both_operands | Ops.Only_first | Ops.Only_second -> at slots.(1) b
      in
      Binop (op, a, b)
  | Unop (op, ((_, ann) as a)) ->
      let slots = operand_eval_precisions ~eval:prec (Ops.Unop op) [| ann |] in
      Unop (op, at slots.(0) a)
  | _ -> value

(* Shared operand-elision walk over [walk_scalar_operands] (audit LL-20): threads a caller-chosen
   loop environment ['env] via [~extend], evaluates each scalar at its slot precision, and drops
   never-evaluated operands decided by [~decided]. *)
let elide_operands_walk (type env) ?(drop_dead_loops = false) ?(strip_projections = false)
    ?(only_local_stmts = false) ~(extend : env -> Indexing.symbol -> from_:int -> to_:int -> env)
    ~(decided : env -> scalar_arg -> bool option) ~(init : env) (llc : t) : t =
  let rec stmt ~env (c : t) : t =
    match c with
    | Noop | Comment _ | Staged_compilation _ | Workgroup_barrier | Declare_local _ | Zero_out _ ->
        c
    | Seq (a, b) ->
        let a = stmt ~env a in
        let b = stmt ~env b in
        Seq (a, b)
    | For_loop { from_; to_; _ } when drop_dead_loops && to_ < from_ -> Noop
    | For_loop ({ index; from_; to_; body; _ } as fc) ->
        For_loop { fc with body = stmt ~env:(extend env index ~from_ ~to_) body }
    | Set_local (id, v) -> Set_local (id, scalar ~env ~prec:(tn_prec id.tn) v)
    | (Scan_loop _ | If _ | Set _ | Set_dynamic _ | Set_from_vec _ | Tile_mma _)
      when only_local_stmts ->
        c
    | Scan_loop ({ index; from_; to_; carried; body; _ } as sc) ->
        let carried =
          List.map carried ~f:(fun cr ->
              { cr with init = scalar ~env ~prec:(tn_prec cr.prev.tn) cr.init })
        in
        let body = stmt ~env:(extend env index ~from_ ~to_) body in
        Scan_loop { sc with carried; body }
    | Set ({ tn; llsc; _ } as set) -> Set { set with llsc = scalar ~env ~prec:(tn_prec tn) llsc }
    | Set_dynamic ({ tn; dyn_value; llsc; _ } as set) ->
        let dyn_value = own ~env dyn_value in
        let llsc = scalar ~env ~prec:(tn_prec tn) llsc in
        Set_dynamic { set with dyn_value; llsc }
    | Set_from_vec ({ arg = a; _ } as set) -> Set_from_vec { set with arg = own ~env a }
    | If { cond; body } ->
        let cond = own ~env cond in
        let body = stmt ~env body in
        If { cond; body }
    | Tile_mma ({ fallback; _ } as tm) -> Tile_mma { tm with fallback = stmt ~env fallback }
  and own ~env ((sc, ann) : scalar_arg) : scalar_arg = (scalar ~env ~prec:ann sc, ann)
  and read ~env (r : read) : read =
    match r with
    | Read_constant _ | Read_constant_bits _ | Read_get _ | Read_local _ | Read_merge_buffer _ -> r
    | Read_get_dynamic ({ dyn_value; _ } as g) ->
        Read_get_dynamic { g with dyn_value = own ~env dyn_value }
    | Read_local_scope ({ body; _ } as scope) ->
        Read_local_scope { scope with body = stmt ~env body }
    | Read_round (inner, t) -> Read_round (read ~env inner, t)
  and scalar ~env ~prec (sc : scalar_t) : scalar_t =
    match sc with
    | Constant _ | Constant_bits _ | Embed_index _ | Get _ | Get_local _ | Get_merge_buffer _ -> sc
    | Get_dynamic ({ dyn_value; _ } as g) -> Get_dynamic { g with dyn_value = own ~env dyn_value }
    | Local_scope ({ body; _ } as scope) -> Local_scope { scope with body = stmt ~env body }
    | Round_read (r, t) -> Round_read (read ~env r, t)
    | Binop (Arg1, (a, _), _) when strip_projections -> scalar ~env ~prec a
    | Binop (Arg2, _, (a, _)) when strip_projections -> scalar ~env ~prec a
    | Ternop _ | Binop _ | Unop _ ->
        walk_scalar_operands ~decided:(decided env) ~prec
          ~walk:(fun ~prec s -> scalar ~env ~prec s)
          sc
  in
  stmt ~env:init llc

let neutral_scalar prec op =
  Either.value_map (Ops.neutral_elem_at prec op)
    ~first:(fun c -> Constant c)
    ~second:(fun bits -> Constant_bits bits)

(** Helper to construct binary/ternary/unary ops with proper precision *)
let mk_binop op arg1 arg2 = Binop (op, (arg1, scalar_precision arg1), (arg2, scalar_precision arg2))

let mk_ternop op arg1 arg2 arg3 =
  Ternop
    (op, (arg1, scalar_precision arg1), (arg2, scalar_precision arg2), (arg3, scalar_precision arg3))

let mk_unop op arg = Unop (op, (arg, scalar_precision arg))

let apply_op op args =
  match (op, args) with
  | Ops.Binop Ops.Arg1, [| rhs1; _ |] -> rhs1
  | Binop Arg2, [| _; rhs2 |] -> rhs2
  | Unop Identity, [| rhs |] -> rhs
  | Ternop op, [| rhs1; rhs2; rhs3 |] -> mk_ternop op rhs1 rhs2 rhs3
  | Binop op, [| rhs1; rhs2 |] -> mk_binop op rhs1 rhs2
  | Unop op, [| rhs |] -> mk_unop op rhs
  | _ -> invalid_arg "Low_level.op: invalid number of arguments"

let rec flat_lines ts =
  List.concat_map ts ~f:(function Seq (t1, t2) -> flat_lines [ t1; t2 ] | t -> [ t ])

let unflat_lines lines =
  (* gh-ocannl-2723: filtering before the singleton case drops a trailing [Noop] too, which a
     singleton match ahead of the [Noop] skip kept as [Seq (llc, Noop)]. *)
  let rec seq = function [] -> Noop | [ llc ] -> llc | llc :: tl -> Seq (llc, seq tl) in
  seq (List.filter lines ~f:(function Noop -> false | _ -> true))

let nonempty_stmts (llc : t) : t list =
  List.filter (flat_lines [ llc ]) ~f:(function Noop | Comment _ -> false | _ -> true)

let loop_over_dims dims ~body =
  let rec for_loop rev_idcs : _ -> t = function
    | [] -> body @@ Indexing.Index_vec.of_list_rev rev_idcs
    | d :: product when not @@ Indexing.iterated d ->
        for_loop (Indexing.Fixed_idx 0 :: rev_idcs) product
    | d :: product ->
        let index = Indexing.get_symbol () in
        For_loop
          {
            index;
            from_ = 0;
            to_ = d - 1;
            body = for_loop (Indexing.Iterator index :: rev_idcs) product;
            axis = Serial;
          }
  in
  for_loop [] (Array.to_list dims)

let unroll_dims dims ~body =
  if Array.is_empty dims then body Indexing.Index_vec.empty ~offset:0
  else
    (* Calculate strides for each dimension (rightmost changes fastest) *)
    let strides = Array.create ~len:(Array.length dims) 1 in
    for i = Array.length dims - 2 downto 0 do
      strides.(i) <- strides.(i + 1) * dims.(i + 1)
    done;

    (* Generate all combinations of indices *)
    let rec generate_all_combinations indices_so_far offset dim_index =
      if dim_index >= Array.length dims then
        (* We have a complete combination, call the body *)
        body (Indexing.Index_vec.of_list_rev indices_so_far) ~offset
      else
        (* Generate all values for current dimension *)
        let results = ref [] in
        for i = 0 to dims.(dim_index) - 1 do
          let new_offset = offset + (i * strides.(dim_index)) in
          let result =
            generate_all_combinations
              (Indexing.Fixed_idx i :: indices_so_far)
              new_offset (dim_index + 1)
          in
          results := result :: !results
        done;
        unflat_lines (List.rev !results)
    in
    generate_all_combinations [] 0 0

let loop_over_padding_region ~dims ~(padding : Ops.axis_padding array) ~body =
  (* Generate loops that iterate ONLY over the padding margins (NOT the data region).

     The padding region is the union of "strips" where at least one dimension's index is in the
     padding range [0, left) or [dim-right, dim).

     For each dimension with padding, we generate: 1. Left padding strip: index in [0, left) -
     iterate ALL remaining dims 2. Middle: index in [left, dim-right) - recurse to find padding in
     other dims 3. Right padding strip: index in [dim-right, dim) - iterate ALL remaining dims

     For dimensions with NO padding, we just iterate the full range while recursing.

     The recursion stops when we've processed all dimensions. If we reach the end without any
     dimension having contributed padding, we DON'T call body (that's data). *)
  let rec build_loops ~any_padding_so_far dim_idx rev_idcs =
    if dim_idx >= Array.length dims then
      (* Only generate body if we're actually in a padding region *)
      if any_padding_so_far then body @@ Indexing.Index_vec.of_list_rev rev_idcs else Noop
    else
      let dim = dims.(dim_idx) in
      let pad = padding.(dim_idx) in
      let index = Indexing.get_symbol () in
      let has_padding = pad.left > 0 || pad.right > 0 in
      if not has_padding then
        (* No padding on this dimension - iterate full range, keep looking for padding *)
        For_loop
          {
            index;
            from_ = 0;
            to_ = dim - 1;
            body =
              build_loops ~any_padding_so_far (dim_idx + 1) (Indexing.Iterator index :: rev_idcs);
            axis = Serial;
          }
      else
        (* Has padding - generate left strip, middle (recurse), right strip. Each sibling strip loop
           binds its OWN symbol (gh-ocannl-1384, as gh-ocannl-765 did for concat segments): a binder
           shared by sibling loops is misread by every flat symbol-keyed scanner (extent tables keep
           one strip's width), and the canonical render calls the second binder shadowed, which
           keeps the schedule cache from keying any routine that resets a padded node's margins --
           every padded conv's operand and its gradient. *)
        let left_loop =
          if pad.left > 0 then
            For_loop
              {
                index;
                from_ = 0;
                to_ = pad.left - 1;
                body =
                  (* In left padding - iterate ALL remaining dims (they're all in padding region) *)
                  loop_over_dims
                    (Array.sub dims ~pos:(dim_idx + 1) ~len:(Array.length dims - dim_idx - 1))
                    ~body:(fun rest_idcs ->
                      body
                      @@ Indexing.Index_vec.concat
                           [
                             Indexing.Index_vec.of_list_rev rev_idcs;
                             Indexing.Index_vec.singleton (Indexing.Iterator index);
                             rest_idcs;
                           ]);
                axis = Serial;
              }
          else Noop
        in
        let middle_loop =
          let middle_from = pad.left in
          let middle_to = dim - pad.right - 1 in
          if middle_from <= middle_to then
            let middle_index = Indexing.get_symbol () in
            For_loop
              {
                index = middle_index;
                from_ = middle_from;
                to_ = middle_to;
                body =
                  (* In middle - NOT in padding for this dim, recurse to find other padded dims *)
                  build_loops ~any_padding_so_far (dim_idx + 1)
                    (Indexing.Iterator middle_index :: rev_idcs);
                axis = Serial;
              }
          else Noop
        in
        let right_loop =
          if pad.right > 0 then
            let right_index = Indexing.get_symbol () in
            For_loop
              {
                index = right_index;
                from_ = dim - pad.right;
                to_ = dim - 1;
                body =
                  (* In right padding - iterate ALL remaining dims *)
                  loop_over_dims
                    (Array.sub dims ~pos:(dim_idx + 1) ~len:(Array.length dims - dim_idx - 1))
                    ~body:(fun rest_idcs ->
                      body
                      @@ Indexing.Index_vec.concat
                           [
                             Indexing.Index_vec.of_list_rev rev_idcs;
                             Indexing.Index_vec.singleton (Indexing.Iterator right_index);
                             rest_idcs;
                           ]);
                axis = Serial;
              }
          else Noop
        in
        unflat_lines [ left_loop; middle_loop; right_loop ]
  in
  build_loops ~any_padding_so_far:false 0 []

let same_cell (tn1, idcs1) (tn2, idcs2) = Tn.equal tn1 tn2 && Indexing.Index_vec.equal idcs1 idcs2

let is_get_cell ~tn ~idcs = function
  | Get (tn', idcs') -> same_cell (tn, idcs) (tn', idcs')
  | _ -> false

(* gh-ocannl-2500: whether [c] is guaranteed to execute at least one [Set_local] to [id] along every
   control-flow path (non-dead loops always execute at least once; guards may skip their body). *)
let rec definitely_updates_local ~id (c : t) =
  match c with
  | Set_local (id', _) -> equal_scope_id id id'
  | Seq (a, b) -> definitely_updates_local ~id a || definitely_updates_local ~id b
  | For_loop { from_; to_; body; _ } -> to_ >= from_ && definitely_updates_local ~id body
  | Noop | Comment _ | If _ | Scan_loop _ | Staged_compilation _ | Zero_out _ | Set _
  | Set_dynamic _ | Set_from_vec _ | Declare_local _ | Workgroup_barrier | Tile_mma _ ->
      false

let guarded_accum_scope ~tn ~idcs (llsc : scalar_t) =
  match llsc with
  | Local_scope { id; body; mint = Schedule_minted; _ } -> (
      match nonempty_stmts body with
      | Set_local (id', Get (tn', idcs')) :: rest
        when equal_scope_id id id'
             && same_cell (tn, idcs) (tn', idcs')
             && not (definitely_updates_local ~id (unflat_lines rest)) ->
          Some id
      | _ -> None)
  | _ -> None

type virtualize_settings = {
  mutable max_visits : int;
  mutable max_inline_reduction : int;
  mutable max_inline_fanin : int;
  mutable inline_scalar_constexprs : bool;
  mutable inline_simple_computations : bool;
  mutable inline_complex_computations : bool;
  mutable footprint_materialization : bool;
}

(* Resolved on first use so linking [arrayjit.ir] without compiling reads no [virtualize_*] /
   [inline_*] keys and a typo does not stop an unrelated program (gh-ocannl-2920). Kept as a
   top-level [lazy] (so [Config_key_scan.process_lifetime_reads] tracks the 7 keys) behind a
   double-checked mutex + atomic memo so concurrent domains cannot hit [Lazy.Undefined]. *)
let virtualize_settings_lazy =
  lazy
    (let max_visits = Utils.registered_int ~arg_name:"virtualize_max_visits" in
     let max_inline_reduction = Utils.registered_int ~arg_name:"virtualize_max_inline_reduction" in
     let max_inline_fanin = Utils.registered_int ~arg_name:"virtualize_max_inline_fanin" in
     let inline_scalar_constexprs =
       Utils.get_global_flag ~default:true ~arg_name:"inline_scalar_constexprs"
     in
     let inline_simple_computations =
       Utils.get_global_flag ~default:true ~arg_name:"inline_simple_computations"
     in
     let inline_complex_computations =
       Utils.get_global_flag ~default:true ~arg_name:"inline_complex_computations"
     in
     let footprint_materialization =
       Utils.get_global_flag ~default:true ~arg_name:"virtualize_footprint_materialization"
     in
     {
       max_visits;
       max_inline_reduction;
       max_inline_fanin;
       inline_scalar_constexprs;
       inline_simple_computations;
       inline_complex_computations;
       footprint_materialization;
     })

let virtualize_settings =
  let lock = Stdlib.Mutex.create () and memo = Atomic.make None in
  fun () ->
    match Atomic.get memo with
    | Some s -> s
    | None ->
        Stdlib.Mutex.protect lock (fun () ->
            match Atomic.get memo with
            | Some s -> s
            | None ->
                let s = Lazy.force virtualize_settings_lazy in
                Atomic.set memo (Some s);
                s)

(* gh-ocannl-2196: where one evaluation reads a contributor -- the index expression of a [Get], or a
   gather's static indices with its spliced value. Two equal keys are one cell, so one setter. *)
module Read_site = struct
  module T = struct
    type direct =
      | Static of Indexing.Index_vec.t
      | Gather of { idcs : Indexing.Index_vec.t; dyn_axis : int; dyn_value : scalar_arg }
    [@@deriving compare, sexp_of]

    type t = Direct of direct | Iterated of direct [@@deriving compare]

    (* A direct site prints as its bare payload, as before [Direct] existed: traced records print
       [read_charge.sites], and the split is a typing move, not a format change. *)
    let sexp_of_t = function
      | Direct d -> sexp_of_direct d
      | Iterated d -> Sexp.List [ Sexp.Atom "Iterated"; sexp_of_direct d ]
  end

  include T
  include Comparator.Make (T)
end

(* Shared by [eval_reads_traversal] and [iter_buffer_accesses]. *)
let direct_read : scalar_t -> (Tn.t * Indexing.Index_vec.t * Read_site.direct) option = function
  | Get (tn, idcs) -> Some (tn, idcs, Read_site.Static idcs)
  | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
      Some (tn, idcs, Read_site.Gather { idcs; dyn_axis; dyn_value })
  | Get_merge_buffer _ | Get_local _ | Local_scope _ | Round_read _ | Ternop _ | Binop _ | Unop _
  | Constant _ | Constant_bits _ | Embed_index _ ->
      None

type read_charge = {
  loads : Set.M(Tnode).t;
  sites : Set.M(Read_site).t Map.M(Tnode).t;
  selects : select_charge list;
}
[@@deriving sexp_of]

and select_charge = { speculable : bool; arms : read_charge list }

type traced_array = {
  tn : Tn.t;
  has_assignment : bool;
  zero_initialized_by_code : bool;
  zeroed_out : bool;
  read_before_write : bool;
  read_only : bool;
  is_scalar_constexpr : bool;
  is_accessing : bool;
  is_complex : bool;
  prefers_virtual_one_hot : bool;
  has_non_one_hot_setter : bool;
  is_range_producer : bool;
  inline_reduction_extent : int;
  read_by_other : bool;
  setter_groups : read_charge list list;
  inline_fanin : int;
}
[@@deriving sexp_of]

let default_traced_array tn =
  {
    tn;
    has_assignment = false;
    zero_initialized_by_code = false;
    zeroed_out = false;
    read_before_write = false;
    read_only = false;
    is_scalar_constexpr = false;
    is_accessing = false;
    is_complex = false;
    prefers_virtual_one_hot = false;
    has_non_one_hot_setter = false;
    is_range_producer = false;
    inline_reduction_extent = 1;
    read_by_other = false;
    setter_groups = [];
    inline_fanin = 1;
  }

type optimize_ctx = {
  computations : (Indexing.Index_vec.t option * t) list Map.M(Tnode).t;
  placements : Tnode.Placements.t;
  alias_candidates : Tnode.t_set;
  inline_preferences : Hash_set.M(Tnode).t;
  footprint_preferences : Hash_set.M(Tnode).t;
}
[@@deriving sexp_of]

let empty_optimize_ctx () =
  {
    computations = Map.empty (module Tnode);
    placements = Tnode.Placements.create ();
    alias_candidates = Set.empty (module Tnode);
    inline_preferences = Hash_set.create (module Tnode);
    footprint_preferences = Hash_set.create (module Tnode);
  }

let copy_optimize_ctx
    { computations; placements; alias_candidates; inline_preferences; footprint_preferences } =
  {
    computations;
    placements = Tnode.Placements.copy placements;
    alias_candidates;
    inline_preferences = Hash_set.copy inline_preferences;
    footprint_preferences = Hash_set.copy footprint_preferences;
  }

let decide_materialized ?(provenance = Tn.Site "31:decide-materialized") (optim_ctx : optimize_ctx)
    tns =
  List.iter tns ~f:(fun tn ->
      match Tnode.Placements.get optim_ctx.placements tn with
      | None | Some ((Tnode.Never_virtual | Tnode.On_device), _) ->
          Tnode.Placements.update optim_ctx.placements tn Tnode.On_device provenance
      | Some ((Tnode.Virtual | Tnode.Local | Tnode.Effectively_constant), _) -> ())

let prefer_inline (optim_ctx : optimize_ctx) tns =
  List.iter tns ~f:(fun tn ->
      Hash_set.remove optim_ctx.footprint_preferences tn;
      Hash_set.add optim_ctx.inline_preferences tn)

let prefer_footprint (optim_ctx : optimize_ctx) tns =
  List.iter tns ~f:(fun tn ->
      Hash_set.remove optim_ctx.inline_preferences tn;
      Hash_set.add optim_ctx.footprint_preferences tn)

type traced_store = traced_array Map.M(Tn).t [@@deriving sexp_of]
type swizzle_kind = Swizzle_elem | Swizzle_b128 [@@deriving sexp, compare, equal]
type reading = [ `Materialize | `Inline | `Footprint ] [@@deriving sexp, compare, equal]

let reading_to_string : reading -> string = function
  | `Materialize -> "materialize"
  | `Inline -> "inline"
  | `Footprint -> "footprint"

let partition_readings readings =
  List.fold_right readings ~init:([], [], []) ~f:(fun (tn, (r : reading)) (mat, inl, fp) ->
      match r with
      | `Materialize -> (tn :: mat, inl, fp)
      | `Inline -> (mat, tn :: inl, fp)
      | `Footprint -> (mat, inl, tn :: fp))

type flip_alternative = {
  fa_flip : reading;
  fa_recompute_cost : int;
  fa_modeled : bool;
  fa_refused : string option;
}
[@@deriving sexp_of]

type flip_candidate = {
  fc_tn : Tnode.t;
  fc_default : reading;
  fc_alternatives : flip_alternative list;
}
[@@deriving sexp_of]

type pipelined_tile = { pt_depth : int; pt_rotor : Indexing.symbol } [@@deriving sexp_of]

type optimized = {
  traced_store : traced_store;
  optimize_ctx : optimize_ctx;
  llc : t;
  merge_node : Tnode.t option;
  workgroup_shared : Set.M(Tnode).t;
  simdgroup_fragments : Set.M(Tnode).t;
  masked_fragments : Set.M(Tnode).t;
  swizzled : swizzle_kind Map.M(Tnode).t;
  pipelined : pipelined_tile Map.M(Tnode).t;
  privatized_tiles : (Tnode.t * Tnode.t) list;
  zero_fringe : Set.M(Tnode).t;
  flip_candidates : flip_candidate list;
  spliced_rbw : Set.M(Tnode).t;
  source : t;
}
[@@deriving sexp_of]

(* Persistent [traced_store] is shared in O(1); [optimize_ctx] stays forked until Slice 5. *)
let hermetic_copy ?optimize_ctx (opt : optimized) : optimized =
  {
    opt with
    optimize_ctx =
      Option.value_or_thunk optimize_ctx ~default:(fun () -> copy_optimize_ctx opt.optimize_ctx);
  }

type footprint = {
  fp_total : int;
  fp_working : int;
  fp_constants : int;
  fp_dedicated : int;
  fp_planned : int;
  fp_nodes : int;
}
[@@deriving sexp_of, equal]

let static_intervals (static_indices : Indexing.static_symbol list) =
  List.fold static_indices
    ~init:(Map.empty (module Indexing.Symbol))
    ~f:(fun env { Indexing.static_symbol; static_range; used_as_extent; used_as_slice = _ } ->
      (* [static_range] is a declared-bounds slot ([None] = unbounded, hence top); see
         docs/design/signed-index-precision.md on bind-time validation. A symbolic extent (gh-490)
         is a size, bind-validated inclusively: its value ranges over [0, range] for any [range >=
         0] (including singleton [0, 0] at [range = 0]). Empty declared ranges ([range < 0], or
         [range <= 0] when not [used_as_extent] — bind validation rejects every value) stay
         [Interval.top]. *)
      let iv =
        match static_range with
        | Some range when range >= 0 && used_as_extent -> Interval.of_int_range 0 range
        | Some range when range > 0 -> Interval.of_int_range 0 (range - 1)
        | _ -> Interval.top
      in
      Map.set env ~key:static_symbol ~data:iv)

(* Exact integer bounds of a symbol under [sym_env]; [None] when unbounded or inexact (loop ranges
   and bounded static indices below [2^53] qualify). *)
let sym_int_bounds sym_env s =
  match Map.find sym_env s with
  | Some { Interval.integral = true; exact = true; lo; hi }
    when Float.is_finite lo && Float.is_finite hi ->
      Some (Float.to_int lo, Float.to_int hi)
  | _ -> None

(* Inclusive value bounds of a static symbol, derived from {!static_intervals} (gh-ocannl-2573): a
   [used_as_extent] range with [r >= 0] gives [(0, r)], any other positive range gives [(0, r - 1)],
   and unbounded, empty ([r < 0], or [r <= 0] when not [used_as_extent]), or inexact ([>= 2^53])
   ranges return [None] so [Affine] never receives an inverted [(lo > hi)] pair. *)
let static_bounds (static_indices : Indexing.static_symbol list) =
  let env = static_intervals static_indices in
  fun s -> sym_int_bounds env s

(* Total renaming of one scope local to another, across both scalar and rounded-read positions. *)
let rec substitute_local_id_scalar ~from ~to_ (llsc : scalar_t) : scalar_t =
  match llsc with
  | Get_local id when equal_scope_id id from -> Get_local to_
  | _ ->
      map_scalar_children
        ~stmt:(substitute_local_id_proc ~from ~to_)
        ~scalar:(substitute_local_id_scalar ~from ~to_)
        ~read:(substitute_local_id_read ~from ~to_)
        llsc

and substitute_local_id_read ~from ~to_ (r : read) : read =
  match r with
  | Read_local id when equal_scope_id id from -> Read_local to_
  | _ ->
      map_read_children
        ~stmt:(substitute_local_id_proc ~from ~to_)
        ~scalar:(substitute_local_id_scalar ~from ~to_)
        ~read:(substitute_local_id_read ~from ~to_)
        r

and substitute_local_id_proc ~from ~to_ (llc : t) : t =
  map_stmt_children
    ~stmt:(substitute_local_id_proc ~from ~to_)
    ~scalar:(substitute_local_id_scalar ~from ~to_)
    llc

(* Substitute [value] for unrounded reads of [id] ([Get_local id]). Refuses ([None]) if any rounded
   read of [id] ([Read_local id] under [Round_read]) is reached: a rounded read would round [value]
   from its own precision rather than the scope's, and [value : scalar_t] cannot even sit in a
   [read] position (gh-ocannl-2809, gh-ocannl-2871). *)
let substitute_unrounded_local ~id ~(value : scalar_t) (llsc : scalar_t) : scalar_t option =
  let exception Rounded_local in
  let rec subst_scalar (s : scalar_t) : scalar_t =
    match s with
    | Get_local id' when equal_scope_id id id' -> value
    | _ -> map_scalar_children ~stmt:subst_proc ~scalar:subst_scalar ~read:subst_read s
  and subst_read (r : read) : read =
    match r with
    | Read_local id' when equal_scope_id id id' -> raise Rounded_local
    | _ -> map_read_children ~stmt:subst_proc ~scalar:subst_scalar ~read:subst_read r
  and subst_proc (c : t) : t = map_stmt_children ~stmt:subst_proc ~scalar:subst_scalar c in
  match subst_scalar llsc with s -> Some s | exception Rounded_local -> None

(** {2 Interval analysis over [scalar_t]}

    Phase A of docs/design/interval-analysis-scalar-t.md: [interval_of] computes machine-value
    bounds of a scalar expression as consumed at a given precision, threading a total symbol
    environment (every in-scope symbol comes from a [For_loop] or a static binding) -- the abstract
    twin of the retired concrete tracer's [symbol -> int] env. Results carry the set of tensor nodes
    whose {e proposed} (unsettled) bounds candidates were consulted; any rewrite that consumes a
    result must settle those sources ({!Tnode.settle_bounds}, binding constraint 2) -- facts derived
    purely from precisions and loop extents have no sources and need no settlement. *)

type interval_result = { ival : Interval.t; srcs : Set.M(Tn).t }

let no_srcs = Set.empty (module Tn)

(* Physical-identity memo keyed per expression node ([Stdlib.Hashtbl.hash] is total, including on
   the closures inside [Tnode.t]; physically equal keys are structurally equal, so the hash is
   consistent). One table per symbol-environment scope, shared across queries within the scope
   (binding constraint 8); the same subtree can be physically shared under different loop nests with
   different intervals, so the memo must not outlive its scope. *)
module Phys_memo = Stdlib.Hashtbl.Make (struct
  type t = scalar_t

  let equal = phys_equal
  let hash = Stdlib.Hashtbl.hash
end)

type ienv = {
  sym_env : Interval.t Map.M(Indexing.Symbol).t;
  memo : (Ops.prec * interval_result) list Phys_memo.t;
  node_bounds : bool;
      (** Whether a tensor read's interval may use the node's bounds candidate. Off only where a
          stored template's unselected operands are elided ({!elide_unevaluated_operands},
          gh-ocannl-625): a decision resting on a candidate settles it, and a template is stored
          long before -- and possibly without -- any read that would consume it. *)
}

let interval_of_symbol ienv s =
  match Map.find ienv.sym_env s with Some iv -> iv | None -> Interval.top

(* [from_ > to_] (a dead loop) yields an empty range; give the singleton [from_] -- the loop body
   never executes, so any interval is sound for its occurrences. *)
let interval_of_loop_range ~from_ ~to_ =
  if from_ <= to_ then Interval.of_int_range from_ to_ else Interval.of_int from_

(* gh-ocannl-1480: set while a transform must be a function of its input code alone. A tensor node's
   bounds candidate is process state that grows as routines link (a [Host_inits] upload proposes its
   scanned range), so a fold that reads it makes the same transform of the same code come out
   differently before and after an unrelated link -- which a replay digest-checked against the code
   its schedule was saved for reads as "no longer applies". *)
let suppress_node_bounds = Stdlib.Domain.DLS.new_key (fun () -> false)

let without_node_bounds f =
  let prior = Stdlib.Domain.DLS.get suppress_node_bounds in
  Stdlib.Domain.DLS.set suppress_node_bounds true;
  Exn.protect ~f ~finally:(fun () -> Stdlib.Domain.DLS.set suppress_node_bounds prior)

let ienv_of_static_indices ?node_bounds (static_indices : Indexing.static_symbol list) =
  let node_bounds =
    match node_bounds with Some b -> b | None -> not (Stdlib.Domain.DLS.get suppress_node_bounds)
  in
  { sym_env = static_intervals static_indices; memo = Phys_memo.create 64; node_bounds }

let ienv_extend ienv sym ~from_ ~to_ =
  {
    ienv with
    sym_env = Map.set ienv.sym_env ~key:sym ~data:(interval_of_loop_range ~from_ ~to_);
    memo = Phys_memo.create 16;
  }

(** {3 Narrowing the environment from a statement guard (gh-ocannl-566)}

    An [If] condition holds on every execution that reaches its body, so it is a fact about the
    body's symbols just as a loop range is. Without it the environment only knows loop extents, and
    a guard the enclosing condition proves survives as a per-element ternary -- the pipelined
    prefetch's zero-fringe edge guard (gh-ocannl-487 phase 1), whose [k := k+1] substitution widens
    the index interval past the extent that the enclosing [If (k < to_)] excludes.

    Recognized conditions are conjunctions of integer-affine index comparisons -- the same shapes
    {!Schedule.partition_breakpoints} reads. Everything else contributes nothing. Only loop-range /
    static-index facts are consulted, never tensor-node bounds candidates, so a narrowing never
    creates a source needing settlement (binding constraint 2). A comparison contributes only when
    its machine evaluation is faithful to the mathematical integers over the incoming bounds
    (binding constraint 5): each side must survive [Interval.at_prec] unchanged at both the index
    precision and the condition's evaluation precision.

    The result is guard-relative: a statement simplified under a condition is valid only where that
    condition holds, exactly as a statement simplified under a loop range is valid only within it.
    Nothing in [optimize_proc] moves statements across an [If] afterwards
    ([hoist_cross_statement_cse] descends only into [Seq]/[For_loop]/[Scan_loop] and never lifts a
    guarded body), and a schedule transform that relocates code owes the same re-derivation it
    already owes for loop extents (docs/design/schedule-ir-optops.md §2). *)

(* Integer-affine view of a scalar as [(coefficient, symbol) terms, constant offset]; [None] for
   anything that is not an integer index expression. *)
let affine_terms_of_scalar (sc : scalar_t) : ((int * Indexing.symbol) list * int) option =
  match sc with
  | Constant c when Float.is_integer c && Float.(abs c < Interval.exact_int_cutoff) ->
      Some ([], Float.to_int c)
  | Embed_index (Indexing.Fixed_idx i) -> Some ([], i)
  | Embed_index Indexing.Sub_axis -> Some ([], 0)
  | Embed_index (Indexing.Iterator s) -> Some ([ (1, s) ], 0)
  | Embed_index (Indexing.Affine { symbols; offset }) ->
      Some (Indexing.coalesce_affine_terms symbols, offset)
  | _ -> None

(* Floor resp. ceiling division, for a nonzero divisor of either sign ([/] truncates towards zero
   and [rem] takes the dividend's sign). *)
let fdiv_int a b =
  let q = a / b and r = Int.rem a b in
  if r <> 0 && Bool.( <> ) (r > 0) (b > 0) then q - 1 else q

let cdiv_int a b =
  let q = a / b and r = Int.rem a b in
  if r <> 0 && Bool.equal (r > 0) (b > 0) then q + 1 else q

(* Narrows [sym_env] by the integer constraint [Σ terms + offset <= 0] (with [terms] coalesced, so
   each symbol occurs once): rewriting it as [k*s <= -rest] for one term at a time, the minimum of
   the remaining terms bounds [s] from above (positive [k]) or below (negative [k]). Every symbol is
   narrowed against the {e incoming} bounds, so the result is a conjunction of independently sound
   facts. Requires every symbol of the constraint to be bounded -- an unbounded one leaves the
   remainder unbounded too, and the constraint yields nothing. *)
let narrow_sym_env_le sym_env ~terms ~offset =
  match
    List.map terms ~f:(fun (c, s) -> Option.map (sym_int_bounds sym_env s) ~f:(fun b -> (c, s, b)))
    |> Option.all
  with
  | None -> sym_env
  | Some bounded ->
      List.fold bounded ~init:sym_env ~f:(fun env (k, s, (lo, hi)) ->
          (* [rest]'s minimum is the lower end of its range; a range or bound the integer cannot
             hold narrows nothing. *)
          let rest = List.filter bounded ~f:(fun (_, s', _) -> not (Indexing.equal_symbol s s')) in
          match
            Indexing.affine_range
              ~range:(fun b -> Some b)
              (List.map rest ~f:(fun (c, _, b) -> (c, b)), offset)
          with
          | Unbounded | Overflow -> env
          | Bounded (rest_lo, _) -> (
              match Indexing.Checked.Int.neg rest_lo with
              | None -> env
              | Some bound ->
                  let lo, hi =
                    if k > 0 then (lo, min hi (fdiv_int bound k))
                    else (max lo (cdiv_int bound k), hi)
                  in
                  (* An empty range means the guard is unsatisfiable and the body dead; any
                     environment is sound there, so keep the incoming one rather than fabricating an
                     empty interval. *)
                  if lo > hi then env else Map.set env ~key:s ~data:(Interval.of_int_range lo hi)))

(* The inliner's eager range conjunction is a product of two pure index comparisons, each 0/1 at
   signed integer precision. Do not interpret arbitrary numeric multiplication as logical
   conjunction (e.g. float 0 * infinity is NaN). *)
let is_pure_index_conjunction (sc : scalar_t) =
  let signed = function Ops.Int32_prec _ | Ops.Int64_prec _ -> true | _ -> false in
  let index_value = function
    | Embed_index _ -> true
    (* [simplify_llc] turns fixed embedded indices into constants before narrowing. *)
    | Constant c -> Float.is_finite c && Float.is_integer c
    | _ -> false
  in
  let comparison = function
    | Constant c when Float.(c = 0. || c = 1.) -> true
    | Binop ((Ops.Cmplt | Ops.Cmple | Ops.Cmpeq | Ops.Cmpne), (a, pa), (b, pb)) ->
        signed pa && signed pb && index_value a && index_value b
    | _ -> false
  in
  match sc with
  | Binop ((Ops.Mul | Ops.And), (a, pa), (b, pb)) ->
      signed pa && signed pb && comparison a && comparison b
  | _ -> false

let ienv_narrow_from_cond ienv ~(cprec : Ops.prec) (cond : scalar_t) : ienv =
  (* The machine evaluates each comparison side at the index precision (the [Embed_index] boundary,
     cf. [interval_of]) and converts it to [cprec], the condition's evaluation precision. The
     comparison outcome is the mathematical-integer fact read off below only when both steps are
     faithful over the side's whole range under the incoming bounds -- e.g. a single-precision guard
     [k <= 2^24] is also true at [k = 2^24 + 1], which rounds down. Integer wrap is modular, so an
     in-range final value suffices; float rounding is not, so [Interval.at_prec] widening to top
     declines the narrowing. (Both checks are conservative for a pure-constant side, which skips the
     index-precision step; declining is always sound.) *)
  let side_faithful sym_env (terms, offset) =
    match Indexing.affine_range ~range:(sym_int_bounds sym_env) (terms, offset) with
    | Unbounded | Overflow -> false
    | Bounded (lo, hi) ->
        let iv = Interval.of_int_range lo hi in
        let faithful prec = Interval.equal (Interval.at_prec prec iv) iv in
        faithful (Ops.index_prec ()) && faithful cprec
  in
  let le sym_env a b ~shift =
    (* On integers [a < b] is [a - b + 1 <= 0] and [a <= b] is [a - b <= 0]. *)
    match Option.both (affine_terms_of_scalar a) (affine_terms_of_scalar b) with
    | Some ((ta, oa), (tb, ob)) when side_faithful sym_env (ta, oa) && side_faithful sym_env (tb, ob)
      -> (
        let (* The difference's coefficients and offset, checked: a wrapped one narrows by a
               constraint the guard does not state. *)
          module
          C =
          Indexing.Checked.Int
        in
        let negated =
          Option.all (List.map tb ~f:(fun (c, s) -> Option.map (C.neg c) ~f:(fun c -> (c, s))))
        in
        let offset = Option.bind (C.sub oa ob) ~f:(C.add shift) in
        let terms =
          Option.bind negated ~f:(fun negated -> Indexing.coalesce_affine_terms_opt (ta @ negated))
        in
        match (terms, offset) with
        | Some terms, Some offset -> narrow_sym_env_le sym_env ~terms ~offset
        | _ -> sym_env)
    | _ -> sym_env
  in
  let rec narrow sym_env (sc : scalar_t) =
    match sc with
    (* Both conjuncts hold in the body; a disjunction implies neither. *)
    | Binop (Ops.And, (a, _), (b, _)) -> narrow (narrow sym_env a) b
    | Binop (Ops.Mul, (a, _), (b, _)) as sc when is_pure_index_conjunction sc ->
        narrow (narrow sym_env a) b
    | Binop (Ops.Cmplt, (a, _), (b, _)) -> le sym_env a b ~shift:1
    | Binop (Ops.Cmple, (a, _), (b, _)) -> le sym_env a b ~shift:0
    | Binop (Ops.Cmpeq, (a, _), (b, _)) -> le (le sym_env a b ~shift:0) b a ~shift:0
    | _ -> sym_env
  in
  let sym_env = narrow ienv.sym_env cond in
  (* The memo is scoped to a symbol environment (binding constraint 8): keep it only when nothing
     narrowed. *)
  if Map.equal Interval.equal sym_env ienv.sym_env then ienv
  else { ienv with sym_env; memo = Phys_memo.create 16 }

(* Exact integral intervals of index expressions; machine validity (the unsigned index precision,
   binding constraint 7's crosses-zero widening) is applied by [interval_of] via [Interval.at_prec
   (Ops.index_prec ())] at the [Embed_index] boundary. *)
let interval_of_index ienv (idx : Indexing.axis_index) : Interval.t =
  match idx with
  | Indexing.Fixed_idx i -> Interval.of_int i
  | Iterator s -> interval_of_symbol ienv s
  | Sub_axis -> Interval.of_int 0
  | Affine { symbols; offset } ->
      List.fold symbols ~init:(Interval.of_int offset) ~f:(fun acc (coeff, s) ->
          Interval.add acc (Interval.mul (Interval.of_int coeff) (interval_of_symbol ienv s)))
  | Concat _ -> Interval.top (* Eliminated during lowering; conservative if ever reached. *)

let interval_safe_at prec iv =
  let dtype = Interval.dtype_range prec in
  iv.Interval.exact
  && Interval.equal (Interval.at_prec prec iv) iv
  (* The non-exact int64/uint64 upper dtype endpoint is rounded OUT of the type's range. A numeric
     constant can be an exact float at that endpoint without being a valid integer. *)
  && (dtype.exact || Float.(iv.hi < dtype.hi))

(* gh-ocannl-2573: totality of an axis index expression at [prec]. Checks every symbol range,
   multiplication, left-associated partial sum and offset in the order
   [Indexing.Doc_helpers.pp_axis_index] emits: a final in-range sum can hide an overflowing partial
   sum, and a negative offset is rendered as unary [-] applied to [-offset] so [-offset] must also
   fit at [prec] (declining [Int32.min_value] at [int32]). Use only exact intervals; unknown or
   rounded bounds decline, including large int64 domains rather than treating their rounded dtype
   endpoint as representable. [Sub_axis] and [Concat] decline (callers handling flattened
   coordinates skip [Sub_axis] themselves). *)
let axis_index_total ~prec ~sym_interval = function
  | Indexing.Fixed_idx i -> interval_safe_at prec (Interval.of_int i)
  | Iterator s -> interval_safe_at prec (sym_interval s)
  | Affine { symbols; offset } ->
      let term (coeff, s) =
        let c = Interval.of_int coeff and v = sym_interval s in
        if coeff = 1 then Option.some_if (interval_safe_at prec v) v
        else
          let product = Interval.mul c v in
          if interval_safe_at prec c && interval_safe_at prec v && interval_safe_at prec product
          then Some product
          else None
      in
      let sum =
        match symbols with
        | [] -> Some (Interval.of_int 0)
        | first :: rest ->
            List.fold rest ~init:(term first) ~f:(fun acc item ->
                match Option.both acc (term item) with
                | None -> None
                | Some (a, b) ->
                    let sum = Interval.add a b in
                    Option.some_if (interval_safe_at prec sum) sum)
      in
      let off = Interval.of_int offset in
      let off_ok =
        interval_safe_at prec off && (offset >= 0 || interval_safe_at prec (Interval.neg off))
      in
      off_ok
      && Option.value_map sum ~default:false ~f:(fun sum ->
          match symbols with
          | [] -> true
          | _ -> offset = 0 || interval_safe_at prec (Interval.add sum off))
  | Sub_axis | Concat _ -> false

(* The concrete-value twin of {!axis_index_total}: the checked signed 64-bit arithmetic below
   ({!Indexing.Checked.Int64}) evaluates in the same order, with the parity [eval_axis_index]'s
   interface states, so a transform proving a guard true on one iteration ([Schedule.Privatize]'s
   touched-flag elision) and the totality check that lets it hoist a bounds test outside that guard
   cannot drift apart. *)
let signed_index_bounds = function
  | Ops.Int32_prec _ -> Some (Int64.of_int32 Int32.min_value, Int64.of_int32 Int32.max_value)
  | Ops.Int64_prec _ -> Some (Int64.min_value, Int64.max_value)
  | _ -> None

module C64 = Indexing.Checked.Int64

let int64_of_float ~lo ~hi x =
  if
    Float.is_finite x
    && Float.equal x (Float.round_towards_zero x)
    && Float.(x >= -0x1p53 && x <= 0x1p53)
  then C64.in_range ~lo ~hi (Int64.of_float x)
  else None

let eval_axis_index ~prec ~env idx =
  Option.bind (signed_index_bounds prec) ~f:(fun (lo, hi) ->
      let value s = List.Assoc.find env ~equal:Indexing.equal_symbol s in
      match idx with
      | Indexing.Fixed_idx n -> C64.in_range ~lo ~hi (Int64.of_int n)
      | Indexing.Iterator s -> Option.bind (value s) ~f:(C64.in_range ~lo ~hi)
      | Indexing.Affine { symbols; offset } ->
          let term (c, s) =
            Option.bind (value s) ~f:(fun v ->
                Option.bind (C64.in_range ~lo ~hi v) ~f:(fun v ->
                    if c = 1 then Some v
                    else
                      Option.bind
                        (C64.in_range ~lo ~hi (Int64.of_int c))
                        ~f:(fun c -> C64.mul ~lo ~hi c v)))
          in
          let sum =
            match symbols with
            | [] -> Some 0L
            | first :: rest ->
                List.fold_until rest ~init:(term first)
                  ~f:(fun acc item ->
                    match Option.both acc (term item) with
                    | None -> Stop None
                    | Some (a, b) -> (
                        match C64.add ~lo ~hi a b with
                        | Some s -> Continue (Some s)
                        | None -> Stop None))
                  ~finish:Fn.id
          in
          Option.bind sum ~f:(fun sum ->
              if offset = 0 then Some sum
              else
                let off64 = Int64.of_int offset in
                let off_ok =
                  if offset > 0 then C64.in_range ~lo ~hi off64
                  else Option.map (C64.neg ~lo ~hi off64) ~f:(fun _ -> off64)
                in
                Option.bind off_ok ~f:(fun off ->
                    match symbols with [] -> Some off | _ -> C64.add ~lo ~hi sum off))
      | Indexing.Sub_axis | Indexing.Concat _ -> None)

let eval_index_condition ~prec ~env (cond : scalar_t) =
  let ip = Ops.index_prec () in
  Option.bind (signed_index_bounds prec) ~f:(fun (lo, hi) ->
      let rec int_value (llsc : scalar_t) =
        match llsc with
        | Constant x -> int64_of_float ~lo ~hi x
        | Embed_index idx ->
            Option.bind (eval_axis_index ~prec:ip ~env idx) ~f:(C64.in_range ~lo ~hi)
        | Unop (Ops.Identity, (a, _)) -> int_value a
        | Unop (Ops.Neg, (a, _)) -> Option.bind (int_value a) ~f:(C64.neg ~lo ~hi)
        | Binop (Ops.Add, (a, _), (b, _)) -> binop (C64.add ~lo ~hi) a b
        | Binop (Ops.Sub, (a, _), (b, _)) -> binop (C64.sub ~lo ~hi) a b
        | Binop (Ops.Mul, (a, _), (b, _)) -> binop (C64.mul ~lo ~hi) a b
        | _ -> None
      and binop op a b =
        Option.bind (Option.both (int_value a) (int_value b)) ~f:(fun (x, y) -> op x y)
      in
      let compare cmp a b =
        Option.map (Option.both (int_value a) (int_value b)) ~f:(fun (x, y) -> cmp x y)
      in
      let rec bool_value (llsc : scalar_t) =
        match llsc with
        | Binop (Ops.Cmplt, (a, _), (b, _)) -> compare Int64.( < ) a b
        | Binop (Ops.Cmple, (a, _), (b, _)) -> compare Int64.( <= ) a b
        | Binop (Ops.Cmpeq, (a, _), (b, _)) -> compare Int64.( = ) a b
        | Binop (Ops.Cmpne, (a, _), (b, _)) -> compare Int64.( <> ) a b
        | Binop (Ops.And, (a, _), (b, _)) -> (
            match (bool_value a, bool_value b) with
            | Some true, Some true -> Some true
            | Some false, _ | _, Some false -> Some false
            | _ -> None)
        | Binop (Ops.Or, (a, _), (b, _)) -> (
            match (bool_value a, bool_value b) with
            | Some true, _ | _, Some true -> Some true
            | Some false, Some false -> Some false
            | _ -> None)
        | Constant x -> Option.map (int64_of_float ~lo ~hi x) ~f:(fun n -> Int64.(n <> 0L))
        | _ -> None
      in
      bool_value cond)

(* Eager comparison evaluation must be total, not merely free of reads/effects. Delegates each
   embedded index's arithmetic to {!axis_index_total} at [Ops.index_prec ()] and additionally checks
   that the resulting value survives conversion to [prec]. No non-negativity assumption is needed,
   including for negative solved indices. *)
let index_comparisons_total ~ienv ~prec (sc : scalar_t) =
  let ip = Ops.index_prec () in
  let sym_interval = interval_of_symbol ienv in
  let value_total = function
    | Embed_index idx ->
        axis_index_total ~prec:ip ~sym_interval idx
        && interval_safe_at prec (interval_of_index ienv idx)
    | Constant c -> interval_safe_at prec (Interval.point c)
    | _ -> false
  in
  let comparison_total = function
    | Constant c when Float.(c = 0. || c = 1.) -> true
    | Binop ((Ops.Cmplt | Ops.Cmple | Ops.Cmpeq | Ops.Cmpne), (a, _), (b, _)) ->
        value_total a && value_total b
    | _ -> false
  in
  match sc with
  | Binop (Ops.And, (a, _), (b, _)) -> comparison_total a && comparison_total b
  | sc -> comparison_total sc

(* Bounds of a tensor-node read: the machine range of the stored precision, narrowed by the node's
   bounds candidate when one exists. The node becomes a source only when the candidate actually
   narrows -- folds justified by the dtype range alone are static facts requiring no settlement. *)
let interval_of_node ~node_bounds ~prec (tn : Tn.t) : interval_result =
  let stored_prec = Lazy.force tn.Tn.storage_prec in
  let dtype = Interval.dtype_range stored_prec in
  let ival, srcs =
    match Tn.bounds_candidate tn with
    | Some c when node_bounds && not (Interval.is_top c) ->
        let narrowed = Interval.inter c dtype in
        if Interval.equal narrowed dtype then (dtype, no_srcs)
        else (narrowed, Set.singleton (module Tn) tn)
    | _ -> (dtype, no_srcs)
  in
  { ival = Interval.at_prec prec ival; srcs }

(* Backend-reachable evaluation precisions for a slot of precision [prec]: backends widen narrow
   floats ([half], [bfloat16], [fp8]) to [Ops.single] through [compute_prec] / [accum_prec] and
   never narrow [single] (matching [const_in_open_unit], gh-ocannl-2958); [Metal_backend] also
   renders [double]-annotated scalar [Where] conditions as [float] ([metal_backend.ml]), so [double]
   asks [[ prec; Ops.single ]] as well (unlike [const_in_open_unit], which serves only
   [Satur01_gate], refused at [double] on Metal). *)
let eval_prec_candidates (prec : Ops.prec) : Ops.prec list =
  match prec with
  | Ops.Half_prec _ | Ops.Bfloat16_prec _ | Ops.Fp8_prec _ | Ops.Double_prec _ ->
      [ prec; Ops.single ]
  | Ops.Single_prec _ | Ops.Void_prec | Ops.Byte_prec _ | Ops.Uint16_prec _ | Ops.Int32_prec _
  | Ops.Uint32_prec _ | Ops.Int64_prec _ | Ops.Uint64_prec _ | Ops.Uint4x32_prec _ ->
      [ prec ]

(** [interval_of ~ienv ~prec llsc] bounds the value [llsc] has where it is rendered at precision
    [prec] -- matching [C_syntax.pp_scalar]'s convention that homogeneous operations evaluate their
    arguments at the consumer's precision, while [Where] conditions keep their annotation precision.
    It is the value the expression has there, not the one a store would keep. A leaf converts to
    [prec], so its interval goes through [Interval.at_prec prec]. An operator's result does not (the
    renderer has no conversion there): it goes through [Interval.at_prec] at what the operator
    computes in, [int] at byte and uint16 ({!Ops.operator_prec}, gh-ocannl-1957), accounting for
    wrapping/rounding there (binding constraint 5), and at any integer precision a float-valued
    operator ({!float_valued}) computes in float, so it is [top]. A byte [a + b] is 300 to whatever
    compares it, as is C, and only a store or a scope makes it 44: the store's conversion is no
    consumer of this function, and a kept scope is a leaf. Currently-unhandled operations return top
    explicitly (exhaustive match: adding an op to [Ops] forces a conscious interval-rule decision).
*)
let rec interval_of ~ienv ~(prec : Ops.prec) (llsc : scalar_t) : interval_result =
  let cached =
    match Phys_memo.find_opt ienv.memo llsc with
    | Some entries -> List.Assoc.find entries ~equal:Ops.equal_prec prec
    | None -> None
  in
  match cached with
  | Some r -> r
  | None ->
      let r = interval_of_uncached ~ienv ~prec llsc in
      let entries = Option.value (Phys_memo.find_opt ienv.memo llsc) ~default:[] in
      Phys_memo.replace ienv.memo llsc ((prec, r) :: entries);
      r

and interval_of_uncached ~ienv ~(prec : Ops.prec) (llsc : scalar_t) : interval_result =
  let pure iv = { ival = Interval.at_prec prec iv; srcs = no_srcs } in
  (* An operator's real-arithmetic result, where the renderer leaves it. *)
  let at iv =
    if Ops.is_integer prec && float_valued llsc then Interval.top
    else Interval.at_prec (Ops.operator_prec prec) iv
  in
  let bool_undecided = { ival = Interval.bool_range; srcs = no_srcs } in
  let decided ~srcs b = { ival = (if b then Interval.true_ else Interval.false_); srcs } in
  match llsc with
  | Constant c -> pure (Interval.point c)
  | Constant_bits _ -> pure Interval.top
  | Embed_index idx ->
      (* The symbol crosses from the index world into the value world: computed at the index
         precision, then converted to the consumer's precision. *)
      pure (Interval.at_prec (Ops.index_prec ()) (interval_of_index ienv idx))
  | Get (tn, _) | Get_merge_buffer (tn, _) | Get_dynamic { tn; _ } ->
      interval_of_node ~node_bounds:ienv.node_bounds ~prec tn
  | Get_local _ | Local_scope _ -> pure Interval.top (* Phase A: locals are unanalyzed. *)
  | Binop (Arg1, (v1, _), _) -> interval_of ~ienv ~prec v1
  | Binop (Arg2, _, (v2, _)) -> interval_of ~ienv ~prec v2
  | Binop (op, (v1, _), (v2, _)) -> (
      let r1 () = interval_of ~ienv ~prec v1 in
      let r2 () = interval_of ~ienv ~prec v2 in
      let lift2 rule =
        let a = r1 () and b = r2 () in
        { ival = at (rule a.ival b.ival); srcs = Set.union a.srcs b.srcs }
      in
      let cmp decides =
        let a = r1 () and b = r2 () in
        match decides a.ival b.ival with
        | Some v -> decided ~srcs:(Set.union a.srcs b.srcs) v
        | None -> bool_undecided
      in
      match op with
      | Ops.Arg1 | Ops.Arg2 -> assert false
      | Ops.Add -> lift2 Interval.add
      | Ops.Sub -> lift2 Interval.sub
      | Ops.Mul -> lift2 Interval.mul
      | Ops.Div -> lift2 Interval.div
      | Ops.Mod -> lift2 Interval.mod_
      | Ops.Max -> lift2 Interval.max_
      | Ops.Min -> lift2 Interval.min_
      | Ops.Relu_gate | Ops.Satur01_gate ->
          (* Hull of [0] (gate shut, also the NaN-condition outcome) and the gated argument. *)
          let b = r2 () in
          { ival = at (Interval.join Interval.false_ b.ival); srcs = b.srcs }
      | Ops.Cmplt -> cmp Interval.cmplt_decides
      | Ops.Cmple -> cmp Interval.cmple_decides
      | Ops.Cmpeq -> cmp Interval.cmpeq_decides
      | Ops.Cmpne -> cmp (fun a b -> Option.map (Interval.cmpeq_decides a b) ~f:not)
      | Ops.And ->
          let a = r1 () and b = r2 () in
          if Interval.definitely_false a.ival then decided ~srcs:a.srcs false
          else if Interval.definitely_false b.ival then decided ~srcs:b.srcs false
          else if Interval.definitely_true a.ival && Interval.definitely_true b.ival then
            decided ~srcs:(Set.union a.srcs b.srcs) true
          else bool_undecided
      | Ops.Or ->
          let a = r1 () and b = r2 () in
          if Interval.definitely_true a.ival then decided ~srcs:a.srcs true
          else if Interval.definitely_true b.ival then decided ~srcs:b.srcs true
          else if Interval.definitely_false a.ival && Interval.definitely_false b.ival then
            decided ~srcs:(Set.union a.srcs b.srcs) false
          else bool_undecided
      | Ops.ToPowOf | Ops.Threefry4x32_crypto | Ops.Threefry4x32_light
      | Ops.Uint4x32_to_prec_uniform_lane ->
          { ival = at Interval.top; srcs = no_srcs })
  | Ternop (op, ((v1, p1) as _a1), (v2, _), (v3, _)) -> (
      match op with
      | Ops.Where ->
          (* Heterogeneous: the condition is evaluated at its annotation precision mapped through
             backend [compute_prec] / [accum_prec] (and Metal's [double]-to-[float] scalar guard
             fallback), so select a branch only when every precision in {!eval_prec_candidates} of
             [p1] decides the same way. Branch selection propagates all consulted sources (binding
             constraint 2). *)
          let cs = List.map (eval_prec_candidates p1) ~f:(fun q -> interval_of ~ienv ~prec:q v1) in
          let c_srcs = List.fold cs ~init:no_srcs ~f:(fun acc r -> Set.union acc r.srcs) in
          if List.for_all cs ~f:(fun r -> Interval.definitely_true r.ival) then
            let t = interval_of ~ienv ~prec v2 in
            { t with srcs = Set.union c_srcs t.srcs }
          else if List.for_all cs ~f:(fun r -> Interval.definitely_false r.ival) then
            let e = interval_of ~ienv ~prec v3 in
            { e with srcs = Set.union c_srcs e.srcs }
          else
            let t = interval_of ~ienv ~prec v2 and e = interval_of ~ienv ~prec v3 in
            { ival = at (Interval.join t.ival e.ival); srcs = Set.union t.srcs e.srcs }
      | Ops.FMA ->
          let a = interval_of ~ienv ~prec v1
          and b = interval_of ~ienv ~prec v2
          and c = interval_of ~ienv ~prec v3 in
          {
            ival = at (Interval.add (Interval.mul a.ival b.ival) c.ival);
            srcs = Set.union a.srcs (Set.union b.srcs c.srcs);
          }
      | Ops.Mul3 ->
          let a = interval_of ~ienv ~prec v1
          and b = interval_of ~ienv ~prec v2
          and c = interval_of ~ienv ~prec v3 in
          (* [Mul3] renders left-associated ([v1 * v2 * v3]) on every backend: pass the intermediate
             product through [at] so an overflowing/wrapping intermediate (e.g. [Mul3(500., 500.,
             0.)] in native half, where [500h * 500h = +inf] and [+inf * 0 = NaN]) widens before
             multiplying by [c]. *)
          let ab = at (Interval.mul a.ival b.ival) in
          { ival = at (Interval.mul ab c.ival); srcs = Set.union a.srcs (Set.union b.srcs c.srcs) })
  | Unop (op, (v, _)) -> (
      let r () = interval_of ~ienv ~prec v in
      let lift1 rule =
        let a = r () in
        { ival = at (rule a.ival); srcs = a.srcs }
      in
      match op with
      | Ops.Identity -> interval_of ~ienv ~prec v
      | Ops.Relu -> lift1 Interval.relu
      | Ops.Satur01 -> lift1 Interval.satur01
      | Ops.Neg -> lift1 Interval.neg
      | Ops.Trunc -> lift1 Interval.trunc
      | Ops.Exp | Ops.Exp2 -> lift1 Interval.exp_like
      | Ops.Sin | Ops.Cos | Ops.Tanh_approx -> lift1 Interval.abs_le_1
      | Ops.Sqrt -> lift1 Interval.sqrt_
      | Ops.Not ->
          let a = r () in
          if Interval.definitely_false a.ival then decided ~srcs:a.srcs true
          else if Interval.definitely_true a.ival then decided ~srcs:a.srcs false
          else bool_undecided
      (* A local's value, the scope this rounding replaces: rounding can leave [v]'s interval. *)
      | Ops.Log | Ops.Log2 | Ops.Recip | Ops.Recip_sqrt | Ops.Uint4x32_to_prec_uniform1 ->
          { ival = at Interval.top; srcs = no_srcs })
  | Round_read _ -> { ival = at Interval.top; srcs = no_srcs }

(** Settles the bounds of every source node consumed by a fold decision (binding constraint 2:
    settlement is transitive and fires at every consumption point). *)
let settle_srcs { srcs; _ } = Set.iter srcs ~f:Tn.settle_bounds

(* Closed, read-free, index-free, constant-free RNG conversion witness kept in the discarded slot of
   an [Arg1]/[Arg2] projection when the original discarded operand carried the sole
   {!mentions_rng_conversion} pin (gh-ocannl-2946). [C_syntax] never renders a projection's
   discarded operand, while {!rendered_store_prec} checks {!mentions_rng_conversion} before peeling
   projections; normalizing to this closed witness avoids retaining dead tensor reads or invalid
   lane moduli that structural walks visit. *)
let rng_pin_witness : scalar_arg =
  (Unop (Ops.Uint4x32_to_prec_uniform1, (Constant_bits 0L, Ops.uint4x32)), Ops.uint4x32)

(* Strip an [Arg1]/[Arg2] projection after walking its selected operand, or retain the projection
   with {!rng_pin_witness} in the discarded slot when only the discarded operand carried
   {!mentions_rng_conversion} (gh-ocannl-2946). *)
let strip_or_pin_projection ~op ~kept_arg ~discarded =
  if mentions_rng_conversion discarded && not (mentions_rng_conversion (fst kept_arg)) then
    match op with
    | Ops.Arg1 -> Binop (Ops.Arg1, kept_arg, rng_pin_witness)
    | Ops.Arg2 -> Binop (Ops.Arg2, rng_pin_witness, kept_arg)
    | _ -> invalid_arg "Low_level.strip_or_pin_projection: expected Arg1 or Arg2"
  else fst kept_arg

(* Whether replacing [orig] with [replacement] at evaluation precision [eval] preserves store-width
   RNG pinning, integer-slot [float_valued] promotion, and (when [preserve_c_type] is true) C
   arithmetic promotion width ({!c_int_typed} and {!renders_no_wider_at_slot}, requiring both to
   satisfy {!renders_no_wider_at_slot} because that predicate is conservative under binary operators
   such as [Tanh_approx x * 1.0] at [double]). Shared by {!try_interval_fold}, {!fp_algebra_step},
   [fold_llc]'s constant [Binop] and [Unop] and exact-identity arms, and [preserve_where_arm]. *)
let preserves_scalar_replacement ~eval ~preserve_c_type ~orig ~replacement =
  ((not (mentions_rng_conversion orig)) || mentions_rng_conversion replacement)
  && ((not (Ops.is_integer eval)) || Bool.equal (float_valued orig) (float_valued replacement))
  && ((not preserve_c_type)
     || Bool.equal
          (c_int_typed ~strict:false ~prec:eval orig)
          (c_int_typed ~strict:false ~prec:eval replacement)
        && Bool.equal
             (c_int_typed ~strict:true ~prec:eval orig)
             (c_int_typed ~strict:true ~prec:eval replacement)
        && renders_no_wider_at_slot ~prec:eval orig
        && renders_no_wider_at_slot ~prec:eval replacement)

(* A truth can have different proofs at different precisions: [Or] can be true by its left operand
   at double but only by its right at single. A fold consumes both proofs, and only after the caller
   accepts the replacement. Capture only needs the verdict. *)
let unanimous_truth ~ienv ~prec c =
  let candidate q = interval_of ~ienv ~prec:q c in
  let results = List.map (eval_prec_candidates prec) ~f:candidate in
  let decided truth =
    let srcs = List.fold results ~init:no_srcs ~f:(fun acc r -> Set.union acc r.srcs) in
    Some { ival = (if truth then Interval.true_ else Interval.false_); srcs }
  in
  match results with
  | [] -> None
  | _ when List.for_all results ~f:(fun r -> Interval.definitely_true r.ival) -> decided true
  | _ when List.for_all results ~f:(fun r -> Interval.definitely_false r.ival) -> decided false
  | _ -> None

(* Interval-driven comparison folding for [simplify_llc]: when every evaluation precision agrees on
   a comparison or logical connective, replace it by the constant and settle the consumed bounds.
   Only these [0,1]-valued operations are folded -- their decided intervals are exact points by
   construction. [prec] is the precision the expression is evaluated at, not its annotation: at a
   homogeneous slot the operands render at the slot's precision (gh-ocannl-1957). Declines before
   [interval_of]/[settle_srcs] when folding would drop an RNG pin or an observable C-[int] truth
   type (gh-ocannl-2946). *)
let try_interval_fold ~ienv ~prec ?(preserve_c_type = false) (llsc : scalar_t) : scalar_t option =
  match llsc with
  | Binop ((Ops.Cmplt | Ops.Cmple | Ops.Cmpeq | Ops.Cmpne | Ops.And | Ops.Or), _, _)
    when (not (mentions_rng_conversion llsc))
         && not (preserve_c_type && c_int_typed ~strict:false ~prec llsc) ->
      Option.bind (unanimous_truth ~ienv ~prec llsc) ~f:(fun r ->
          let folded = Constant r.ival.Interval.lo in
          if preserves_scalar_replacement ~eval:prec ~preserve_c_type ~orig:llsc ~replacement:folded
          then (
            settle_srcs r;
            Some folded)
          else None)
  | _ -> None

(* gh-ocannl-625: a stored template with its UNEVALUATED operands elided -- the arm of a [Where]
   whose condition is decided, the second operand of an [And] / [Or] / [Relu_gate] whose first
   decides the gate shut and erasure preserves its numeric typing -- replaced by the constant [0.]. That
   is the whole rewrite: every operand that is evaluated, conditions and gates included, stays as
   captured, and an elided operand is never evaluated, so the template computes the same value in
   the same representation wherever it replays. The routine's simplify is NOT that: its interval
   decisions rest on the producer's loop extents and bounds candidates, which need not hold where
   the template replays (below); the consumer's own simplify runs at every replay site, threefry
   operands included (gh-ocannl-1498). What this buys is the readers of the computations table -- the merge-taint and spliced-read scans,
   the fan-in guard, footprint eligibility, flip pricing -- not seeing reads that never execute. Decisions are what hold wherever the template replays: the loops of the write
   index's symbols ([~opaque]) do not extend the interval environment, since the inliner substitutes
   the read site's index for them and it need not lie in the producer's extent (a kept loop keeps
   its extent, freshened); and no bounds candidate is consulted ([node_bounds = false]). *)
(* A test is decided only if it comes out the same at every precision it may be EVALUATED at. That
   is the precision of its slot as the renderer reads it -- a homogeneous operator's operands at the
   operator's result precision, a [Where] condition at its own annotation ([C_syntax.pp_scalar_op])
   -- mapped through {!eval_prec_candidates} (which models backend [compute_prec] / [accum_prec]
   widening of narrow floats and Metal's [double]-to-[float] scalar guard fallback; nested [Where]
   conditions inside [interval_of] share the same candidates). Thus narrow floats and [double] ask
   [[ prec; Ops.single ]] (a half gate of [1e-8] is shut in half where it is open in single,
   [2048 < 2049] is false in half where it is true in single, and [16777216 < 16777217] is true in
   double where Metal's float guard sees false), while [single] and integer slots ask only
   [[ prec ]]. *)
let decided_at_every_precision ~ienv ~prec (c : scalar_t) : bool option =
  Option.map (unanimous_truth ~ienv ~prec c) ~f:(fun r -> Interval.definitely_true r.ival)

(* gh-ocannl-1469: the decision [virtual_llc] uses to skip the arm of a [Where] its condition never
   selects, in the routine's own code. The environment is the static indices plus the loops
   [virtual_llc] passes -- those whose extent holds at every place the walked code runs (its
   [decision_loops]) -- and, as for a stored template, no bounds candidate is consulted: a decision
   resting on one would have to settle it, and the walk is no consumption point of the node's
   bounds. *)
let where_condition_decided static_indices ~(loops : (Indexing.symbol * (int * int)) list)
    ((cnd, cprec) : scalar_arg) : bool option =
  let ienv =
    List.fold loops ~init:(ienv_of_static_indices ~node_bounds:false static_indices)
      ~f:(fun ienv (s, (from_, to_)) -> ienv_extend ienv s ~from_ ~to_)
  in
  decided_at_every_precision ~ienv ~prec:cprec cnd

(* gh-ocannl-1620: an analysis view of the raw code its emitted walk evaluates. The static indices
   and enclosing loop extents can decide a [Where] or shut a gate. A condition reading a buffer is
   kept unknown here: the emit walk decides after inlining, and interval analysis cannot see through
   the resulting scope. Projections' discarded operands are the access folds' to skip. *)
let live_view static_indices (llc : t) : t =
  let rec reads_buffer (sc : scalar_t) =
    match sc with
    | Get _ | Get_dynamic _ | Get_merge_buffer _ | Local_scope _ -> true
    | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:reads_buffer sc
  in
  elide_operands_walk ~drop_dead_loops:true
    ~extend:(fun loops index ~from_ ~to_ -> (index, (from_, to_)) :: loops)
    ~decided:(fun loops ((value, _) as arg) ->
      if reads_buffer value then None else where_condition_decided static_indices ~loops arg)
    ~init:[] llc

let elide_unevaluated_operands static_indices ~(opaque : Indexing.symbol -> bool) (llc : t) : t =
  let extend ienv index ~from_ ~to_ =
    if opaque index then ienv else ienv_extend ienv index ~from_ ~to_
  in
  elide_operands_walk ~extend
    ~decided:(fun ienv (value, prec) -> decided_at_every_precision ~ienv ~prec value)
    ~init:(ienv_of_static_indices ~node_bounds:false static_indices)
    llc

(* Private mutable builder for {!trace_node_facts}'s single linear walk, frozen into immutable
   {!traced_array} records inside persistent {!traced_store} before returning (ahrefs/ocannl#1000
   Slice 2 / row Y5a). *)
type traced_array_mut = {
  m_tn : Tn.t;
  mutable m_has_assignment : bool;
  mutable m_zero_initialized_by_code : bool;
  mutable m_zeroed_out : bool;
  mutable m_is_scalar_constexpr : bool;
  mutable m_is_accessing : bool;
  mutable m_is_complex : bool;
  mutable m_prefers_virtual_one_hot : bool;
  mutable m_has_non_one_hot_setter : bool;
  mutable m_is_range_producer : bool;
  mutable m_inline_reduction_extent : int;
  mutable m_read_by_other : bool;
  mutable m_setter_groups : read_charge list list;
}

let get_mut_node store tn =
  Hashtbl.find_or_add store tn ~default:(fun () ->
      {
        m_tn = tn;
        m_has_assignment = false;
        m_zero_initialized_by_code = false;
        m_zeroed_out = false;
        m_is_scalar_constexpr = false;
        m_is_accessing = false;
        m_is_complex = false;
        m_prefers_virtual_one_hot = false;
        m_has_non_one_hot_setter = false;
        m_is_range_producer = false;
        m_inline_reduction_extent = 1;
        m_read_by_other = false;
        m_setter_groups = [];
      })

let freeze_traced_array
    ({
       m_tn;
       m_has_assignment;
       m_zero_initialized_by_code;
       m_zeroed_out;
       m_is_scalar_constexpr;
       m_is_accessing;
       m_is_complex;
       m_prefers_virtual_one_hot;
       m_has_non_one_hot_setter;
       m_is_range_producer;
       m_inline_reduction_extent;
       m_read_by_other;
       m_setter_groups;
     } :
      traced_array_mut) : traced_array =
  {
    tn = m_tn;
    has_assignment = m_has_assignment;
    zero_initialized_by_code = m_zero_initialized_by_code;
    zeroed_out = m_zeroed_out;
    read_before_write = false;
    read_only = false;
    is_scalar_constexpr = m_is_scalar_constexpr;
    is_accessing = m_is_accessing;
    is_complex = m_is_complex;
    prefers_virtual_one_hot = m_prefers_virtual_one_hot;
    has_non_one_hot_setter = m_has_non_one_hot_setter;
    is_range_producer = m_is_range_producer;
    inline_reduction_extent = m_inline_reduction_extent;
    read_by_other = m_read_by_other;
    setter_groups = m_setter_groups;
    inline_fanin = 1;
  }

(* Read-only scalar-expression classifiers: [is_constexpr_comp] and [is_one_hot_selector_assignment]
   run only inside [trace_node_facts]'s builder walk, while [is_accessing_comp] and
   [is_complex_comp] are shared with [template_facts] over frozen [traced_store] via boolean field
   projections. Absent nodes default to [false]. *)
let is_constexpr_comp (builder : (Tn.t, traced_array_mut) Hashtbl.t) llsc =
  let rec loop llsc =
    match llsc with
    | Get_local { tn; _ }
    | Local_scope { id = { tn; _ }; _ }
    | Get (tn, _)
    | Get_merge_buffer (tn, _) ->
        Option.exists (Hashtbl.find builder tn) ~f:(fun t -> t.m_is_scalar_constexpr)
    | Get_dynamic _ | Embed_index _ -> false (* a runtime gather or index is never a constexpr *)
    | _ -> not (exists_scalar_children ~stmt:(Fn.const false) ~scalar:(Fn.non loop) llsc)
  in
  loop llsc

let is_accessing_comp ~is_scalar_constexpr ~is_accessing llsc =
  let rec loop llsc =
    match llsc with
    | Get_local { tn; _ } | Local_scope { id = { tn; _ }; _ } -> is_accessing tn
    | Get (tn, _) -> not (is_scalar_constexpr tn)
    | Get_dynamic _ | Get_merge_buffer _ ->
        true (* accesses a table at a runtime index or reads the merge buffer *)
    | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:loop llsc
  in
  loop llsc

let is_complex_comp ~is_scalar_constexpr ~is_accessing ~is_complex llsc =
  match llsc with
  | Get_local { tn; _ } | Local_scope { id = { tn; _ }; _ } -> is_complex tn
  | _ ->
      exists_scalar_children ~stmt:(Fn.const false)
        ~scalar:(is_accessing_comp ~is_scalar_constexpr ~is_accessing)
        llsc

let is_scalar_dims tn = Array.for_all ~f:(( = ) 1) @@ Lazy.force tn.Tn.dims

type capture_candidate = { candidate_tn : Tn.t; fixed_index_capture : bool }

(* Records [tn] as a candidate owner of each loop symbol appearing in its assignment indices.
   Multiple tensors may share a symbol (e.g. Block/concat lowering): all are recorded, in first-seen
   (trace) order and deduplicated, so that [virtual_llc] can store one computation per candidate.
   See #134. *)
let track_symbol reverse_node_map tn idcs ~(enclosing : Access_fold.binder list) =
  let add_registration s fixed_index_capture =
    let existing = Hashtbl.find reverse_node_map s |> Option.value ~default:[] in
    match List.find existing ~f:(fun c -> Tn.equal c.candidate_tn tn) with
    | None ->
        Hashtbl.set reverse_node_map ~key:s
          ~data:(existing @ [ { candidate_tn = tn; fixed_index_capture } ])
    | Some c when c.fixed_index_capture && not fixed_index_capture ->
        (* An indexed registration retains the existing capture rule if both kinds meet here. *)
        Hashtbl.set reverse_node_map ~key:s
          ~data:
            (List.map existing ~f:(fun c ->
                 if Tn.equal c.candidate_tn tn then { c with fixed_index_capture = false } else c))
    | Some _ -> ()
  in
  let add s = add_registration s false in
  Indexing.Index_vec.iter idcs ~f:(fun idx -> List.iter (Indexing.symbols_of_index idx) ~f:add);
  (* A symbol-free output has no indexing loop to own its capture. Capture at the outermost
     enclosing loop instead, keeping the whole reduction/repetition in the replay (gh-ocannl-2149).
     Without this, per-statement storage loses its binders and refuses valid extent-1 reductions. *)
  if
    Indexing.Index_vec.for_all idcs ~f:(function
      | Indexing.Fixed_idx _ | Indexing.Sub_axis -> true
      | _ -> false)
  then Option.iter (List.last enclosing) ~f:(fun b -> add_registration b.index true)

(* gh-343 / task-73617488: helpers for the one-hot reduction rewrite and the virtualizer exemption.
   Placed before [trace_node_facts] so [is_one_hot_selector_assignment] is available during
   tracing. *)

let axis_index_mentions_symbol = Indexing.axis_index_mentions_symbol

let rec scalar_mentions_symbol (s : Indexing.symbol) (llsc : scalar_t) : bool =
  exists_scalar_children ~stmt:(proc_mentions_symbol s) ~scalar:(scalar_mentions_symbol s)
    ~idx:(axis_index_mentions_symbol s) llsc

and proc_mentions_symbol (s : Indexing.symbol) (llc : t) : bool =
  match llc with
  | Tile_mma { lane; _ } when Indexing.equal_symbol s lane -> true
  | _ ->
      exists_stmt_children ~stmt:(proc_mentions_symbol s) ~scalar:(scalar_mentions_symbol s)
        ~idx:(axis_index_mentions_symbol s) llc

(* Count occurrences of [Iterator s] in [idcs], and report whether every occurrence is a plain
   [Iterator s] (no [Affine]/[Concat] use). Returns [(count, axis_of_last_plain_occurrence)]. *)
let count_plain_iterator (s : Indexing.symbol) (idcs : Indexing.Index_vec.t) :
    int * int option * bool =
  let count = ref 0 and axis = ref None and only_plain = ref true in
  Indexing.Index_vec.iteri idcs ~f:(fun i idx ->
      if axis_index_mentions_symbol s idx then (
        Int.incr count;
        match idx with Indexing.Iterator _ -> axis := Some i | _ -> only_plain := false));
  (!count, !axis, !only_plain)

(* task-73617488: true when [expr] is an embedded loop iterator [k] in either plain or unit-affine
   form. Shared by [match_one_hot_contribution] and [is_one_hot_selector_assignment]. *)
let is_embedded_range_iterator (k : Indexing.symbol) (expr : scalar_t) : bool =
  match expr with
  | Embed_index (Indexing.Iterator k') -> Indexing.equal_symbol k k'
  | Embed_index (Indexing.Affine { symbols = [ (1, k') ]; offset = 0 }) ->
      Indexing.equal_symbol k k'
  | _ -> false

(* task-73617488: true when a [Set] assignment is a one-hot selector producer. Recognises two forms:
   - Direct: the [llsc] is [Cmpeq(Embed_index (Iterator k), expr_free_of_k)] (or unit-affine). -
   Indirect: one side is [Get(range_tn, [|Iterator k|])] where [range_tn.is_range_producer] is true,
   meaning it was set from a bare [Embed_index] (the [Range_over_offsets] lowering). [virtual_llc]
   will inline such a tensor to [Embed_index k] so the gather rewrite fires. [traced_store] is
   consulted to classify the indirect case. [Set_from_vec] is never a one-hot selector (the caller
   sets [has_non_one_hot_setter] instead). *)
let is_one_hot_selector_assignment (builder : (Tn.t, traced_array_mut) Hashtbl.t)
    ~(idcs : Indexing.Index_vec.t) (llsc : scalar_t) : bool =
  let is_range_side k expr =
    is_embedded_range_iterator k expr
    ||
    match expr with
    | Get (rtn, inner_idcs) when Indexing.Index_vec.length inner_idcs = 1 -> (
        match Indexing.Index_vec.get inner_idcs 0 with
        | Indexing.Iterator k' when Indexing.equal_symbol k k' ->
            (* Only accept a tensor that was itself assigned from Embed_index (a real range
               producer). Read-only inputs and arbitrary computed tensors are NOT range producers
               even if they happen to be non-complex and non-accessing. *)
            Option.exists (Hashtbl.find builder rtn) ~f:(fun rt -> rt.m_is_range_producer)
        | _ -> false)
    | _ -> false
  in
  Indexing.Index_vec.exists idcs ~f:(function
    | Indexing.Iterator k -> (
        match llsc with
        | Binop (Ops.Cmpeq, (a, _), (b, _)) ->
            (is_range_side k a && not (scalar_mentions_symbol k b))
            || (is_range_side k b && not (scalar_mentions_symbol k a))
        | _ -> false)
    | _ -> false)

(* The affine form of an access position component as the retired concrete tracer evaluated it:
   statics contribute 0 (they are fixed per routine invocation, so equal statics cancel and distinct
   statics are conflated — mirroring the tracer's statics-pinned-to-0 environment). [None] =
   uninterpretable component. Shared by the read-modify-write exemption of [trace_node_facts],
   [read_multiplicity_query] and [reads_covered_query]. *)
let norm_position_comp ~statics_set (idx : Indexing.axis_index) =
  let drop_statics symbols =
    List.filter (Indexing.coalesce_affine_terms symbols) ~f:(fun (_, s) ->
        not (Set.mem statics_set s))
    |> List.sort ~compare:[%compare: int * Indexing.symbol]
  in
  Option.map (Indexing.affine_terms idx) ~f:(fun (terms, offset) -> (drop_statics terms, offset))

(* Whether two access positions denote the same cell at every iteration: per-axis affine-form
   equality with statics zeroed. The [inline_complex_computations] exemption ("a read at the
   enclosing statement's write position is a read-modify-write self-read, not a visit") compares
   positions with this — whichever nodes the two accesses touch, exactly as the retired tracer
   compared concrete index vectors. [?dyn_axis] leaves that slot out of the comparison: a caller
   passes it only for two maps whose dynamic coordinates along it are already known to agree, where
   both slots hold the placeholder rather than a position (gh-ocannl-1244). *)
let same_position ?dyn_axis ~statics_set (m : Indexing.Index_vec.t) (m' : Indexing.Index_vec.t) =
  Indexing.Index_vec.length m = Indexing.Index_vec.length m'
  && Indexing.Index_vec.for_alli m ~f:(fun i a ->
      Option.exists dyn_axis ~f:(Int.equal i)
      ||
      match
        ( norm_position_comp ~statics_set a,
          norm_position_comp ~statics_set (Indexing.Index_vec.get m' i) )
      with
      | Some fa, Some fb -> [%equal: (int * Indexing.symbol) list * int] fa fb
      | _ -> false)

let select_arm_is_load_free scalar =
  let open Access_fold in
  let policy =
    {
      discarded_operands = Skip;
      gated_operands = Visit;
      dead_loops = Skip;
      local_scopes = Visit;
      guards = Ignore;
      scan_implicit = Visit;
    }
  in
  let hooks =
    {
      (hooks ()) with
      scalar =
        (fun _ load_free -> function
          | Get _ | Get_dynamic _ | Get_merge_buffer _ -> Prune false
          | Local_scope _ | Get_local _ | Round_read _ | Constant _ | Constant_bits _
          | Embed_index _ | Ternop _ | Binop _ | Unop _ ->
              if load_free then Continue true else Prune false);
      statement =
        (fun _ load_free stmt ->
          match classify_statement stmt with
          | Zero_write _ | Indexed_write _ | Dynamic_write _ | Cooperative_write _ | Sync_effect
          | Opaque_effect ->
              Prune false
          | Benign | Structural | Local_write | Local_decl | Guard | Scan ->
              if load_free then Continue true else Prune false);
    }
  in
  fold_scalar ~policy ~hooks ~init:true scalar

(* Whether [s] mentions an embedded index syntactically (discarded operands included, [Local_scope]
   bodies excluded — a lowering guard splices its comparison in place, never behind a scope, and the
   only pass minting [Get_local] for an expression ([hoist_cross_statement_cse]) replaces
   [Local_scope]s, never a guard). Shared by {!speculable_select} and {!unguarded_read_violation}'s
   [never_blends] check so both agree on which select/gate conditions never blend. *)
let rec cond_mentions_index (s : scalar_t) =
  match s with
  | Embed_index _ -> true
  | Local_scope _ -> false
  | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:cond_mentions_index s

(* See the interface: the select a backend may render as a branchless blend (gh-ocannl-1622). Ahead
   of the read collector, which charges such a select's arms by their union on a blending backend
   (gh-ocannl-1775). *)
let speculable_select ~(cond : scalar_t) ~(arms : scalar_arg list) =
  (* Whether evaluating [s] RENDERED AT [prec] is safe whatever the select's condition is. The
     precision is the one [C_syntax.pp_scalar_op] renders each operand at -- the operator's own for
     a homogeneous operator, the operand's for a heterogeneous one, and for a [Where] its own
     precision for the condition and the operator's for the arms -- never the operand's stored
     annotation, which a homogeneous operator overrides: an integer division the annotation calls
     f32 renders as C integer division, and traps on a zero divisor (review round 1). *)
  let rec safe prec (s : scalar_t) =
    match s with
    | Get _ | Get_local _ | Get_merge_buffer _ | Local_scope _ | Constant _ | Constant_bits _
    | Embed_index _ ->
        true
    | Get_dynamic _ -> false
    | Ternop (op, (a, pa), (b, pb), (c, pc)) -> (
        let ps = operand_eval_precisions ~eval:prec (Ops.Ternop op) [| pa; pb; pc |] in
        (* A nested select is walked whole: once the enclosing arm evaluates eagerly, its condition
           can hold where the enclosing one did not, so everything its arms evaluate is reachable
           (review round 2) -- even while it keeps short-circuiting itself. *)
        match Ops.ternop_conditionality op with
        | Ops.All_three | Ops.Cond_and_one_arm -> safe ps.(0) a && safe ps.(1) b && safe ps.(2) c)
    | Binop ((Ops.Div | Ops.Mod), _, _) when not (Ops.is_float prec) -> false
    | Binop (op, (a, pa), (b, pb)) -> (
        let ps = operand_eval_precisions ~eval:prec (Ops.Binop op) [| pa; pb |] in
        match Ops.binop_conditionality op with
        (* A gated operand is reachable, as a nested select's arms are. *)
        | Ops.Both_operands | Ops.Gated_second -> safe ps.(0) a && safe ps.(1) b
        | Ops.Only_first -> safe ps.(0) a
        | Ops.Only_second -> safe ps.(1) b)
    | Round_read (r, t) -> safe t (scalar_of_read r)
    | Unop (op, (a, pa)) ->
        let ps = operand_eval_precisions ~eval:prec (Ops.Unop op) [| pa |] in
        safe ps.(0) a
  in
  (not (cond_mentions_index cond)) && List.for_all arms ~f:(fun (s, prec) -> safe prec s)

(* gh-ocannl-1451: the one read collector -- the tensor nodes one evaluation of a setter of [self]
   loads, as the transitive inline-fanin guard (gh-573) charges them. Shared by [trace_node_facts]'
   per-setter [setter_groups] and the guard's replay of a computation an earlier routine stored, so
   the two can no longer drift. Its algebra: - a [Get] or [Get_dynamic] of a node other than [self]
   is a contributor (a gather is a read of its table, recorded after its index expression, which
   evaluates first; gh-ocannl-1327); - a projection's discarded operand is not evaluated, a gated
   binary operand is charged (its worst case evaluates both), and merge-buffer reads are not
   contributors: a merge-buffer read loads a materialized copy, never inlining the source's
   computation; - a [Cond_and_one_arm] ternary's arms are kept apart, as a {!select_charge}
   ({!resolve_charge} reads them); - [Local_scope] bodies hoist to statement level, so their reads
   join the STATEMENT sink, never an arm's: exact under a gate, whose hoisted definitions run
   unconditionally, and an upper charge under a short-circuiting [Where], whose arm definitions run
   under its condition (gh-ocannl-2145); - a dead loop's body replays zero times, and a [Tile_mma]
   (constructed after the analyses) is opaque; - each contributor's distinct sites at its level are
   kept ({!Read_site}, gh-ocannl-2196): [a[j] + a[j+dim]] evaluates two cells of [a], so two of its
   alternatives, where the same index twice is one cell. The level is the sink the read joins, so
   two arms of one select never pair, while a read beside a [Local_scope] body's does. A re-read
   across levels -- an arm re-reading a site of the statement or of an enclosing arm -- is the same
   cell, and {!resolve_alternatives} does not expand it again (gh-ocannl-2228). A site whose index
   mentions a loop the evaluation iterates is [Iterated], charged every alternative: a loop inside
   the right-hand side, or one absent from [self]'s written indices -- the caller's [~iterated] for
   a setter's enclosing reduction, a stored computation's loops outside its [self] write. *)
type eval_reads = {
  e_stmt : read_charge;
  e_cur : read_charge;
  e_saved : read_charge list;
  e_defining : Set.M(Indexing.Symbol).t;
      (** The index symbols of the innermost [self] write met: its loops pick the cell, one per
          evaluation, so they are not iterated by it. *)
}

let empty_charge = { loads = Set.empty (module Tn); sites = Map.empty (module Tn); selects = [] }

let merge_charges a b =
  {
    loads = Set.union a.loads b.loads;
    sites = Map.merge_skewed a.sites b.sites ~combine:(fun ~key:_ s1 s2 -> Set.union s1 s2);
    selects = a.selects @ b.selects;
  }

let eval_reads_traversal ~self ~iterated =
  let open Access_fold in
  let policy = live in
  (* gh-ocannl-2196: a site whose index mentions a loop the evaluation itself iterates -- one inside
     the right-hand side (a [Local_scope] body's), or an enclosing loop absent from [self]'s own
     indices (a reduction, [iterated] where the caller knows it) -- reads a cell per trip. *)
  let iterates (ctx : context) acc idcs =
    Indexing.Index_vec.exists idcs ~f:(fun idx ->
        List.exists (Indexing.symbols_of_index idx) ~f:(fun s ->
            Set.mem iterated s
            || List.exists ctx.loops ~f:(fun (b : binder) -> Indexing.equal_symbol b.index s)
               && not (Set.mem acc.e_defining s)))
  in
  let contributor ctx acc q idcs site =
    let site = if iterates ctx acc idcs then Read_site.Iterated site else Read_site.Direct site in
    if Tn.equal q self then acc
    else
      let sites =
        Map.update acc.e_cur.sites q ~f:(function
          | None -> Set.singleton (module Read_site) site
          | Some s -> Set.add s site)
      in
      { acc with e_cur = { acc.e_cur with loads = Set.add acc.e_cur.loads q; sites } }
  in
  let hooks =
    {
      (hooks ()) with
      statement =
        (fun _ acc stmt ->
          match stmt with
          | Tile_mma _ -> Prune acc
          | (Set { tn; idcs; _ } | Set_from_vec { tn; idcs; _ }) when Tn.equal tn self ->
              Continue
                {
                  acc with
                  e_defining =
                    Set.of_list
                      (module Indexing.Symbol)
                      (List.concat_map (Indexing.Index_vec.to_list idcs)
                         ~f:Indexing.symbols_of_index);
                }
          | _ -> Continue acc);
      scalar =
        (fun _ acc sc ->
          match sc with
          | Local_scope _ ->
              Continue { acc with e_cur = empty_charge; e_saved = acc.e_cur :: acc.e_saved }
          | _ -> Continue acc);
      after_scalar =
        (fun ctx acc sc ->
          match direct_read sc with
          | Some (q, idcs, site) -> contributor ctx acc q idcs site
          | None -> (
              match sc with
              | Local_scope _ -> (
                  match acc.e_saved with
                  | cur :: saved ->
                      {
                        acc with
                        e_stmt = merge_charges acc.e_stmt acc.e_cur;
                        e_cur = cur;
                        e_saved = saved;
                      }
                  | [] -> assert false)
              | _ -> acc));
      branches =
        (fun _ acc ~select arms ->
          let speculable =
            match select with
            | Ternop (_, (cond, _), b, c) -> speculable_select ~cond ~arms:[ b; c ]
            | _ -> false
          in
          let acc', arm_charges =
            List.fold arms ~init:(acc, []) ~f:(fun (acc', charges) arm ->
                let r = arm { acc' with e_cur = empty_charge } in
                ({ r with e_cur = acc.e_cur }, r.e_cur :: charges))
          in
          let select = { speculable; arms = List.rev arm_charges } in
          { acc' with e_cur = { acc.e_cur with selects = acc.e_cur.selects @ [ select ] } });
    }
  in
  ( policy,
    hooks,
    {
      e_stmt = empty_charge;
      e_cur = empty_charge;
      e_saved = [];
      e_defining = Set.empty (module Indexing.Symbol);
    } )

let eval_reads_result r = merge_charges r.e_stmt r.e_cur

(* See the comment above [eval_reads]. *)
let read_charge ?(iterated = Set.empty (module Indexing.Symbol)) ~(self : Tn.t) (llsc : scalar_t) :
    read_charge =
  let policy, hooks, init = eval_reads_traversal ~self ~iterated in
  eval_reads_result (Access_fold.fold_scalar ~policy ~hooks ~init llsc)

let read_charge_of_proc ~(self : Tn.t) (code : t) : read_charge =
  let policy, hooks, init =
    eval_reads_traversal ~self ~iterated:(Set.empty (module Indexing.Symbol))
  in
  eval_reads_result (Access_fold.fold ~policy ~hooks ~init code)

(* gh-ocannl-1874: a charge's contributors, each load folded in by [expand] (the transitive guard
   expands a virtual dependency into its own fan-in; the plain reading adds the node itself). A
   select [~blends] (when the backend charges an arm union, gh-ocannl-1775) renders as a blend --
   one {!speculable_select} admits -- evaluates every arm and is charged their union. Any other
   select evaluates exactly one arm per visit, so one arm is charged, not the union -- two arms each
   within the cap must not jointly trip it: the arm whose EXPANDED reads, joined with what this
   evaluation has already been charged, are the most. Choosing after expansion is the point: an arm
   loading fewer nodes directly can load more once a virtual dependency's computation is inlined
   into it, and a choice made on direct loads under-counts there. The loads of a level are charged
   before its selects, so an arm re-reading a node already loaded adds nothing.

   gh-ocannl-2098: the result is EVERY tied widest alternative, not one of them. Keeping the first
   arm on a tie let the spelling of a select decide its charge: [where m (x+y) (y+z)] and [where
   (not m) (y+z) (x+y)] kept different contributors, so a consumer also loading [x] and [w] cost 4
   or 5. The alternatives are a beam: each takes the level's loads, a short-circuiting select
   continues every alternative through every arm, and only the widest survive each step,
   deduplicated and in {!Set.compare_direct} order -- a function of the program's sets, never of arm
   order. That also keeps a later select's charge from depending on which tie an earlier one took.

   gh-ocannl-2128: the beam keeps every MAXIMAL alternative, not only the widest: a narrower path
   can be the widest once a consumer joins its own loads ([where m (x+y) z] read beside [x], [y] and
   [w] costs 5 on the cells taking [z], where the wider arm costs 4). Pruning to the antichain under
   inclusion is exact -- [A ⊆ B] implies [A ∪ X ⊆ B ∪ X], so a dominated set never wins later -- and
   {!resolve_alternatives} returns it; {!resolve_charge} keeps its widest members. The growth is
   bounded by {!max_fanin_alternatives}: past it the narrowest tail is unioned into one alternative,
   a superset of real paths, which can only over-charge (the materializing direction). Each
   alternative is otherwise a path some visit runs. The admission ([speculable]) is judged before
   inlining and at the arms' own annotations, while the renderer judges it after virtualization at
   the select's compute precision (and HIP keeps [?:] over a NaN literal): the difference errs only
   toward the union -- inlining can add an index to a condition or a gather to an arm, never remove
   one -- the materializing direction the guard takes for undecided dependencies too. *)
let max_fanin_alternatives = 8

(* By cardinality descending, then [Set.compare_direct]: a function of the sets, never of their
   order. A set is dominated only by a strictly larger one or an equal one, both earlier. *)
let compare_alternatives a b =
  match Int.compare (Set.length b) (Set.length a) with 0 -> Set.compare_direct a b | c -> c

let antichain alts =
  List.dedup_and_sort alts ~compare:compare_alternatives
  |> List.fold ~init:[] ~f:(fun kept s ->
      if List.exists kept ~f:(fun k -> Set.is_subset s ~of_:k) then kept else s :: kept)
  |> List.rev

(* The antichain, at most {!max_fanin_alternatives} long, and whether the cap merged a tail. *)
let cap_alternatives alts =
  let alts = antichain alts in
  if List.length alts <= max_fanin_alternatives then (alts, false)
  else
    let kept, rest = List.split_n alts (max_fanin_alternatives - 1) in
    (antichain (List.fold rest ~init:(Set.empty (module Tn)) ~f:Set.union :: kept), true)

let widest_alternatives alts =
  let width = List.fold alts ~init:0 ~f:(fun w s -> Int.max w (Set.length s)) in
  List.filter alts ~f:(fun s -> Set.length s = width)
  |> List.dedup_and_sort ~compare:Set.compare_direct

(* gh-ocannl-2196: how many of [q]'s alternatives one evaluation at this level runs -- one per
   distinct site, each a cell of its own. Past {!max_fanin_alternatives} sites nothing changes: a
   node keeps at most that many alternatives, so that many expansions already reach their union.
   gh-ocannl-2228: a site in [enclosing] -- one an enclosing level of the same evaluation (the
   statement, or an arm holding this select) already read -- is the same cell, whose alternative
   every path entering this level already carries, so it runs nothing new: an arm re-reading only
   such sites costs [0]. An [Iterated] enclosing site already reached the union. *)
let site_multiplicity ~(enclosing : Set.M(Read_site).t Map.M(Tn).t) (c : read_charge) q =
  let iterated = Set.exists ~f:(function Read_site.Iterated _ -> true | _ -> false) in
  let seen = Option.value (Map.find enclosing q) ~default:(Set.empty (module Read_site)) in
  match Map.find c.sites q with
  | None -> 1
  | Some _ when iterated seen -> 0
  | Some s ->
      let fresh = Set.diff s seen in
      if iterated fresh then max_fanin_alternatives
      else Int.min (Set.length fresh) max_fanin_alternatives

(* [resolve_alternatives] continuing from [init] instead of the empty evaluation: the setters of one
   write-overlap group replay in sequence (gh-ocannl-2228), each path through the next setter joined
   to each the earlier ones left. The enclosing sites start empty for each setter: two setters'
   equal index expressions need not name one cell. *)
let resolve_alternatives_from ~blends ~expand ~init (c : read_charge) : Set.M(Tn).t list =
  let prune alts = fst (cap_alternatives alts) in
  let rec go ~enclosing alts c =
    let alts =
      Set.fold c.loads ~init:alts ~f:(fun alts q ->
          (* A node read at [k] distinct sites is expanded [k] times, pruned after each: the
             antichain of every union of [k] of its alternatives, repetition allowed, so the widest
             is the max over [k]-multisets -- exact where which cell runs which alternative is
             unknown, and never past the union of them all. A step that changes nothing is a
             fixpoint of the (deterministic) step, so the rest are skipped: a dependency with one
             alternative, the common case of an iterated read, costs two expansions. *)
          let step alts = prune (List.concat_map alts ~f:(fun acc -> expand acc q)) in
          let rec repeat n alts =
            if n = 0 then alts
            else
              let alts' = step alts in
              if List.equal Set.equal alts alts' then alts else repeat (n - 1) alts'
          in
          match site_multiplicity ~enclosing c q with 0 -> alts | k -> repeat (k - 1) (step alts))
    in
    (* Every alternative leaving the loads above carries their expansion, so the arms below see
       these sites as already read; sibling arms and sibling selects do not (a path carries one
       arm), so their re-reads stay charged -- the materializing direction. *)
    let enclosing = Map.merge_skewed enclosing c.sites ~combine:(fun ~key:_ a b -> Set.union a b) in
    List.fold c.selects ~init:alts ~f:(fun alts s ->
        if blends && s.speculable then List.fold s.arms ~init:alts ~f:(go ~enclosing)
        else if List.is_empty s.arms then alts
        else prune (List.concat_map s.arms ~f:(go ~enclosing alts)))
  in
  go ~enclosing:(Map.empty (module Tn)) init c

let resolve_alternatives ~blends ~expand (c : read_charge) : Set.M(Tn).t list =
  resolve_alternatives_from ~blends ~expand ~init:[ Set.empty (module Tn) ] c

let resolve_charge ~blends ~expand (c : read_charge) : Set.M(Tn).t list =
  widest_alternatives (resolve_alternatives ~blends ~expand:(fun acc q -> [ expand acc q ]) c)

(* gh-ocannl-2228: the write a setter statement makes, as the affine engine reads it -- the fields
   {!Affine.may_touch_same_cell} consults: the map, the enclosing loops (outermost first) and a
   vectorized write's run. Built at the setter itself, so no association with another walk's
   accesses is needed. *)
let setter_write_access ~(tn : Tn.t) ~idcs ~vec_len ~loops : Tn.t Affine.access =
  {
    Affine.a_tn = tn;
    a_map = idcs;
    a_write = true;
    a_dyn_axis = None;
    a_whole = false;
    a_vec_last = vec_len > 0;
    a_vec_len = vec_len;
    a_guarded = false;
    a_gated = false;
    a_rmw = false;
    a_val_syms = [];
    a_stmt_write = None;
    a_loops = loops;
    a_path = [];
  }

(* Whether a charge loads nothing whichever way its selects go: a constant init, a [Zero_out]. *)
let rec loads_nothing (c : read_charge) =
  Set.is_empty c.loads && List.for_all c.selects ~f:(fun s -> List.for_all s.arms ~f:loads_nothing)

(* gh-ocannl-2228: [items] (in program order) partitioned into the connected components of [touch]
   -- two items whose writes may share a cell are in one group, transitively -- each group in
   program order, the groups ordered by their first member. Different groups write disjoint cells.
   An item whose charge loads nothing touches nothing: it adds no load to a group, so it must not
   bridge two (a whole-node init before a concat's components). *)
let write_overlap_groups (items : ('w * read_charge) list) ~(touch : 'w -> 'w -> bool) =
  let items = Array.of_list items in
  let n = Array.length items in
  let parent = Array.init n ~f:Fn.id in
  let rec find i = if parent.(i) = i then i else find parent.(i) in
  for i = 0 to n - 1 do
    for j = i + 1 to n - 1 do
      let ri = find i and rj = find j in
      let (wi, ci), (wj, cj) = (items.(i), items.(j)) in
      if ri <> rj && (not (loads_nothing ci)) && (not (loads_nothing cj)) && touch wi wj then
        parent.(Int.max ri rj) <- Int.min ri rj
    done
  done;
  let groups = Hashtbl.create (module Int) in
  for i = n - 1 downto 0 do
    Hashtbl.add_multi groups ~key:(find i) ~data:items.(i)
  done;
  Hashtbl.to_alist groups
  |> List.sort ~compare:(fun (a, _) (b, _) -> Int.compare a b)
  |> List.map ~f:(fun (_, g) -> List.map g ~f:snd)

(* Each enclosing loop binder mapped to its full trip count, an inner binder shadowing an outer one.
   Shared by {!trace_node_facts} and {!check_and_store_virtual}. *)
let binder_widths (ctx : Access_fold.context) =
  List.fold_right ctx.loops
    ~init:(Map.empty (module Indexing.Symbol))
    ~f:(fun (b : Access_fold.binder) m -> Map.set m ~key:b.index ~data:(b.to_ - b.from_ + 1))

(* Structural facts pass (gh-554): a single non-enumerating program-order traversal computing the
   per-node facts of {!traced_array} that are not affine questions — setter/reader structure,
   scalar-constexpr and one-hot classifications, reduction extents, loop-symbol ownership and the
   merge node. Each statement is visited exactly once (the retired concrete-index tracer's
   [first_visit] pass); the per-cell visit counts and read-before-write facts the tracer sampled by
   enumerating loop iterations are answered exactly by the affine queries instead
   ({!read_multiplicity_query}, {!reads_covered_query}, consumed by {!decide_placements}).

   gh-ocannl-1451: the traversal is {!Access_fold}'s (dead loops skipped, projection-discarded
   operands skipped, both [Where] arms and scope bodies visited, scan inits as scalars outside the
   scan's binder), and a setter's fan-in sink is {!read_charge}. A write this pass does not know --
   anything {!direct_write} classifies as a write besides [Set], [Set_from_vec] and [Zero_out] -- is
   refused rather than silently passed over. *)
let trace_node_facts ~static_indices llc :
    traced_store * capture_candidate list Map.M(Indexing.Symbol).t * Tn.t option =
  let builder : (Tn.t, traced_array_mut) Hashtbl.t = Hashtbl.create (module Tnode) in
  let reverse_node_map : (Indexing.symbol, capture_candidate list) Hashtbl.t =
    Hashtbl.create (module Indexing.Symbol)
  in
  let merge_node_ref = ref None in
  let is_scalar_constexpr tn =
    Option.exists (Hashtbl.find builder tn) ~f:(fun t -> t.m_is_scalar_constexpr)
  in
  let is_accessing tn = Option.exists (Hashtbl.find builder tn) ~f:(fun t -> t.m_is_accessing) in
  let is_complex tn = Option.exists (Hashtbl.find builder tn) ~f:(fun t -> t.m_is_complex) in
  let statics_set = Indexing.statics_set static_indices in
  (* Nodes with a non-exempt read seen so far, in program order — the first-touch state behind
     [is_scalar_constexpr] and [zero_initialized_by_code] (the tracer's accesses-empty test). *)
  let read_seen = Hash_set.create (module Tnode) in
  (* Concat indices are eliminated during lowering (concatenation lowers to sequenced components);
     one reaching this pass would survive to codegen, which has no rendering for it. Reject loudly,
     as the retired tracer's concrete-index evaluator did. *)
  let check_no_concat idcs =
    Indexing.Index_vec.iter idcs ~f:(function
      | Indexing.Concat _ ->
          invalid_arg
            "BUG: Concat index encountered during virtualization - should have been eliminated \
             during lowering"
      | _ -> ())
  in
  (* At a setter, the fiber cardinality of the LHS map over the enclosing binder box — the product
     over symbols absent from the LHS indices — is the recompute cost (per read site) of inlining
     that setter's computation (gh-494: {!Affine.fiber_cardinality}; the exact-vs-lower-bound
     distinction is not needed here, the absent-symbol product is the cost either way). *)
  let reduction_extent loop_ranges idcs =
    match Affine.fiber_cardinality ~domain:(Map.to_alist loop_ranges) idcs with
    | `Exact n | `At_least n -> n
  in
  (* The innermost enclosing statement's write target, when that statement is a [Set] or
     [Set_from_vec]: a read in its right-hand side is a read by the setter itself. A [Local_scope]
     body's statements, an [If] condition and a scan's inits push [None]. *)
  let lhs : (Tn.t * Indexing.Index_vec.t) option list ref = ref [] in
  let current_lhs () = match !lhs with top :: _ -> top | [] -> None in
  (* gh-ocannl-2228: each node's setters with their write accesses, latest first; grouped by write
     overlap into [setter_groups] once the walk is done. *)
  let setters : (Tn.t, (Tn.t Affine.access * read_charge) list) Hashtbl.t =
    Hashtbl.create (module Tnode)
  in
  let setter_facts ?(vec_len = 0) (ctx : Access_fold.context) ~tn ~idcs ~(rhs : scalar_t) =
    let traced : traced_array_mut = get_mut_node builder tn in
    let loop_ranges = binder_widths ctx in
    (* gh-ocannl-2196: the enclosing loops absent from the written indices are a reduction one read
       of a cell replays, so a site mentioning one reads a cell per trip. *)
    let iterated =
      let own =
        Set.of_list
          (module Indexing.Symbol)
          (List.concat_map (Indexing.Index_vec.to_list idcs) ~f:Indexing.symbols_of_index)
      in
      Map.keys loop_ranges
      |> List.filter ~f:(fun s -> not (Set.mem own s))
      |> Set.of_list (module Indexing.Symbol)
    in
    let write =
      setter_write_access ~tn ~idcs ~vec_len
        ~loops:
          (Affine.Loop_chain.of_bindings_exn
             (List.rev_map ctx.loops ~f:(fun (b : Access_fold.binder) ->
                  (b.index, (b.from_, b.to_)))))
    in
    Hashtbl.add_multi setters ~key:tn ~data:(write, read_charge ~iterated ~self:tn rhs);
    traced.m_inline_reduction_extent <-
      max traced.m_inline_reduction_extent (reduction_extent loop_ranges idcs);
    (traced, loop_ranges)
  in
  let open Access_fold in
  let policy = live in
  let statement _ () (stmt : t) =
    (match classify_statement stmt with
    | Zero_write tn ->
        let traced : traced_array_mut = get_mut_node builder tn in
        if (not traced.m_has_assignment) && not (Hash_set.mem read_seen tn) then (
          traced.m_zero_initialized_by_code <- true;
          traced.m_is_accessing <- false;
          traced.m_is_complex <- false;
          if is_scalar_dims tn then traced.m_is_scalar_constexpr <- true);
        traced.m_zeroed_out <- true
    | Indexed_write (_, idcs) -> (
        match stmt with
        | Set _ | Set_from_vec _ -> check_no_concat idcs
        | _ -> invalid_arg "Low_level.trace_node_facts: a write this pass does not trace reached it"
        )
    | Dynamic_write _ ->
        (* gh-466: [rewrite_one_hot_reductions] constructs [Set_dynamic] after fact tracing. *)
        invalid_arg "Low_level.trace_node_facts: Set_dynamic reached fact tracing"
    | Cooperative_write _ ->
        (* Schedule transforms construct [Tile_mma] after the optimization pipeline ran; it never
           reaches fact tracing. *)
        invalid_arg "Low_level.trace_node_facts: Tile_mma reached the optimization pipeline"
    | Benign | Structural | Local_write | Local_decl | Guard | Scan | Sync_effect | Opaque_effect ->
        ());
    lhs :=
      (match stmt with
      | Set { tn; idcs; _ } | Set_from_vec { tn; idcs; _ } -> Some (tn, idcs)
      | _ -> None)
      :: !lhs;
    Continue ()
  in
  let after_statement ctx () (stmt : t) =
    lhs := List.tl_exn !lhs;
    match stmt with
    | Set { tn; idcs; llsc; debug = _ } ->
        let traced, loop_ranges = setter_facts ctx ~tn ~idcs ~rhs:llsc in
        if (not traced.m_has_assignment) && (not (Hash_set.mem read_seen tn)) && is_scalar_dims tn
        then
          (* An assignment re-executed by an enclosing loop is not a single constant assignment (the
             retired tracer cleared the flag on the statement's second enumerated visit). *)
          traced.m_is_scalar_constexpr <-
            Map.for_all loop_ranges ~f:(fun w -> w <= 1) && is_constexpr_comp builder llsc
        else if traced.m_has_assignment then traced.m_is_scalar_constexpr <- false;
        traced.m_is_accessing <-
          traced.m_is_accessing || is_accessing_comp ~is_scalar_constexpr ~is_accessing llsc;
        traced.m_is_complex <-
          traced.m_is_complex || is_complex_comp ~is_scalar_constexpr ~is_accessing ~is_complex llsc;
        traced.m_has_assignment <- true;
        (* task-73617488: track range producers (assigned purely from Embed_index) so the indirect
           arm of is_one_hot_selector_assignment can identify them precisely. *)
        (match llsc with
        | Embed_index _ -> traced.m_is_range_producer <- true
        | _ -> ());
        (* task-73617488: track whether all setters are one-hot selector assignments so the
           virtualizer can exempt this tensor from the visit-count Never_virtual rule. *)
        if is_one_hot_selector_assignment builder ~idcs llsc then
          traced.m_prefers_virtual_one_hot <- true
        else traced.m_has_non_one_hot_setter <- true;
        (* Track which tensors use which loop symbol. Multiple tensors may legitimately share a
           symbol (e.g. Block/concat lowering); all of them are recorded as candidate owners in
           first-seen (trace) order. Sharing a symbol no longer marks tensors [is_complex] -- only
           genuine computation complexity does (see #134). *)
        track_symbol reverse_node_map tn idcs ~enclosing:ctx.loops
    | Set_from_vec { tn; idcs; length; vec_unop = _; arg = arg, _; debug = _ } ->
        let traced, _ = setter_facts ~vec_len:length ctx ~tn ~idcs ~rhs:arg in
        (* Vector operations cannot be scalar constexpr or one-hot selectors. *)
        traced.m_is_scalar_constexpr <- false;
        traced.m_has_non_one_hot_setter <- true;
        traced.m_is_accessing <-
          traced.m_is_accessing || is_accessing_comp ~is_scalar_constexpr ~is_accessing arg;
        traced.m_is_complex <- traced.m_is_complex || not (is_constexpr_comp builder arg);
        traced.m_has_assignment <- true;
        track_symbol reverse_node_map tn idcs ~enclosing:ctx.loops
    | _ -> ()
  in
  let scalar _ () (sc : scalar_t) =
    (match sc with
    | Get (_, idcs) | Get_dynamic { idcs; _ } -> check_no_concat idcs
    | Get_merge_buffer (source, _) ->
        Option.iter !merge_node_ref ~f:(fun merge_node ->
            if not (Tn.equal merge_node source) then
              raise
              @@ Utils.User_error
                   (Stdlib.Format.asprintf
                      "Low_level.trace_node_facts: currently only one merge buffer per routine is \
                       allowed, found nodes %a and %a"
                      Tn.Debug_name.pp (Tn.debug_name source) Tn.Debug_name.pp
                      (Tn.debug_name merge_node)));
        merge_node_ref := Some source
    | _ -> ());
    Continue ()
  in
  let read_by_other ptr =
    let traced : traced_array_mut = get_mut_node builder ptr in
    if not (Option.exists (current_lhs ()) ~f:(fun (tn, _) -> Tn.equal ptr tn)) then
      traced.m_read_by_other <- true
  in
  let after_scalar _ () (sc : scalar_t) =
    match sc with
    | Get (ptr, indices) ->
        read_by_other ptr;
        (* The read-modify-write exemption: a read at the enclosing statement's write position is
           not a visit ([inline_complex_computations]), whichever node it reads. *)
        let exempt =
          (virtualize_settings ()).inline_complex_computations
          && Option.exists (current_lhs ()) ~f:(fun (_, w_idcs) ->
              same_position ~statics_set w_idcs indices)
        in
        if not exempt then Hash_set.add read_seen ptr
    | Get_dynamic { tn = ptr; _ } ->
        (* gh-343: the pipeline mints [Get_dynamic] after this pass; hand-built IR handed to
           [optimize] reaches it (test/operations/dynamic_axis_coverage). A gather is a read of its
           table like a static [Get] (gh-ocannl-1327): it counts for [read_by_other] and the
           setter's fan-in sink ({!read_charge}), and it is a first touch, so a later constant [Set]
           or [Zero_out] is not taken for the table's first touch. No read-modify-write exemption:
           the runtime row is not provably the write's cell, as [reads_covered_query] rules for a
           gather under a static write (gh-ocannl-1244), and the one write that could share it,
           [Set_dynamic], never reaches this pass. Recorded after the index expression
           ([after_scalar]): it is evaluated before the load (a [Local_scope] in it hoists ahead of
           the statement), so a touch inside it precedes the gather's in program order. *)
        read_by_other ptr;
        Hash_set.add read_seen ptr
    | Local_scope { id = { tn; _ }; _ } ->
        (* gh-ocannl-681 / ahrefs/ocannl#1000 Slice 1: register raw input [Local_scope] targets
           explicitly in the builder rather than relying on a side effect of [is_accessing_comp], so
           a [Local_scope] over a fresh node with no setter or declared placement still enters
           [decide_per_node_caps], lands non-virtual, and triggers [scope_target_rejection] unless
           declared virtual. Standalone [Get_local] reads belong to [Declare_local] lexical
           temporaries and deliberately stay out of the tensor registry. *)
        ignore (get_mut_node builder tn : traced_array_mut)
    | _ -> ()
  in
  fold ~policy
    ~hooks:{ statement; scalar; after_statement; after_scalar; branches = in_order }
    ~init:() llc;
  let static_range = static_bounds static_indices in
  Hashtbl.iteri setters ~f:(fun ~key:tn ~data ->
      let traced : traced_array_mut = get_mut_node builder tn in
      let dims = Lazy.force tn.Tn.dims in
      traced.m_setter_groups <-
        write_overlap_groups (List.rev data) ~touch:(Affine.may_touch_same_cell ~static_range ~dims));
  let traced_store =
    Hashtbl.fold builder
      ~init:(Map.empty (module Tn))
      ~f:(fun ~key ~data acc -> Map.add_exn acc ~key ~data:(freeze_traced_array data))
  in
  let frozen_reverse =
    Hashtbl.fold reverse_node_map
      ~init:(Map.empty (module Indexing.Symbol))
      ~f:(fun ~key ~data acc -> Map.add_exn acc ~key ~data)
  in
  (traced_store, frozen_reverse, !merge_node_ref)

(* Review round 2 of the gh-610/611 PR: the refusal of a cross-routine merge splice, shared by the
   consumption-time check ([inline_computation]) and the store that a capture walk's merge-tainted
   read refuses on a node that cannot fall back to materialization (gh-ocannl-1514). *)
let cross_routine_merge_splice_rejection (tn : Tn.t) : string =
  Stdlib.Format.asprintf
    "the deferred computation of %a was stored by an earlier routine of this compilation lineage \
     and reads a merge buffer: merge-buffer contents are transient to the routine receiving the \
     transfer, so the computation cannot be consumed across routines. Mark %a as materialized \
     (e.g. via Train.set_materialized) in the routine that computes it."
    Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name tn)

(* gh-ocannl-1620: whether [tn] is routine-local scratch ([Local] is only ever an earlier routine's
   finalization decision, never declared intent or a mid-optimization placement). *)
let routine_local (plc : Tn.Placements.t) (tn : Tn.t) =
  Tn.Placements.known_non_virtual plc tn && Tn.Placements.known_not_materialized plc tn

(* gh-ocannl-1551: the refusal of a read of an INHERITED node that an earlier routine of the lineage
   placed as routine-local ([Local]) scratch, shared by [virtual_llc]'s read arm and the store a
   capture walk's hit of it refuses on a node that cannot fall back to materialization, and the
   emitted-code check of every read of it ([refuse_uncovered_local_reads], gh-ocannl-1646, which
   also reaches the reads a stored template replays). *)
let inherited_local_read_rejection (tn : Tn.t) : string =
  Stdlib.Format.asprintf
    "the node %a was computed as routine-local scratch by an earlier routine of this compilation \
     lineage: its buffer does not persist, so a later routine can read it only where its own \
     earlier writes cover every cell read, and this routine reads it (directly, or through a \
     deferred computation that reads it) without such writes. Write %a in this routine before the \
     read, or mark it as materialized (e.g. via Train.set_materialized) in the routine that \
     computes it."
    Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name tn)

(* gh-ocannl-793: an inlined read of a virtual node for which neither this routine nor an earlier
   routine of the lineage stored a computation. The decider never virtualizes a read-before-write
   node it decides itself, so a node this routine writes got here through a [Virtual] placement made
   elsewhere: an intent, or an earlier routine. *)
let missing_computation_rejection (plc : Tn.Placements.t) (traced : traced_array) : string =
  let tn = traced.tn in
  let name = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn) in
  let cause =
    if traced.has_assignment || traced.zeroed_out then
      [%string
        "This routine writes %{name}, but reads it before it does, or reads its own previous value \
         -- an =: whose right-hand side names %{name}, or =+ and the other accumulations without \
         the =: prefix: such a node carries state from one run of the routine to the next, which a \
         virtual node has no buffer to hold."]
    else
      "No routine compiled into this context computes it: the context passed in does not descend \
       from the compilation of the routine that does."
  in
  [%string
    "the node %{name} is placed virtual (%{Tn.debug_memory_mode (Tn.Placements.get plc tn)}), but \
     neither this routine nor an earlier routine of its compilation lineage stored a computation \
     to inline at its reads. %{cause} Mark %{name} as materialized (e.g. via \
     Train.set_materialized) before its first compilation, or drop the placement that made it \
     virtual."]

(* Why [instantiate_computations] can refuse a read site, for the two refusals below: they relay its
   code and cannot dispatch on it. *)
let uninlinable_causes =
  "unsupported indexing or vector form for inlining, a guard of the computation that would fall \
   back, at a cell no write of it reaches, on a value no write put there, or a first write that \
   reads the cell's previous value, which only a buffer holds"

(* gh-ocannl-1551: the refusal of an INHERITED computation that cannot be instantiated at a read
   site ([code] is [instantiate_computations]' rejection), shared like the one above. *)
let inherited_uninlinable_rejection (tn : Tn.t) ~(code : string) : string =
  Stdlib.Format.asprintf
    "the deferred computation of %a, stored by an earlier routine of this compilation lineage, \
     could not be inlined at a read site of this routine (rejection %s: %s): no routine writes the \
     node's buffer, so the read cannot fall back to a materialized access. Mark %a as materialized \
     (e.g. via Train.set_materialized) in the routine that computes it."
    Tn.Debug_name.pp (Tn.debug_name tn) code uninlinable_causes Tn.Debug_name.pp (Tn.debug_name tn)

(* gh-ocannl-1897: the same refusal for a node DECLARED virtual, which has no materialization to
   decline to either -- before, it surfaced as the placement table's "already virtual" collision. *)
let declared_uninlinable_rejection (tn : Tn.t) ~(code : string) : string =
  Stdlib.Format.asprintf
    "%a is declared virtual, but its computation could not be inlined at a read site of this \
     routine (rejection %s: %s), and a node declared virtual has no buffer to read instead. \
     Initialize every cell the routine reads (e.g. with an =: assignment covering the node), or \
     mark %a as materialized (e.g. via Train.set_materialized)."
    Tn.Debug_name.pp (Tn.debug_name tn) code uninlinable_causes Tn.Debug_name.pp (Tn.debug_name tn)

(* Storage refuses before any read site is considered. A virtual decision may be declared intent or
   an earlier routine's commitment; retain its provenance and give only the materialization remedy,
   since initializing cells cannot repair a store-time legality refusal (gh-ocannl-2048). *)
let virtual_unstorable_rejection (tn : Tn.t) ~(decided_by : Tn.provenance) ~(code : string) : string
    =
  Stdlib.Format.asprintf
    "%a is virtual in this compilation lineage (decision %s), but its computation could not be \
     stored for inlining (rejection %s: store-time inlining check failed). Mark %a as materialized \
     (e.g. via Train.set_materialized) before compiling the routine that computes it."
    Tn.Debug_name.pp (Tn.debug_name tn)
    (Tn.provenance_to_string decided_by)
    code Tn.Debug_name.pp (Tn.debug_name tn)

let virtual_replay_remedy (tn : Tn.t) ~(placement : string) : string =
  Stdlib.Format.asprintf
    "%a is virtual (%s) and has no buffer. Materialize %a (e.g. via Train.set_materialized) in the \
     routine that computes it."
    Tn.Debug_name.pp (Tn.debug_name tn) placement Tn.Debug_name.pp (Tn.debug_name tn)

let cyclic_virtual_replay_rejection (tn : Tn.t) ~(placement : string) : string =
  Stdlib.Format.asprintf
    "cyclic virtual replay: expanding a retained read of %a reached %a itself, but %s"
    Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name tn)
    (virtual_replay_remedy tn ~placement)

let shared_loop_mid_write_rejection (tn : Tn.t) ~(placement : string) : string =
  Stdlib.Format.asprintf
    "shared-loop mid-write read: cannot inline %a between two writes of %a in the same shared \
     loop, because %s"
    Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name tn)
    (virtual_replay_remedy tn ~placement)

(* gh-ocannl-1514, gh-ocannl-1551, gh-ocannl-2510: a read a capture walk (see [virtual_llc]'s
   [capture]) met and left un-inlined, because the read would refuse the routine where it executes
   -- a merge-tainted computation, routine-local scratch, an uninstantiable inherited computation, a
   cyclic virtual replay, or a mid-write shared-loop read -- and the walk cannot tell whether it
   executes. *)
type capture_hit =
  | Capture_reads_merge of Tn.t
  | Capture_reads_local of Tn.t
  | Capture_read_uninlinable of Tn.t * string
  | Capture_cyclic_replay of Tn.t * string
  | Capture_mid_write_read of Tn.t * string
[@@deriving sexp_of]

(* The refusal the hit's read raises where it executes. *)
let capture_hit_rejection = function
  | Capture_reads_merge tn -> cross_routine_merge_splice_rejection tn
  | Capture_reads_local tn -> inherited_local_read_rejection tn
  | Capture_read_uninlinable (tn, code) -> inherited_uninlinable_rejection tn ~code
  | Capture_cyclic_replay (tn, placement) -> cyclic_virtual_replay_rejection tn ~placement
  | Capture_mid_write_read (tn, placement) -> shared_loop_mid_write_rejection tn ~placement

(* The alpha-equivalence comparators of {!cse_equal_scalar} (documented there), over one set of
   renaming maps: a fresh call compares one pair of trees. Shared with the stored-template
   supersession of {!check_and_store_virtual} (gh-ocannl-1653), which compares statements. *)
let alpha_comparators () =
  (* The renaming maps must be partial bijections, not just functions: alpha-equivalence requires an
     injective correspondence between bound variables. We therefore keep a reverse map alongside
     each forward map and reject when a target is already claimed by a different source (Bug 1: a
     forward-only map judged [t[i;j]] equal to [t[i;i]]). Renamings are registered ONLY at binder
     sites ([For_loop] indices; [Local_scope] / [Declare_local] scope ids); use sites look the
     mapping up and fall back to requiring exact equality for unmapped (free) names (Bug 2 -- the
     stale-local bug above). The maps are persistent for the whole comparison (no scope push/pop on
     entering binders): [Indexing.get_symbol] and [get_scope] are global counters, so symbols and
     scope ids are globally unique and no binder shadows another within a single tree. If the IR
     ever starts reusing symbol/scope ids, this assumption breaks and the maps would need
     scoping. *)
  let scope_renaming = Hashtbl.create (module Int) in
  let scope_renaming_rev = Hashtbl.create (module Int) in
  let sym_renaming = Hashtbl.create (module Indexing.Symbol) in
  let sym_renaming_rev = Hashtbl.create (module Indexing.Symbol) in
  let ids_bind (id1 : scope_id) (id2 : scope_id) =
    Tn.equal id1.tn id2.tn
    &&
    match
      (Hashtbl.find scope_renaming id1.scope_id, Hashtbl.find scope_renaming_rev id2.scope_id)
    with
    | Some mapped, _ -> Int.equal mapped id2.scope_id
    | None, Some _ -> false (* id2 already claimed by a different source scope id *)
    | None, None ->
        Hashtbl.set scope_renaming ~key:id1.scope_id ~data:id2.scope_id;
        Hashtbl.set scope_renaming_rev ~key:id2.scope_id ~data:id1.scope_id;
        true
  in
  let ids_equal (id1 : scope_id) (id2 : scope_id) =
    Tn.equal id1.tn id2.tn
    &&
    match Hashtbl.find scope_renaming id1.scope_id with
    | Some mapped -> Int.equal mapped id2.scope_id
    | None ->
        (* Free scope id: no renaming -- requires the identical id, which must not be claimed as a
           bound id of the other tree. *)
        (not (Hashtbl.mem scope_renaming_rev id2.scope_id)) && Int.equal id1.scope_id id2.scope_id
  in
  let sym_bind (s1 : Indexing.symbol) (s2 : Indexing.symbol) =
    match (Hashtbl.find sym_renaming s1, Hashtbl.find sym_renaming_rev s2) with
    | Some mapped, _ -> Indexing.equal_symbol mapped s2
    | None, Some _ -> false (* s2 already claimed by a different source symbol *)
    | None, None ->
        Hashtbl.set sym_renaming ~key:s1 ~data:s2;
        Hashtbl.set sym_renaming_rev ~key:s2 ~data:s1;
        true
  in
  let sym_equal (s1 : Indexing.symbol) (s2 : Indexing.symbol) =
    match Hashtbl.find sym_renaming s1 with
    | Some mapped -> Indexing.equal_symbol mapped s2
    | None ->
        (* Free symbol (bound outside the compared trees, e.g. an enclosing loop iterator): no
           renaming -- requires the identical symbol, not claimed as a bound symbol of the other
           tree. *)
        (not (Hashtbl.mem sym_renaming_rev s2)) && Indexing.equal_symbol s1 s2
  in
  (* [orig_indices] carry call-site metadata, not value semantics: [inline_computation] already
     substituted the call indices into the body, so body equality (with free symbols exact) alone
     guarantees value equality. Free symbols in [orig_indices] therefore keep the legacy bijective
     renaming -- consistently-renamed call sites of a producer whose body ignores an index (e.g. a
     broadcast) still merge -- in maps of their own, so an orig-position renaming never justifies
     renaming a free symbol inside a body. Bound symbols still follow the binder map. *)
  let orig_sym_renaming = Hashtbl.create (module Indexing.Symbol) in
  let orig_sym_renaming_rev = Hashtbl.create (module Indexing.Symbol) in
  let orig_sym_equal (s1 : Indexing.symbol) (s2 : Indexing.symbol) =
    match Hashtbl.find sym_renaming s1 with
    | Some mapped -> Indexing.equal_symbol mapped s2
    | None -> (
        (not (Hashtbl.mem sym_renaming_rev s2))
        &&
        match (Hashtbl.find orig_sym_renaming s1, Hashtbl.find orig_sym_renaming_rev s2) with
        | Some mapped, _ -> Indexing.equal_symbol mapped s2
        | None, Some _ -> false (* s2 already claimed by a different source symbol *)
        | None, None ->
            Hashtbl.set orig_sym_renaming ~key:s1 ~data:s2;
            Hashtbl.set orig_sym_renaming_rev ~key:s2 ~data:s1;
            true)
  in
  let idx_equal_gen sym_equal (i1 : Indexing.axis_index) (i2 : Indexing.axis_index) =
    match (i1, i2) with
    | Indexing.Iterator s1, Indexing.Iterator s2 -> sym_equal s1 s2
    | Fixed_idx n1, Fixed_idx n2 -> Int.equal n1 n2
    | Sub_axis, Sub_axis -> true
    | Affine { symbols = syms1; offset = o1 }, Affine { symbols = syms2; offset = o2 } ->
        Int.equal o1 o2
        && List.equal (fun (c1, s1) (c2, s2) -> Int.equal c1 c2 && sym_equal s1 s2) syms1 syms2
    | Concat ss1, Concat ss2 -> List.equal sym_equal ss1 ss2
    | _ -> false
  in
  let idx_equal = idx_equal_gen sym_equal in
  let orig_idx_equal = idx_equal_gen orig_sym_equal in
  let rec equal_t (a : t) (b : t) : bool =
    match (a, b) with
    | Noop, Noop -> true
    | Comment s1, Comment s2 -> String.equal s1 s2
    | Seq (a1, a2), Seq (b1, b2) -> equal_t a1 b1 && equal_t a2 b2
    | ( For_loop { index = i1; from_ = f1; to_ = t1; body = bd1; axis = ax1 },
        For_loop { index = i2; from_ = f2; to_ = t2; body = bd2; axis = ax2 } ) ->
        Int.equal f1 f2 && Int.equal t1 t2 && equal_axis_type ax1 ax2 && sym_bind i1 i2
        && equal_t bd1 bd2
    | Zero_out tn1, Zero_out tn2 -> Tn.equal tn1 tn2
    | Set { tn = tn1; idcs = i1; llsc = s1; _ }, Set { tn = tn2; idcs = i2; llsc = s2; _ } ->
        Tn.equal tn1 tn2 && Indexing.Index_vec.equal_by idx_equal i1 i2 && equal_scalar s1 s2
    | Set_local (id1, s1), Set_local (id2, s2) -> ids_equal id1 id2 && equal_scalar s1 s2
    | Declare_local { id = id1; _ }, Declare_local { id = id2; _ } -> ids_bind id1 id2
    (* Conservative: computations containing barriers are never judged alpha-equivalent --
       deduplicating them would delete a synchronization point. *)
    | Workgroup_barrier, _ -> false
    (* Conservative in v1: guarded statements are not deduplicated. *)
    | If _, _ -> false
    | _ -> false
  and equal_scalar (a : scalar_t) (b : scalar_t) : bool =
    match (a, b) with
    | ( Local_scope { id = id1; body = b1; orig_indices = oi1; mint = m1 },
        Local_scope { id = id2; body = b2; orig_indices = oi2; mint = m2 } ) ->
        (* Record the binder mapping through the checked path (Bug 3) before comparing the body, so
           the binder and its nested [Set_local] / [Get_local] uses all agree via [ids_equal]. *)
        equal_scope_mint m1 m2 && ids_bind id1 id2
        && Indexing.Index_vec.equal_by orig_idx_equal oi1 oi2
        && equal_t b1 b2
    | Get_local id1, Get_local id2 -> ids_equal id1 id2
    | Get (tn1, i1), Get (tn2, i2) ->
        Tn.equal tn1 tn2 && Indexing.Index_vec.equal_by idx_equal i1 i2
    | ( Get_dynamic { tn = tn1; idcs = i1; dyn_axis = da1; dyn_value = v1 },
        Get_dynamic { tn = tn2; idcs = i2; dyn_axis = da2; dyn_value = v2 } ) ->
        Tn.equal tn1 tn2 && Int.equal da1 da2
        && Indexing.Index_vec.equal_by idx_equal i1 i2
        && equal_arg v1 v2
    | Get_merge_buffer (tn1, i1), Get_merge_buffer (tn2, i2) ->
        Tn.equal tn1 tn2 && Indexing.Index_vec.equal_by idx_equal i1 i2
    | Round_read (r1, p1), Round_read (r2, p2) ->
        Ops.equal_prec p1 p2 && equal_scalar (scalar_of_read r1) (scalar_of_read r2)
    | Ternop (op1, a1, a2, a3), Ternop (op2, b1, b2, b3) ->
        Ops.equal_ternop op1 op2 && equal_arg a1 b1 && equal_arg a2 b2 && equal_arg a3 b3
    | Binop (op1, a1, a2), Binop (op2, b1, b2) ->
        Ops.equal_binop op1 op2 && equal_arg a1 b1 && equal_arg a2 b2
    | Unop (op1, a1), Unop (op2, b1) -> Ops.equal_unop op1 op2 && equal_arg a1 b1
    | Constant c1, Constant c2 -> Float.equal c1 c2
    | Constant_bits i1, Constant_bits i2 -> Int64.equal i1 i2
    | Embed_index idx1, Embed_index idx2 -> idx_equal idx1 idx2
    | _ -> false
  and equal_arg ((s1, p1) : scalar_arg) ((s2, p2) : scalar_arg) : bool =
    Ops.equal_prec p1 p2 && equal_scalar s1 s2
  in
  (equal_t, equal_scalar, idx_equal)

(* gh-ocannl-1653: the components of [self]'s stored template that a newly stored component [c]
   supersedes. A template replays as one scope local written by each component in turn, oldest first
   ([instantiate_computations]), and before this every store prepended, so a recompile in the
   lineage that ran a step added a whole copy of each re-stored node's components: every later read
   -- the recompiled routine's own included -- replayed them all, and a single-setter node
   recompiled once replayed with the range guards of a multi-component one. Two rules, both
   value-preserving by construction; everything else is prepended as before.

   - A RESET supersedes everything older: a component whose first statement is [Zero_out self]
   replays as [local := 0] at every read site, unconditionally, and older components write nothing
   but that local (each component's other locals are its own). The template becomes [c] alone. - A
   PLAIN component supersedes its newest alpha-equivalent twin. Plain: no read of [self] anywhere in
   it (inlined scopes included) and no statement-level local, staged or exotic statement, so it
   replays as a masked assignment [local := cond ? v : local] whose [v] does not depend on the
   local. Its mask comes only from its [def_args] against the read site's indices (and the
   template-wide component count), so an equivalent twin has the same mask and the same [v]: the
   twin is overwritten wherever it wrote and the identity elsewhere. Only when every component
   between the two is plain too: dropping the twin must not leave an accumulation replaying ahead of
   the local's first write. An accumulation (which reads [self]) is never dropped this way: two
   identical accumulations both contribute.

   Applied at store time, so the recompiled routine's own reads already replay the reduced list.
   Boundary: a re-trace whose template differs (its decisions changed between the compiles) still
   prepends. *)
let rec first_effective_statement (c : t) =
  match c with
  | Seq (a, b) -> (
      match first_effective_statement a with
      | Some _ as r -> r
      | None -> first_effective_statement b)
  | Noop | Comment _ -> None
  | c -> Some c

let plain_overwrite self (c : t) =
  let rec stmt ~top (c : t) =
    match c with
    | Noop | Comment _ | Zero_out _ -> true
    | Seq (a, b) -> stmt ~top a && stmt ~top b
    | For_loop { body; _ } -> stmt ~top body
    | Set { llsc; _ } -> scalar llsc
    | Set_local (_, llsc) -> (not top) && scalar llsc
    | Set_from_vec _ | Set_dynamic _ | Declare_local _ | Staged_compilation _ | Scan_loop _ | If _
    | Workgroup_barrier | Tile_mma _ ->
        false
  and scalar (sc : scalar_t) =
    match sc with
    | Get (tn, _) | Get_merge_buffer (tn, _) -> not (Tn.equal tn self)
    | Get_dynamic { tn; _ } when Tn.equal tn self -> false
    | _ -> not (exists_scalar_children ~stmt:(Fn.non (stmt ~top:false)) ~scalar:(Fn.non scalar) sc)
  in
  stmt ~top:true c

let supersede ~self ((at, body) as c) (current : (Indexing.Index_vec.t option * t) list) =
  match first_effective_statement body with
  | Some (Zero_out tn) when Tn.equal tn self -> [ c ]
  | _ when plain_overwrite self body ->
      let equivalent (at', body') =
        let equal_t, _, idx_equal = alpha_comparators () in
        equal_t body body' && Option.equal (Indexing.Index_vec.equal_by idx_equal) at at'
      in
      let rec drop_newest acc = function
        | [] -> current
        | s :: rest ->
            if equivalent s then List.rev_append acc rest
            else if plain_overwrite self (snd s) then drop_newest (s :: acc) rest
            else current
      in
      c :: drop_newest [] current
  | _ -> c :: current

let keeps_observable_scope plc tn =
  Option.exists (Tn.Placements.get plc tn) ~f:(fun (_, provenance) ->
      Tn.equal_provenance (Tn.leading_provenance provenance) Tn.Observed_reader_reads_local)

let scope_retracts_to_buffer plc tn =
  Tn.Placements.known_non_virtual plc tn && not (keeps_observable_scope plc tn)

let scope_id_retracts_to_buffer ?retractable_observable_scopes plc (id : scope_id) =
  Tn.Placements.known_non_virtual plc id.tn
  && ((not (keeps_observable_scope plc id.tn))
     || Option.exists retractable_observable_scopes ~f:(fun s -> Set.mem s id))

(* gh-ocannl-2258, gh-ocannl-2551: [Local_scope] binders living directly in a statement's scalar
   expression (outside any nested [Local_scope] body). [C_syntax.pp_local_defs] declares them in the
   containing statement's shared block and orders their dependencies, so sibling operands of the
   same statement can read them regardless of operand order. Dead [Where]/gated/projected operands
   are skipped so an elided scope cannot authorize a live sibling read, using each operand's slot
   evaluation precision ([operand_eval_precisions]) rather than its raw annotation (gh-ocannl-1709).
   Shared by placement/free-local analysis and read-site replay. *)
let scalar_sibling_scope_binders ?(scope_retracts = fun _ -> false)
    ?(init = Set.empty (module Scope_id)) ~decided ~prec (sc : scalar_t) =
  let empty = Set.empty (module Scope_id) in
  let rec go acc ~prec (sc : scalar_t) =
    match sc with
    | Local_scope { id; _ } -> if scope_retracts id.tn then acc else Set.add acc id
    | Get_dynamic { dyn_value = v, p; _ } -> go acc ~prec:p v
    | Binop (Arg1, (v, _), _) | Binop (Arg2, _, (v, _)) -> go acc ~prec v
    | Ternop (op, (va, pa), (vb, pb), (vc, pc)) -> (
        let slots = operand_eval_precisions ~eval:prec (Ops.Ternop op) [| pa; pb; pc |] in
        let acc = go acc ~prec:slots.(0) va in
        match Ops.ternop_conditionality op with
        | Ops.All_three -> go (go acc ~prec:slots.(1) vb) ~prec:slots.(2) vc
        | Ops.Cond_and_one_arm -> (
            let selection = match op with Ops.Where -> decided (va, slots.(0)) | _ -> None in
            match selection with
            | Some true -> go acc ~prec:slots.(1) vb
            | Some false -> go acc ~prec:slots.(2) vc
            | None ->
                let b_only = go empty ~prec:slots.(1) vb and c_only = go empty ~prec:slots.(2) vc in
                Set.union acc (Set.inter b_only c_only)))
    | Binop (op, ((va, pa) as a), (vb, pb)) -> (
        let slots = operand_eval_precisions ~eval:prec (Ops.Binop op) [| pa; pb |] in
        match Ops.binop_conditionality op with
        | Ops.Both_operands -> go (go acc ~prec:slots.(0) va) ~prec:slots.(1) vb
        | Ops.Only_first -> go acc ~prec:slots.(0) va
        | Ops.Only_second -> go acc ~prec:slots.(1) vb
        | Ops.Gated_second ->
            let acc = go acc ~prec:slots.(0) va in
            if gate_open ~decided ~prec:slots.(0) op a then go acc ~prec:slots.(1) vb else acc)
    | Round_read (r, t) -> go acc ~prec:t (scalar_of_read r)
    | Unop (op, (va, pa)) ->
        let slots = operand_eval_precisions ~eval:prec (Ops.Unop op) [| pa |] in
        go acc ~prec:slots.(0) va
    | Constant _ | Constant_bits _ | Get _ | Get_local _ | Get_merge_buffer _ | Embed_index _ -> acc
  in
  go init ~prec sc

(* gh-ocannl-2551: scope locals ([Get_local] / [Set_local]) referenced by a stored computation of
   [self] that are not bound inside the computation itself, paired with the retained tensor reads
   [(dep, idcs_opt, read_loops, bound)] (the read's static index vector when present, the enclosing
   loop ranges, and the lexical local binders in scope at that read site). Keeps the same statements
   as [collect_replay_facts] / [instantiate_computations]: sibling setters of a shared-loop body are
   dropped when replayed, and retracted [Local_scope] bodies ([scope_retracts id.tn]) are skipped
   (turning into a buffer read of [id.tn]) just as [close_replay_scalar] skips them. *)
let computation_free_locals_and_reads ?(scope_retracts = fun _ -> false)
    ?(decide_where :
       (loops:(Indexing.symbol * (int * int)) list -> scalar_arg -> bool option) option)
    ?(init_bound = Set.empty (module Scope_id)) ?(init_loops = []) ~self code =
  let empty = Set.empty (module Scope_id) in
  let decided loops arg = Option.bind decide_where ~f:(fun dw -> dw ~loops arg) in
  let note_read loops bound (free, reads) tn idcs_opt =
    if Tn.equal tn self then (free, reads) else (free, (tn, idcs_opt, loops, bound) :: reads)
  in
  let rec scalar loops ~prec bound ((free, reads) as acc) (sc : scalar_t) =
    match sc with
    | Get_local id -> if Set.mem bound id then acc else (Set.add free id, reads)
    | Local_scope { id; body; _ } ->
        if scope_retracts id.tn then note_read loops bound acc id.tn None
        else fst (stmt loops (Set.add bound id) acc body)
    | Get (tn, idcs) -> note_read loops bound acc tn (Some idcs)
    | Get_dynamic { tn; dyn_value = v, vp; _ } ->
        scalar loops ~prec:vp bound (note_read loops bound acc tn None) v
    | Ternop (op, (va, pa), ((vb, pb) as b), ((vc, pc) as c)) -> (
        let slots = operand_eval_precisions ~eval:prec (Ops.Ternop op) [| pa; pb; pc |] in
        let acc = scalar loops ~prec:slots.(0) bound acc va in
        match Ops.ternop_conditionality op with
        | Ops.All_three ->
            scalar loops ~prec:slots.(2) bound (scalar loops ~prec:slots.(1) bound acc vb) vc
        | Ops.Cond_and_one_arm -> (
            let selection =
              match op with Ops.Where -> decided loops (va, slots.(0)) | _ -> None
            in
            let extra_rng = mentions_rng_conversion va in
            match selection with
            | Some true ->
                let acc = scalar loops ~prec:slots.(1) bound acc vb in
                if preserves_elision_types ~prec:slots.(2) ~where_arm:true ~extra_rng b c then acc
                else scalar_rhs loops ~prec:slots.(2) bound acc vc
            | Some false ->
                let acc =
                  if preserves_elision_types ~prec:slots.(1) ~where_arm:true ~extra_rng c b then acc
                  else scalar_rhs loops ~prec:slots.(1) bound acc vb
                in
                scalar loops ~prec:slots.(2) bound acc vc
            | None ->
                scalar_rhs loops ~prec:slots.(2) bound
                  (scalar_rhs loops ~prec:slots.(1) bound acc vb)
                  vc))
    | Binop (op, ((va, pa) as a), ((vb, pb) as b)) -> (
        let slots = operand_eval_precisions ~eval:prec (Ops.Binop op) [| pa; pb |] in
        match Ops.binop_conditionality op with
        | Ops.Both_operands ->
            scalar loops ~prec:slots.(1) bound (scalar loops ~prec:slots.(0) bound acc va) vb
        | Ops.Only_first -> scalar loops ~prec:slots.(0) bound acc va
        | Ops.Only_second -> scalar loops ~prec:slots.(1) bound acc vb
        | Ops.Gated_second ->
            let acc = scalar loops ~prec:slots.(0) bound acc va in
            let decided = decided loops in
            if gate_open ~decided ~prec:slots.(0) op a then
              scalar loops ~prec:slots.(1) bound acc vb
            else if
              gate_shut ~decided ~prec:slots.(0) op a
              && preserves_elision_types ~prec:slots.(0) ~gate_op:op a b
            then acc
            else scalar_rhs loops ~prec:slots.(1) bound acc vb)
    | Round_read (r, t) -> scalar loops ~prec:t bound acc (scalar_of_read r)
    | Unop (op, (va, pa)) ->
        let slots = operand_eval_precisions ~eval:prec (Ops.Unop op) [| pa |] in
        scalar loops ~prec:slots.(0) bound acc va
    | Get_merge_buffer _ | Constant _ | Constant_bits _ | Embed_index _ -> acc
  and scalar_rhs loops ~prec bound acc (sc : scalar_t) =
    let rhs_bound =
      scalar_sibling_scope_binders ~scope_retracts ~init:bound ~decided:(decided loops) ~prec sc
    in
    scalar loops ~prec rhs_bound acc sc
  and stmt loops bound acc (c : t) :
      (Set.M(Scope_id).t
      * (Tn.t
        * Indexing.Index_vec.t option
        * (Indexing.symbol * (int * int)) list
        * Set.M(Scope_id).t)
        list)
      * Set.M(Scope_id).t =
    match c with
    | Noop | Comment _ | Staged_compilation _ | Workgroup_barrier | Zero_out _ -> (acc, bound)
    | Declare_local { id; _ } -> (acc, Set.add bound id)
    | Seq (a, b) ->
        let acc, bound = stmt loops bound acc a in
        stmt loops bound acc b
    | For_loop { index; from_; to_; body; _ } ->
        if from_ > to_ then (acc, bound)
        else (fst (stmt ((index, (from_, to_)) :: loops) bound acc body), bound)
    | Scan_loop { index; from_; to_; carried; body; _ } ->
        if from_ > to_ then (acc, bound)
        else
          let acc =
            List.fold carried ~init:acc ~f:(fun acc c ->
                scalar_rhs loops ~prec:(tn_prec c.prev.tn) bound acc c.init)
          in
          (* [C_syntax.pp_ll] closes each initializer's local-definition block before entering the
             loop, so only [c.prev] and [c.next] stay in scope inside [body]. *)
          let inner_bound =
            List.fold carried ~init:bound ~f:(fun b c -> Set.add (Set.add b c.prev) c.next)
          in
          (fst (stmt ((index, (from_, to_)) :: loops) inner_bound acc body), bound)
    | If { cond = c, prec; body } ->
        let cond_bound =
          scalar_sibling_scope_binders ~scope_retracts ~init:bound ~decided:(decided loops) ~prec c
        in
        (fst (stmt loops cond_bound (scalar loops ~prec cond_bound acc c) body), bound)
    | Set { tn; llsc; _ } ->
        ( (if Tn.equal tn self then scalar_rhs loops ~prec:(tn_prec tn) bound acc llsc else acc),
          bound )
    | Set_dynamic { tn; dyn_value = v, vp; llsc; _ } ->
        ( (if Tn.equal tn self then
             let llsc_prec = tn_prec tn in
             let rhs_bound =
               scalar_sibling_scope_binders ~scope_retracts ~init:bound ~decided:(decided loops)
                 ~prec:vp v
             in
             let rhs_bound =
               scalar_sibling_scope_binders ~scope_retracts ~init:rhs_bound ~decided:(decided loops)
                 ~prec:llsc_prec llsc
             in
             scalar loops ~prec:llsc_prec rhs_bound (scalar loops ~prec:vp rhs_bound acc v) llsc
           else acc),
          bound )
    | Set_from_vec { tn; arg = a, arg_prec; _ } ->
        ((if Tn.equal tn self then scalar_rhs loops ~prec:arg_prec bound acc a else acc), bound)
    | Set_local (id, llsc) ->
        let free, reads = acc in
        let free = if Set.mem bound id then free else Set.add free id in
        (scalar_rhs loops ~prec:(tn_prec id.tn) bound (free, reads) llsc, bound)
    | Tile_mma { fallback; _ } -> (fst (stmt loops bound acc fallback), bound)
  in
  fst (stmt init_loops init_bound (empty, []) code)

let computation_free_locals ?scope_retracts ?decide_where ?init_loops ~self code =
  fst (computation_free_locals_and_reads ?scope_retracts ?decide_where ?init_loops ~self code)

(* {!elide_unevaluated_operands} is applied to what is stored once the candidate is accepted
   (gh-ocannl-625). The legality walk judges the computation as captured: the elision changes what
   the table's readers see, not which candidates are accepted. This pass remains load-bearing even
   though [virtual_llc]'s [walk_scalar_operands] already elides decided [Where] arms and shut gates
   during capture (using the same precision-aware [preserves_elision_types] rule, so float-slot
   nested gates over [Where] elide in pass 1 and integer-slot ones stay aligned): (1) [Set_from_vec]
   producers are captured raw without walking their operands (gh-509 task 4), and (2) a shut gate
   whose operand is an [Arg1]/[Arg2] projection discarding an RNG conversion blocks pass 1 before
   [virtual_walk_scalar] strips the projection, after which this second pass elides the gate's
   operand.

   [capture_hit] (gh-ocannl-1514, gh-ocannl-1551) is an inherited read that the capture walk
   producing [top_llc] met in the candidate's own code and left un-inlined (see [virtual_llc]'s
   [capture]): such a capture is never stored. *)
let%diagn2_sexp check_and_store_virtual (optim_ctx : optimize_ctx)
    ~(capture_hit : capture_hit option) ~guarded ~in_scan ~enclosing ~enclosing_locals traced
    static_indices top_llc =
  let exception Non_virtual of string in
  let statics_set = Indexing.statics_set static_indices in
  let at_idcs = ref None in
  let has_setter = ref false in
  let top_tn = traced.tn in
  let check_idcs loop_ranges indices =
    (match !at_idcs with
    | None -> at_idcs := Some indices
    | Some at ->
        if not @@ [%equal: Indexing.Index_vec.t] at indices then
          raise @@ Non_virtual "4:lhs-idcs-differ");
    (* gh-133 Stage A: repeated non-static symbols (diagonal [i;i] / partially-diagonal [i;j;i]) and
       covered single-symbol affine positions are supported. gh-133 Stage B: multi-symbol affine
       positions ([stride*oh+kh], [K*i+k], triangular [(s1, s1+s2)]) are also supported, but only
       when the whole LHS index map is proven injective over the producer loop widths -- otherwise
       dropping the producer loops in [inline_computation] would lose fold contributions. [Concat]
       ([Non_virtual 52]) remains rejected. *)
    let symbol_range s = Map.find loop_ranges s |> Option.value ~default:1 in
    (* Non-static symbols per position; a position with more than one non-static affine symbol is
       only admissible when the whole vector is injective. *)
    let has_multi_affine = ref false in
    let syms =
      Indexing.Index_vec.fold indices
        ~init:(Set.empty (module Indexing.Symbol))
        ~f:(fun acc -> function
          | Indexing.Fixed_idx _ | Indexing.Sub_axis -> acc
          | Indexing.Iterator s -> if Set.mem statics_set s then acc else Set.add acc s
          | Indexing.Affine { symbols; offset = _ } ->
              let nonstatic =
                List.filter_map symbols ~f:(fun (_, s) ->
                    Option.some_if (not @@ Set.mem statics_set s) s)
              in
              (match nonstatic with [] | [ _ ] -> () | _ -> has_multi_affine := true);
              List.fold nonstatic ~init:acc ~f:Set.add
          | Indexing.Concat _syms ->
              (* Concat indices should be eliminated before virtualization *)
              raise @@ Non_virtual "52:concat-index")
    in
    let injective = lazy (Indexing.Index_vec.affine_injective ~symbol_range indices) in
    (* A multi-symbol affine position is sound to drop only if the LHS map is injective. *)
    if !has_multi_affine && not (Lazy.force injective) then
      raise @@ Non_virtual "51:affine-not-injective";
    (* Non-static symbols appearing in a bare [Iterator] position. [inline_computation]'s pass 1
       binds only such positions from the call args; pass 2 grounds any affine occurrence via
       [subst]. *)
    let iter_syms =
      Indexing.Index_vec.fold indices
        ~init:(Set.empty (module Indexing.Symbol))
        ~f:(fun acc -> function
          | Indexing.Iterator s when not @@ Set.mem statics_set s -> Set.add acc s | _ -> acc)
    in
    (* Coverage check (replaces the old uniqueness check): every non-static symbol used must be
       groundable by [inline_computation]. A symbol that appears in a bare [Iterator] position is
       bound from the call args; otherwise (a symbol that occurs only inside affine positions, Stage
       B) the whole map must be affine-injective so its symbols are pinned/solvable. Repeated
       [Iterator] positions are allowed and produce equality guards. [inline_computation]
       re-validates per call site, so over-accepting here only risks a later [Non_virtual 13] fall
       back to materialization. *)
    if (not (Lazy.force injective)) && not (Set.is_subset syms ~of_:iter_syms) then
      raise @@ Non_virtual "5:index-not-groundable"
  in
  (* A sibling tensor's access is fine as long as its indices are bound within the candidate's
     computation; only an escaping (unbound) non-static symbol disqualifies (see #134). gh-133 Stage
     B: inspect symbols hidden inside [Affine]/[Concat] too, not just bare [Iterator], so the
     relaxed affine path cannot admit an escaping symbol concealed in an affine index. *)
  let in_env_dom (ctx : Access_fold.context) s =
    Set.mem statics_set s
    || List.exists ctx.loops ~f:(fun (b : Access_fold.binder) -> Indexing.equal_symbol b.index s)
  in
  let check_sibling_escaping ?skip_axis ~ctx ~code idcs =
    Indexing.Index_vec.iteri idcs ~f:(fun i idx ->
        if not (Option.exists skip_axis ~f:(Int.equal i)) then
          List.iter (Indexing.symbols_of_index idx) ~f:(fun s ->
              if not (in_env_dom ctx s) then (
                [%log2
                  "INFO: Inlining candidate has an escaping variable",
                  (idx : Indexing.axis_index),
                  (top_llc : t)];
                raise @@ Non_virtual code)))
  in
  (* gh-ocannl-1628, gh-ocannl-2536: the legality walk runs on {!Access_fold} with
     {!Access_fold.structural} (every operand, dead loops, scope bodies; pre-order hooks preserve
     first-refusal provenance order), matching exhaustively on {!classify_statement} with no
     fail-open wildcard. *)
  let check_legality llc =
    let open Access_fold in
    let statement ctx () stmt =
      (match classify_statement stmt with
      | Scan ->
          (* gh-ocannl-696: a scan anywhere in the captured computation refuses the candidate.
             Writing the candidate inside it is the obvious case -- cell [i]'s value depends on the
             whole prefix through state the index does not parameterize, so replaying instance [i]
             cannot reproduce it -- but a scan that feeds the candidate through a scope local is the
             same recurrence one level down, and a sibling scan is dropped by the inline filter,
             which cannot keep it without re-minting its carried locals per replay. One verdict for
             the three, decided where the computation is captured. *)
          raise @@ Non_virtual "148:scan-recurrence"
      | Zero_write tn -> if Tn.equal tn top_tn then has_setter := true
      | Indexed_write (tn, idcs) ->
          if Tn.equal tn top_tn then (
            check_idcs (binder_widths ctx) idcs;
            has_setter := true)
          else check_sibling_escaping ~ctx ~code:"7:sibling-escaping-write-index" idcs
      (* #296, revised for gh-ocannl-483: this arm is LIVE, not defensive. Within [optimize_proc]
         nothing reaches it -- [hoist_cross_statement_cse] is the only pass here that mints
         [Declare_local] and it runs last, whereas capture happens during [virtual_llc] -- but the
         algebraic rewrite tier runs BEFORE [Low_level.optimize] ([Assignments.lower] calls
         [Rewrites.apply]), and [Online_softmax.hoist] declares its cached probability cell this way
         beside the statement consuming it, so with [online_softmax] on (the [approximate] profile)
         a candidate captured around one is refused here. The same pass's other [Declare_local], in
         [emit_normalizer]'s scan body, does not reach this arm: an enclosing [Scan_loop] is refused
         as 148 first. What is refused is the constructor, not that pass -- any hoisted local in the
         captured nest does it ([row_hoisted_local] in
         test/operations/virtual_rejection_boundary.ml). It also still guards a hoisted program
         re-entering virtualization. *)
      | Local_decl -> raise @@ Non_virtual "19:declare-local"
      | Opaque_effect -> raise @@ Non_virtual "8:staged-compilation"
      (* A barrier is an opaque effect: a computation containing one cannot be inlined/recomputed.
         Defensive: schedule transforms run after virtualization, so this should be unreachable. *)
      | Sync_effect -> raise @@ Non_virtual "141:workgroup-barrier"
      (* Cooperative statements are barrier-strength opaque effects; defensive like the barrier. *)
      | Cooperative_write _ -> raise @@ Non_virtual "143:tile-mma"
      (* gh-466: a dynamically-indexed write is never a definite write of a virtual candidate.
         Defensive: [rewrite_one_hot_reductions] runs after virtualization. *)
      | Dynamic_write _ -> raise @@ Non_virtual "144:dynamic-write"
      (* Conservative in v1: a guarded computation is not inlined (a conditional write is not a
         definite write, so recomputing it at the read site could read an unset scope). This arm
         sees guards INTERIOR to the captured subtree; a guard ENCLOSING it is reported by the
         caller via [~guarded] (gh-651). Reachable pre-virtualization: [Assignments.to_low_level]
         emits interval guards for clamped-window pooling (gh-504) and extent guards for symbolic
         extents (gh-490), besides the launch-extent guards introduced at backend-compile time. *)
      | Guard -> raise @@ Non_virtual "142:guarded-computation"
      | Local_write | Benign | Structural -> ());
      Continue ()
    in
    let scalar ctx () llsc =
      (match llsc with
      | Get (tn, idcs) | Get_merge_buffer (tn, idcs) ->
          if Tn.equal tn top_tn then check_idcs (binder_widths ctx) idcs
          else check_sibling_escaping ~ctx ~code:"9:sibling-escaping-read-index" idcs
      | Get_dynamic { tn; idcs; dyn_axis; _ } ->
          (* gh-ocannl-1628: a dynamic gather's static coordinates ([i <> dyn_axis]) are rendered at
             the replay site like [Get], so an escaping loop symbol there would become unbound (e.g.
             under a width-1 enclosing loop exempt from rule 147); [Access_fold] descends into
             [dyn_value] next. A gather of the candidate itself never matches its static write
             position ([4:lhs-idcs-differ]). *)
          if Tn.equal tn top_tn then raise @@ Non_virtual "4:lhs-idcs-differ"
          else
            check_sibling_escaping ~skip_axis:dyn_axis ~ctx ~code:"9:sibling-escaping-read-index"
              idcs
      | Embed_index idx ->
          List.iter (Indexing.symbols_of_index idx) ~f:(fun s ->
              if not (in_env_dom ctx s) then (
                [%log2
                  "Inlining candidate has an escaping variable",
                  (s : Indexing.symbol),
                  (top_llc : t)];
                raise @@ Non_virtual "10:escaping-index-symbol"))
      | _ -> ());
      Continue ()
    in
    fold ~policy:structural ~hooks:{ (hooks ()) with statement; scalar } ~init:() llc
  in
  try
    if Tn.Placements.known_non_virtual optim_ctx.placements traced.tn then
      raise @@ Non_virtual "11:already-non-virtual";
    (* gh-ocannl-1514, gh-ocannl-1551: the capture met, in the candidate's own code, an inherited
       read that refuses the routine where it executes, in an arm the template cannot decide (its
       write-index loops are opaque to the capture). The candidate materializes instead, and the
       emit walk -- which holds those loops' extents -- decides the arm: a dead one is skipped
       there, a live one raises the read's own rejection as before. A node already committed virtual
       has no such fallback, so it keeps that rejection rather than a provenance collision; the one
       scratch read such a node's store may carry -- one this routine covers, whose replays are
       judged wherever they land ([refuse_uncovered_local_reads], gh-ocannl-1646) -- is never
       recorded as a hit ([virtual_llc]'s [carried_local_read], gh-ocannl-1645). *)
    Option.iter capture_hit ~f:(fun hit ->
        if Tn.Placements.known_virtual optim_ctx.placements traced.tn then
          raise @@ Utils.User_error (capture_hit_rejection hit);
        match hit with
        | Capture_reads_merge _ -> raise @@ Non_virtual "154:capture-reads-merge"
        | Capture_reads_local _ -> raise @@ Non_virtual "155:capture-reads-local"
        | Capture_read_uninlinable _ -> raise @@ Non_virtual "156:capture-read-uninlinable"
        | Capture_cyclic_replay _ -> raise @@ Non_virtual "164:capture-cyclic-replay"
        | Capture_mid_write_read _ -> raise @@ Non_virtual "165:capture-mid-write-read");
    (* gh-651: the candidate's whole nest sits inside an enclosing [If], which is NOT part of
       [top_llc] — the walk below would never see it, and the stored computation would replay
       unguarded at every read site. Same verdict as the interior-guard arm, decided here because
       only the caller knows the context the subtree was captured from. *)
    if guarded then raise @@ Non_virtual "142:guarded-computation";
    (* gh-ocannl-696: the candidate's setter sits inside a [Scan_loop], which is outside [top_llc]
       like an enclosing guard, so only the caller can report it. Same verdict as a scan met inside
       the nest by the walk above. *)
    if in_scan then raise @@ Non_virtual "148:scan-recurrence";
    check_legality top_llc;
    (* gh-ocannl-2551: block-scoped locals declared in an enclosing [For_loop]/[If]/[Scan_loop] are
       never in scope outside that block. Check only [top_tn]'s retained statements (via
       [computation_free_locals]) so a discarded sibling setter in a shared loop referencing an
       enclosing local does not falsely reject a valid virtual candidate. Routine-level
       [Declare_local]s referenced directly or transitively by an observable output are instead
       caught by [materialize_observable_readers] ([replay_reads_local]) at the end of
       [virtual_llc], where final retained-dependency chains are known. *)
    (if not (Set.is_empty enclosing_locals) then
       let scope_retracts tn =
         (not (Tn.equal tn top_tn)) && scope_retracts_to_buffer optim_ctx.placements tn
       in
       if
         Set.exists
           (computation_free_locals ~scope_retracts ~self:top_tn top_llc)
           ~f:(Set.mem enclosing_locals)
       then raise @@ Non_virtual "19:declare-local");
    if not !has_setter then raise @@ Non_virtual "12:no-setter";
    (* gh-651 (loop half): an enclosing [For_loop] whose symbol the candidate's index map does not
       mention replays the whole captured nest into the SAME cells — it is a reduction/repetition
       loop, and it is outside [top_llc], so inlining would replay the setter once instead of
       [width] times. [virtual_llc] captures at the outermost loop whose symbol occurs in the
       candidate's indices, so a reduction loop BELOW that point does ride along inside [top_llc]
       (the ordinary [x[t] += a[s]] shape, whose cost the [max_inline_reduction] cap governs); one
       ABOVE it does not. Symbol-free maps instead capture at the outermost enclosing loop
       (gh-ocannl-2149), keeping every repetition. Only widths above 1 matter: replaying a
       single-iteration loop once is exact. *)
    List.iter enclosing ~f:(fun (s, (from_, to_)) ->
        let width = to_ - from_ + 1 in
        if
          width > 1
          && not
               (Option.exists !at_idcs
                  ~f:(Indexing.Index_vec.exists ~f:(axis_index_mentions_symbol s)))
        then raise @@ Non_virtual "147:enclosing-repetition-loop");
    let current_computations =
      Map.find optim_ctx.computations traced.tn |> Option.value ~default:[]
    in
    let stored =
      elide_unevaluated_operands static_indices
        ~opaque:(fun s ->
          Option.exists !at_idcs ~f:(Indexing.Index_vec.exists ~f:(axis_index_mentions_symbol s)))
        top_llc
    in
    {
      optim_ctx with
      computations =
        Map.set optim_ctx.computations ~key:traced.tn
          ~data:(supersede ~self:traced.tn (!at_idcs, stored) current_computations);
    }
  with Non_virtual i -> (
    match Tn.Placements.get optim_ctx.placements traced.tn with
    | Some (Virtual, decided_by) ->
        raise (Utils.User_error (virtual_unstorable_rejection traced.tn ~decided_by ~code:i))
    | _ ->
        Tn.Placements.update optim_ctx.placements traced.tn Never_virtual (Site i);
        optim_ctx)

(* Loop symbols a scalar expression's value depends on, syntactically, resolving scalar scope-locals
   through [locals] — accumulated per-scope-id assignment symbols (see {!scope_value_syms}). *)
let scalar_value_syms ~(locals : (int, Indexing.symbol list) Hashtbl.t) (llsc : scalar_t) :
    Indexing.symbol list =
  let idx_syms acc idx = List.rev_append (Indexing.symbols_of_index idx) acc in
  let rec scalar acc (sc : scalar_t) =
    match sc with
    | Local_scope { body; _ } -> body_acc acc body
    | Get_local id ->
        List.rev_append (Hashtbl.find locals id.scope_id |> Option.value ~default:[]) acc
    | Get_merge_buffer _ -> acc
    (* The dead operand of a projection is never evaluated (codegen renders only the used one). *)
    | Binop (Ops.Arg1, (a, _), _) -> scalar acc a
    | Binop (Ops.Arg2, _, (b, _)) -> scalar acc b
    | _ -> fold_scalar_children ~stmt:body_acc ~scalar ~idx:idx_syms ~init:acc sc
  and body_acc acc (llc : t) = fold_stmt_children ~stmt:body_acc ~scalar ~init:acc llc in
  List.rev (scalar [] llsc)

(* Fixpoint over statement-level [Set_local]s; [local_scopes = Skip] leaves scope-internal flow to
   [scalar_value_syms]. *)
let scope_value_syms (llc : t) : (int, Indexing.symbol list) Hashtbl.t =
  let locals = Hashtbl.create (module Int) in
  let changed = ref true in
  let record id llsc =
    let s = scalar_value_syms ~locals llsc in
    let old = Hashtbl.find locals id.scope_id |> Option.value ~default:[] in
    let merged = List.dedup_and_sort ~compare:Indexing.compare_symbol (s @ old) in
    if List.length merged > List.length old then (
      Hashtbl.set locals ~key:id.scope_id ~data:merged;
      changed := true)
  in
  let open Access_fold in
  let policy =
    {
      discarded_operands = Visit;
      gated_operands = Visit;
      dead_loops = Visit;
      local_scopes = Skip;
      guards = Ignore;
      scan_implicit = Visit;
    }
  in
  let hooks =
    {
      (hooks ()) with
      statement =
        (fun _ () stmt ->
          (match stmt with Set_local (id, llsc) -> record id llsc | _ -> ());
          Continue ());
    }
  in
  while !changed do
    changed := false;
    fold ~policy ~hooks ~init:() llc
  done;
  locals

(* gh-ocannl-1244: the write map a read of a [Set]-family right-hand side records as its
   [a_stmt_write] — the position the read-modify-write exemption ({!rmw_exempt}) compares it with. A
   dynamic slot ([Get_dynamic]'s / [Set_dynamic]'s [dyn_axis]) holds a [Fixed_idx 0] placeholder,
   not a position, so the two maps are comparable only when the dynamic coordinates agree: both
   static, or both dynamic along the same axis with structurally equal runtime values (the
   embedding-gradient accumulation [g[?(id); e] := g[?(id); e] + ...]). Otherwise the read is at no
   position the statement's write is known to share — a gather [tbl[?; e]] inside [Set tbl[0; e]]
   can name any row, a static [tbl[0; e]] inside a scatter [tbl[?; e]] need not be the scattered row
   — and it records none. *)
let stmt_write_for_read ?(stmt_write : (Indexing.Index_vec.t * (int * scalar_arg) option) option)
    (read_dyn : (int * scalar_arg) option) : Indexing.Index_vec.t option =
  Option.bind stmt_write ~f:(fun (map, write_dyn) ->
      match (write_dyn, read_dyn) with
      | None, None -> Some map
      | Some (w_axis, w_value), Some (r_axis, r_value)
        when w_axis = r_axis && equal_scalar_arg w_value r_value ->
          Some map
      | _ -> None)

let affine_relations (llc : t) : Tn.t Affine.access list * Tn.t Affine.statement_effect list =
  let affine_local (id : scope_id) = { Affine.local_tn = id.tn; local_id = id.scope_id } in
  let rec reads_tn uid (llsc : scalar_t) =
    match llsc with
    | Get (tn, _) -> tn.Tn.uid = uid
    | Get_dynamic { tn; _ } when tn.Tn.uid = uid -> true
    | Binop (op, (a, _), (b, _)) -> (
        (* The dead operand of a projection is never evaluated (codegen renders only the used one),
           per {!Ops.binop_conditionality}. A gated operand can still evaluate, so it counts. *)
        match Ops.binop_conditionality op with
        | Ops.Only_first -> reads_tn uid a
        | Ops.Only_second -> reads_tn uid b
        | Ops.Both_operands | Ops.Gated_second -> reads_tn uid a || reads_tn uid b)
    | _ -> exists_scalar_children ~stmt:(body_reads uid) ~scalar:(reads_tn uid) llsc
  and body_reads uid (llc : t) =
    exists_stmt_children ~stmt:(body_reads uid) ~scalar:(reads_tn uid) llc
  in
  let acc = ref [] in
  let effs = ref [] in
  let add_effect ~loops ~path ~guarded ?(gated = false) kind =
    effs :=
      {
        Affine.e_kind = kind;
        e_loops = loops;
        e_guarded = guarded;
        e_gated = gated;
        e_path = List.rev path;
      }
      :: !effs
  in
  let add ~loops ~path ~guarded ?(gated = false) ?dyn_axis ?(whole = false) ?(vec_len = 0)
      ?(rmw = false) ?(val_syms = []) ?stmt_write ~write tn map =
    acc :=
      {
        Affine.a_tn = tn;
        a_map = map;
        a_write = write;
        a_dyn_axis = dyn_axis;
        a_whole = whole;
        a_vec_last = vec_len > 0;
        a_vec_len = vec_len;
        a_guarded = guarded;
        a_gated = gated;
        a_rmw = rmw;
        a_val_syms = val_syms;
        a_stmt_write = stmt_write;
        a_loops = loops;
        a_path = List.rev path;
      }
      :: !acc
  in
  let local_syms = lazy (scope_value_syms llc) in
  let scalar_syms llsc = scalar_value_syms ~locals:(Lazy.force local_syms) llsc in
  (* [stmt_write] threads the enclosing [Set]-family statement's write map through its right-hand
     side, and only there: [If] conditions and [Set_local] pass [None], and a [Local_scope] body's
     statements establish their own (its reads are subordinate to the inner setters, not to the
     statement the scope is inlined into). It travels with the write's dynamic coordinate
     ([Set_dynamic]'s axis and value; [None] for a static write), because a dynamic slot of either
     map holds a placeholder, not a position: a read records the write map ([a_stmt_write]) only
     when its own dynamic coordinate agrees with the write's ({!stmt_write_for_read},
     gh-ocannl-1244). *)
  let rec code ?(arm = false) ~loops ~path ~guarded (llc : t) =
    (* gh-561: paths gain an intra-statement component at each statement the traversal descends into
       — [Cond]/[Body] for [If], [Rhs]/[Write] for the [Set] family — so lexicographic path order is
       program order within a statement too: a guarded body's write no longer shares its condition's
       path, and a statement's write orders after its right-hand side (including [Local_scope]
       bodies inlined there, which used to need a prefix-exclusion rule in
       [Affine.read_covered_before]). Each statement's scalar tree carries an evaluation-position
       counter ([arg_c], shared across [Set_dynamic]'s dynamic index and value): every [Local_scope]
       occurrence extends the path with a distinct [Arg] component, so sibling scope bodies inlined
       into one statement never interleave their interior components — and [path_before]
       deliberately does not order across sibling [Arg]s. *)
    let arg_c = ref 0 in
    let stmt_effect kind = add_effect ~loops ~path:(Affine.Write :: path) ~guarded kind in
    match llc with
    | Noop | Comment _ -> ()
    | Staged_compilation _ -> stmt_effect Affine.Staged
    | Workgroup_barrier -> stmt_effect Affine.Barrier
    | Declare_local { id; _ } -> stmt_effect (Affine.Local_declare (affine_local id))
    | Seq _ ->
        List.iteri (flat_lines [ llc ]) ~f:(fun k stmt ->
            code ~arm ~loops ~path:(Affine.Stmt k :: path) ~guarded stmt)
    | For_loop { index; from_; to_; body; _ } ->
        code ~arm ~loops:(Affine.Loop_chain.enter_exn loops index (from_, to_)) ~path ~guarded body
    | Scan_loop { index; from_; to_; carried; body; _ } ->
        (* gh-ocannl-696: the carried declarations and inits are statement [0] of the construct (for
           each carried entry: [Declare_local prev], [Declare_local next], [Set_local (prev, init)],
           gh-ocannl-2872), and the body is statement [1] -- so every declaration and init read
           orders before every body access, and the scan index bounds the body like a loop index.
           gh-ocannl-1016: the carried state's rotations are statement [2], one [Set_local]-shaped
           position each, run per iteration (under the scan index). *)
        List.iteri carried ~f:(fun j c ->
            let base = Affine.Stmt j :: Affine.Stmt 0 :: path in
            add_effect ~loops
              ~path:(Affine.Write :: Affine.Stmt 0 :: base)
              ~guarded
              (Affine.Local_declare (affine_local c.prev));
            add_effect ~loops
              ~path:(Affine.Write :: Affine.Stmt 1 :: base)
              ~guarded
              (Affine.Local_declare (affine_local c.next));
            let init_path = Affine.Stmt 2 :: base in
            scalar ~loops ~path:(Affine.Rhs :: init_path) ~guarded ~gated:arm ~arm ~arg_c
              ?stmt_write:None c.init;
            add_effect ~loops ~path:(Affine.Write :: init_path) ~guarded
              (Affine.Local_write (affine_local c.prev)));
        let loops = Affine.Loop_chain.enter_exn loops index (from_, to_) in
        code ~arm ~loops ~path:(Affine.Stmt 1 :: path) ~guarded body;
        List.iteri carried ~f:(fun j c ->
            let path = Affine.Stmt j :: Affine.Stmt 2 :: path in
            add_effect ~loops ~path:(Affine.Rhs :: path) ~guarded ~gated:arm
              (Affine.Local_read (affine_local c.next));
            add_effect ~loops ~path:(Affine.Write :: path) ~guarded
              (Affine.Local_write (affine_local c.prev)))
    | If { cond = c, _; body } ->
        scalar ~loops ~path:(Affine.Cond :: path) ~guarded ~gated:arm ~arm ~arg_c ?stmt_write:None c;
        code ~arm ~loops ~path:(Affine.Body :: path) ~guarded:true body
    | Zero_out tn ->
        add ~loops ~path:(Affine.Write :: path) ~guarded ~whole:true ~write:true tn
          Indexing.Index_vec.empty
    | Set { tn; idcs; llsc; _ } ->
        scalar ~loops ~path:(Affine.Rhs :: path) ~guarded ~gated:arm ~arm ~arg_c
          ~stmt_write:(idcs, None) llsc;
        add ~loops ~path:(Affine.Write :: path) ~guarded ~rmw:(reads_tn tn.Tn.uid llsc)
          ~val_syms:(scalar_syms llsc) ~write:true tn idcs
    | Set_dynamic { tn; idcs; dyn_axis; dyn_value = (v, _) as dyn_value; llsc; _ } ->
        let stmt_write = (idcs, Some (dyn_axis, dyn_value)) in
        scalar ~loops ~path:(Affine.Rhs :: path) ~guarded ~gated:arm ~arm ~arg_c ~stmt_write v;
        scalar ~loops ~path:(Affine.Rhs :: path) ~guarded ~gated:arm ~arm ~arg_c ~stmt_write llsc;
        add ~loops ~path:(Affine.Write :: path) ~guarded ~dyn_axis
          ~rmw:(reads_tn tn.Tn.uid llsc || reads_tn tn.Tn.uid v)
          ~val_syms:(scalar_syms v @ scalar_syms llsc)
          ~write:true tn idcs
    | Set_from_vec { tn; idcs; length; arg = a, _; _ } ->
        scalar ~loops ~path:(Affine.Rhs :: path) ~guarded ~gated:arm ~arm ~arg_c
          ~stmt_write:(idcs, None) a;
        add ~loops ~path:(Affine.Write :: path) ~guarded ~vec_len:length ~rmw:(reads_tn tn.Tn.uid a)
          ~val_syms:(scalar_syms a) ~write:true tn idcs
    | Set_local (id, llsc) ->
        scalar ~loops ~path:(Affine.Rhs :: path) ~guarded ~gated:arm ~arm ~arg_c ?stmt_write:None
          llsc;
        stmt_effect (Affine.Local_write (affine_local id))
    | Tile_mma { fallback; _ } ->
        code ~arm ~loops ~path ~guarded fallback;
        stmt_effect Affine.Mma
  (* Thread [gated] and [arm] separately so descending into a [Local_scope] body resets [gated] to
     [arm] while leaving [arm] sticky across nested expressions. *)
  and scalar ?(arm = false) ~loops ~path ~guarded ~gated ~arg_c ?stmt_write (llsc : scalar_t) =
    let operand kind sub =
      match kind with
      | `Always -> scalar ~arm ~loops ~path ~guarded ~gated ~arg_c ?stmt_write sub
      | `Gated -> scalar ~arm ~loops ~path ~guarded ~gated:true ~arg_c ?stmt_write sub
      | `Arm -> scalar ~arm:true ~loops ~path ~guarded ~gated:true ~arg_c ?stmt_write sub
      | `Discarded -> ()
    in
    match llsc with
    | Local_scope { id; body; _ } ->
        let k = !arg_c in
        Int.incr arg_c;
        let path = Affine.Arg k :: path in
        add_effect ~loops ~path ~guarded Affine.Scope_body;
        add_effect ~loops ~path ~guarded (Affine.Local_declare (affine_local id));
        code ~arm ~loops ~path ~guarded body
    | Get_merge_buffer (tn, _) -> add_effect ~loops ~path ~guarded ~gated (Affine.Merge_read tn)
    | Get_local id -> add_effect ~loops ~path ~guarded ~gated (Affine.Local_read (affine_local id))
    | Constant _ | Constant_bits _ | Embed_index _ -> ()
    | Get (tn, idcs) ->
        add ~loops ~path ~guarded ~gated
          ?stmt_write:(stmt_write_for_read ?stmt_write None)
          ~write:false tn idcs
    | Get_dynamic { tn; idcs; dyn_axis; dyn_value = (v, _) as dyn_value; _ } ->
        add ~loops ~path ~guarded ~gated ~dyn_axis
          ?stmt_write:(stmt_write_for_read ?stmt_write (Some (dyn_axis, dyn_value)))
          ~write:false tn idcs;
        operand `Always v
    | Ternop (op, (a, _), (b, _), (c, _)) ->
        let arms =
          match Ops.ternop_conditionality op with
          | Ops.All_three -> `Always
          | Ops.Cond_and_one_arm -> `Arm
        in
        operand `Always a;
        operand arms b;
        operand arms c
    | Binop (op, (a, _), (b, _)) -> (
        (* The dead operand of a projection is never evaluated (codegen renders only the used one),
           so it contributes no access; a gated operand can evaluate, and these accesses are the
           guards-taken upper bound, marked [a_gated] — both per {!Ops.binop_conditionality}. *)
        match Ops.binop_conditionality op with
        | Ops.Only_first -> operand `Always a
        | Ops.Only_second -> operand `Always b
        | Ops.Both_operands ->
            operand `Always a;
            operand `Always b
        | Ops.Gated_second ->
            operand `Always a;
            operand `Gated b)
    | Round_read (r, _) -> operand `Always (scalar_of_read r)
    | Unop (_, (a, _)) -> operand `Always a
  in
  code ~loops:Affine.Loop_chain.empty ~path:[] ~guarded:false llc;
  (List.rev !acc, List.rev !effs)

type local_binders = Indexing.Symbol.t Hash_set.t Hashtbl.M(Scope_id).t

let local_binders_of_effects (effects : Tn.t Affine.statement_effect list) : local_binders =
  let tbl = Hashtbl.create (module Scope_id) in
  List.iter effects ~f:(fun (e : _ Affine.statement_effect) ->
      match e.Affine.e_kind with
      | Affine.Local_declare { local_tn; local_id } ->
          let id = { tn = local_tn; scope_id = local_id } in
          let syms =
            Hashtbl.find_or_add tbl id ~default:(fun () -> Hash_set.create (module Indexing.Symbol))
          in
          List.iter (Affine.Loop_chain.to_alist e.Affine.e_loops) ~f:(fun (sym, _) ->
              Hash_set.add syms sym)
      | Affine.Local_write _ | Affine.Local_read _ | Affine.Scope_body | Affine.Merge_read _
      | Affine.Barrier | Affine.Staged | Affine.Mma ->
          ());
  tbl

let local_bound_in_loop (binders : local_binders) ~(loop_index : Indexing.symbol) (id : scope_id) :
    bool =
  match Hashtbl.find binders id with Some syms -> Hash_set.mem syms loop_index | None -> false

let affine_accesses (llc : t) : Tn.t Affine.access list = fst (affine_relations llc)

(* Whether the computation stored for [self] would replay a merge-buffer read when inlined: a
   shared-loop stored body carries SIBLING setters that [inline_computation] filters out, so only
   [self]'s own setters' right-hand sides (and shared control scalars — [If] conditions — which
   inlining keeps) can taint (review round 6). The body is the one [check_and_store_virtual] stored,
   with the operands that never evaluate elided there (gh-ocannl-625), so a merge read in an arm its
   condition never selects is gone before this scan, and before [record_spliced_reads] walks its
   instantiation. *)
let computation_reads_merge ~self code =
  (* gh-ocannl-1016: a query over the body's relations — a live merge-buffer read that no sibling
     setter's statement encloses ({!Affine.within_statement}: its right-hand side, [Local_scope]
     bodies inlined there included). *)
  let accs, effs = affine_relations code in
  let sibling_writes =
    List.filter_map accs ~f:(fun (a : _ Affine.access) ->
        Option.some_if (a.a_write && (not a.a_whole) && not (Tn.equal a.a_tn self)) a.a_path)
  in
  List.exists effs ~f:(fun (e : _ Affine.statement_effect) ->
      match e.e_kind with
      | Affine.Merge_read _ ->
          Affine.loops_live e.e_loops
          && not
               (List.exists sibling_writes ~f:(fun write -> Affine.within_statement ~write e.e_path))
      | Affine.Local_write _ | Affine.Local_read _ | Affine.Local_declare _ | Affine.Scope_body
      | Affine.Barrier | Affine.Staged | Affine.Mma ->
          false)

type replay_facts = {
  replay_reads : Set.M(Tn).t;
  replay_merge_reads : bool;
  replay_free_symbols : Set.M(Indexing.Symbol).t;
}

(* gh-ocannl-777: what one replay of a stored computation of [self] touches, for
   [Context.observability]. The statements kept are exactly the ones [instantiate_computations]'
   [loop_proc] keeps -- loops (a dead one replays nothing), [self]'s own setters, scope-local
   assignments -- and the sibling setters of a shared-loop body it drops are dropped here too, so a
   read or a launch symbol only a sibling uses cannot refuse the node. Every operand is visited: the
   stored body already had its never-evaluated operands elided ({!elide_unevaluated_operands}), and
   an observation needs every node the replay may load, not the cost collector's wider arm. A free
   symbol is an index symbol no enclosing loop of the replayed code binds: a static (launch) index
   of the routine that stored the computation. The match arms are exhaustive on purpose, so a new
   constructor has to decide what a replay of it reads. *)
let collect_replay_facts ~scope_retracts ~(self : Tn.t) (code : t) : replay_facts =
  let reads = ref (Set.empty (module Tn)) in
  let merge = ref false in
  let free = ref (Set.empty (module Indexing.Symbol)) in
  let note_symbol bound s = if not (Set.mem bound s) then free := Set.add !free s in
  let note_index bound idx = List.iter (Indexing.symbols_of_index idx) ~f:(note_symbol bound) in
  let note_read tn = if not (Tn.equal tn self) then reads := Set.add !reads tn in
  let rec scalar bound (llsc : scalar_t) =
    match llsc with
    | Local_scope { id; body; orig_indices; mint = _ } ->
        Indexing.Index_vec.iter orig_indices ~f:(note_index bound);
        if scope_retracts id.tn then note_read id.tn else stmt bound body
    | Get_local _ | Constant _ | Constant_bits _ -> ()
    | Get (tn, idcs) ->
        note_read tn;
        Indexing.Index_vec.iter idcs ~f:(note_index bound)
    | Get_dynamic { tn; idcs; dyn_axis = _; dyn_value = v, _ } ->
        note_read tn;
        Indexing.Index_vec.iter idcs ~f:(note_index bound);
        scalar bound v
    | Get_merge_buffer (_, idcs) ->
        merge := true;
        Indexing.Index_vec.iter idcs ~f:(note_index bound)
    | Embed_index idx -> note_index bound idx
    | Ternop (_, (a, _), (b, _), (c, _)) ->
        scalar bound a;
        scalar bound b;
        scalar bound c
    | Binop (_, (a, _), (b, _)) ->
        scalar bound a;
        scalar bound b
    | Round_read (r, _) -> scalar bound (scalar_of_read r)
    | Unop (_, (a, _)) -> scalar bound a
  and stmt bound (code : t) =
    match code with
    | Noop | Comment _ | Staged_compilation _ | Declare_local _ | Workgroup_barrier -> ()
    | Seq (a, b) ->
        stmt bound a;
        stmt bound b
    | For_loop { from_; to_; _ } when to_ < from_ -> ()
    | For_loop { index; body; _ } -> stmt (Set.add bound index) body
    | Scan_loop { from_; to_; _ } when to_ < from_ -> ()
    | Scan_loop { index; carried; body; _ } ->
        List.iter carried ~f:(fun c -> scalar bound c.init);
        stmt (Set.add bound index) body
    | Zero_out _ -> ()
    | Set { tn; idcs; llsc; debug = _ } ->
        if Tn.equal tn self then (
          Indexing.Index_vec.iter idcs ~f:(note_index bound);
          scalar bound llsc)
    | Set_dynamic { tn; idcs; dyn_axis = _; dyn_value = v, _; llsc; _ } ->
        if Tn.equal tn self then (
          Indexing.Index_vec.iter idcs ~f:(note_index bound);
          scalar bound v;
          scalar bound llsc)
    | Set_from_vec { tn; idcs; length = _; vec_unop = _; arg = a, _; debug = _ } ->
        if Tn.equal tn self then (
          Indexing.Index_vec.iter idcs ~f:(note_index bound);
          scalar bound a)
    | Set_local (_, llsc) -> scalar bound llsc
    | If { cond = c, _; body } ->
        scalar bound c;
        stmt bound body
    | Tile_mma { fallback; _ } -> stmt bound fallback
  in
  stmt (Set.empty (module Indexing.Symbol)) code;
  { replay_reads = !reads; replay_merge_reads = !merge; replay_free_symbols = !free }

let replay_facts ?placements ~self code =
  let scope_retracts tn =
    Option.exists placements ~f:(fun plc -> scope_retracts_to_buffer plc tn)
  in
  let facts = collect_replay_facts ~scope_retracts ~self code in
  { facts with replay_merge_reads = facts.replay_merge_reads || computation_reads_merge ~self code }

(* gh-466, gh-ocannl-2827: the one owner of "does this code read or write [tn]", descending into
   [Local_scope] bodies and [Get_dynamic] index values. [merge_buffer]: whether a merge-buffer read
   counts, which names [tn] but reads a separate staging buffer, not [tn]'s own cells. *)
let rec scalar_mentions_tn ~merge_buffer (tn : Tn.t) (llsc : scalar_t) : bool =
  match llsc with
  | Get (g, _) -> Tn.equal g tn
  | Get_merge_buffer (g, _) -> merge_buffer && Tn.equal g tn
  | Get_dynamic { tn = g; _ } when Tn.equal g tn -> true
  | _ ->
      exists_scalar_children
        ~stmt:(code_mentions_tn ~merge_buffer tn)
        ~scalar:(scalar_mentions_tn ~merge_buffer tn)
        llsc

and code_mentions_tn ~merge_buffer (tn : Tn.t) (llc : t) : bool =
  match llc with
  | Zero_out g -> Tn.equal g tn
  | (Set { tn = g; _ } | Set_dynamic { tn = g; _ } | Set_from_vec { tn = g; _ }) when Tn.equal g tn
    ->
      true
  | Tile_mma { d = d_tn, _; a = a_tn, _; b = b_tn, _; _ }
    when Tn.equal d_tn tn || Tn.equal a_tn tn || Tn.equal b_tn tn ->
      true
  | _ ->
      exists_stmt_children
        ~stmt:(code_mentions_tn ~merge_buffer tn)
        ~scalar:(scalar_mentions_tn ~merge_buffer tn)
        llc

(* Whether a scalar reads the scope local [id], descending into nested scope bodies — certifies that
   an update's contribution or unwrapped selector index is free of the local it updates (the
   scope-local counterpart of {!scalar_mentions_tn} [~merge_buffer:false]). *)
let rec scalar_reads_scope ~id (s : scalar_t) =
  match s with
  | Get_local id' -> Scope_id.equal id id'
  | _ -> exists_scalar_children ~stmt:(code_reads_scope ~id) ~scalar:(scalar_reads_scope ~id) s

and code_reads_scope ~id (llc : t) =
  match llc with
  | Scan_loop { carried; _ } when List.exists carried ~f:(fun c -> Scope_id.equal id c.next) -> true
  (* [exists_stmt_children] enters [Tile_mma]'s [fallback]: that is what a backend without an MMA
     hook executes, so a local it reads is read. *)
  | _ -> exists_stmt_children ~stmt:(code_reads_scope ~id) ~scalar:(scalar_reads_scope ~id) llc

(* The instantiation half of [inline_computation] (gh-ocannl-1011): [computations] (a
   stored-template list, newest first) replayed at [call_args] as the body of the scope [id], or the
   rejection code of the read site. Loop symbols it keeps come from [fresh_symbol]. It reads
   [placements] and writes none: the lane-extract form returns its counter beside the body, which
   must be materialized wherever the body is kept ({!pin_lane_extract_counter}). Given a
   [fresh_symbol] that does not draw on [Indexing.get_symbol], it touches nothing the lineage or the
   generated code's numbering can observe. [call_range s] is the inclusive [(from_, to_)] range of a
   call-site symbol [s] -- the bounds of the read site's loop binding it -- or [None] where unknown
   (a static index, a symbol no loop of the read site binds): a range must contain every value [s]
   takes at the read, and only ever licenses a binding (gh-ocannl-1896), so [None] is always
   sound. *)
type instantiation = {
  body : t;
  counter : Tn.t option;
      (** The lane-extract form's counter, which must be materialized wherever [body] is kept
          ({!pin_lane_extract_counter}). *)
  active : Set.M(Int).t;
      (** The positions (oldest first) of the index-carrying components [body] replays, which a walk
          following a chain of replays tests for a re-entered component. The lane-extract form
          replays one value stream for every component, so it reports the sentinel [{-1}], which no
          component position equals but any other lane-extract replay of the node intersects. *)
}

type instantiation_rejection =
  | Call_site_index_mismatch
  | Empty_inlined_body
  | Vector_setter_unsupported
  | Lane_extract_layout
  | Lane_extract_counter
  | Scan_at_inline
  | Guard_fallback_unproven
  | Accumulation_without_init
  | Guard_bound_overflow

type set_from_vec_def = {
  idcs : Indexing.Index_vec.t;
  vec_unop : Ops.vec_unop;
  arg_scalar : scalar_t;
}

(* gh-509 task 4: locate a packed-uniform producer ([Set_from_vec]) writing [self]. *)
let find_set_from_vec_def ~self (computations : (Indexing.Index_vec.t option * t) list) :
    set_from_vec_def option =
  List.find_map computations ~f:(fun (_, def) ->
      fold_statement_positions ~init:None def ~statement:(fun _ found stmt ->
          if Option.is_some found then Access_fold.Prune found
          else
            match stmt with
            | Set_from_vec { tn; idcs; length = _; vec_unop; arg = arg_scalar, _; debug = _ }
              when Tn.equal tn self ->
                Prune (Some { idcs; vec_unop; arg_scalar })
            | Scan_loop _ | If _ -> Prune None
            | _ -> Continue None))

(* gh-509 task 4: a packed-uniform producer ([Set_from_vec]) is inlined via the lane-extract scalar
   form [vec_convert(counter[flat / lanes]).v[flat mod lanes]], where [flat] is the read cell's flat
   offset -- bitwise-identical to the vectorized stores (the lane builtins index the same converted
   block). The value stream depends only on the element index, so a single builder serves every
   peeled computation (interior and tail write the same stream). The counter is read at a
   runtime-computed block index ([Get_dynamic]), so it is returned for the caller to commit to a
   materialized placement; its own (inlineable) chain stays virtual inside its setter. Reads
   [placements] and writes none. *)
let instantiate_lane_extract ~(placements : Tn.Placements.t)
    ~(static_indices : Set.M(Indexing.Symbol).t) ~id ~(self : Tn.t)
    (call_args : Indexing.Index_vec.t) ({ idcs; vec_unop; arg_scalar } : set_from_vec_def) :
    (instantiation, instantiation_rejection) Result.t =
  let exception Lane_rejected of instantiation_rejection in
  try
    (* [Set_from_vec] assumes an unpadded dense target; lowering rejects padded targets, re-check
       defensively (the flat-offset arithmetic below would be wrong under padding). *)
    (match Tn.get_padding self with
    | None -> ()
    | Some (pads, _) when Array.for_all pads ~f:(fun p -> p.Ops.left = 0 && p.Ops.right = 0) -> ()
    | Some _ -> raise @@ Lane_rejected Lane_extract_layout);
    let prec = Lazy.force self.Tn.storage_prec in
    let lanes = Ops.vec_unop_lanes prec in
    let dims = Lazy.force self.Tn.dims in
    (* Flat row-major offset of an index vector over [dims], as affine terms plus a constant. *)
    let flat_of arr =
      if Indexing.Index_vec.length arr <> Array.length dims then
        raise @@ Lane_rejected Lane_extract_layout;
      let module C = Indexing.Checked.Int in
      let exact = function Some v -> v | None -> raise @@ Lane_rejected Lane_extract_layout in
      let terms = ref [] and offset = ref 0 and stride = ref 1 in
      for i = Indexing.Index_vec.length arr - 1 downto 0 do
        (match Indexing.terms_of_index (Indexing.Index_vec.get arr i) with
        | Indexing.Terms (ts, o) ->
            offset := exact (Option.bind (C.mul o !stride) ~f:(C.add !offset));
            List.iter ts ~f:(fun (c, s) -> terms := (exact (C.mul c !stride), s) :: !terms)
        | Indexing.Flattened -> ()
        | Indexing.Concatenated -> raise @@ Lane_rejected Lane_extract_layout);
        stride := exact (C.mul !stride dims.(i))
      done;
      (exact (Indexing.coalesce_affine_terms_opt !terms), !offset)
    in
    (* The producer's flat store offset must be [lanes * counter_iterator] (a single-block target
       collapses to a constant 0: its dim-1 counter axis has no iterator in the projections). *)
    let ctr_sym =
      match flat_of idcs with
      | [], 0 -> None
      | [ (c, s) ], 0 when c = lanes -> Some s
      | _ -> raise @@ Lane_rejected Lane_extract_layout
    in
    let flat_idx =
      match flat_of call_args with
      | [], offset -> Indexing.Fixed_idx offset
      | terms, offset -> Indexing.affine ~symbols:terms ~offset
    in
    let iprec = Ops.index_prec () in
    let flat_sc = Embed_index flat_idx in
    let lanes_sc = Embed_index (Indexing.Fixed_idx lanes) in
    let mentions_nonstatic = Indexing.mentions_nonstatic ~statics:static_indices in
    let ctr, ctr_read =
      match arg_scalar with
      | Get (ctr, ctr_idcs) ->
          (* The counter is about to gain a dynamically-indexed read, which recomputation cannot
             serve: it must stay materialized. Bail out (keeping the uniform result materialized, as
             before gh-509 task 4) if the counter's placement is already committed the other way. *)
          (match Tn.Placements.get placements ctr with
          | Some ((Virtual | Effectively_constant), _) ->
              raise @@ Lane_rejected Lane_extract_counter
          | _ -> ());
          let ctr_read =
            match ctr_sym with
            | None ->
                (* Single-block target: the counter read is at static indices; keep the plain [Get]
                   (cleanup commits the surviving read to [Never_virtual]). *)
                if Indexing.Index_vec.exists ctr_idcs ~f:mentions_nonstatic then
                  raise @@ Lane_rejected Lane_extract_counter;
                Get (ctr, ctr_idcs)
            | Some c ->
                let dyn_positions =
                  Indexing.Index_vec.foldi ctr_idcs ~init:[] ~f:(fun i acc idx ->
                      match idx with
                      | Indexing.Iterator s when Indexing.equal_symbol s c -> i :: acc
                      | idx when mentions_nonstatic idx -> -1 :: acc
                      | _ -> acc)
                  |> List.rev
                in
                let dyn_axis =
                  match dyn_positions with
                  | [ i ] when i >= 0 -> i
                  | _ -> raise @@ Lane_rejected Lane_extract_counter
                in
                let idcs' = Indexing.Index_vec.with_axis ctr_idcs dyn_axis (Indexing.Fixed_idx 0) in
                let block_sc = Binop (Ops.Div, (flat_sc, iprec), (lanes_sc, iprec)) in
                Get_dynamic { tn = ctr; idcs = idcs'; dyn_axis; dyn_value = (block_sc, iprec) }
          in
          (ctr, ctr_read)
      | _ ->
          (* Argument is not a plain counter read (e.g. the counter chain was materialized away or
             the computation is exotic); keep the vector store materialized. *)
          raise @@ Lane_rejected Vector_setter_unsupported
    in
    let lane_sc =
      match ctr_sym with
      | None -> flat_sc (* Single block: [flat < lanes] already. *)
      | Some _ -> Binop (Ops.Mod, (flat_sc, iprec), (lanes_sc, iprec))
    in
    let lane_op =
      match vec_unop with Ops.Uint4x32_to_prec_uniform -> Ops.Uint4x32_to_prec_uniform_lane
    in
    let body =
      Set_local (id, Binop (lane_op, (ctr_read, scalar_precision ctr_read), (lane_sc, iprec)))
    in
    Ok { body; counter = Some ctr; active = Set.singleton (module Int) (-1) }
  with Lane_rejected rej -> Error rej

(* What a computation does to [self], in statement order: [true] for a read of it, which the replay
   turns into a read of the shared local, [false] for a store reading none. Each [Set] is one entry
   -- a store that reads the node reads first -- and a dead loop replays nothing. A computation's
   writes all share one index vector ([4:lhs-idcs-differ]), and a read of the node there is at that
   vector, so a read names the cell of the store it stands in. *)
let self_accesses ~self def =
  (* Not a merge-buffer read: the replay keeps that one, and it holds no previous cell. *)
  let reads_cell = scalar_mentions_tn ~merge_buffer:false self in
  List.rev
    (fold_statement_positions ~init:[] def ~statement:(fun _ acc stmt ->
         match stmt with
         | For_loop { from_; to_; _ } when to_ < from_ -> Access_fold.Prune acc
         | If _ -> Prune acc
         | Set { tn; llsc; _ } when Tn.equal tn self -> Continue (reads_cell llsc :: acc)
         | Set_local (_, llsc) when reads_cell llsc -> Continue (true :: acc)
         | _ -> Continue acc))

type template_facts = {
  static_indices : Set.M(Indexing.Symbol).t;
  has_zero_init : bool;
  set_computation_count : int;
  literal_table : bool;
  fallback_defined : bool Lazy.t;
}
(** Pure facts derived once over a node's stored template list before per-component solving. *)

(* gh-133 Stage A, gh-ocannl-1735, gh-ocannl-1795: derive the template-wide facts shared by every
   component of [self] -- whether a [Zero_out] initializes the shared local, how many index-carrying
   [Set] components exist, whether the node is a literal table, and (lazily) whether the replay's
   fallback value is proven defined ([has_zero_init || union_covers]).

   A guard's else-branch reads [Get_local id] -- the zero/init local produced by a [Zero_out]
   computation. Without one, the guarded update starts from an explicit [0.] init, which is the
   materialized value only where some write overwrites it: the components together covering the node
   ([union_covers]), or -- for a node [decide_placements] decides -- the coverage rule, which
   materializes a node read where its writes do not reach. A node that skipped that rule
   ([coverage_exempt]) is held to [fallback_defined] (gh-ocannl-1897).

   Why [union_covers] defines the replay's fallback, in any component order: at an in-bounds read
   cell [r] some component writes [r], every component's guard is exact, and the replay applies the
   components oldest first over one shared local -- so it applies exactly the writes the
   materialized program applies to [r], in its order, and a component that does not write [r] leaves
   the local as it was. The init a guard falls back on before the first write to [r] is overwritten
   by that write -- provided that write stores without reading the node. A first write that
   ACCUMULATES reads the cell's entry value: an input by the read-before-write rule for a node
   [decide_placements] decides, and nothing the replay has for a coverage-exempt node, where it
   would build on the init (gh-ocannl-1954). So on such a node only the PLAIN PREFIX proves: the
   components, oldest first, ahead of the first one reading the node. If they cover it, every cell
   is defined before any accumulation replays -- the update of an inherited virtual, a non-zero
   neutral's fill ahead of its reduction. A component that reads the node ends the prefix even where
   it stores first, the conservative direction. A [Zero_out] proves regardless, since the
   materialized cell starts from that zero too.

   A literal table is excluded from [union_covers] and from disjoint-component omission: a
   host-constant node ([Tn.known_host_constant]), or one every setter of which stores a constant --
   the in-kernel spelling of a [Tensor.ndarray] / [Tensor.term_init] literal ([Constant_fill],
   gh-ocannl-633), one component per cell. Replaying a table at a symbolic read costs a guard per
   cell, and dissolving its buffer would hide a later host write ([Context.set_values]) from the
   reads it feeds, or turn a parameter's initial values into code; a multi-cell table read off its
   own cell stays a buffer read, refused as [13] as before. *)
let collect_template_facts ~coverage_exempt ~(self : Tn.t)
    ~(static_indices : Set.M(Indexing.Symbol).t)
    (computations : (Indexing.Index_vec.t option * t) list) : template_facts =
  let has_zero_init =
    List.exists computations ~f:(fun (_, def) ->
        fold_statement_positions ~init:false def ~statement:(fun _ found stmt ->
            if found then Access_fold.Prune true
            else
              match stmt with
              | Zero_out tn when Tn.equal tn self -> Prune true
              | If _ -> Prune false
              | _ -> Continue false))
  in
  (* For Block/Concat virtual nodes with multiple Set computations (each writing a distinct slice),
     a single init local is shared across all component computations so that each guarded update
     sees the preceding component's value via [Get_local id] rather than a per-component reset to 0.
     [None] entries are [Zero_out] computations and are excluded from the count. *)
  let set_computation_count =
    List.count computations ~f:(fun (def_args, _) -> Option.is_some def_args)
  in
  let literal_table =
    Tn.known_host_constant self
    ||
    let constant_stores def =
      fold_statement_positions ~init:true def ~statement:(fun _ ok stmt ->
          if not ok then Access_fold.Prune false
          else
            match stmt with
            | Set { tn; llsc = Constant _ | Constant_bits _; _ } when Tn.equal tn self ->
                Continue true
            | Set { tn; _ } when Tn.equal tn self -> Prune false
            | Scan_loop _ | If _ -> Prune true
            | _ -> Continue true)
    in
    set_computation_count > 1
    && List.for_all computations ~f:(fun (def_args, def) ->
        Option.is_none def_args || constant_stores def)
  in
  (* Each setter of [self] reached through loops alone, none of them dead, writes the box its view
     spans over those loops. A component holds no guard ([check_and_store_virtual] refuses an [If]
     as [142]) and no scan ([148]), so such a setter executes once per iteration of its loops.
     Static symbols have no range here and so prove nothing -- the conservative direction. The union
     includes the component a guard is built for: cell-by-cell writers cover the node only
     together. *)
  let union_covers =
    lazy
      ((not literal_table)
      &&
      let dims = Lazy.force self.Tn.dims in
      let writes acc def =
        fold_statement_positions ~init:acc def ~statement:(fun ctx acc stmt ->
            match stmt with
            | For_loop { from_; to_; _ } when to_ < from_ -> Access_fold.Prune acc
            | Scan_loop _ | If _ -> Prune acc
            | Set { tn; idcs; _ } when Tn.equal tn self ->
                let range s =
                  List.find_map ctx.loops ~f:(fun (b : Access_fold.binder) ->
                      Option.some_if (Indexing.equal_symbol b.index s) (b.from_, b.to_))
                in
                Continue ((range, Affine.view ~dims idcs) :: acc)
            | _ -> Continue acc)
      in
      let reads_self (_, def) = List.exists (self_accesses ~self def) ~f:Fn.id in
      let proving =
        if coverage_exempt then List.take_while (List.rev computations) ~f:(Fn.non reads_self)
        else computations
      in
      Affine.union_covers_box
        (List.fold proving ~init:[] ~f:(fun acc (def_args, def) ->
             if Option.is_some def_args then writes acc def else acc)))
  in
  let fallback_defined = lazy (has_zero_init || Lazy.force union_covers) in
  { static_indices; has_zero_init; set_computation_count; literal_table; fallback_defined }

(* One substitution step: replace env-bound symbols, folding nested affine/fixed contributions.
   Every image left has an affine decomposition, so [None] means coefficient or offset overflow;
   callers decline the inlining rather than substituting a wrapped index. *)
let subst_index_step (env : Indexing.axis_index Map.M(Indexing.Symbol).t)
    (idx : Indexing.axis_index) : Indexing.axis_index option =
  match idx with
  | Indexing.Iterator s when Map.mem env s -> Some (Map.find_exn env s)
  | Indexing.Affine _ ->
      let image s =
        match Map.find env s with
        (* A term bound to a [Sub_axis] contributes neither a term nor an offset. *)
        | Some Indexing.Sub_axis -> Some (Indexing.Fixed_idx 0)
        | Some (Indexing.Concat _) ->
            (* Concat should not appear in affine substitution *)
            failwith "BUG: Concat in affine substitution not supported"
        | image -> image
      in
      Indexing.subst_affine image idx
  | idx -> Some idx

(* gh-133 Stage B: a solved producer symbol can be bound to an affine expression that still mentions
   other producer symbols (e.g. [wh := t - 2*oh] when [oh]'s loop is kept). Those inner symbols are
   themselves env-bound (to a freshened loop variable), so substitution must be applied transitively
   to a fixpoint. Bindings are acyclic and finite, so this terminates. *)
let rec subst_index_fixpoint env idx =
  match subst_index_step env idx with
  | None -> None
  | Some stepped ->
      if Indexing.equal_axis_index stepped idx then Some stepped
      else subst_index_fixpoint env stepped

type range_guard = {
  unit_coeff : int;
  rest : Indexing.axis_index;
  rhs : Indexing.axis_index;
  bounds : int * int;
      (** Inclusive [(from_, to_)] bounds of the solved producer symbol's loop (gh-ocannl-2867). *)
}
(** A range constraint on a solved producer symbol: for [unit_coeff = +1],
    [rest + lo <= rhs < rest + hi + 1]; for [unit_coeff = -1], [rhs + lo <= rest < rhs + hi + 1]. *)

type binding_solution = {
  def_args : Indexing.Index_vec.t;
      (** Layout-normalized producer index vector, aligned position-for-position with [call_args].
      *)
  call_args : Indexing.Index_vec.t;
      (** Layout-normalized call-site index vector, aligned position-for-position with [def_args].
      *)
  env : Indexing.axis_index Map.M(Indexing.Symbol).t;
  bound_pos : bool array;
      (** [bound_pos.(i)] marks positions that define bindings (no consistency guard for them). *)
  range_guards : range_guard list;
}

let same_coordinate_layout (a : Indexing.Index_vec.t) (b : Indexing.Index_vec.t) =
  Indexing.Index_vec.for_alli a ~f:(fun i lhs ->
      let is_sub = function Indexing.Sub_axis -> true | _ -> false in
      Bool.equal (is_sub lhs) (is_sub (Indexing.Index_vec.get b i)))

(* gh-ocannl-1795, gh-ocannl-1898: the producer and the read must index the node in the same
   coordinate layout -- a [Sub_axis] at the same positions on both sides. Every step below solves
   positions pairwise, which is sound only when position [i] names the same coordinate on both sides
   ({!Affine.view}): after a [Sub_axis] run the next component is a flattened index over the run's
   extent product, not its own axis's. Solved raw, a one-sided [Sub_axis] bound a producer symbol to
   the run placeholder, which the substitution carried into the replay's other reads, affine reads
   and guards -- each measured to miscompute (the [flattened_read_*] rows of
   [virtual_rejection_boundary]).

   So a mismatched pair is first re-expressed in its common frame ({!Affine.common_layout}): both
   sides coarsened to the grouping either needs, each coordinate written back as a [Sub_axis] run
   and its composed row-major index -- the same flat cells, now position for position the same
   coordinates. A flattened read of a per-axis producer [x[i; k]] becomes the producer position [K·i
   + k] against the read's [t], which unit solving serves under a range guard with the [i] loop
   kept; a per-axis read of a flattened producer binds the producer's flat symbol to [K·h + e]. The
   frame is never refined below a side's own grouping, so no flattened index is split into per-axis
   components: a multi-term match on the normalized form still has to pass the containment rule of
   [try_structural_match] (gh-ocannl-1896). Only a mismatched pair is normalized -- an agreeing
   pair's frames are already identical -- and the solving below runs on the normalized copies; the
   original [def_args] itself, which the replay's setters and self-reads are checked against, is
   untouched. A pair with no common frame (a map of another rank, a [Concat] component) is refused.
   With the layouts agreeing, no symbol is ever bound to [Sub_axis]: pass 1 binds to a call index
   that is not one, and the solving rounds bind to [Iterator]s and affine forms of the call's
   symbols.

   Coarsening also folds what a per-axis reading would have checked into one index: the producer
   [x[1; k]] becomes [K + k], so its [Fixed_idx] no longer meets [fixed_guardable], and a flattened
   producer's symbol binds with no per-axis proof that the read stays inside its loop. Their guards
   are answered as any guard is: by the coverage rule, or for a [coverage_exempt] node by
   [fallback_defined] (gh-ocannl-1897); a binding without a guard, by [needs_range_guard]. *)
let normalize_component_layout ~(self : Tn.t) (def_args : Indexing.Index_vec.t option)
    (call_args : Indexing.Index_vec.t) :
    (Indexing.Index_vec.t * Indexing.Index_vec.t, instantiation_rejection) Result.t =
  let def_args_arr = Option.value def_args ~default:Indexing.Index_vec.empty in
  let n = Indexing.Index_vec.length def_args_arr in
  if n > Indexing.Index_vec.length call_args then
    failwith
      (Stdlib.Format.asprintf
         "inline_computation: call_args too short, maybe stale optimization context? Tnode: %a #%d \
          n: %d"
         Tn.Debug_name.pp (Tn.debug_name self) self.Tn.id n);
  if same_coordinate_layout def_args_arr call_args then Ok (def_args_arr, call_args)
  else
    match Affine.common_layout ~dims:(Lazy.force self.Tn.dims) def_args_arr call_args with
    | Some (d, c) when same_coordinate_layout d c -> Ok (d, c)
    | _ -> Error Call_site_index_mismatch

(* Per-symbol inclusive loop bounds of this producer computation, as [(from_, to_)], for range
   guards on solved symbols. A loop need not start at 0 (gh-ocannl-1795): a guard over [0, width)
   would admit [0] and refuse [to_] of a [from_ = 1] loop. Storing inclusive bounds directly avoids
   computing [to_ - from_ + 1] (which wraps for spans past [max_int]) and keeps every loop in the
   map rather than falling back to the missing-symbol default [(0, 0)] (gh-ocannl-2867). *)
let producer_loop_ranges (def : t) : (int * int) Map.M(Indexing.Symbol).t =
  fold_statement_positions
    ~init:(Map.empty (module Indexing.Symbol))
    def
    ~statement:(fun _ acc stmt ->
      match stmt with
      | For_loop { index; from_; to_; _ } | Scan_loop { index; from_; to_; _ } ->
          Access_fold.Continue (Map.set acc ~key:index ~data:(from_, to_))
      | If _ -> Prune acc
      | _ -> Continue acc)

(* gh-133 Stage A/B: build the substitution environment, bound positions, and range guards for one
   component in several passes, so a producer index vector that repeats a non-static symbol
   (diagonal [i;i] / partially-diagonal [i;j;i]) does not crash on duplicate keys, and so
   multi-symbol affine positions (Stage B) can be solved. *)
let solve_component_bindings ~(facts : template_facts) ~(coverage_exempt : bool)
    ~(call_range : Indexing.symbol -> (int * int) option) ~(self : Tn.t)
    (def_args : Indexing.Index_vec.t option) (def : t) (call_args : Indexing.Index_vec.t) :
    (binding_solution, instantiation_rejection) Result.t =
  Result.map (normalize_component_layout ~self def_args call_args)
    ~f:(fun (def_args_arr, call_args) ->
      let canon = Indexing.affine_terms in
      let def_loop_ranges = producer_loop_ranges def in
      let symbol_range s = Map.find def_loop_ranges s |> Option.value ~default:(0, 0) in
      let n = Indexing.Index_vec.length def_args_arr in
      let bound_pos = Array.create ~len:n false in
      let env = ref (Map.empty (module Indexing.Symbol)) in
      let range_guards = ref [] in
      (* gh-ocannl-1953: whether a binding of producer symbol [s] to the call index [idx] takes a
         range guard. A binding replays the component at the iteration [idx] names, whether or not
         the producer's loop has one. In a multi-component replay the read ranges over the whole
         node, so it always may not (the pass-1 comment). With one component, that one iteration is
         the one writing the read cell only if the read stays inside the loop, and what proves that
         is the coverage rule -- every cell read is written, and a symbol pinned by its position has
         no other iteration to write it. The rule says nothing here in two cases: a [Zero_out]
         satisfies it at cells no iteration writes, where the unguarded replay ran the producer
         outside its loop ([x[s]] for [s] in 0..1, zeroed, read at [x[t]], gave [t + 1] where the
         zeros are), and a [coverage_exempt] node skipped it. Both take the guard, which on the
         exempt node then asks the fallback proof -- unless the read's own range ([call_range]) lies
         within the loop, where the guard could never be false. That is what keeps a read inside a
         partial exempt node servable; on a zeroed node the simplifier would fold such a guard
         against the read's loop anyway. An unknown range is not containment, so a static index
         takes the guard. *)
      let needs_range_guard s (idx : Indexing.axis_index) =
        let within_loop () =
          match (canon idx, Map.find def_loop_ranges s) with
          | Some (terms, offset), Some (from_, to_) -> (
              match Indexing.affine_range ~range:call_range (terms, offset) with
              | Bounded (lo, hi) -> from_ <= to_ && from_ <= lo && hi <= to_
              | Unbounded | Overflow -> false)
          | _ -> false
        in
        facts.set_computation_count > 1
        || ((facts.has_zero_init || coverage_exempt) && not (within_loop ()))
      in
      (* Pass 1: bind the first bare non-static [Iterator] occurrence of each symbol. For
         Block/Concat virtual nodes with multiple Set computations, also emit a range guard: the
         producer's loop covers [lo, lo + width) while the consumer iterates a wider range, so
         out-of-range consumer iterations must fall back to [Get_local id]. A single component can
         need one too ([needs_range_guard]). *)
      Indexing.Index_vec.iteri def_args_arr ~f:(fun i lhs_ind ->
          match lhs_ind with
          | Indexing.Iterator s when (not (Set.mem facts.static_indices s)) && not (Map.mem !env s)
            ->
              let call_i = Indexing.Index_vec.get call_args i in
              bound_pos.(i) <- true;
              env := Map.add_exn !env ~key:s ~data:call_i;
              if needs_range_guard s call_i then
                range_guards :=
                  {
                    unit_coeff = 1;
                    rest = Indexing.Fixed_idx 0;
                    rhs = call_i;
                    bounds = symbol_range s;
                  }
                  :: !range_guards
          | _ -> ());
      (* gh-133 Stage B: structural affine match -- producer [Σ cₖ·sₖ + off] read at a call-site
         affine with the same canonical (distinct) coefficient list and equal offset binds producer
         symbols pairwise to the call-site symbols, no inversion and no guard. *)
      let try_structural_match i lhs_ind =
        if bound_pos.(i) then false
        else
          match (lhs_ind, canon (Indexing.Index_vec.get call_args i)) with
          | Indexing.Affine { symbols = psyms; offset = poff }, Some (cterms, coff) when poff = coff
            ->
              let pterms = Indexing.coalesce_affine_terms psyms in
              let pcoeffs = List.map pterms ~f:fst in
              let ccoeffs = List.map cterms ~f:fst in
              let distinct l =
                List.length (List.dedup_and_sort ~compare:Int.compare l) = List.length l
              in
              let unbound (_, s) = (not (Set.mem facts.static_indices s)) && not (Map.mem !env s) in
              let call_symbol c = snd (List.find_exn cterms ~f:(fun (cc, _) -> cc = c)) in
              (* gh-ocannl-1896: the pairwise binding replays the producer at the iteration the
                 read's symbols name, and the store-time injectivity check (51) makes that iteration
                 the one writing the read cell exactly when it lies in the producer's loops. With
                 one term the position pins its symbol, so an iteration outside the loop names a
                 cell no iteration writes, which is the question [needs_range_guard] answers, as for
                 a pass-1 binding. With several, the read's symbols need not decompose a cell the
                 way the producer's loops do: [x[2u + v]] for [v] in 0..3 reads cell [2u + 2], which
                 the producer writes as [x[2s + t]] at [(u + 1, 0)], not at the [(u, 2)] the binding
                 replays -- a silent miscompute with one component, and with several the range guard
                 below would suppress a cell the component does write (gh-ocannl-1795). So a
                 multi-term match binds only where every call-site symbol's range lies within its
                 producer symbol's loop; otherwise the position is left to unit-coefficient solving,
                 which keeps a producer loop and guards the decomposition that holds. *)
              let within_producer_bounds () =
                List.for_all pterms ~f:(fun (c, ps) ->
                    match (call_range (call_symbol c), Map.find def_loop_ranges ps) with
                    | Some (lo, hi), Some (from_, to_) -> from_ <= to_ && from_ <= lo && hi <= to_
                    | _ -> false)
              in
              if
                (not (List.is_empty pterms))
                && List.for_all pterms ~f:unbound && distinct pcoeffs
                && List.equal Int.equal
                     (List.sort ~compare:Int.compare pcoeffs)
                     (List.sort ~compare:Int.compare ccoeffs)
                && (List.length pterms = 1 || within_producer_bounds ())
              then (
                List.iter pterms ~f:(fun (c, ps) ->
                    let cs = call_symbol c in
                    env := Map.set !env ~key:ps ~data:(Indexing.Iterator cs);
                    (* As for a pass-1 binding: in a multi-component replay the call-site symbol
                       ranges over the whole node, the producer's over its own loop, so the
                       component replays only where [cs] falls in that loop (Codex review of
                       gh-ocannl-1795's PR: [x[s + 1]] for [s] in 0..1, read at [x[t + 1]], wrote
                       cell 3 at [t = 2]), and a single component only where nothing proves the read
                       stays in it. *)
                    if needs_range_guard ps (Indexing.Iterator cs) then
                      range_guards :=
                        {
                          unit_coeff = 1;
                          rest = Indexing.Fixed_idx 0;
                          rhs = Indexing.Iterator cs;
                          bounds = symbol_range ps;
                        }
                        :: !range_guards);
                bound_pos.(i) <- true;
                true)
              else false
          | _ -> false
      in
      (* gh-133 Stage B: unit-coefficient solving -- after substituting already-bound symbols, if
         exactly one unbound producer symbol has coefficient ±1, bind it to the residual affine
         expression and emit a range guard. Other unbound symbols stay free; their producer loops
         are kept (and range-guarded indirectly via injectivity), guaranteeing exactly one matching
         iteration. *)
      let try_unit_solve i lhs_ind =
        if bound_pos.(i) then false
        else
          match lhs_ind with
          | Indexing.Affine { symbols; offset } -> (
              let terms = Indexing.coalesce_affine_terms symbols in
              let unbound =
                List.filter terms ~f:(fun (_, s) ->
                    (not (Set.mem facts.static_indices s)) && not (Map.mem !env s))
              in
              match List.filter unbound ~f:(fun (c, _) -> abs c = 1) with
              | [ (uc, us) ] -> (
                  let call_i = Indexing.Index_vec.get call_args i in
                  match canon call_i with
                  | None -> false
                  | Some (rterms, roff) -> (
                      (* us = uc * (rhs − offset − Σ_{other terms} c·s). uc = ±1 so uc⁻¹ = uc. Other
                         producer terms are left symbolic and resolved by [subst] (transitively). *)
                      let value_opt =
                        let ( let* ) x f = Option.bind x ~f in
                        let module C = Indexing.Checked.Int in
                        let* r_scaled =
                          List.map rterms ~f:(fun (rc, rs) ->
                              Option.map (C.mul uc rc) ~f:(fun c -> (c, rs)))
                          |> Option.all
                        in
                        let* neg_uc = C.neg uc in
                        let* o_scaled =
                          List.filter_map terms ~f:(fun (c, s) ->
                              if Indexing.equal_symbol s us then None
                              else Some (Option.map (C.mul neg_uc c) ~f:(fun c' -> (c', s))))
                          |> Option.all
                        in
                        let* diff = C.sub roff offset in
                        let* value_offset = C.mul uc diff in
                        Indexing.affine_opt ~symbols:(r_scaled @ o_scaled) ~offset:value_offset
                      in
                      match value_opt with
                      | None -> false
                      | Some value ->
                          env := Map.set !env ~key:us ~data:value;
                          (* Range guard [lo <= us <= hi] (emitted as [lo <= us < hi + 1]),
                             reformulated with NON-NEGATIVE operands so it is correct under unsigned
                             index precision (a negative [rhs - rest] would underflow): [rest :=
                             Σ_{s≠us} c·s + offset], [rhs := call index]. uc=+1 needs [rest + lo <=
                             rhs < rest + hi + 1]; uc=-1 needs [rhs + lo <= rest < rhs + hi + 1]. *)
                          let rest_axis =
                            Indexing.affine
                              ~symbols:
                                (List.filter terms ~f:(fun (_, s) ->
                                     not (Indexing.equal_symbol s us)))
                              ~offset
                          in
                          range_guards :=
                            {
                              unit_coeff = uc;
                              rest = rest_axis;
                              rhs = call_i;
                              bounds = symbol_range us;
                            }
                            :: !range_guards;
                          bound_pos.(i) <- true;
                          true))
              | _ -> false)
          | _ -> false
      in
      (* Run the Stage B binding rounds to a fixpoint, in pinning order (structural match before
         unit-coefficient solving). *)
      let progress = ref true in
      while !progress do
        progress := false;
        Indexing.Index_vec.iteri def_args_arr ~f:(fun i lhs_ind ->
            if (not bound_pos.(i)) && (try_structural_match i lhs_ind || try_unit_solve i lhs_ind)
            then progress := true)
      done;
      {
        def_args = def_args_arr;
        call_args;
        env = !env;
        bound_pos;
        range_guards = List.rev !range_guards;
      })

type guard_derivation =
  | Omitted_component
  | Component_guards of {
      eq_guards : (Indexing.axis_index * Indexing.axis_index) list;
      range_guards : range_guard list;
    }

(* Derive consistency (equality) guards for one component from its solved bindings, detect a
   disjoint component that never writes the read cell, and enforce the coverage-exempt fallback
   proof. Pure: reads [facts], [self.dims], and [solution]. *)
let derive_component_guards ~(facts : template_facts) ~(coverage_exempt : bool) ~(self : Tn.t)
    (solution : binding_solution) : (guard_derivation, instantiation_rejection) Result.t =
  let { def_args = def_args_arr; call_args; env; bound_pos; range_guards } = solution in
  let n = Indexing.Index_vec.length def_args_arr in
  (* gh-ocannl-1795: the disjointness test runs before the guard fold, so a position of an omitted
     component that would refuse cannot refuse the read site. The layouts agree (the gate above), so
     position [i] is the same coordinate on both sides and two different fixed values there are two
     different cells. A position resolving to a fixed value through a repeated symbol counts too. If
     every component is omitted, the read site is refused as [13] in assembly: no write reaches the
     cell it reads. *)
  let rec check_disjoint i =
    if i >= n then Ok false
    else if bound_pos.(i) then check_disjoint (i + 1)
    else
      match subst_index_fixpoint env (Indexing.Index_vec.get def_args_arr i) with
      | None -> Error Call_site_index_mismatch
      | Some (Indexing.Fixed_idx a) -> (
          match Indexing.Index_vec.get call_args i with
          | Indexing.Fixed_idx b when a <> b -> Ok true
          | _ -> check_disjoint (i + 1))
      | Some _ -> check_disjoint (i + 1)
  in
  let ( let* ) x f = Result.bind x ~f in
  let* omitted = if facts.literal_table then Ok false else check_disjoint 0 in
  if omitted then Ok Omitted_component
  else
    (* Remaining non-binding positions become consistency guards: [subst(producer_pos) = call_site].
       [Fixed_idx]/[Sub_axis] carry no symbol: a [Fixed_idx] position read at a symbolic index is
       guarded too, under a fallback proof ([fixed_guardable], gh-ocannl-1735); a static mismatch
       between two fixed cells omitted the component above, and a [Sub_axis] position equals its
       counterpart (the layout gate above). Guards are materialized at the [Set] node with the live
       (freshened) env. *)
    let depends_on_symbol = Indexing.mentions_nonstatic ~statics:facts.static_indices in
    (* gh-ocannl-1690: a coordinate of extent 1 has one cell, so a producer position [Fixed_idx 0]
       there addresses the same cell as every in-bounds symbolic call index -- typically a read
       through a one-iteration loop. The two forms are equal: no guard, no refusal. The extent is
       the COORDINATE's on both sides ([Affine.axis_extents]), not the axis's dim: after a
       [Sub_axis] run a component is a flattened index over the run's extent product, so
       [x[Sub_axis; t]] on dims [4; 1] reads four cells, and a [Fixed_idx 0] component there is a
       fixed-index guard's case ([fixed_guardable]). A [Fixed_idx] call index other than 0 would
       read out of bounds, and stays a mismatch. *)
    let unit_extent =
      lazy
        (let dims = Lazy.force self.Tn.dims in
         let def_ext = Affine.axis_extents ~dims def_args_arr
         and call_ext = Affine.axis_extents ~dims call_args in
         fun i -> i < Array.length dims && def_ext.(i) = 1 && call_ext.(i) = 1)
    in
    let same_unit_cell i (lhs_ind : Indexing.axis_index) (rhs_ind : Indexing.axis_index) =
      (match lhs_ind with Indexing.Fixed_idx 0 -> true | _ -> false)
      && (match rhs_ind with
        | Indexing.Iterator _ | Indexing.Affine _ -> true
        | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> false)
      && (Lazy.force unit_extent) i
    in
    (* gh-ocannl-1735: a producer position [Fixed_idx k] on a wider coordinate, read at a symbolic
       index, writes the read cell exactly when [k = index] -- the guard (index precision on the
       condition). Where it is false the component contributes nothing and the replay's shared local
       carries on, which is the materialized value only if that local is defined at the cell: a
       [Zero_out] of the node ([has_zero_init]) or the components together covering it
       ([union_covers], gh-ocannl-1795). Without either proof the position refuses as before -- it
       is not the guard's job to invent a value for a cell no write of the replay reaches. For a
       coverage-exempt node the shape is admitted here and the proof is asked once, of every guard,
       below (gh-ocannl-1897), so its refusal names the fallback rather than an index mismatch. *)
    let fixed_guardable (lhs_ind : Indexing.axis_index) (rhs_ind : Indexing.axis_index) =
      (match lhs_ind with Indexing.Fixed_idx _ -> true | _ -> false)
      && (match rhs_ind with
        | Indexing.Iterator _ | Indexing.Affine _ -> true
        | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> false)
      && (coverage_exempt || Lazy.force facts.fallback_defined)
    in
    let rec collect_eq_guards i acc =
      if i >= n then Ok (List.rev acc)
      else if bound_pos.(i) then collect_eq_guards (i + 1) acc
      else
        let lhs_ind = Indexing.Index_vec.get def_args_arr i in
        let rhs_ind = Indexing.Index_vec.get call_args i in
        match subst_index_fixpoint env lhs_ind with
        | None -> Error Call_site_index_mismatch
        | Some lhs' ->
            if Indexing.equal_axis_index lhs' rhs_ind || same_unit_cell i lhs_ind rhs_ind then
              collect_eq_guards (i + 1) acc
            else if depends_on_symbol lhs_ind || fixed_guardable lhs_ind rhs_ind then
              collect_eq_guards (i + 1) ((lhs_ind, rhs_ind) :: acc)
            else Error Call_site_index_mismatch
    in
    let* eq_guards = collect_eq_guards 0 [] in
    (* gh-ocannl-1897: where a guard is false the replay carries the shared local on, which is the
       materialized value only if some write defines it. For a node [decide_placements] decides, the
       coverage rule proves that of every cell the routine reads -- a node read where its writes do
       not reach owns a buffer instead -- so any guard is sound. A node that skipped the rule
       ([coverage_exempt]: declared virtual, or committed by an earlier routine of the lineage) has
       no such proof and no buffer to fall back to, so every guard on it -- equality from a repeated
       or unsolved symbol, range from a binding or a unit solve, fixed -- needs [fallback_defined]:
       without it the guard would read, at a cell no write reaches, the [0.] the replay invents
       ([needs_init]). Checked ahead of the init and after omission, so an omitted component still
       needs nothing. *)
    if
      coverage_exempt
      && (not (List.is_empty eq_guards && List.is_empty range_guards))
      && not (Lazy.force facts.fallback_defined)
    then Error Guard_fallback_unproven
    else Ok (Component_guards { eq_guards; range_guards })

type replayed_component = { body : t option; needs_init : bool }

(* Materialize equality and range guard conditions at a replayed [Set] node under the live
   (freshened) [env]. Index comparisons use index precision; an overflowing substitution declines
   with [Call_site_index_mismatch] and an overflowing range bound declines with
   [Guard_bound_overflow] rather than comparing against a wrapped host integer. *)
let materialize_guard_conds ~index_prec ~eq_guards ~range_guards env :
    (scalar_t list, instantiation_rejection) Result.t =
  let ( let* ) x f = Result.bind x ~f in
  let subst idx = Result.of_option (subst_index_fixpoint env idx) ~error:Call_site_index_mismatch in
  let exact opt = Result.of_option opt ~error:Guard_bound_overflow in
  (* gh-133 Stage A: consistency (equality) guards for repeated / covered single-symbol affine
     positions -- the substituted producer index must equal the call-site index. Indices are
     resolved with the live (freshened) env so kept-loop symbols match the loop body. Index
     comparison uses index precision (Cmpeq is homogeneous); the [Where] keeps value precision on
     its then/else arms. *)
  let* eq_conds =
    List.fold_result eq_guards ~init:[] ~f:(fun acc (lhs_ind, rhs_ind) ->
        let* lhs' = subst lhs_ind in
        Ok
          (Binop (Ops.Cmpeq, (Embed_index lhs', index_prec), (Embed_index rhs_ind, index_prec))
          :: acc))
    |> Result.map ~f:List.rev
  in
  (* gh-133 Stage B: range guards -- a unit-solved symbol's value must fall within its producer loop
     range [[lo, hi]] (emitted as [[lo, hi + 1)]). Compare [rest] and [rhs] without subtracting them
     (either can be negative after substitution); the loop's [lo] is added on the side that keeps
     every operand non-negative. uc=+1: [rest+lo <= rhs] & [rhs < rest+hi+1]; uc=-1: [rhs+lo <=
     rest] & [rest < rhs+hi+1] -- one canonical shape per role, a direct [Cmple] lower bound and a
     strict [Cmplt] upper bound. *)
  let add_offset (idx : Indexing.axis_index) d :
      (Indexing.axis_index, instantiation_rejection) Result.t =
    if d = 0 then Ok idx
    else
      match idx with
      | Indexing.Iterator s -> Ok (Indexing.affine ~symbols:[ (1, s) ] ~offset:d)
      | Indexing.Affine { symbols; offset } ->
          let* offset = exact (Indexing.Checked.Int.add offset d) in
          Ok (Indexing.affine ~symbols ~offset)
      | Indexing.Fixed_idx i ->
          let* i = exact (Indexing.Checked.Int.add i d) in
          Ok (Indexing.Fixed_idx i)
      | Indexing.Sub_axis | Indexing.Concat _ -> Ok idx
  in
  let cmp op a b = Binop (op, (Embed_index a, index_prec), (Embed_index b, index_prec)) in
  let le = cmp Ops.Cmple and lt = cmp Ops.Cmplt in
  let* range_conds =
    List.fold_result range_guards ~init:[]
      ~f:(fun acc { unit_coeff; rest = rest_axis; rhs = rhs_axis; bounds = lo, hi } ->
        let* rest = subst rest_axis in
        let* rhs = subst rhs_axis in
        let* end_ = exact (Indexing.Checked.Int.add hi 1) in
        let* lower, upper =
          if unit_coeff >= 0 then
            let* rest_lo = add_offset rest lo in
            let* rest_end = add_offset rest end_ in
            Ok (le rest_lo rhs, lt rhs rest_end)
          else
            let* rhs_lo = add_offset rhs lo in
            let* rhs_end = add_offset rhs end_ in
            Ok (le rhs_lo rest, lt rest rhs_end)
        in
        (* The scoped simplifier can make this pure 0/1 conjunction eager when the active index
           domain proves every comparison intermediate total. Otherwise retain short-circuit
           evaluation, including its bounded operation price. *)
        Ok (Binop (Ops.And, (lower, index_prec), (upper, index_prec)) :: acc))
    |> Result.map ~f:List.rev
  in
  Ok (eq_conds @ range_conds)

(* Replay one producer component into the scope [id]: elide env-bound loops and sibling stores,
   freshen kept loops via [fresh_symbol], substitute indices, and wrap [self]'s stores in the
   derived guards. *)
let replay_component ~(fresh_symbol : unit -> Indexing.symbol) ~(facts : template_facts) ~id
    ~(self : Tn.t) ~(def_args : Indexing.Index_vec.t option)
    ~(env : Indexing.axis_index Map.M(Indexing.Symbol).t)
    ~(eq_guards : (Indexing.axis_index * Indexing.axis_index) list)
    ~(range_guards : range_guard list) (def : t) :
    (replayed_component, instantiation_rejection) Result.t =
  let exception Replay_rejected of instantiation_rejection in
  let subst_exn env idx =
    match subst_index_fixpoint env idx with
    | Some idx -> idx
    | None -> raise @@ Replay_rejected Call_site_index_mismatch
  in
  (* Set when a guard is introduced but the producer emitted no [Zero_out]: an explicit init local
     is then prepended before the (possibly loop-nested) guarded updates. *)
  let needs_init = ref false in
  let rec loop env llc : t option =
    match llc with
    | Noop -> None
    | Seq _ ->
        let body = List.filter_map ~f:(loop env) @@ flat_lines [ llc ] in
        if List.is_empty body then None else Some (unflat_lines body)
    | For_loop { index; body; _ } when Map.mem env index -> loop env body
    | For_loop { from_; to_; _ } when to_ < from_ ->
        (* A dead loop replays zero times: drop it from the spliced body (review round 10) — it
           would otherwise RENDER in the consumer (renderers emit dead loops), and a merge read
           inside it would reference a parameter the consumer cannot declare. Mirrors the tracer's
           and the fan-in collector's dead-body skips. *)
        Some Noop
    | For_loop { index; from_; to_; body; axis } ->
        (* Freshen the binding. *)
        let fresh = fresh_symbol () in
        let env = Map.add_exn ~key:index ~data:(Indexing.Iterator fresh) env in
        Option.map ~f:(fun body : t -> For_loop { index = fresh; from_; to_; body; axis })
        @@ loop env body
    | Scan_loop _ ->
        (* gh-ocannl-696: a computation containing a scan never reaches storage
           ([check_and_store_virtual]'s [Non_virtual 148] on the scan itself), so this arm is a
           consumption-time backstop with the same verdict, never a silent drop: the filter cannot
           keep a scan without re-minting its carried locals per replay, and dropping one that feeds
           the value through a scope local would return the pre-scan value. Its own tag, not 148's:
           the provenance is what says which phase spoke, so should the store-time refusal ever
           lapse, a node refused here reads as a consumption-time refusal (gh-ocannl-1015). *)
        raise @@ Replay_rejected Scan_at_inline
    | Zero_out tn when Tn.equal tn self -> Some (Set_local (id, Constant 0.0))
    | Set { tn; idcs; llsc; debug = _ } when Tn.equal tn self ->
        assert ([%equal: Indexing.Index_vec.t option] (Some idcs) def_args);
        let inlined = loop_scalar env llsc in
        let value_prec = Lazy.force self.Tn.storage_prec in
        let index_prec = Ops.index_prec () in
        let conds =
          match materialize_guard_conds ~index_prec ~eq_guards ~range_guards env with
          | Ok conds -> conds
          | Error rej -> raise @@ Replay_rejected rej
        in
        (* Off-condition reads fall back to [Get_local id] -- the init local emitted by the
           producer's [Zero_out] ([has_zero_init]) or, when absent, the explicit init prepended in
           assembly. That init is overwritten at every cell the read reaches by the write the guard
           selects -- injectivity makes it exactly one iteration's -- because something proved every
           such cell written: the coverage rule for a node [decide_placements] decides,
           [fallback_defined] for a coverage-exempt one (the check after the guard fold), and for a
           fixed-index guard on any node [fixed_guardable]. *)
        if (not (List.is_empty conds)) && not facts.has_zero_init then needs_init := true;
        (* task-9658aac9: the then-arm [acc] structurally contains the producer read at the
           unit-solved index, so for a non-matching kept-loop iteration that index (hence the flat
           offset) can be out of range. A read in the arm's EXPRESSION is safe: every backend lowers
           [Where] to a C/CUDA/Metal ternary that short-circuits, so arithmetic execution never
           dereferences the discarded then-branch -- the cc backend's branchless value selects
           (gh-ocannl-1622) never take these index-only conditions ([speculable_select]). The one
           path that would dereference it unconditionally is debug value-logging, which is made safe
           by [C_syntax.debug_float]'s [Where] arm gating each branch read on its (negated)
           condition. Full structural soundness -- index clamping or an IR branch so the discarded
           read is never even constructed -- is deferred until an eager/predicated backend that
           evaluates both [Where] arms actually lands.

           A read inside a [Local_scope] of the arm is protected too: codegen emits the scope's body
           under the [Where]'s condition ([C_syntax.pp_local_defs], gh-ocannl-2145), where it once
           ran ahead of the statement for every iteration the guard rejects (gh-ocannl-2077: a
           producer reading a virtual reduction, replayed past its writes, read its input megabytes
           outside the node). *)
        let guarded =
          List.fold conds ~init:inlined ~f:(fun acc cond ->
              Ternop (Ops.Where, (cond, index_prec), (acc, value_prec), (Get_local id, value_prec)))
        in
        Some (Set_local (id, guarded))
    | Set_from_vec { tn; idcs; length = _; vec_unop = _; arg = _; debug = _ } when Tn.equal tn self
      ->
        assert ([%equal: Indexing.Index_vec.t option] (Some idcs) def_args);
        (* Unreachable since gh-509 task 4: computations containing a [Set_from_vec] setter of this
           node are diverted to [instantiate_lane_extract] before the generic path. *)
        raise @@ Replay_rejected Vector_setter_unsupported
    | Zero_out _ -> None
    | Set _ -> None
    | Set_from_vec _ -> None
    | Set_local (id, llsc) -> Some (Set_local (id, loop_scalar env llsc))
    | Declare_local _ -> None
    | Comment _ -> Some llc
    | Staged_compilation _ -> Some llc
    (* Unreachable: [check_and_store_virtual] rejects computations containing barriers, cooperative
       tile statements, guarded statements, and (gh-466) dynamic scatters. *)
    | If _ | Workgroup_barrier | Tile_mma _ | Set_dynamic _ -> assert false
  and loop_read env (r : read) : read =
    match r with
    | Read_get (tn, indices) when Tn.equal tn self ->
        assert ([%equal: Indexing.Index_vec.t option] (Some indices) def_args);
        Read_local id
    | _ ->
        map_read_children
          ~stmt:(fun body -> Option.value_exn ~here:[%here] @@ loop env body)
          ~scalar:(loop_scalar env) ~read:(loop_read env) ~idx:(subst_exn env) r
  and loop_scalar env llsc : scalar_t =
    match llsc with
    | Get (tn, indices) when Tn.equal tn self ->
        assert ([%equal: Indexing.Index_vec.t option] (Some indices) def_args);
        Get_local id
    | _ ->
        (* gh-ocannl-2052: the map freshens nested scopes left to right, in program order. *)
        map_scalar_children
          ~stmt:(fun body -> Option.value_exn ~here:[%here] @@ loop env body)
          ~scalar:(loop_scalar env) ~read:(loop_read env) ~idx:(subst_exn env) llsc
  in
  try
    match loop env def with
    | Some body -> Ok { body = Some body; needs_init = !needs_init }
    | None -> Ok { body = None; needs_init = false }
  with Replay_rejected rej -> Error rej

type component_outcome =
  | Component_omitted
  | Component_replayed of {
      position : int;
      has_def_args : bool;
      opening : bool option;
      body : t option;
      needs_init : bool;
    }

(* Assemble oldest-first per-component replay outcomes into the final {!instantiation}: refuse
   uninitialized accumulation on a coverage-exempt node, refuse an empty replay, prepend one shared
   zero-init local when guarded updates lack a [Zero_out], and collect the active component
   positions. Pure. *)
let assemble_instantiation ~(coverage_exempt : bool) ~id (facts : template_facts)
    (outcomes : component_outcome list) : (instantiation, instantiation_rejection) Result.t =
  let first_opening =
    List.find_map outcomes ~f:(function
      | Component_replayed { opening; _ } -> opening
      | Component_omitted -> None)
  in
  (* gh-ocannl-1954: no guard is left to ask about, but a coverage-exempt node's first replayed
     access may still read the cell's entry value, which is nothing the replay holds: no init is
     prepended without a guard, so the read was an undeclared local and a backend compile failure. A
     [Zero_out] defines it, and so does a store opening the replay. *)
  if coverage_exempt && (not facts.has_zero_init) && Option.value ~default:false first_opening then
    Error Accumulation_without_init
  else
    let body =
      List.filter_map outcomes ~f:(function
        | Component_replayed { body; _ } -> body
        | Component_omitted -> None)
    in
    let omitted_any =
      List.exists outcomes ~f:(function Component_omitted -> true | Component_replayed _ -> false)
    in
    if List.is_empty body && omitted_any then Error Call_site_index_mismatch
    else if List.is_empty body then Error Empty_inlined_body
    else
      let global_needs_init =
        List.exists outcomes ~f:(function
          | Component_replayed { needs_init; _ } -> needs_init
          | Component_omitted -> false)
      in
      let active =
        List.fold outcomes
          ~init:(Set.empty (module Int))
          ~f:(fun acc -> function
            | Component_replayed { position; has_def_args = true; body = Some _; _ } ->
                Set.add acc position
            | _ -> acc)
      in
      (* Prepend a single init local when any component computation has guards but the producer has
         no [Zero_out] to supply the initial value. For multi-computation nodes (Block/Concat) this
         emits exactly one reset rather than one per component, so each component's guarded update
         sees the preceding component's value via [Get_local id] rather than 0. *)
      let body =
        if global_needs_init && not facts.has_zero_init then Set_local (id, Constant 0.0) :: body
        else body
      in
      Ok { body = unflat_lines body; counter = None; active }

let instantiate_computations ~(fresh_symbol : unit -> Indexing.symbol)
    ~(placements : Tn.Placements.t) ~(call_range : Indexing.symbol -> (int * int) option)
    ~(coverage_exempt : bool) ~id (self : Tn.t)
    (computations : (Indexing.Index_vec.t option * t) list)
    (static_indices : Indexing.static_symbol list) (call_args : Indexing.Index_vec.t) :
    (instantiation, string) Result.t =
  let exception Non_virtual of string in
  (* Mint every Consumption rejection code in one place inside [instantiate_computations] so
     [provenance_tag_inventory] attributes the phase cleanly and no code is minted in two
     functions. *)
  let reject = function
    | Call_site_index_mismatch -> raise @@ Non_virtual "13:call-site-index-mismatch"
    | Empty_inlined_body -> raise @@ Non_virtual "14:empty-inlined-body"
    | Vector_setter_unsupported -> raise @@ Non_virtual "140:vector-setter-unsupported"
    | Lane_extract_layout -> raise @@ Non_virtual "145:lane-extract-layout"
    | Lane_extract_counter -> raise @@ Non_virtual "146:lane-extract-counter"
    | Scan_at_inline -> raise @@ Non_virtual "149:scan-at-inline"
    | Guard_fallback_unproven -> raise @@ Non_virtual "157:guard-fallback-unproven"
    | Accumulation_without_init -> raise @@ Non_virtual "158:accumulation-without-init"
    | Guard_bound_overflow -> raise @@ Non_virtual "166:guard-bound-overflow"
  in
  let ( let* ) x f = Result.bind x ~f in
  let static_indices = Indexing.statics_set static_indices in
  let result =
    match find_set_from_vec_def ~self computations with
    | Some def -> instantiate_lane_extract ~placements ~static_indices ~id ~self call_args def
    | None ->
        let facts = collect_template_facts ~coverage_exempt ~self ~static_indices computations in
        let n_comps = List.length computations in
        (* Replay components newest first (matching [computations]' storage order and preserving
           freshened symbol numbering), consing outcomes into oldest-first order for assembly. *)
        let rec instantiate_components idx acc = function
          | [] -> Ok acc
          | (def_args, def) :: rest ->
              let* solution =
                solve_component_bindings ~facts ~coverage_exempt ~call_range ~self def_args def
                  call_args
              in
              let* derived = derive_component_guards ~facts ~coverage_exempt ~self solution in
              let* outcome =
                match derived with
                | Omitted_component -> Ok Component_omitted
                | Component_guards { eq_guards; range_guards } ->
                    let opening = List.hd (self_accesses ~self def) in
                    let* { body; needs_init } =
                      replay_component ~fresh_symbol ~facts ~id ~self ~def_args ~env:solution.env
                        ~eq_guards ~range_guards def
                    in
                    Ok
                      (Component_replayed
                         {
                           position = n_comps - 1 - idx;
                           has_def_args = Option.is_some def_args;
                           opening;
                           body;
                           needs_init;
                         })
              in
              instantiate_components (idx + 1) (outcome :: acc) rest
        in
        let* outcomes = instantiate_components 0 [] computations in
        assemble_instantiation ~coverage_exempt ~id facts outcomes
  in
  try match result with Ok inst -> Ok inst | Error rej -> reject rej
  with Non_virtual i -> Error i

(* The commitment a kept lane-extract body needs ([instantiate_computations]): its counter is read
   at a runtime-computed block index, which recomputation cannot serve. The instantiation refused a
   counter already committed virtual, so this commitment does not collide. *)
let pin_lane_extract_counter placements ctr =
  Tn.Placements.update placements ctr Never_virtual (Site "146:lane-extract-counter")

let%track7_sexp inline_computation ~fresh_symbol ?on_inherited_unservable ~call_range ~id
    ~inherited_merge_tainted ~inherited_tns (optim_ctx : optimize_ctx) (traced : traced_array)
    (static_indices : Indexing.static_symbol list) (call_args : Indexing.Index_vec.t) :
    (t * Set.M(Int).t) option =
  let computations =
    Map.find optim_ctx.computations traced.tn
    |> Option.value_or_thunk ~default:(fun () ->
        raise @@ Utils.User_error (missing_computation_rejection optim_ctx.placements traced))
  in
  (* Review round 2 of the gh-610/611 PR: a computation INHERITED from an earlier routine of the
     lineage that reads a merge buffer must not be consumed here — merge-buffer contents are
     transient to the routine receiving the transfer, and this routine declaring the SAME merge
     source does not rescue the splice: the deferred read would observe this routine's transfer, not
     the one it was written against. Detection is at consumption time because only the entry-time
     snapshot (taken in [virtual_llc]) can tell inherited components from ones stored during this
     routine's own walk; a post-hoc scan of the final code cannot. *)
  if Hash_set.mem inherited_merge_tainted traced.tn then
    raise @@ Utils.User_error (cross_routine_merge_splice_rejection traced.tn);
  (* gh-ocannl-1897: a node already committed virtual when the routine started -- declared, or by an
     earlier routine of the lineage -- skipped [decide_placements]' coverage rule, so the inliner
     must prove its guards' fallback itself. During the walk nothing else is [Virtual]: this
     routine's own commitments come at cleanup, and sibling compiles fork the lineage. An inherited
     node is one of these or was judged by that rule here (no local write covers its reads, so it
     owns a buffer and no read of it is inlined), so [inherited_tns] adds nothing. *)
  let coverage_exempt = Tn.Placements.known_virtual optim_ctx.placements traced.tn in
  match
    instantiate_computations ~fresh_symbol ~placements:optim_ctx.placements ~call_range
      ~coverage_exempt ~id traced.tn computations static_indices call_args
  with
  | Ok { body; counter; active } ->
      Option.iter counter ~f:(pin_lane_extract_counter optim_ctx.placements);
      Some (body, active)
  | Error i ->
      (* Review round 11: an INHERITED computation has no materialization fallback — the deferring
         routine already dropped the setters from its schedule, so committing [Never_virtual] here
         would either conflict with the lineage's [Virtual] commitment (a cryptic
         provenance-collision error) or commit the consumer to a buffer no routine writes. Fail
         actionably instead. gh-ocannl-1551: a capture walk, which cannot tell whether the read
         executes, passes [on_inherited_unservable] to record the refusal instead; the read then
         stays a buffer read and nothing is committed. *)
      if Hash_set.mem inherited_tns traced.tn then (
        match on_inherited_unservable with
        | None -> raise (Utils.User_error (inherited_uninlinable_rejection traced.tn ~code:i))
        | Some record ->
            record i;
            None)
      else if Tn.Placements.known_virtual optim_ctx.placements traced.tn then
        (* Declared virtual: no materialization to decline to either ([Never_virtual] over [Virtual]
           is the placement table's "already virtual" collision). *)
        raise (Utils.User_error (declared_uninlinable_rejection traced.tn ~code:i))
      else (
        Tn.Placements.update optim_ctx.placements traced.tn Never_virtual (Site i);
        None)

(* Unspecialized [Local] scratch-buffer dependency walk, matching [Context.observability]
   ([arrayjit/lib/context.ml]), which walks every arm via [replay_facts] / [collect_replay_facts].
   Keeping [Local] scratch-buffer detection on this exact same walk ensures an undecided observable
   output that [Context.observability] would classify as [Unobservable_local] materializes here
   rather than staying virtual and failing a subsequent [Context.to_host] read. *)
let replay_reads_local_buffer plc computations ~self components =
  let seen = Hash_set.create (module Tnode) in
  let rec reads_local tn =
    Tn.Placements.is_local_peek plc tn
    || (not (Tn.Placements.known_non_virtual plc tn))
       && (not (Hash_set.mem seen tn))
       &&
       (Hash_set.add seen tn;
        Option.exists (Map.find computations tn) ~f:(components_read_local ~self:tn))
  and components_read_local ~self components =
    let scope_retracts tn = (not (Tn.equal tn self)) && scope_retracts_to_buffer plc tn in
    List.exists components ~f:(fun (_, code) ->
        let facts = collect_replay_facts ~scope_retracts ~self code in
        Set.exists facts.replay_reads ~f:reads_local)
  in
  Hash_set.add seen self;
  components_read_local ~self components

(* gh-ocannl-2551: unbound routine-level [Declare_local] requirements of replaying [self]'s stored
   [components]. At each retained read [(dep, idcs_opt, read_loops, site_bound)], when static
   indices and [decide_where] are available we specialize [dep] at [idcs_opt] through
   [instantiate_computations] and dead-arm / dead-gate elision (matching [close_replay_scalar]) so
   components or [Where] arms that cannot execute at the retained read's indices do not pollute
   [free_locals]; lexical binders in scope at the read site (e.g. a sibling [Local_scope],
   gh-ocannl-2258) satisfy matching free locals of [dep]. *)
let replay_free_locals ?(static_indices = [])
    ?(decide_where :
       (loops:(Indexing.symbol * (int * int)) list -> scalar_arg -> bool option) option) plc
    computations ~self components : Set.M(Scope_id).t =
  let empty_locals = Set.empty (module Scope_id) in
  let memo = Hashtbl.create (module Tnode) in
  let fresh_counter = ref (-100000) in
  let fresh_symbol () =
    Int.decr fresh_counter;
    Indexing.Symbol !fresh_counter
  in
  let fresh_scope tn =
    Int.decr fresh_counter;
    { tn; scope_id = !fresh_counter }
  in
  let elide_proc ~decide_where ~loops (code : t) : t =
    elide_operands_walk ~drop_dead_loops:true ~strip_projections:true ~only_local_stmts:true
      ~extend:(fun loops index ~from_ ~to_ -> (index, (from_, to_)) :: loops)
      ~decided:(fun loops arg -> decide_where ~loops arg)
      ~init:loops code
  in
  (* Track active [Set] component indices per node (mirroring [close_replay_scalar]'s
     [replay_stack]) so disjoint cell chains like [a[1,i] -> b[i] -> a[0,i]] are traversed fully
     rather than stopping at the second visit to [a], while [unspec_visiting] guards unspecialized
     fallback walks. *)
  let rec deps_of_unspecialized visiting unspec_visiting tn =
    if Tn.Placements.known_non_virtual plc tn then (empty_locals, false)
    else if Set.mem unspec_visiting tn then (empty_locals, true)
    else
      let prev_active = Map.find visiting tn |> Option.value ~default:(Set.empty (module Int)) in
      match (Set.is_empty prev_active, Hashtbl.find memo tn) with
      | true, Some fl -> (fl, false)
      | _ -> (
          match Map.find computations tn with
          | None -> (empty_locals, false)
          | Some comps ->
              let fl, hit_cycle =
                deps_of_components visiting (Set.add unspec_visiting tn) ~skip_indices:prev_active
                  ~self:tn comps
              in
              if Set.is_empty prev_active && not hit_cycle then Hashtbl.set memo ~key:tn ~data:fl;
              (fl, hit_cycle))
  and deps_of_read visiting unspec_visiting dep idcs_opt read_loops =
    if Tn.Placements.known_non_virtual plc dep then (empty_locals, false)
    else
      match (idcs_opt, decide_where, Map.find computations dep) with
      | Some call_args, Some decide_where, Some comps -> (
          let call_range s = List.Assoc.find read_loops s ~equal:Indexing.equal_symbol in
          let id = fresh_scope dep in
          match
            instantiate_computations ~fresh_symbol ~placements:plc ~call_range ~coverage_exempt:true
              ~id dep comps static_indices call_args
          with
          | Ok { body = inst_body; counter = _; active } ->
              let prev_active =
                Map.find visiting dep |> Option.value ~default:(Set.empty (module Int))
              in
              if not (Set.are_disjoint prev_active active) then (empty_locals, true)
              else
                let visiting' = Map.set visiting ~key:dep ~data:(Set.union prev_active active) in
                let elided = elide_proc ~decide_where ~loops:read_loops inst_body in
                deps_of_code visiting' unspec_visiting ~self:dep
                  ~init_bound:(Set.singleton (module Scope_id) id)
                  ~init_loops:read_loops elided
          | Error _ -> deps_of_unspecialized visiting unspec_visiting dep)
      | _ -> deps_of_unspecialized visiting unspec_visiting dep
  and deps_of_code visiting unspec_visiting ~self ?init_bound ?init_loops code =
    let scope_retracts tn = (not (Tn.equal tn self)) && scope_retracts_to_buffer plc tn in
    let own_free, reads =
      computation_free_locals_and_reads ~scope_retracts ?decide_where ?init_bound ?init_loops ~self
        code
    in
    List.fold reads ~init:(own_free, false)
      ~f:(fun (free_acc, cycle_acc) (dep, idcs_opt, read_loops, site_bound) ->
        let dep_free, dep_cycle = deps_of_read visiting unspec_visiting dep idcs_opt read_loops in
        let remaining = Set.diff dep_free site_bound in
        (Set.union free_acc remaining, cycle_acc || dep_cycle))
  and deps_of_components visiting unspec_visiting ?(skip_indices = Set.empty (module Int)) ~self
      components =
    let ordered = List.rev components in
    List.foldi ordered ~init:(empty_locals, false)
      ~f:(fun idx (free_acc, cycle_acc) (def_args, code) ->
        if Option.is_some def_args && Set.mem skip_indices idx then (free_acc, true)
        else
          let visiting' =
            if Option.is_some def_args then
              let prev = Map.find visiting self |> Option.value ~default:(Set.empty (module Int)) in
              Map.set visiting ~key:self ~data:(Set.add prev idx)
            else visiting
          in
          let fl, cyc = deps_of_code visiting' unspec_visiting ~self code in
          (Set.union free_acc fl, cycle_acc || cyc))
  in
  fst (deps_of_components (Map.empty (module Tnode)) (Set.empty (module Tnode)) ~self components)

let replay_reads_local ?static_indices ?decide_where plc computations ~self components =
  replay_reads_local_buffer plc computations ~self components
  || not
       (Set.is_empty
          (replay_free_locals ?static_indices ?decide_where plc computations ~self components))

let observable_replay_reads_local ?static_indices ?decide_where plc computations self components =
  Tn.is_observable self
  && (not (Tn.Placements.known_virtual plc self))
  && replay_reads_local ?static_indices ?decide_where plc computations ~self components

let materialize_observable_readers ~stores ~static_indices (optim_ctx : optimize_ctx)
    (traced_store : traced_store) : Tn.t list =
  let { placements = plc; computations; _ } = optim_ctx in
  let decide_where = where_condition_decided static_indices in
  (* A later use site can refuse a producer whose scope an earlier reader already captured. Classify
     every undecided observable reader against the same incoming placements so traversal order
     cannot affect the verdict. *)
  let readers =
    Map.fold traced_store ~init:[] ~f:(fun ~key:tn ~data:traced readers ->
        if
          Tn.is_observable tn && stores tn
          && (traced.has_assignment || traced.zeroed_out)
          && (not (Tn.Placements.known_non_virtual plc tn))
          && Option.exists (Map.find computations tn)
               ~f:(observable_replay_reads_local ~static_indices ~decide_where plc computations tn)
        then tn :: readers
        else readers)
  in
  (* gh-ocannl-2551: check committed-virtual observable outputs against the planned persistent
     placements (after [readers] receive [On_device] buffers) before issuing refusals, so a
     committed-virtual reader whose retained dependency is itself observable and planned to
     materialize is not falsely refused; any committed-virtual observable output whose closed replay
     still has an unbound routine-level [Declare_local] fails in the producing routine
     ([19:declare-local]) so [Context.observability] cannot misclassify it as recomputable
     (gh-ocannl-777). *)
  let planned_plc = Tn.Placements.copy plc in
  List.iter readers ~f:(fun tn ->
      Tn.Placements.update planned_plc tn On_device Tn.Observed_reader_reads_local);
  let incompatible_virtuals =
    Map.fold traced_store ~init:[] ~f:(fun ~key:tn ~data:traced acc ->
        if Tn.is_observable tn && stores tn && (traced.has_assignment || traced.zeroed_out) then
          match (Tn.Placements.get plc tn, Map.find computations tn) with
          | Some (Virtual, decided_by), Some comps ->
              let free_locals =
                replay_free_locals ~static_indices ~decide_where planned_plc computations ~self:tn
                  comps
              in
              if not (Set.is_empty free_locals) then (tn, decided_by) :: acc else acc
          | _ -> acc
        else acc)
  in
  (match List.sort incompatible_virtuals ~compare:(fun (a, _) (b, _) -> Tn.compare a b) with
  | (tn, decided_by) :: _ ->
      raise
        (Utils.User_error (virtual_unstorable_rejection tn ~decided_by ~code:"19:declare-local"))
  | [] -> ());
  (* An observable output owns a device buffer. Commit it now so fission does not promote an
     unresolved placement and replace the verdict that preserves its earlier captures. *)
  List.iter readers ~f:(fun tn ->
      Tn.Placements.update plc tn On_device Tn.Observed_reader_reads_local);
  readers

(* gh-509 task 4: packed-uniform ([Set_from_vec]) producers are stored RAW -- without the phase-1
   rewriting that inlines virtual providers into the argument -- so that [inline_computation]'s
   lane-extract builder sees the argument as a plain [Get] of the counter tensor (which it turns
   into a dynamically-indexed read of block [flat / lanes]). The stored computation of such a node
   is consumed exclusively by the lane-extract builder, so skipping the rewrite loses nothing; the
   phase-2 emitted statement (used when the node stays materialized) is rewritten as before. *)
let proc_contains_set_from_vec tn (c : t) =
  fold_statement_positions ~init:false c ~statement:(fun _ found stmt ->
      if found then Access_fold.Prune true
      else
        match stmt with
        | Set_from_vec { tn = tn2; _ } when Tn.equal tn tn2 -> Prune true
        | _ -> Continue false)

(** gh-ocannl-734: a dynamic-gather table that is already committed [Virtual] is unsatisfiable — the
    gather index is only known at runtime, so recomputation cannot serve the read, while a [Virtual]
    node owns no buffer to load from. Both [Get_dynamic] arms of the virtualization pipeline report
    it with this message instead of letting [Tn.Placements.update] answer with a bare provenance
    collision ("update 152:cleanup-dropped-set -> 17:surviving-read for ... is already virtual"),
    which named neither the node's two readings nor anything the author could act on.

    The situation is out of contract for the ordinary pipeline — [Assignments] lowering builds no
    [Get_dynamic], and the one the pipeline does produce comes from [rewrite_one_hot_reductions],
    which runs after both arms — so it is reached only from hand-built IR through [optimize] /
    [Ll_test], which is a supported input class for the analysis probes. *)
let virtualized_gather_table_rejection (tn : Tn.t) ~(decided_by : string) : string =
  Stdlib.Format.asprintf
    "the program reads %a as a dynamic-gather table (Get_dynamic), but %a is virtual in this \
     routine (%s). A dynamically-indexed read cannot be served by inlining -- the gathered row is \
     only known at runtime, so there is no computation to replay at the read site -- while a \
     virtual node has no buffer to load from, so the two readings cannot both hold. Materialize %a \
     (e.g. via Train.set_materialized, or Ll_test's ~materialized for hand-built IR) instead of \
     declaring it virtual; a table whose placement is merely undecided is materialized for you by \
     this arm."
    Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name tn) decided_by
    Tn.Debug_name.pp (Tn.debug_name tn)

(* gh-ocannl-616: footprint-scoped scratch nodes live in their own namespace, like the schedule's
   tiles, so their session ids are independent of tensor-land ids — and so a test can tell them from
   the program's own nodes by the namespace alone. *)
let footprint_namespace = "footprint"

let fresh_footprint_id =
  let c = ref (-1) in
  fun () ->
    Int.incr c;
    !c

(* Whether a write of [tn] in [c] mentions [s] in its index: the symbols the inliner substitutes the
   read site's index for when [c] replays as [tn]'s template (all of [tn]'s write indices agree, or
   the store is refused with [Non_virtual 4]). *)
let write_index_mentions tn s (c : t) =
  fold_statement_positions ~init:false c ~statement:(fun _ found stmt ->
      if found then Access_fold.Prune true
      else
        match stmt with
        | (Set { tn = t; idcs; _ } | Set_from_vec { tn = t; idcs; _ })
          when Tn.equal t tn && Indexing.Index_vec.exists idcs ~f:(axis_index_mentions_symbol s) ->
            Prune true
        | _ -> Continue false)

let record_spliced_reads spliced_reads code =
  let open Access_fold in
  let policy =
    {
      discarded_operands = Skip;
      gated_operands = Visit;
      dead_loops = Visit;
      local_scopes = Visit;
      guards = Ignore;
      scan_implicit = Skip;
    }
  in
  let hooks =
    {
      (hooks ()) with
      scalar =
        (fun _ () sc ->
          (match sc with
          | Get (tn, _) | Get_dynamic { tn; _ } -> Hash_set.add spliced_reads tn
          | _ -> ());
          Continue ());
    }
  in
  fold ~policy ~hooks ~init:() code

(* The first read satisfying [f] in the right-hand sides of [tn]'s OWN setters in [code] -- the code
   a template of [tn] replays at a read site, since [instantiate_computations] drops sibling setters
   -- under [policy]. *)
let setter_read ~policy tn code ~f =
  let open Access_fold in
  let found = ref None in
  let in_scalar =
    {
      (hooks ()) with
      scalar =
        (fun _ () sc ->
          (match sc with
          | (Get (t, _) | Get_dynamic { tn = t; _ }) when Option.is_none !found && f t ->
              found := Some t
          | _ -> ());
          Continue ());
    }
  in
  let statement _ () (c : t) =
    match c with
    | (Set { tn = t; _ } | Set_from_vec { tn = t; _ }) when Tn.equal t tn ->
        (match c with
        | Set { llsc; _ } -> fold_scalar ~policy ~hooks:in_scalar ~init:() llsc
        | Set_from_vec { arg = a, _; _ } -> fold_scalar ~policy ~hooks:in_scalar ~init:() a
        | _ -> ());
        Prune ()
    | _ -> Continue ()
  in
  fold ~policy ~hooks:{ (hooks ()) with statement } ~init:() code;
  !found

(* Locals declared directly in a block's [Seq] spine; they go out of scope when the enclosing
   [For_loop]/[If]/[Scan_loop] exits, so [check_and_store_virtual] rejects templates whose retained
   statements reference them (gh-ocannl-2551). *)
let rec seq_declared_locals acc (llc : t) =
  match llc with
  | Seq (a, b) -> seq_declared_locals (seq_declared_locals acc a) b
  | Declare_local { id; _ } -> Set.add acc id
  | _ -> acc

(* gh-ocannl-1469: the loops whose extent may decide a [Where] condition in the walked code — every
   enclosing loop except the [opaque] ones. Code that executes where it stands holds every loop's
   extent; code the walk is producing as a node's stored template replays with the read site's index
   substituted for the template's write-index symbols, which need not lie in the producer's extent,
   so the capture of a [For_loop] candidate (phase 1 below) makes those symbols [opaque] (the rule
   [elide_unevaluated_operands] applies to a template, gh-ocannl-625). Any other enclosing loop --
   every loop around a statement stored on its own, its write-index loops included -- is outside the
   stored code, and a template mentioning its symbol is refused at its store ([Non_virtual 9] /
   [10]): an emitted decision resting on it never reaches a stored template, and its extent holds
   where the code runs. *)
let decision_loops ~opaque enclosing = List.filter enclosing ~f:(fun (s, _) -> not (opaque s))

let count_live_setters targets code =
  let counts = Hashtbl.create (module Tnode) in
  let bump tn =
    if Set.mem targets tn then Hashtbl.update counts tn ~f:(function None -> 1 | Some n -> n + 1)
  in
  fold_statement_positions ~init:() code ~statement:(fun _ () stmt ->
      match classify_statement stmt with
      | Structural -> (
          match stmt with
          | For_loop { from_; to_; _ } when to_ < from_ -> Access_fold.Prune ()
          | _ -> Continue ())
      | Zero_write tn | Indexed_write (tn, _) ->
          bump tn;
          Continue ()
      (* [Set_dynamic] and [Tile_mma] are deliberately excluded from the phase-2 setter census. *)
      | Dynamic_write _ | Cooperative_write _ | Benign | Local_write | Local_decl | Guard | Scan
      | Sync_effect | Opaque_effect ->
          Continue ());
  counts

(* The nodes a top-level statement writes, for the single-writer test in [virtual_llc]. *)
let statement_writers init (llc : t) =
  fold_statement_positions ~init llc ~statement:(fun _ acc stmt ->
      match stmt with
      (* A dead loop writes nothing — the access relations the eligibility query read agree, and the
         prologue's position must not follow a writer that never runs. *)
      | For_loop { from_; to_; _ } when to_ < from_ -> Access_fold.Prune acc
      | _ -> Continue (Option.fold (direct_write stmt) ~init:acc ~f:Set.add))

(* Unlike an output-indexed capture, a fixed-index capture replays every iteration. Keep it to
   assignment nests owned by one node: sibling buffer OR statement-local writes can observe
   intermediate values. RHS scope bodies are pure and keep their own locals (scope purity). *)
let rec fixed_capture_body tn = function
  | Noop | Comment _ -> true
  | Seq (a, b) -> fixed_capture_body tn a && fixed_capture_body tn b
  | For_loop { body; _ } -> fixed_capture_body tn body
  | Set { tn = target; _ } | Set_from_vec { tn = target; _ } | Zero_out target -> Tn.equal tn target
  | Scan_loop _ | If _ | Set_local _ | Declare_local _ | Staged_compilation _ | Workgroup_barrier
  | Tile_mma _ | Set_dynamic _ ->
      false

(* Nodes written anywhere in [llc] (including inside [Local_scope] bodies, matching
   [trace_node_facts]'s [local_scopes = Visit] so raw analysis probes like [prelowered_seam] phase 6
   keep their registration while sibling loops reusing a symbol do not claim each other's
   candidates, gh-ocannl-2551). *)
let body_writers (llc : t) =
  let open Access_fold in
  let statement _ acc stmt = Continue (Option.fold (direct_write stmt) ~init:acc ~f:Set.add) in
  fold ~policy:live ~hooks:{ (hooks ()) with statement } ~init:(Set.empty (module Tnode)) llc

let rec retract_proc retractable_observable_scopes (llc : t) : t =
  map_stmt_children
    ~stmt:(retract_proc retractable_observable_scopes)
    ~scalar:(retract_scalar retractable_observable_scopes)
    llc

and retract_read retractable_observable_scopes (r : read) : read =
  match r with
  | Read_local_scope { id; orig_indices; _ } when Set.mem retractable_observable_scopes id ->
      Read_get (id.tn, orig_indices)
  | _ ->
      map_read_children
        ~stmt:(retract_proc retractable_observable_scopes)
        ~scalar:(retract_scalar retractable_observable_scopes)
        ~read:(retract_read retractable_observable_scopes)
        r

and retract_scalar retractable_observable_scopes (llsc : scalar_t) : scalar_t =
  match llsc with
  | Local_scope { id; orig_indices; _ } when Set.mem retractable_observable_scopes id ->
      Get (id.tn, orig_indices)
  | _ ->
      map_scalar_children
        ~stmt:(retract_proc retractable_observable_scopes)
        ~scalar:(retract_scalar retractable_observable_scopes)
        ~read:(retract_read retractable_observable_scopes)
        llsc

(* gh-ocannl-1514, gh-ocannl-1551: active Phase-1 capture state, unifying the former [capture] and
   [capturing] refs that always agreed. [candidate] is the node whose template the walk produces;
   [owner] is the setter whose right-hand side is currently being walked (or [candidate] outside
   every setter); [hits] maps each owner to the first un-inlinable read met in its code. *)
type active_capture = {
  candidate : Tn.t;
  mutable owner : Tn.t;
  hits : (Tn.t, capture_hit) Hashtbl.t;
}

type phase2_entry = {
  remaining : int;
  started : bool;
  is_top_level : bool;
  after_comp : (Indexing.Index_vec.t option * t) list option;
}

(* Mutable and entry-time state threaded through {!virtual_llc}'s walk, in five groups: 1. Capture
   ledger: Phase-1 capture state, current RHS setter owner, emit-time local-scratch dependents, and
   inherited spliced reads. 2. Provisional stores: Phase-1 speculative per-statement stores and
   nested live-loop candidates deferred out of outer Phase 1, both cleared at the end of each
   Phase-1 candidate walk. 3. Phase-2 visibility: candidates whose Phase-1 computations are held
   back until their final setter in the loop body runs, top-level candidates that finished inside
   the current statement, and scopes minted after a node's final write that can retract if the node
   materializes. 4. Statement position and footprint prologues: current top-level statement index
   and writers, each node's last top-level writer, emitted prologues, top-level visible locals, and
   the caller's footprint tables. 5. Inputs and entry-time snapshots (read-only across the walk,
   save [optim_ctx] and [traced_store] mutations from storing templates and minting footprint
   scratch nodes). *)
type walk_env = {
  (* 1. Capture ledger *)
  mutable capture : active_capture option;
  mutable rhs_owner : Tn.t option;
  local_dependents : (Tn.t, capture_hit) Hashtbl.t;
  spliced_reads : Tnode.t Hash_set.t;
  (* 2. Provisional stores *)
  deferred_nested : Tnode.t Hash_set.t;
  (* 3. Phase-2 visibility *)
  phase2_pending : (Tn.t, phase2_entry) Hashtbl.t;
  phase2_finished_top : Tnode.t Hash_set.t;
  retractable_observable_scopes : Scope_id.t Hash_set.t;
  (* 4. Statement position and footprint prologues *)
  mutable current_stmt : int;
  mutable current_writers : Set.M(Tnode).t;
  last_writer : (Tn.t, int) Hashtbl.t;
  mutable prologues : ([ `Before of int | `After of int ] * t) list;
  top_visible_locals : Set.M(Scope_id).t ref;
  footprint_scoped : (Tn.t, Tn.provenance option) Hashtbl.t;
  footprint_retracted : Tnode.t Hash_set.t;
  (* 5. Inputs and entry-time snapshots *)
  fresh_symbol : unit -> Indexing.symbol;
  fresh_scope : Tn.t -> scope_id;
  only_store : Tn.t option;
  live_local : Tn.t -> [ `Unread | `Covered | `Uncovered ];
  mutable optim_ctx : optimize_ctx;
  mutable traced_store : traced_store;
  reverse_node_map : capture_candidate list Map.M(Indexing.Symbol).t;
  static_indices : Indexing.static_symbol list;
  statics : Set.M(Indexing.Symbol).t;
  inherited_tns : Tnode.t Hash_set.t;
  inherited_merge_tainted : Tnode.t Hash_set.t;
}

(* Walk-private functional find-or-register on [env.traced_store]: fast-path read on existing keys,
   functional insert of [default_traced_array tn] when absent so dead-loop and inherited
   [known_virtual] references keep exact parity with base [reconcile_traced_store]. *)
let ensure_node env tn =
  match Map.find env.traced_store tn with
  | Some traced -> traced
  | None ->
      let traced = default_traced_array tn in
      env.traced_store <- Map.add_exn env.traced_store ~key:tn ~data:traced;
      traced

(* gh-ocannl-1620: whether this routine's own writes strictly cover its live reads of the
   routine-local scratch [tn] (vacuously so when it has none). *)
let walk_local_read_covered env tn =
  match env.live_local tn with `Uncovered -> false | `Unread | `Covered -> true

(* gh-ocannl-1011: a pricing re-walk ({!walked_computations}) stores only the node it prices; every
   other node keeps the computation the routine's own walk stored, rather than gaining a second copy
   of it. *)
let walk_stores env tn = match env.only_store with None -> true | Some self -> Tn.equal self tn

let record_hit env hit =
  Option.iter env.capture ~f:(fun { owner; hits; _ } ->
      ignore (Hashtbl.add hits ~key:owner ~data:hit : [ `Ok | `Duplicate ]))

(* The direct read checks before footprint dispatch, whose retraction can leave it uninstantiated. A
   nested replay checks at its own read site. *)
let capture_reads_inherited_merge env tn =
  if Option.is_some env.capture && Hash_set.mem env.inherited_merge_tainted tn then (
    record_hit env (Capture_reads_merge tn);
    true)
  else false

let owner_hit env tn = Option.bind env.capture ~f:(fun { hits; _ } -> Hashtbl.find hits tn)

let record_local_dependent env tn =
  Option.iter env.rhs_owner ~f:(fun owner ->
      ignore
        (Hashtbl.add env.local_dependents ~key:owner ~data:(Capture_reads_local tn)
          : [ `Ok | `Duplicate ]))

(* The hit refusing a per-statement store of [tn]: a capture walk's own, or a covered scratch read
   the emit walk met in [tn]'s code. *)
let statement_hit env tn =
  Option.first_some (owner_hit env tn) (Hashtbl.find env.local_dependents tn)

(* gh-ocannl-1645: a scratch read a template of [owner] may carry after all. [owner] is already
   committed virtual, so refusing its store is a refusal of the routine (it has no materialization
   fallback), and recompiling a step in the lineage that ran it is the ordinary case: the first
   compile stored [owner]'s template while [tn] was undecided, and only its finalization placed [tn]
   [Local]. The read is admitted when this routine reads [tn] live and its own earlier writes
   strictly cover every such read. gh-ocannl-1646: the template's replays then read covered scratch
   wherever they land -- in this routine, and in a later one only if that routine covers them too,
   which [refuse_uncovered_local_reads] enforces on every routine's emitted code. So the lineage may
   gain the dependency (a declared-virtual consumer storing its first template reading the scratch,
   or an owner whose inherited template did not read it): a stored template's scratch reads are
   covered at replay or refused at replay, never silently uninitialized. An owner not yet committed
   virtual is not admitted: its store is refused and it materializes, the cheaper outcome, which
   pushes no refusal onto later routines. *)
let carried_local_read env ~owner tn =
  Tn.Placements.known_virtual env.optim_ctx.placements owner
  && match env.live_local tn with `Covered -> true | `Unread | `Uncovered -> false

(* A read of routine-local scratch in [tn]'s own setters in [code], which a RAW capture (a
   packed-uniform producer's, see [proc_contains_set_from_vec]) stores as written: no walk meets it,
   so the hit is read off the code (local review of the gh-ocannl-1620 PR). Every operand that may
   execute counts here, the safe direction for a refusal. *)
let raw_local_read env tn code =
  Option.map
    (setter_read ~policy:Access_fold.live tn code ~f:(fun t ->
         routine_local env.optim_ctx.placements t && not (carried_local_read env ~owner:tn t)))
    ~f:(fun t -> Capture_reads_local t)

(* Walks a setter's right-hand side with the setter as the owner of any hit in it. *)
let owning_rhs env tn f =
  let outer_rhs_owner = env.rhs_owner in
  env.rhs_owner <- Some tn;
  let result =
    match env.capture with
    | None -> f ()
    | Some cap ->
        let outer_owner = cap.owner in
        cap.owner <- tn;
        let result = f () in
        cap.owner <- outer_owner;
        result
  in
  env.rhs_owner <- outer_rhs_owner;
  result

let is_deferred_read env ~process_for tn =
  Set.mem process_for tn || Hash_set.mem env.deferred_nested tn

(* gh-ocannl-1551, gh-ocannl-2551: a statement of another node stored on its own inside a Phase-1
   capture walk (a bare non-loop-owned node; nested-loop candidates are deferred via
   [deferred_nested]) is PROVISIONAL: it exists so a later setter of the same walk can inline the
   node, and Phase 1 restores the pre-capture persistent [computations] map in O(1) when the capture
   walk ends so the emit walk's store is the one kept. *)
let store_statement env ~capture_hit ~guarded ~in_scan ~enclosing ~enclosing_locals traced llc =
  env.optim_ctx <-
    check_and_store_virtual env.optim_ctx ~capture_hit ~guarded ~in_scan ~enclosing
      ~enclosing_locals traced env.static_indices llc

(* A setter the capture walk will not store and that is not the candidate's -- a sibling of the
   shared loop, which [instantiate_computations] drops from the template -- never replays at a read
   site, so its right-hand side decides [Where] with every enclosing loop's extent, as the emit walk
   does ([decision_loops]). *)
let rhs_opaque env ~opaque ~will_store tn =
  match env.capture with
  | Some { candidate; _ } when (not (Tn.equal candidate tn)) && not will_store -> fun _ -> false
  | _ -> opaque

let decide env ~opaque ~enclosing arg =
  where_condition_decided env.static_indices ~loops:(decision_loops ~opaque enclosing) arg

let set_computations_opt env tn = function
  | None ->
      env.optim_ctx <-
        { env.optim_ctx with computations = Map.remove env.optim_ctx.computations tn }
  | Some data ->
      env.optim_ctx <-
        { env.optim_ctx with computations = Map.set env.optim_ctx.computations ~key:tn ~data }

let finish_phase2_setter env ~in_storage_pass tn =
  if not in_storage_pass then
    match Hashtbl.find env.phase2_pending tn with
    | None -> ()
    | Some ({ remaining; is_top_level; after_comp; _ } as entry) ->
        let remaining = remaining - 1 in
        if remaining <= 0 then (
          Hashtbl.remove env.phase2_pending tn;
          if is_top_level then Hash_set.add env.phase2_finished_top tn;
          set_computations_opt env tn after_comp)
        else Hashtbl.set env.phase2_pending ~key:tn ~data:{ entry with remaining; started = true }

let refuse_mid_write env tn =
  let plc = env.optim_ctx.placements in
  match Hashtbl.find env.phase2_pending tn with
  | Some { started = true; _ } ->
      if Tn.Placements.known_virtual plc tn || Hash_set.mem env.inherited_tns tn then (
        let placement = Tn.Placements.debug plc tn in
        if Option.is_some env.capture then record_hit env (Capture_mid_write_read (tn, placement))
        else raise (Utils.User_error (shared_loop_mid_write_rejection tn ~placement));
        true)
      else (
        Tn.Placements.update plc tn Never_virtual (Site "163:shared-loop-mid-write-read");
        true)
  | Some { started = false; _ } | None -> false

let retract_footprint_if_capped env tn =
  match Hashtbl.find env.footprint_scoped tn with
  | Some (Some cap) ->
      Tn.Placements.update env.optim_ctx.placements tn Never_virtual cap;
      Hashtbl.remove env.footprint_scoped tn;
      Hash_set.add env.footprint_retracted tn;
      true
  | Some None | None -> false

let env_sibling_scope_binders env ~opaque ~enclosing ~prec (sc : scalar_t) =
  scalar_sibling_scope_binders
    ~scope_retracts:(scope_retracts_to_buffer env.optim_ctx.placements)
    ~decided:(decide env ~opaque ~enclosing) ~prec sc

let rhs_in_scope_locals env ~opaque ~enclosing ~visible_locals ~prec sc =
  Set.union !visible_locals (env_sibling_scope_binders env ~opaque ~enclosing ~prec sc)

(* gh-ocannl-2551: check a closed inherited replay body (after supersession, fixed-index component
   omission, [close_replay]'s dead-operand elision, and skipping [Local_scope] bodies that retract
   to buffer reads) for any free [Get_local]/[Set_local] not bound by [id] or in scope at the read
   site (allowing consumers that declare the same [scope_id] in scope, e.g.
   [footprint_materialization]'s [inherited-local] case, or supply it via a sibling [Local_scope] in
   the same statement, gh-ocannl-2258). *)
let check_inherited_free_locals env ?on_unbound_local ~opaque ~enclosing ~tn ~id ~in_scope_locals
    body =
  if Hash_set.mem env.inherited_tns tn then
    let bound_at_site = Set.add in_scope_locals id in
    let scope_retracts tn' =
      (not (Tn.equal tn' tn)) && scope_retracts_to_buffer env.optim_ctx.placements tn'
    in
    let decide_where ~loops arg = decide env ~opaque ~enclosing:loops arg in
    let has_unbound =
      Set.exists
        (computation_free_locals ~scope_retracts ~decide_where ~init_loops:enclosing ~self:tn body)
        ~f:(fun lid -> not (Set.mem bound_at_site lid))
    in
    if has_unbound then
      match on_unbound_local with
      | Some f ->
          f ();
          false
      | None -> (
          match env.capture with
          | Some _ ->
              record_hit env (Capture_read_uninlinable (tn, "19:declare-local"));
              false
          | None ->
              raise (Utils.User_error (inherited_uninlinable_rejection tn ~code:"19:declare-local"))
          )
    else true
  else true

let instantiate_read env ~(traced : traced_array) indices ~enclosing ~id =
  let tn = traced.tn in
  let on_inherited_unservable =
    Option.map env.capture ~f:(fun _ code -> record_hit env (Capture_read_uninlinable (tn, code)))
  in
  let call_range s = List.Assoc.find enclosing s ~equal:Indexing.equal_symbol in
  inline_computation ~fresh_symbol:env.fresh_symbol ?on_inherited_unservable ~call_range ~id
    ~inherited_merge_tainted:env.inherited_merge_tainted ~inherited_tns:env.inherited_tns
    env.optim_ctx traced env.static_indices indices

(* A [Local_scope] minted for [tn] after [tn]'s final write in this routine reads [tn]'s final
   value. If [materialize_observable_readers] commits [tn] to [On_device] at the end of the pass,
   retracting these scopes to [Get] keeps same-routine consumers aligned with [tn]'s buffer while
   earlier captures (before a later write, gh-ocannl-2415) keep their lexical scopes. *)
let can_retract_observable_scope env tn =
  match Hashtbl.find env.last_writer tn with
  | None -> false
  | Some lw ->
      env.current_stmt > lw
      || env.current_stmt = lw && Option.is_none env.capture
         && Hash_set.mem env.phase2_finished_top tn

let replay_scope env (id : scope_id) orig_indices body : read =
  if can_retract_observable_scope env id.tn then Hash_set.add env.retractable_observable_scopes id;
  Read_local_scope { id; body; orig_indices; mint = Inlined_computation }

(* gh-ocannl-2493, gh-ocannl-2510: a shared-loop capture leaves later candidates in [store_pf], so
   an earlier candidate's stored template can retain a [Get] of a later virtual candidate. Expand
   those retained reads whenever the template is instantiated -- locally or across routines -- after
   sibling setters and omitted components have been dropped, using the dependency's stored
   components visible at the consuming statement. Reads still in [outer_process_for] (not-yet-stored
   siblings during phase-1 capture, or the target of an enclosing setter) stay intact.
   [replay_stack] tracks the active [Set] component indices per node so disjoint cell replays (e.g.
   [a[1,i] -> b[i] -> a[0,i]]) succeed while genuine cycles re-entering an active component
   materialize an undecided local node ([162:cyclic-virtual-replay]) or refuse a committed-virtual /
   inherited node (deferred as a capture hit during speculative phase-1 capture so dead [Where] arms
   do not fail). During phase 2 of a shared loop, [phase2_pending] keeps each candidate on its
   pre-loop computations until its final setter in the loop body runs, preventing reads before a
   later sibling write from observing uninitialized inputs; a read between two writes of the same
   candidate inside one loop materializes an undecided local node ([163:shared-loop-mid-write-read])
   or refuses a committed-virtual / inherited node. *)
let rec close_replay env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
    ~in_scope_locals (code : t) : t =
  let proc =
    close_replay env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
      ~in_scope_locals
  in
  match code with
  | Seq (a, b) ->
      let a = proc a in
      let b = proc b in
      Seq (a, b)
  | For_loop ({ index; from_; to_; body; _ } as loop) ->
      let body =
        close_replay env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack
          ~enclosing:((index, (from_, to_)) :: enclosing)
          ~in_scope_locals body
      in
      For_loop { loop with body }
  | Set_local (id, value) ->
      let prec = tn_prec id.tn in
      let rhs_locals =
        Set.union in_scope_locals (env_sibling_scope_binders env ~opaque ~enclosing ~prec value)
      in
      Set_local
        ( id,
          close_replay_scalar env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack
            ~enclosing ~in_scope_locals:rhs_locals ~prec value )
  | Noop | Comment _ | Staged_compilation _ -> code
  | Scan_loop _ | Zero_out _ | Set _ | Set_dynamic _ | Set_from_vec _ | Declare_local _
  | Workgroup_barrier | Tile_mma _ | If _ ->
      (* Instantiation emits a scalar computation with local writes. *)
      assert false

and close_replay_read env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
    ~in_scope_locals (r : read) : read =
  let plc = env.optim_ctx.placements in
  let loop =
    close_replay_scalar env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
      ~in_scope_locals
  in
  let arg (value, prec) = (loop ~prec value, prec) in
  match r with
  | Read_get (tn, indices) when not (Tn.Placements.known_non_virtual plc tn) -> (
      if is_deferred_read env ~process_for:outer_process_for tn then r
      else if
        capture_reads_inherited_merge env tn
        || retract_footprint_if_capped env tn
        || refuse_mid_write env tn
      then r
      else
        let traced = ensure_node env tn in
        let id = env.fresh_scope tn in
        match instantiate_read env ~traced indices ~enclosing ~id with
        | None -> r
        | Some (body, active) ->
            let prev_active =
              Map.find replay_stack tn |> Option.value ~default:(Set.empty (module Int))
            in
            if not (Set.are_disjoint prev_active active) then (
              if Tn.Placements.known_virtual plc tn || Hash_set.mem env.inherited_tns tn then
                let placement = Tn.Placements.debug plc tn in
                if Option.is_some env.capture then
                  record_hit env (Capture_cyclic_replay (tn, placement))
                else raise (Utils.User_error (cyclic_virtual_replay_rejection tn ~placement))
              else Tn.Placements.update plc tn Never_virtual (Site "162:cyclic-virtual-replay");
              r)
            else
              let replay_stack =
                Map.set replay_stack ~key:tn ~data:(Set.union prev_active active)
              in
              let body =
                close_replay env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack
                  ~enclosing ~in_scope_locals body
              in
              if
                not
                  (check_inherited_free_locals env ?on_unbound_local ~opaque ~enclosing ~tn ~id
                     ~in_scope_locals body)
              then r
              else (
                if Hash_set.mem env.inherited_tns tn then
                  record_spliced_reads env.spliced_reads body;
                replay_scope env id indices body))
  | Read_local_scope opts when not (scope_retracts_to_buffer plc opts.id.tn) ->
      let body =
        close_replay env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
          ~in_scope_locals:(Set.add in_scope_locals opts.id) opts.body
      in
      Read_local_scope { opts with body }
  | Read_get_dynamic opts -> Read_get_dynamic { opts with dyn_value = arg opts.dyn_value }
  | Read_round (inner, t) ->
      Read_round
        ( close_replay_read env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack
            ~enclosing ~in_scope_locals inner,
          t )
  | Read_constant _ | Read_constant_bits _ | Read_get _ | Read_local _ | Read_merge_buffer _
  | Read_local_scope _ ->
      r

and close_replay_scalar env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
    ~in_scope_locals ~prec (value : scalar_t) : scalar_t =
  let loop ~prec sc =
    close_replay_scalar env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
      ~in_scope_locals ~prec sc
  in
  let walk_read =
    close_replay_read env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
      ~in_scope_locals
  in
  match value with
  | Get (tn, indices) -> scalar_of_read (walk_read (Read_get (tn, indices)))
  | Local_scope { id; body; orig_indices; mint } ->
      scalar_of_read (walk_read (Read_local_scope { id; body; orig_indices; mint }))
  | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
      scalar_of_read (walk_read (Read_get_dynamic { tn; idcs; dyn_axis; dyn_value }))
  | Round_read (r, t) -> Round_read (walk_read r, t)
  | Binop (Arg1, (a, p1), (discarded, _)) ->
      strip_or_pin_projection ~op:Ops.Arg1 ~kept_arg:(loop ~prec a, p1) ~discarded
  | Binop (Arg2, (discarded, _), (a, p2)) ->
      strip_or_pin_projection ~op:Ops.Arg2 ~kept_arg:(loop ~prec a, p2) ~discarded
  | Ternop _ | Binop _ | Unop _ ->
      let walk_conditional ~prec sub =
        let sub_locals =
          Set.union in_scope_locals (env_sibling_scope_binders env ~opaque ~enclosing ~prec sub)
        in
        close_replay_scalar env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack
          ~enclosing ~in_scope_locals:sub_locals ~prec sub
      in
      walk_scalar_operands ~walk_conditional ~decided:(decide env ~opaque ~enclosing) ~prec
        ~walk:loop value
  | Constant _ | Constant_bits _ | Get_local _ | Get_merge_buffer _ | Embed_index _ -> value

let instantiate_at_read env ?on_unbound_local ~opaque ~process_for ~(traced : traced_array) indices
    ~enclosing ~in_scope_locals ~id =
  Option.bind (instantiate_read env ~traced indices ~enclosing ~id) ~f:(fun (body, active) ->
      let replay_stack = Map.singleton (module Tnode) traced.tn active in
      let unbound = ref false in
      let on_unbound =
        Option.map on_unbound_local ~f:(fun f () ->
            unbound := true;
            f ())
      in
      let body =
        close_replay env ?on_unbound_local:on_unbound ~opaque ~outer_process_for:process_for
          ~replay_stack ~enclosing ~in_scope_locals body
      in
      if
        !unbound
        || not
             (check_inherited_free_locals env ?on_unbound_local:on_unbound ~opaque ~enclosing
                ~tn:traced.tn ~id ~in_scope_locals body)
      then None
      else (
        if Hash_set.mem env.inherited_tns traced.tn then record_spliced_reads env.spliced_reads body;
        Some body))

let inline_get env ~opaque ~process_for (traced : traced_array) indices ~enclosing ~in_scope_locals
    : read =
  if refuse_mid_write env traced.tn then Read_get (traced.tn, indices)
  else
    let id = env.fresh_scope traced.tn in
    match
      instantiate_at_read env ~opaque ~process_for ~traced indices ~enclosing ~in_scope_locals ~id
    with
    | Some body -> replay_scope env id indices body
    | None -> Read_get (traced.tn, indices)

(* gh-ocannl-616: footprint-scoped materialization of a read. The prologues minted while a top-level
   statement is walked are spliced ahead of it by the driver at the bottom; the scratch's box is the
   reader's box, so the prologue must run once, outside every loop of the reader — right after the
   producer's last top-level write for a local producer, ahead of the reader's statement for an
   inherited template — and [current_writers] (that statement's written nodes) is what lets the
   setter arms tell a single-writer nest, which may host a footprint read, from a shared loop, which
   may not. *)
let footprint_prologue env ~opaque ~process_for (traced : traced_array)
    (indices : Indexing.Index_vec.t) ~enclosing =
  let tn = traced.tn in
  let mentioned =
    Indexing.Index_vec.fold indices
      ~init:(Set.empty (module Indexing.Symbol))
      ~f:(fun acc idx ->
        match idx with
        | Indexing.Iterator s -> if Set.mem env.statics s then acc else Set.add acc s
        | Indexing.Affine { symbols; _ } ->
            List.fold symbols ~init:acc ~f:(fun acc (_, s) ->
                if Set.mem env.statics s then acc else Set.add acc s)
        | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> acc)
  in
  (* The scratch axes: the enclosing loops the read mentions, outermost first (the reader's own
     traversal order, so the scratch is read row-major). *)
  let loops = List.filter (List.rev enclosing) ~f:(fun (s, _) -> Set.mem mentioned s) in
  (* Where the prologue runs: right after the top-level statement carrying a LOCAL producer's last
     write — the position its materialized buffer would have been complete at, so the scratch
     snapshots exactly what that buffer would have held, whatever later statements do to the
     template's inputs — and, for a node with no local write (an inherited template), ahead of the
     reader's statement, the recompute-at-read reading inlining gives it. *)
  let placement =
    match Hashtbl.find env.last_writer tn with
    | Some p when p < env.current_stmt -> Some (`After p)
    | Some _ -> None
    | None -> Some (`Before env.current_stmt)
  in
  match placement with
  | None -> `Unsupported
  | Some _
    when Set.length mentioned <> List.length loops
         || List.exists loops ~f:(fun (_, (from_, _)) -> from_ <> 0) ->
      `Unsupported
  | Some placement -> (
      let fresh = List.map loops ~f:(fun (s, (_, to_)) -> (s, env.fresh_symbol (), to_)) in
      let sym_env =
        Map.of_alist_exn (module Indexing.Symbol) (List.map fresh ~f:(fun (s, f, _) -> (s, f)))
      in
      let substitute (idx : Indexing.axis_index) : Indexing.axis_index =
        match idx with
        | Indexing.Iterator s -> (
            match Map.find sym_env s with Some f -> Indexing.Iterator f | None -> idx)
        | Indexing.Affine { symbols; offset } ->
            Indexing.affine
              ~symbols:
                (List.map symbols ~f:(fun (c, s) ->
                     (c, Option.value (Map.find sym_env s) ~default:s)))
              ~offset
        | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> idx
      in
      let call_args = Indexing.Index_vec.map indices ~f:substitute in
      let id = env.fresh_scope tn in
      let enclosing = List.rev_map fresh ~f:(fun (_, f, to_) -> (f, (0, to_))) in
      let unbound_local = ref false in
      match
        instantiate_at_read env
          ~on_unbound_local:(fun () -> unbound_local := true)
          ~opaque ~process_for ~traced call_args ~enclosing
          ~in_scope_locals:!(env.top_visible_locals) ~id
      with
      | None -> if !unbound_local then `Unsupported else `Rejected
      | Some body ->
          let dims =
            match fresh with
            | [] -> [| 1 |]
            | _ -> Array.of_list_map fresh ~f:(fun (_, _, to_) -> to_ + 1)
          in
          let scratch =
            Tn.create ~namespace:footprint_namespace
              (Tn.Specified (Lazy.force tn.Tn.storage_prec))
              ~id:(fresh_footprint_id ())
              ~label:(Tn.Label.cons "footprint" tn.Tn.label)
              ~unpadded_dims:(lazy dims)
              ~padding:(lazy None)
              ()
          in
          (* Routine-private and unobservable: [Never_virtual] here, and backend finalization
             resolves it to [Local] (or [On_device] above the stack threshold, and across a fission
             boundary). The traced entry is minted now, ahead of [reconcile_traced_store], which
             would otherwise read the scratch's write-then-read as a fresh node's read-before-write
             and demand its contents from a prior context.

             The [Never_virtual] is the node's declared intent, not an entry in this lineage's table
             (gh-ocannl-1481): the scratch is a fresh node only this lowering's code mentions, and
             that code may be compiled under ANOTHER compile's fork of the lineage — every autotune
             candidate rebases the one base lowering's code onto its own fresh [optimize_ctx], whose
             lowering minted a scratch of its own. A table entry stayed behind in the base's fork,
             and the candidate's placement queries met a node with no placement at all. Intent
             travels with the node; finalization still settles it per fork. *)
          Tn.update_memory_mode scratch Never_virtual (Site "153:footprint-scratch");
          env.traced_store <-
            Map.add_exn env.traced_store ~key:scratch
              ~data:
                {
                  (default_traced_array scratch) with
                  has_assignment = true;
                  read_by_other = true;
                  is_accessing = true;
                  is_complex = true;
                };
          let write_idcs =
            match fresh with
            | [] -> Indexing.Index_vec.singleton (Indexing.Fixed_idx 0)
            | _ -> Indexing.Index_vec.of_list_map fresh ~f:(fun (_, f, _) -> Indexing.Iterator f)
          in
          let read_idcs =
            match loops with
            | [] -> Indexing.Index_vec.singleton (Indexing.Fixed_idx 0)
            | _ -> Indexing.Index_vec.of_list_map loops ~f:(fun (s, _) -> Indexing.Iterator s)
          in
          let stmt =
            Set
              {
                tn = scratch;
                idcs = write_idcs;
                llsc =
                  Local_scope { id; body; orig_indices = call_args; mint = Inlined_computation };
                debug = "";
              }
          in
          let nest =
            List.fold_right fresh ~init:stmt ~f:(fun (_, f, to_) body ->
                For_loop { index = f; from_ = 0; to_; body; axis = Serial })
          in
          env.prologues <- (placement, nest) :: env.prologues;
          `Footprinted (Read_get (scratch, read_idcs)))

(* A read of a footprint-scoped node. Outside a position that may host the footprint form
   ([footprint_ok]), or at a site the prologue builder cannot shape, the decision retracts: to the
   cap's own materialization for a local producer (recorded so the decision surface does not offer
   the flip again), to plain inlining for an inherited node or an explicit preference. *)
let footprint_get env ~opaque ~process_for ~footprint_ok (traced : traced_array) indices ~enclosing
    ~in_scope_locals : read =
  let tn = traced.tn in
  let retract () =
    if retract_footprint_if_capped env tn then Read_get (tn, indices)
    else inline_get env ~opaque ~process_for traced indices ~enclosing ~in_scope_locals
  in
  if not footprint_ok then retract ()
  else
    match footprint_prologue env ~opaque ~process_for traced indices ~enclosing with
    | `Footprinted read -> read
    | `Rejected -> Read_get (tn, indices)
    | `Unsupported -> retract ()

let loop_candidates env ~process_for ~owned index body =
  match Map.find env.reverse_node_map index with
  | None | Some [] -> []
  | Some tns ->
      let writers = body_writers body in
      (* First-seen (trace) order is preserved by [track_symbol], so a forward provider is stored
         before its consumer below. *)
      List.filter_map tns ~f:(fun { candidate_tn = tn; fixed_index_capture } ->
          (* Only the new fixed-index registration requires an exclusive assignment nest. Keep the
             existing indexed capture rule, including for raw analysis probes whose nested scope
             writes [write_index_mentions] deliberately does not inspect. *)
          Option.some_if
            (Set.mem writers tn
            && (not @@ Set.mem process_for tn)
            && (not @@ Set.mem owned tn)
            && (not @@ Tn.Placements.known_non_virtual env.optim_ctx.placements tn)
            && ((not fixed_index_capture) || fixed_capture_body tn body))
            tn)

(* Position-dependent context re-passed down {!virtual_walk_proc} and {!virtual_walk_scalar}.
   [process_for] holds tensors whose [Get]s must be left untouched (self/recursive references,
   replaced by [Get_local] during the tensor's own [inline_computation]). [owned] holds tensors
   whose whole-loop computation is captured at an enclosing [For_loop]: their per-statement
   auto-store is suppressed and they are excluded from nested candidate lists, but -- unlike
   [process_for] -- reads of them are still inlined, so surviving sibling readers can inline a
   virtualized provider. [in_storage_pass] is set within a per-candidate storage sub-pass so it does
   not recursively re-store nested-loop candidates. See #134. *)
type walk_pos = {
  opaque : Indexing.symbol -> bool;
  process_for : Set.M(Tnode).t;
  owned : Set.M(Tnode).t;
  in_storage_pass : bool;
  guarded : bool;
  in_scan : bool;
  enclosing : (Indexing.symbol * (int * int)) list;
  enclosing_locals : Set.M(Scope_id).t;
  visible_locals : Set.M(Scope_id).t ref;
}

let can_store_stmt env (pos : walk_pos) ~deferred tn =
  (not @@ Set.mem pos.process_for tn)
  && (not @@ Set.mem pos.owned tn)
  && (not deferred)
  && (not @@ Tn.Placements.known_non_virtual env.optim_ctx.placements tn)
  && walk_stores env tn

let rec virtual_walk_proc env (pos : walk_pos) (llc : t) : t =
  match llc with
  | Noop -> Noop
  | Seq (c1, c2) ->
      let c1 = virtual_walk_proc env pos c1 in
      let c2 = virtual_walk_proc env pos c2 in
      Seq (c1, c2)
  (* Review round 13: dead loops are dropped at virtualization — they replay zero times, and
     descending into them could reject valid programs (a merge-tainted splice in code that never
     executes) or mint phantom parameters for identifiers only dead code renders. Aligns the
     consumer side with [inline_computation]'s spliced-body elision (round 10); stored computations
     lose their dead sub-loops at store time for the same reason. *)
  | For_loop { from_; to_; _ } when to_ < from_ -> Noop
  | Scan_loop ({ index; from_; to_; carried; body; _ } as scan_config) ->
      (* gh-ocannl-696: no candidate capture at the scan's binder. A node written in the body is
         refused wherever its store is attempted -- per statement here, through [in_scan] reaching
         [check_and_store_virtual], or at an enclosing loop's capture, whose validity walk meets the
         scan -- so inside a scan only reads inline. The inits evaluate once, outside the loop, in
         the enclosing context. *)
      let carried =
        List.map carried ~f:(fun c ->
            let prec = tn_prec c.prev.tn in
            let in_scope_locals =
              rhs_in_scope_locals env ~opaque:pos.opaque ~enclosing:pos.enclosing
                ~visible_locals:pos.visible_locals ~prec c.init
            in
            {
              c with
              init = virtual_walk_scalar env pos ~in_scope_locals ~footprint_ok:false ~prec c.init;
            })
      in
      let enclosing_locals =
        List.fold carried ~init:(seq_declared_locals pos.enclosing_locals body) ~f:(fun acc c ->
            Set.add (Set.add acc c.prev) c.next)
      in
      (* [C_syntax.pp_ll] closes each initializer's local-definition block before entering the loop,
         so only [c.prev] and [c.next] stay in scope inside [body]. *)
      let body_visible_locals =
        ref
          (List.fold carried ~init:!(pos.visible_locals) ~f:(fun acc c ->
               Set.add (Set.add acc c.prev) c.next))
      in
      Scan_loop
        {
          scan_config with
          carried;
          body =
            virtual_walk_proc env
              {
                pos with
                in_scan = true;
                enclosing = (index, (from_, to_)) :: pos.enclosing;
                enclosing_locals;
                visible_locals = body_visible_locals;
              }
              body;
        }
  | For_loop { index; from_; to_; body; axis } ->
      walk_for_loop env pos ~index ~from_ ~to_ ~axis ~body
  | Zero_out tn ->
      let traced : traced_array = ensure_node env tn in
      if can_store_stmt env pos ~deferred:(Hash_set.mem env.deferred_nested tn) tn then
        store_statement env ~capture_hit:None ~guarded:pos.guarded ~in_scan:pos.in_scan
          ~enclosing:pos.enclosing ~enclosing_locals:pos.enclosing_locals traced llc;
      finish_phase2_setter env ~in_storage_pass:pos.in_storage_pass tn;
      llc
  | Set { tn; idcs; llsc; debug } ->
      (* gh-ocannl-1514: a store made inside a capture walk stores [result], so a hit in this node's
         own code refuses it like the capture's; gh-ocannl-1620: so does a covered scratch read met
         outside one. *)
      walk_setter env pos ~tn ~prec:(tn_prec tn) ~rhs:llsc
        ~rebuild:(fun llsc -> Set { tn; idcs; llsc; debug })
        ~stored_stmt:Fn.id
        ~capture_hit:(fun () -> statement_hit env tn)
  | Set_from_vec { tn; idcs; length; vec_unop; arg = arg_scalar, arg_prec; debug } ->
      (* gh-509 task 4: store the raw statement (argument not rewritten), see
         [proc_contains_set_from_vec]. The emitted statement remains [result]. The raw statement
         inlines nothing, so a capture's hit cannot reach it -- except a read of routine-local
         scratch, which the raw statement keeps (gh-ocannl-1620). *)
      walk_setter env pos ~tn ~prec:arg_prec ~rhs:arg_scalar
        ~rebuild:(fun arg_scalar ->
          Set_from_vec { tn; idcs; length; vec_unop; arg = (arg_scalar, arg_prec); debug })
        ~stored_stmt:(Fn.const llc)
        ~capture_hit:(fun () ->
          match statement_hit env tn with
          | Some (Capture_reads_local _ as hit) -> Some hit
          | _ -> None)
  | Set_local (id, llsc) ->
      let prec = tn_prec id.tn in
      let in_scope_locals =
        rhs_in_scope_locals env ~opaque:pos.opaque ~enclosing:pos.enclosing
          ~visible_locals:pos.visible_locals ~prec llsc
      in
      Set_local (id, virtual_walk_scalar env pos ~in_scope_locals ~footprint_ok:false ~prec llsc)
  | Declare_local { id; _ } ->
      pos.visible_locals := Set.add !(pos.visible_locals) id;
      llc
  | Comment _ -> llc
  | Staged_compilation _ -> llc
  | Workgroup_barrier -> llc
  (* Unreachable pre-schedule (visit tracing already rejected it); kept opaque. *)
  | Tile_mma _ -> llc
  (* gh-466: unreachable — [Set_dynamic] is produced after virtualization; kept opaque. *)
  | Set_dynamic _ -> llc
  (* gh-651: a candidate captured inside the guard would be stored without it and replayed unguarded
     at every read site. The flag rides down into [check_and_store_virtual], which rejects such a
     candidate as [Non_virtual 142] — the same verdict the walk's own [If] arm gives an interior
     guard. The CONDITION is evaluated whenever this statement is reached, so it inherits the
     enclosing flag rather than the one this [If] establishes. Lifting this (prepending the guard to
     the stored computation) is adjacent to the Block virtualizer's range-guard machinery. *)
  | If { cond = c, prec; body } ->
      (* gh-ocannl-2052: the condition precedes the guarded body in program order; [C_syntax.pp_ll]
         emits the condition's [Local_scope] definitions and the [if] in one enclosing block, so
         live condition binders stay visible inside [body]. *)
      let in_scope_locals =
        rhs_in_scope_locals env ~opaque:pos.opaque ~enclosing:pos.enclosing
          ~visible_locals:pos.visible_locals ~prec c
      in
      let c = virtual_walk_scalar env pos ~in_scope_locals ~footprint_ok:false ~prec c in
      let enclosing_locals = seq_declared_locals pos.enclosing_locals body in
      let body =
        virtual_walk_proc env
          { pos with guarded = true; enclosing_locals; visible_locals = ref in_scope_locals }
          body
      in
      If { cond = (c, prec); body }

and walk_setter env (pos : walk_pos) ~tn ~prec ~rhs ~rebuild ~stored_stmt ~capture_hit =
  let plc = env.optim_ctx.placements in
  let traced : traced_array = ensure_node env tn in
  let known = Tn.Placements.known_non_virtual plc tn in
  let next = if known then pos.process_for else Set.add pos.process_for tn in
  (* gh-ocannl-616: a footprint read may sit only in the right-hand side of a MATERIALIZED
     consumer's setter, in a top-level statement writing nothing else, unguarded, outside a scan,
     and not in a subtree being captured as a template — anywhere else the read would reach a stored
     template (which a later routine may replay, where the scratch does not exist), a statement
     cleanup drops, or a position the prologue cannot be hoisted from. *)
  let footprint_ok =
    known && (not pos.in_storage_pass) && (not pos.guarded) && (not pos.in_scan)
    && Set.equal env.current_writers (Set.singleton (module Tnode) tn)
  in
  let deferred = Hash_set.mem env.deferred_nested tn in
  let will_store = can_store_stmt env pos ~deferred tn in
  let rhs' =
    owning_rhs env tn (fun () ->
        let opaque = rhs_opaque env ~opaque:pos.opaque ~will_store tn in
        let in_scope_locals =
          rhs_in_scope_locals env ~opaque ~enclosing:pos.enclosing
            ~visible_locals:pos.visible_locals ~prec rhs
        in
        virtual_walk_scalar env
          { pos with opaque; process_for = next }
          ~in_scope_locals ~footprint_ok ~prec rhs)
  in
  let result = rebuild rhs' in
  if can_store_stmt env pos ~deferred tn then
    store_statement env ~capture_hit:(capture_hit ()) ~guarded:pos.guarded ~in_scan:pos.in_scan
      ~enclosing:pos.enclosing ~enclosing_locals:pos.enclosing_locals traced (stored_stmt result);
  finish_phase2_setter env ~in_storage_pass:pos.in_storage_pass tn;
  result

and walk_for_loop env (pos : walk_pos) ~index ~from_ ~to_ ~axis ~body =
  let plc = env.optim_ctx.placements in
  let wrap body = For_loop { index; from_; to_; axis; body } in
  (* What an inner candidate's capture would be replaying: this loop is outside any subtree stored
     below it (gh-651 loop half). *)
  let enclosing' = (index, (from_, to_)) :: pos.enclosing in
  let enclosing_locals' = seq_declared_locals pos.enclosing_locals body in
  let body_pos ~in_storage_pass =
    {
      pos with
      in_storage_pass;
      enclosing = enclosing';
      enclosing_locals = enclosing_locals';
      visible_locals = ref !(pos.visible_locals);
    }
  in
  if pos.in_storage_pass then (
    (* gh-ocannl-2551: defer candidates claimed by this nested live [For_loop] out of outer Phase 1
       in program order so bare inner setters do not hit per-statement [store_statement] without
       their binding loop, while later outer setters (direct or transitive via
       [close_replay_scalar]) retain [Get] for [close_replay] and earlier bare writes before this
       loop keep provisional capture. *)
    List.iter
      (loop_candidates env ~process_for:pos.process_for ~owned:pos.owned index body)
      ~f:(Hash_set.add env.deferred_nested);
    wrap (virtual_walk_proc env (body_pos ~in_storage_pass:true) body))
  else
    let candidates = loop_candidates env ~process_for:pos.process_for ~owned:pos.owned index body in
    match candidates with
    | [] -> wrap (virtual_walk_proc env (body_pos ~in_storage_pass:false) body)
    | _ ->
        let owned' = List.fold candidates ~init:pos.owned ~f:Set.add in
        let stored_candidates = List.filter candidates ~f:(walk_stores env) in
        let prior_comps =
          List.map stored_candidates ~f:(fun tn -> (tn, Map.find env.optim_ctx.computations tn))
        in
        (* Phase 1 -- store, sequentially in source order. For candidate [k], its stored loop is
           processed with [process_for] containing [k] AND every later (not-yet-stored) candidate.
           Keeping the not-yet-stored candidates in [process_for] leaves their [Get]s intact, so a
           sibling setter (e.g. an in-loop materialized consumer) that reads a later candidate does
           NOT trigger [inline_computation] before that candidate is stored (which would raise the
           stale optimize_ctx error). Earlier candidates are already stored and are left OUT, so
           [k]'s own setter can inline them (forward provider chains). [owned'] suppresses
           per-statement auto-store for outer shared-loop candidates; [deferred_nested] (populated
           in program order as Phase 1 enters each nested live [For_loop], gh-ocannl-2551) does the
           same for nested-loop candidates and retains later reads of them for [close_replay], while
           Phase 2 enters their owning loops with [in_storage_pass = false] and captures them
           normally. [check_and_store_virtual] stores the whole body, and [inline_computation] (via
           [instantiate_computations]) filters it to [k]'s own setters at replay, so the irrelevant
           sibling setters left un-rewritten here are dropped. A raw read of a later or nested-loop
           candidate in [k]'s own setter is served at consumption time by [close_replay]. *)
        List.iteri candidates ~f:(fun k tn ->
            if walk_stores env tn then (
              let node : traced_array = ensure_node env tn in
              let store_pf = List.fold (List.drop candidates k) ~init:pos.process_for ~f:Set.add in
              (* Snapshot the persistent computations map right before this candidate's capture walk
                 (including earlier accepted candidates) so provisional bare stores inside the
                 capture roll back in O(1) when the walk finishes. *)
              let pre_capture_computations = env.optim_ctx.computations in
              (* gh-ocannl-1514: the hits of this capture, [tn] owning the code outside every setter
                 (see [active_capture]). *)
              let hits = Hashtbl.create (module Tnode) in
              env.capture <- Some { candidate = tn; owner = tn; hits };
              let stored =
                (* gh-509 task 4: vector-store producers are stored raw, see
                   [proc_contains_set_from_vec]. *)
                if proc_contains_set_from_vec tn body then (
                  let raw = wrap body in
                  Option.iter (raw_local_read env tn raw) ~f:(fun hit ->
                      ignore (Hashtbl.add hits ~key:tn ~data:hit : [ `Ok | `Duplicate ]));
                  raw)
                else
                  (* gh-ocannl-1469: this walk becomes [tn]'s stored template, which replays with
                     the read site's index substituted for its write index's symbols — so their
                     loops decide no [Where] here (see [decision_loops]). *)
                  let opaque s = pos.opaque s || write_index_mentions tn s (wrap body) in
                  wrap
                    (virtual_walk_proc env
                       {
                         (body_pos ~in_storage_pass:true) with
                         opaque;
                         process_for = store_pf;
                         owned = owned';
                       }
                       body)
              in
              env.capture <- None;
              env.optim_ctx <- { env.optim_ctx with computations = pre_capture_computations };
              Hash_set.clear env.deferred_nested;
              (* The stored subtree is rooted AT this loop, so [pos.enclosing] (not [enclosing'])
                 and [pos.enclosing_locals] (not [enclosing_locals']) are what it fails to
                 contain. *)
              env.optim_ctx <-
                check_and_store_virtual env.optim_ctx ~capture_hit:(Hashtbl.find hits tn)
                  ~guarded:pos.guarded ~in_scan:pos.in_scan ~enclosing:pos.enclosing
                  ~enclosing_locals:pos.enclosing_locals node env.static_indices stored));
        (* Phase 2 -- emit. Restore pre-loop computations for candidates still virtual and make each
           candidate's new computation visible only once its writes in [body] finish
           (gh-ocannl-2510), so a reader positioned before a sibling write cannot load inputs that
           are only initialized later in the loop body. *)
        let after_comps =
          List.map stored_candidates ~f:(fun tn -> (tn, Map.find env.optim_ctx.computations tn))
        in
        let live_candidates =
          List.filter stored_candidates ~f:(fun tn -> not (Tn.Placements.known_non_virtual plc tn))
          |> Set.of_list (module Tnode)
        in
        let setter_counts = count_live_setters live_candidates body in
        let is_top_level = List.is_empty pos.enclosing in
        List.iter2_exn prior_comps after_comps ~f:(fun (tn, prior) (_, after) ->
            if Set.mem live_candidates tn then
              match Hashtbl.find setter_counts tn with
              | Some count when count > 0 ->
                  set_computations_opt env tn prior;
                  Hashtbl.set env.phase2_pending ~key:tn
                    ~data:{ remaining = count; started = false; is_top_level; after_comp = after }
              | _ -> ());
        let emitted_body =
          Exn.protect
            ~f:(fun () ->
              virtual_walk_proc env { (body_pos ~in_storage_pass:false) with owned = owned' } body)
            ~finally:(fun () ->
              List.iter after_comps ~f:(fun (tn, after) ->
                  Hashtbl.remove env.phase2_pending tn;
                  set_computations_opt env tn after))
        in
        wrap emitted_body

and virtual_walk_read env (pos : walk_pos) ~in_scope_locals ~footprint_ok (r : read) : read =
  let plc = env.optim_ctx.placements in
  let loop = virtual_walk_scalar env pos ~in_scope_locals ~footprint_ok in
  match r with
  | Read_constant _ | Read_constant_bits _ | Read_local _ | Read_merge_buffer _ -> r
  | Read_get (tn, _) when is_deferred_read env ~process_for:pos.process_for tn ->
      (* [Get_local]/[Read_local] will replace this read during [inline_computation] if [tn] remains
         virtual. *)
      r
  | Read_get (tn, indices) ->
      let traced = ensure_node env tn in
      if Tn.Placements.known_non_virtual plc traced.tn then (
        (* Review round 13: [Local] is non-virtual yet does NOT persist across routines — a node an
           earlier routine materialized as routine-local scratch has no buffer a later routine can
           read. [Local] is only ever an earlier routine's finalization decision (never declared
           intent, never decided during optimization), so a [Local] node here is inherited, whether
           or not a computation of it is in the table. gh-ocannl-1620: a read this routine's own
           writes cover reads this routine's scratch and executes; no template may hold it (see
           [local_dependents]) unless its owner is already committed virtual ([carried_local_read],
           gh-ocannl-1645; its replays are judged where they land, gh-ocannl-1646). *)
        (if Tn.Placements.known_not_materialized plc tn then
           (* gh-ocannl-1551: during a capture walk, a hit (see [active_capture]), covered or
              not. *)
           match env.capture with
           | Some { owner; _ } ->
               if not (carried_local_read env ~owner tn) then
                 record_hit env (Capture_reads_local tn)
           | None ->
               if walk_local_read_covered env tn then (
                 if
                   not
                     (Option.exists env.rhs_owner ~f:(fun owner -> carried_local_read env ~owner tn))
                 then record_local_dependent env tn)
               else raise (Utils.User_error (inherited_local_read_rejection tn)));
        r)
      else if capture_reads_inherited_merge env tn then r
      else if Hashtbl.mem env.footprint_scoped tn then
        footprint_get env ~opaque:pos.opaque ~process_for:pos.process_for ~footprint_ok traced
          indices ~enclosing:pos.enclosing ~in_scope_locals
      else
        inline_get env ~opaque:pos.opaque ~process_for:pos.process_for traced indices
          ~enclosing:pos.enclosing ~in_scope_locals
  | Read_get_dynamic { tn; idcs; dyn_axis; dyn_value = v, prec } ->
      (* Review round 12: a dynamically-indexed read cannot be served by recomputation (the gather
         index is only known at runtime), so a LOCAL table materializes — but an INHERITED table has
         no setter left in any schedule, and letting it reach cleanup produces the cryptic
         already-virtual provenance collision. Fail actionably here. *)
      if
        Hash_set.mem env.inherited_tns tn
        && ((not (Tn.Placements.known_non_virtual plc tn))
           (* Round 13: [Local] passes [known_non_virtual] yet does not persist across routines —
              only a persistent materialized table can serve the gather. *)
           || Tn.Placements.known_not_materialized plc tn)
      then
        raise
          (Utils.User_error
             (Stdlib.Format.asprintf
                "the deferred computation of %a, stored by an earlier routine of this compilation \
                 lineage, is read as a dynamic-gather table in this routine: dynamically-indexed \
                 reads cannot be served by inlining, and no routine writes a persistent buffer for \
                 the node. Mark %a as materialized (e.g. via Train.set_materialized) in the \
                 routine that computes it."
                Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name tn)));
      (* gh-ocannl-734: the LOCAL table's materialization, which the paragraph above always asserted
         but never performed. Leaving it undecided here let the node stay a virtualization
         candidate: its setter then reached [cleanup_virtual_llc]'s [Set] arm first, was committed
         [Virtual 152] and dropped as dead, and cleanup's own [Get_dynamic] arm hit the resulting
         [152 -> 17] collision. Deciding it here is what the sibling lane-extract gather already
         does for its counter ([Never_virtual 146]). *)
      if Tn.Placements.known_virtual plc tn then
        raise
          (Utils.User_error
             (virtualized_gather_table_rejection tn
                ~decided_by:"declared virtual, or committed virtual before this read"));
      Tn.Placements.update plc tn Never_virtual Surviving_read;
      Read_get_dynamic { tn; idcs; dyn_axis; dyn_value = (loop ~prec v, prec) }
  | Read_local_scope opts ->
      let enclosing_locals = seq_declared_locals (Set.add pos.enclosing_locals opts.id) opts.body in
      Read_local_scope
        {
          opts with
          body =
            virtual_walk_proc env
              {
                pos with
                process_for = Set.add pos.process_for opts.id.tn;
                enclosing_locals;
                visible_locals = ref (Set.add in_scope_locals opts.id);
              }
              opts.body;
        }
  | Read_round (inner, t) ->
      Read_round (virtual_walk_read env pos ~in_scope_locals ~footprint_ok inner, t)

and virtual_walk_scalar env (pos : walk_pos) ~in_scope_locals ~footprint_ok ~prec (llsc : scalar_t)
    : scalar_t =
  let loop ~prec sc = virtual_walk_scalar env pos ~in_scope_locals ~footprint_ok ~prec sc in
  let walk_read = virtual_walk_read env pos ~in_scope_locals ~footprint_ok in
  match llsc with
  | Constant _ | Constant_bits _ | Get_local _ | Get_merge_buffer _ | Embed_index _ -> llsc
  | Get (tn, indices) -> scalar_of_read (walk_read (Read_get (tn, indices)))
  | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
      scalar_of_read (walk_read (Read_get_dynamic { tn; idcs; dyn_axis; dyn_value }))
  | Local_scope { id; body; orig_indices; mint } ->
      scalar_of_read (walk_read (Read_local_scope { id; body; orig_indices; mint }))
  | Round_read (r, t) -> Round_read (walk_read r, t)
  (* Projected operands never run, so do not instantiate their reads; preserve an RNG pin carried
     only by the discarded operand via {!strip_or_pin_projection} (gh-ocannl-2946). *)
  | Binop (Arg1, (value, p1), (discarded, _)) ->
      strip_or_pin_projection ~op:Ops.Arg1 ~kept_arg:(loop ~prec value, p1) ~discarded
  | Binop (Arg2, (discarded, _), (value, p2)) ->
      strip_or_pin_projection ~op:Ops.Arg2 ~kept_arg:(loop ~prec value, p2) ~discarded
  | Ternop _ | Binop _ | Unop _ ->
      let walk_conditional ~prec sub =
        let sub_locals =
          Set.union in_scope_locals
            (env_sibling_scope_binders env ~opaque:pos.opaque ~enclosing:pos.enclosing ~prec sub)
        in
        virtual_walk_scalar env pos ~in_scope_locals:sub_locals ~footprint_ok ~prec sub
      in
      walk_scalar_operands ~walk_conditional
        ~decided:(decide env ~opaque:pos.opaque ~enclosing:pos.enclosing)
        ~prec ~walk:loop llsc

let virtual_llc ?(fresh_symbol = Indexing.get_symbol) ?(fresh_scope = get_scope) ?only_store
    ~(live_local : Tn.t -> [ `Unread | `Covered | `Uncovered ]) (optim_ctx : optimize_ctx)
    (traced_store : traced_store) reverse_node_map static_indices
    ~(footprint_scoped : (Tn.t, Tn.provenance option) Hashtbl.t)
    ~(footprint_retracted : Tnode.t Hash_set.t) (llc : t) :
    t * Tnode.t Hash_set.t * Set.M(Scope_id).t * traced_store * optimize_ctx =
  (* The entry-time snapshot of inherited and merge-tainted deferred computations: everything in the
     table at this point was stored by an earlier routine of the lineage (this routine's own
     computations are stored during the walk below). A node found here with a merge-buffer-reading
     body is a cross-routine merge splice waiting to happen — [inline_computation] rejects its
     consumption. *)
  let inherited_tns = Hash_set.create (module Tnode) in
  let inherited_merge_tainted = Hash_set.create (module Tnode) in
  Map.iteri optim_ctx.computations ~f:(fun ~key ~data ->
      Hash_set.add inherited_tns key;
      if List.exists data ~f:(fun (_, body) -> computation_reads_merge ~self:key body) then
        Hash_set.add inherited_merge_tainted key);
  (* Top-level statement by statement: a footprint prologue is spliced right after the statement of
     its producer's last write, or ahead of the reader's when the producer is inherited; the [Seq]
     spine is rebuilt flat, which every later pass reads through [flat_lines] anyway. *)
  let stmts = Array.of_list (flat_lines [ llc ]) in
  let last_writer = Hashtbl.create (module Tnode) in
  Array.iteri stmts ~f:(fun i stmt ->
      Set.iter
        (statement_writers (Set.empty (module Tnode)) stmt)
        ~f:(fun tn -> Hashtbl.set last_writer ~key:tn ~data:i));
  let env =
    {
      capture = None;
      rhs_owner = None;
      local_dependents = Hashtbl.create (module Tnode);
      spliced_reads = Hash_set.create (module Tnode);
      deferred_nested = Hash_set.create (module Tnode);
      phase2_pending = Hashtbl.create (module Tnode);
      phase2_finished_top = Hash_set.create (module Tnode);
      retractable_observable_scopes = Hash_set.create (module Scope_id);
      current_stmt = 0;
      current_writers = Set.empty (module Tnode);
      last_writer;
      prologues = [];
      top_visible_locals = ref (Set.empty (module Scope_id));
      footprint_scoped;
      footprint_retracted;
      fresh_symbol;
      fresh_scope;
      only_store;
      live_local;
      optim_ctx;
      traced_store;
      reverse_node_map;
      static_indices;
      statics = Indexing.statics_set static_indices;
      inherited_tns;
      inherited_merge_tainted;
    }
  in
  let top_pos =
    {
      opaque = (fun _ -> false);
      process_for = Set.empty (module Tnode);
      owned = Set.empty (module Tnode);
      in_storage_pass = false;
      guarded = false;
      in_scan = false;
      enclosing = [];
      enclosing_locals = Set.empty (module Scope_id);
      visible_locals = env.top_visible_locals;
    }
  in
  let processed =
    Array.mapi stmts ~f:(fun i stmt ->
        env.current_stmt <- i;
        env.current_writers <- statement_writers (Set.empty (module Tnode)) stmt;
        Hash_set.clear env.phase2_finished_top;
        virtual_walk_proc env top_pos stmt)
  in
  let newly_materialized =
    materialize_observable_readers ~stores:(walk_stores env) ~static_indices env.optim_ctx
      env.traced_store
  in
  let retractable_observable_scopes =
    if List.is_empty newly_materialized then Set.empty (module Scope_id)
    else
      let retract_set = Set.of_list (module Tnode) newly_materialized in
      Hash_set.fold env.retractable_observable_scopes
        ~init:(Set.empty (module Scope_id))
        ~f:(fun acc id -> if Set.mem retract_set id.tn then Set.add acc id else acc)
  in
  let optim_ctx =
    if Set.is_empty retractable_observable_scopes then env.optim_ctx
    else
      (* Stored computations are not walked by [cleanup_virtual_llc], so retract their
         post-final-write observable scopes here; [processed] and [prologues] (spliced into [result]
         below) retract in [cleanup_virtual_llc]'s [Local_scope] arm via
         [retractable_observable_scopes]. *)
      {
        env.optim_ctx with
        computations =
          Map.map env.optim_ctx.computations ~f:(fun comps ->
              List.map comps ~f:(fun (idcs, body) ->
                  (idcs, retract_proc retractable_observable_scopes body)));
      }
  in
  let before = Array.map stmts ~f:(fun _ -> []) and after = Array.map stmts ~f:(fun _ -> []) in
  (* Consed in program order, statements and operands left to right; reversed per slot below. *)
  List.iter env.prologues ~f:(fun (placement, nest) ->
      match placement with
      | `Before j -> before.(j) <- nest :: before.(j)
      | `After p -> after.(p) <- nest :: after.(p));
  let result =
    Array.to_list processed
    |> List.concat_mapi ~f:(fun i stmt -> List.rev before.(i) @ [ stmt ] @ List.rev after.(i))
    |> unflat_lines
  in
  (result, env.spliced_reads, retractable_observable_scopes, env.traced_store, optim_ctx)

(* Cleanup may resolve [Never_virtual] to [Local] / [On_device] and commit setter-only candidates
   [Virtual] while dropping their stores, so it must not be the first phase to decide a surviving
   read: otherwise its source-order walk can drop an undecided node's setter as [Virtual] before
   reaching the read that asks for [Never_virtual], turning a missing virtualizer arm into an
   order-dependent provenance collision. The [proc] match on [t] is intentionally exhaustive so a
   new statement constructor must declare whether and where it can contain a surviving read. *)
let validate_virtualization_decision_coverage ?retractable_observable_scopes (plc : Tn.Placements.t)
    (llc : t) : unit =
  let undecided = ref (Set.empty (module Tn)) in
  let check tn =
    if Option.is_none (Tn.Placements.get plc tn) then undecided := Set.add !undecided tn
  in
  let rec proc (llc : t) : bool =
    match llc with
    | Noop -> false
    | Comment _ | Staged_compilation _ | Workgroup_barrier | Declare_local _ -> true
    | Seq (a, b) ->
        let a_survives = proc a in
        let b_survives = proc b in
        a_survives || b_survives
    | For_loop { body; _ } -> proc body
    | Scan_loop { carried; body; _ } ->
        (* Kept whole by cleanup: the body's setters are all non-virtual and the rotation is an
           effect on the carried locals. *)
        List.iter carried ~f:(fun c -> scalar c.init);
        ignore (proc body : bool);
        true
    | Zero_out tn -> Tn.Placements.known_non_virtual plc tn
    | Set { tn; llsc; _ } ->
        let survives = Tn.Placements.known_non_virtual plc tn in
        if survives then scalar llsc;
        survives
    | Set_from_vec { tn; arg = llsc, _; _ } ->
        let survives = Tn.Placements.known_non_virtual plc tn in
        if survives then scalar llsc;
        survives
    | Set_local (_, llsc) ->
        scalar llsc;
        true
    | Set_dynamic { dyn_value = dyn, _; llsc; _ } ->
        scalar dyn;
        scalar llsc;
        true
    | If { cond = c, _; body } ->
        let survives = proc body in
        if survives then scalar c;
        survives
    | Tile_mma { fallback; _ } ->
        ignore (proc fallback : bool);
        true
  and scalar (llsc : scalar_t) : unit =
    match llsc with
    | Get (tn, _) -> check tn
    | Get_dynamic { tn; dyn_value = dyn, _; _ } ->
        check tn;
        scalar dyn
    | Local_scope { id; body; _ } ->
        if not (scope_id_retracts_to_buffer ?retractable_observable_scopes plc id) then
          ignore (proc body : bool)
    | _ ->
        fold_scalar_children
          ~stmt:(fun () b -> ignore (proc b : bool))
          ~scalar:(fun () s -> scalar s)
          ~init:() llsc
  in
  ignore (proc llc : bool);
  if not (Set.is_empty !undecided) then
    let names =
      List.map (Set.to_list !undecided) ~f:(fun tn ->
          Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))
      |> String.concat ~sep:", "
    in
    invalid_arg
      [%string
        "Low_level.virtual_llc decision-coverage seam: the post-pass code retains a tensor read \
         with no virtualization decision for %{names}. Every surviving Get / Get_dynamic must be \
         decided before cleanup."]

(** gh-ocannl-681: the scope-TARGET contract, companion to the scope-BODY contract
    {!validate_scope_bodies} enforces. A [Local_scope] over [X] denotes THE INLINED COMPUTATION OF
    [X], so it means something only while [X] is virtual. Over a materialized [X] the body is not
    what a read of [X] yields — [X]'s own setter writes the buffer — so the optimizer cannot honour
    it, and used to answer by discarding it: [Set (X, Local_scope ...)] became [Set (X, Get X)],
    silently. That is a false green waiting to happen, and it happened twice. Two
    [test/operations/accum_width.ml] legs ran kernels literally spelling [acc[0] = acc[0]] while
    claiming to pin an accumulation width — the identity copy reproduced the expected value. And a
    hand-built scope over a FRESH node collapses the same way, because a node with no setter is
    decided non-virtual: [test/operations/affine_extraction.ml]'s sibling-operand probe said in its
    own comment that its scope nodes were "fresh (virtualizable) ... so the program below also
    survives [specialize_proc]", and they did not.

    The shape IS legal on the far side of the pipeline — [Schedule]'s materializing [Unroll] and
    [Partition] mints and [C_syntax.try_localize_serial_reduce] build exactly it over a materialized
    accumulator, and codegen renders it. One IR, two meanings, with nothing saying which side of
    [optimize] a program was on. This is the statement of which side: localizing a materialized
    accumulator is codegen's accumulator peel (gh-ocannl-693), and rejecting here is what keeps that
    the ONE route. IR already in the scope form reaches a backend past the optimizer, through
    [Context.lowering_as_written] ([Ll_test.optimize_scoped]).

    The optimizer's OWN scopes are exempt, and only they — the exemption is a retraction of its own
    decision, not of the caller's program. [virtual_llc] mints a scope at a [Get] of a node still
    virtual at that point; a later refusal can commit that node [Never_virtual], and then the
    surviving setter writes the very value the body recomputes, so rewriting back to a [Get] is
    sound. Hence the ids the pass was HANDED are threaded in: a scope in that set may not be
    rewritten away.

    gh-ocannl-704 settled that the retraction is not hypothetical. [virtual_llc] walks statements in
    SOURCE ORDER while a node's placement is a single mutable cell shared by the whole walk, so a
    refusal decided at a statement reached AFTER a read that already minted flips the node under an
    existing scope, and nothing revisits that scope in between. Both rejection families reach it:
    store time ([check_and_store_virtual]'s [Non_virtual 142] on a guarded LATER setter of a node an
    earlier statement already read) and consumption time ([inline_computation]'s [Non_virtual 13] at
    a second read the producer's index map cannot serve). Dropping the exemption would make
    [optimize] refuse IR it built itself; [test/operations/scope_over_materialized.ml] pins one
    witness of each family, with executed parity against the materialized reading. *)
let scope_target_rejection (id : scope_id) : string =
  Stdlib.Format.asprintf
    "the program wraps a computation of %a in a Local_scope (v%d), but %a is materialized in this \
     routine. A Local_scope over a node denotes the INLINED computation of that node, which is \
     meaningful only while the node is virtual: materialized, its own setter writes the buffer, \
     the scope body is not what a read of it yields, and honouring the scope would mean discarding \
     the body. Note that a node with no setter at all is decided non-virtual, so a scope over a \
     freshly created node lands here too -- declare such a scope's node virtual. Localizing a \
     MATERIALIZED accumulator is codegen's accumulator peel (gh-ocannl-693), not the virtualizer's \
     business: hand that form to a backend past the optimizer, through the \
     Context.lowering_as_written seam (Ll_test.optimize_scoped)."
    Tn.Debug_name.pp (Tn.debug_name id.tn) id.scope_id Tn.Debug_name.pp (Tn.debug_name id.tn)

(** The [Local_scope] ids occurring anywhere in [llc], at any depth: the scopes the optimization was
    handed, as opposed to the ones it mints. See {!scope_target_rejection}. Ids are collected whole
    rather than by their integer, because hand-built IR can mint two locals sharing an integer while
    naming different tensor nodes. *)
let input_scope_ids (llc : t) : Set.M(Scope_id).t =
  let rec proc acc (llc : t) = fold_stmt_children ~stmt:proc ~scalar ~init:acc llc
  and scalar acc (llsc : scalar_t) =
    let acc = match llsc with Local_scope { id; _ } -> Set.add acc id | _ -> acc in
    fold_scalar_children ~stmt:proc ~scalar ~init:acc llsc
  in
  proc (Set.empty (module Scope_id)) llc

let cleanup_virtual_llc ?retractable_observable_scopes plc ~input_scopes ~static_indices (llc : t) :
    t =
  let note_scope_local (id : scope_id) provenance =
    if not (keeps_observable_scope plc id.tn) then (
      assert (not (Tn.Placements.known_non_virtual plc id.tn));
      Tn.Placements.update plc id.tn Virtual provenance)
  in
  (* The current position is within scope of the definitions of the process_for virtual arrays. *)
  let rec loop_proc ~env_dom (llc : t) : t option =
    let loop = loop_proc ~env_dom in
    match llc with
    | Noop -> None
    | Seq _ ->
        let body = List.filter_map ~f:loop @@ flat_lines [ llc ] in
        if List.is_empty body then None else Some (unflat_lines body)
    | For_loop ({ index; body; _ } as for_config) ->
        (* Recurse into the loop body. A shared loop may compute several tensors: the per-statement
           cases below drop (and force [Virtual]) the setters of virtual tensors and keep those of
           non-virtual tensors, so we must not drop the whole loop just because its index has a
           virtual owner. The loop is elided only when its cleaned body is empty. See #134. *)
        let env_dom = Set.add env_dom index in
        Option.map ~f:(fun body : t -> For_loop { for_config with body }) @@ loop_proc ~env_dom body
    | Scan_loop ({ index; carried; body; _ } as scan_config) ->
        (* gh-ocannl-696: kept whole -- every setter in the body is non-virtual ([Non_virtual 148])
           and the rotation is an effect on the carried locals; the state node is committed
           [Virtual] like a scope local's. *)
        let carried =
          List.map carried ~f:(fun c ->
              assert (not @@ Tn.Placements.known_non_virtual plc c.prev.tn);
              Tn.Placements.update plc c.prev.tn Virtual Scope_local;
              { c with init = loop_scalar ~env_dom c.init })
        in
        let env_dom = Set.add env_dom index in
        let body = Option.value ~default:Noop (loop_proc ~env_dom body) in
        Some (Scan_loop { scan_config with carried; body })
    | Zero_out tn ->
        if not @@ Tn.Placements.known_non_virtual plc tn then (
          (* #296: a tnode still not [known_non_virtual] by cleanup was never forced [Never_virtual]
             during tracing/virtualization, so it has no materialized reader left -- its only uses
             were inlined into [Local_scope] bodies. We therefore commit it to [Virtual] and drop
             this now-dead initializer. Provenance 151 = dropped from the [Zero_out] cleanup arm. *)
          Tn.Placements.update plc tn Virtual (Site "151:cleanup-dropped-zero-out");
          None)
        else Some llc
    | Set { tn; idcs; llsc; debug } ->
        if not @@ Tn.Placements.known_non_virtual plc tn then (
          (* #296: same default-to-[Virtual] policy as the [Zero_out] arm above -- an undecided
             tnode has no materialized reader left after inlining, so commit it [Virtual] and drop
             the store. Provenance 152 = dropped from the [Set]/[Set_from_vec] cleanup arms. *)
          Tn.Placements.update plc tn Virtual (Site "152:cleanup-dropped-set");
          None)
        else (
          assert (
            Indexing.Index_vec.for_all idcs ~f:(function
              | Indexing.Iterator s -> Set.mem env_dom s
              | _ -> true));
          Some (Set { tn; idcs; llsc = loop_scalar ~env_dom llsc; debug }))
    | Set_from_vec { tn; idcs; length; vec_unop; arg = arg_scalar, arg_prec; debug } ->
        if not @@ Tn.Placements.known_non_virtual plc tn then (
          (* #296: same default-to-[Virtual] policy as [Set]. A vector op that genuinely cannot be
             scalar-inlined was already forced [Never_virtual] (via [Non_virtual 140] in
             [inline_computation]), so reaching here means the node stayed virtual-eligible and its
             vector store is dead -- drop it. Provenance 152. *)
          Tn.Placements.update plc tn Virtual (Site "152:cleanup-dropped-set");
          None)
        else (
          assert (
            Indexing.Index_vec.for_all idcs ~f:(function
              | Indexing.Iterator s -> Set.mem env_dom s
              | _ -> true));
          Some
            (Set_from_vec
               {
                 tn;
                 idcs;
                 length;
                 vec_unop;
                 arg = (loop_scalar ~env_dom arg_scalar, arg_prec);
                 debug;
               }))
    | Set_local (id, llsc) ->
        note_scope_local id Scope_local;
        Some (Set_local (id, loop_scalar ~env_dom llsc))
    | Declare_local _ -> Some llc
    | Comment _ -> Some llc
    | Staged_compilation _ -> Some llc
    | Workgroup_barrier -> Some llc
    (* Unreachable pre-schedule; kept opaque. *)
    | Tile_mma _ -> Some llc
    (* gh-466: defensive — [Set_dynamic] is produced after cleanup; a scatter target is always
       materialized. Keep, recursing like the [Set] arm. *)
    | Set_dynamic { tn; idcs; dyn_axis; dyn_value = v, prec; llsc; debug } ->
        Tn.Placements.update plc tn Never_virtual Surviving_read;
        (* gh-ocannl-1974: last operand first, spelled -- the scalar walk commits placements and
           retracts scopes, so the order can decide a retraction and which error is raised. *)
        let llsc = loop_scalar ~env_dom llsc in
        let v = loop_scalar ~env_dom v in
        Some (Set_dynamic { tn; idcs; dyn_axis; dyn_value = (v, prec); llsc; debug })
    | If { cond = c, prec; body } ->
        (* The guard is elided when its cleaned body is empty, like an empty loop. *)
        Option.map (loop_proc ~env_dom body) ~f:(fun body : t ->
            If { cond = (loop_scalar ~env_dom c, prec); body })
  and loop_read ~env_dom (r : read) : read =
    let loop = loop_scalar ~env_dom in
    match r with
    | Read_constant _ | Read_constant_bits _ | Read_merge_buffer _ -> r
    | Read_get (a, indices) ->
        (* #296: keep [update_memory_mode] rather than [assert (Tn.known_non_virtual a)]. A [Get]
           surviving into cleaned code reads a materialized array, but its target's mode is not
           guaranteed finalized before this point: cleanup is itself the phase that commits
           surviving reads to [Never_virtual] (a node read here but only written under a virtualized
           setter is decided right now), so this update is the commitment point, not a redundant
           re-assertion. Mirrors the [Get_dynamic] arm just below. Provenance 17. *)
        if Tn.Placements.known_virtual plc a then
          raise
            (Utils.User_error
               (Stdlib.Format.asprintf
                  "a buffer read of %a survived inlining, but the node is virtual (%s) and has no \
                   buffer. Mark %a as materialized (e.g. via Train.set_materialized) in the \
                   routine that computes it."
                  Tn.Debug_name.pp (Tn.debug_name a) (Tn.Placements.debug plc a) Tn.Debug_name.pp
                  (Tn.debug_name a)));
        Tn.Placements.update plc a Never_virtual Surviving_read;
        assert (
          Indexing.Index_vec.for_all indices ~f:(function
            | Indexing.Iterator s -> Set.mem env_dom s
            | _ -> true));
        r
    | Read_get_dynamic { tn; idcs; dyn_axis; dyn_value = v, prec } ->
        (* gh-343: defensive -- the table is a materialized read; recurse into the dynamic index. *)
        (* gh-ocannl-734: [virtual_llc]'s own [Get_dynamic] arm decides every table it walks, so a
           table still virtual here was never seen by that arm (a [Get_dynamic] minted after
           virtualization over a node this cleanup then virtualized). Report it rather than letting
           the update below answer with a bare provenance collision. *)
        if Tn.Placements.known_virtual plc tn then
          raise
            (Utils.User_error
               (virtualized_gather_table_rejection tn
                  ~decided_by:"its setter was inlined into the read sites and dropped as dead"));
        Tn.Placements.update plc tn Never_virtual Surviving_read;
        Read_get_dynamic { tn; idcs; dyn_axis; dyn_value = (loop v, prec) }
    | Read_local_scope { id; body; orig_indices; mint } ->
        assert (
          Indexing.Index_vec.for_all orig_indices ~f:(function
            | Indexing.Iterator s -> Set.mem env_dom s
            | _ -> true));
        if scope_id_retracts_to_buffer ?retractable_observable_scopes plc id then (
          (* gh-ocannl-681: the pass may retract a scope IT minted -- the node was a virtualization
             candidate at that read site and a later refusal committed it [Never_virtual], or
             [materialize_observable_readers] committed it [On_device] after its final write, so the
             setter that now survives writes the very value the body recomputes -- but never one it
             was handed. See {!scope_target_rejection}. *)
          if Set.mem input_scopes id then
            invalid_arg ("Low_level.cleanup_virtual_llc: " ^ scope_target_rejection id);
          Read_get (id.tn, orig_indices))
        else
          let body = Option.value_exn ~here:[%here] @@ loop_proc ~env_dom body in
          (* An observable reader's buffer holds its last value. An earlier capture can still
             require an older computation, which has its own lexical scope. *)
          note_scope_local id (Site "18:inlined-scope");
          Read_local_scope { id; orig_indices; body; mint }
    | Read_local id ->
        note_scope_local id Scope_local;
        r
    | Read_round (inner, t) -> Read_round (loop_read ~env_dom inner, t)
  and loop_scalar ~env_dom (llsc : scalar_t) : scalar_t =
    let loop = loop_scalar ~env_dom in
    match llsc with
    | Constant _ | Constant_bits _ | Get_merge_buffer _ -> llsc
    | Get (a, indices) -> scalar_of_read (loop_read ~env_dom (Read_get (a, indices)))
    | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
        scalar_of_read (loop_read ~env_dom (Read_get_dynamic { tn; idcs; dyn_axis; dyn_value }))
    | Local_scope { id; body; orig_indices; mint } ->
        scalar_of_read (loop_read ~env_dom (Read_local_scope { id; body; orig_indices; mint }))
    | Get_local id -> scalar_of_read (loop_read ~env_dom (Read_local id))
    | Round_read (r, t) -> Round_read (loop_read ~env_dom r, t)
    | Embed_index (Fixed_idx _ | Sub_axis) -> llsc
    | Embed_index (Iterator s) ->
        assert (Set.mem env_dom s);
        llsc
    | Embed_index (Affine { symbols; _ }) ->
        List.iter symbols ~f:(fun (_, s) -> assert (Set.mem env_dom s));
        llsc
    | Embed_index (Concat syms) ->
        List.iter syms ~f:(fun s -> assert (Set.mem env_dom s));
        llsc
    | Ternop (op, (llv1, prec1), (llv2, prec2), (llv3, prec3)) ->
        let v3 = loop llv3 in
        let v2 = loop llv2 in
        let v1 = loop llv1 in
        Ternop (op, (v1, prec1), (v2, prec2), (v3, prec3))
    | Binop (op, (llv1, prec1), (llv2, prec2)) ->
        let v2 = loop llv2 in
        let v1 = loop llv1 in
        Binop (op, (v1, prec1), (v2, prec2))
    | Unop (op, (llsc, prec)) -> Unop (op, (loop llsc, prec))
  in
  let static_indices = Indexing.statics_set static_indices in
  (* gh-611: a routine whose every statement virtualizes away is legal, not a crash — its runtime
     schedule is empty while its stored computations and placements persist in the lineage, awaiting
     consumption by later routines (the incremental flows: [Context.decide_inline], the as-written
     seam, the documented cross-routine computation sharing). *)
  Option.value ~default:Noop @@ loop_proc ~env_dom:static_indices llc

module Fp_licence = struct
  type t = { contract : bool; reassociate : bool; finite_math : bool }
  [@@deriving sexp, equal, compare]

  let exact = { contract = false; reassociate = false; finite_math = false }
  let all = { contract = true; reassociate = true; finite_math = true }

  (* Each licence is its own key, read where the algebra runs, and off by default: they change
     results, so the [approximate] profile is the word that opts in (gh-ocannl-998). *)
  let of_config () =
    {
      contract = Utils.get_global_flag ~default:false ~arg_name:"fp_contract";
      reassociate = Utils.get_global_flag ~default:false ~arg_name:"fp_reassociate";
      finite_math = Utils.get_global_flag ~default:false ~arg_name:"fp_finite_math";
    }

  let fields { contract; reassociate; finite_math } =
    [ ("fp_contract", contract); ("fp_reassociate", reassociate); ("fp_finite_math", finite_math) ]
end

let optimize_integer_pow = ref true

let rec unroll_pow ~(base : scalar_t) ~(exp : int) : scalar_t =
  if exp < 0 then
    unroll_pow
      ~base:(Binop (Div, (Constant 1., Ops.single), (base, scalar_precision base)))
      ~exp:(Int.neg exp)
  else if exp = 0 then Constant 1.
  else
    Fn.apply_n_times ~n:(exp - 1)
      (fun accu -> Binop (Mul, (base, scalar_precision base), (accu, scalar_precision accu)))
      base

(* One step of the rounding-changing algebra at the root of [llsc]: the first licensed arm that
   matches, unsimplified (the caller re-simplifies the result), or [None]. Arm order is the
   first-match order of the simplifier it was lifted from. Integer precisions take every licence but
   the floating-only arms (multiplication/division interchange, contraction): their reassociation is
   exact in wrapping arithmetic, but a constant an arm mints is a leaf, rendered at the slot's
   [eval] (gh-ocannl-2018): [Ops.integer_leaf_holds] gates it, so [(x + 3) - 5] stays as it is at
   uint32 and [0 - x] stays a subtraction at any unsigned precision. [ToPowOf] expects its operands
   simplified. *)
let fp_algebra_step ?eval ?(preserve_c_type = false) (licence : Fp_licence.t)
    ((llsc, prec) : scalar_t * Ops.prec) : (scalar_t * Ops.prec) option =
  let eval = Option.value eval ~default:prec in
  let mintable c = (not (Ops.is_integer eval)) || Ops.integer_leaf_holds eval c in
  (* Declining here, not in the arm's guard: an or-pattern's bindings cannot reach a guard, and no
     later arm matches the shapes these do. *)
  let minted c build = if mintable c then Some (build (Constant c)) else None in
  let licensed flag = flag || (Ops.is_integer eval && not (float_valued llsc)) in
  let float_only flag = flag && Ops.is_float eval in
  let identities = licensed licence.finite_math in
  let reassociate = licensed licence.reassociate in
  let mul_div = float_only licence.reassociate in
  let contract = float_only licence.contract in
  let candidate =
    match llsc with
    | Binop (Add, (v, prec1), (Constant 0., _))
    | Binop (Sub, (v, prec1), (Constant 0., _))
    | Binop (Add, (Constant 0., _), (v, prec1))
      when identities ->
        Some (v, prec1)
    | Binop (Sub, (Constant 0., _), (llsc, prec1)) when identities && mintable (-1.) ->
        Some (Binop (Mul, (Constant (-1.), eval), (llsc, prec1)), prec)
    | Binop (Mul, (_, _), (Constant 0., _))
    | Binop (Div, (Constant 0., _), (_, _))
    | Binop (Mul, (Constant 0., _), (_, _))
      when identities ->
        Some (Constant 0., prec)
    | Binop
        ( Add,
          (Binop (Add, (Constant c2, _), llsc), _ | Binop (Add, llsc, (Constant c2, _)), _),
          (Constant c1, _) )
    | Binop
        ( Add,
          (Constant c1, _),
          (Binop (Add, (Constant c2, _), llsc), _ | Binop (Add, llsc, (Constant c2, _)), _) )
      when reassociate ->
        minted (c1 +. c2) (fun c -> (Binop (Add, (c, eval), llsc), prec))
    | Binop
        ( Sub,
          (Binop (Add, (Constant c2, _), llsc), _ | Binop (Add, llsc, (Constant c2, _)), _),
          (Constant c1, _) )
      when reassociate ->
        minted (c2 -. c1) (fun c -> (Binop (Add, (c, eval), llsc), prec))
    | Binop
        ( Sub,
          (Constant c1, _),
          (Binop (Add, (Constant c2, _), llsc), _ | Binop (Add, llsc, (Constant c2, _)), _) )
      when reassociate ->
        (* c1 - (c2 + x) = (c1 - c2) - x: the summand keeps its negation. *)
        minted (c1 -. c2) (fun c -> (Binop (Sub, (c, eval), llsc), prec))
    | Binop (Add, llv1, (Binop (Sub, llv2, llv3), _))
    | Binop (Add, (Binop (Sub, llv2, llv3), _), llv1)
      when reassociate ->
        Some (Binop (Sub, (Binop (Add, llv1, llv2), eval), llv3), prec)
    | Binop (Sub, llv1, (Binop (Sub, llv2, llv3), _)) when reassociate ->
        Some (Binop (Sub, (Binop (Add, llv1, llv3), eval), llv2), prec)
    | Binop (Sub, (Binop (Sub, llv1, llv2), _), llv3) when reassociate ->
        Some (Binop (Sub, llv1, (Binop (Add, llv2, llv3), eval)), prec)
    | Binop
        ( Mul,
          (Binop (Mul, (Constant c2, _), llsc), _ | Binop (Mul, llsc, (Constant c2, _)), _),
          (Constant c1, _) )
    | Binop
        ( Mul,
          (Constant c1, _),
          (Binop (Mul, (Constant c2, _), llsc), _ | Binop (Mul, llsc, (Constant c2, _)), _) )
      when reassociate ->
        minted (c1 *. c2) (fun c -> (Binop (Mul, (c, eval), llsc), prec))
    | Binop
        ( Div,
          (Binop (Mul, (Constant c2, _), llsc), _ | Binop (Mul, llsc, (Constant c2, _)), _),
          (Constant c1, _) )
      when mul_div ->
        Some (Binop (Mul, (Constant (c2 /. c1), eval), llsc), prec)
    | Binop (Div, (Constant c1, _), (Binop (Mul, (Constant c2, _), llsc), _))
    | Binop (Div, (Constant c1, _), (Binop (Mul, llsc, (Constant c2, _)), _))
      when mul_div ->
        (* TODO: this might worsen the conditioning in hand-designed formula cases. *)
        Some (Binop (Div, (Constant (c1 /. c2), eval), llsc), prec)
    | Binop (Mul, llv1, (Binop (Div, llv2, llv3), _))
    | Binop (Mul, (Binop (Div, llv2, llv3), _), llv1)
      when mul_div ->
        (* Decline moving operands across an inner [Div] that renders as C [int] or narrower than
           [eval] (gh-ocannl-2946): turning an integer division into a floating division changes
           truncation, not floating-point rounding. *)
        if typed_at_slot ~prec:eval (Binop (Div, llv2, llv3)) then
          Some (Binop (Div, (Binop (Mul, llv1, llv2), eval), llv3), prec)
        else None
    | Binop (Div, llv1, (Binop (Div, llv2, llv3), _))
      when mul_div && typed_at_slot ~prec:eval (Binop (Div, llv2, llv3)) ->
        Some (Binop (Div, (Binop (Mul, llv1, llv3), eval), llv2), prec)
    | Binop (Div, (Binop (Div, llv1, llv2), _), llv3)
      when mul_div && typed_at_slot ~prec:eval (Binop (Div, llv1, llv2)) ->
        (* (a / b) / c = a / (b * c). *)
        Some (Binop (Div, llv1, (Binop (Mul, llv2, llv3), eval)), prec)
    | Binop (ToPowOf, (v1, _), (Constant c, _))
      when !optimize_integer_pow && reassociate
           (* A base that exact simplification folds to a constant stays a power: the folded product
              would be computed in double, not at the target's multiplication rounding. On the raw
              lowering such a base can still be wrapped ([Identity], a fixed embedded index). *)
           && (not
                 (Ops.is_float eval
                 &&
                 let rec folds_to_constant = function
                   | Constant _ | Constant_bits _ | Embed_index (Fixed_idx _ | Sub_axis) -> true
                   | Binop (Arg1, (a, _), _) | Binop (Arg2, _, (a, _)) -> folds_to_constant a
                   | Get _ | Get_dynamic _ | Get_local _ | Get_merge_buffer _ | Local_scope _
                   | Embed_index _ ->
                       false
                   | sc ->
                       not
                         (exists_scalar_children ~stmt:(Fn.const false)
                            ~scalar:(Fn.non folds_to_constant) sc)
                 in
                 folds_to_constant v1))
           && Float.is_finite c && Float.is_integer c
           (* Negative powers keep the helper's reciprocal-after-positive-power order; [unroll_pow]
              instead reciprocates the base before multiplication. *)
           && Float.(c >= 0. && c <= 8.)
           &&
           let rec effect_free = function
             | Local_scope _ -> false
             | sc ->
                 not (exists_scalar_children ~stmt:(Fn.const false) ~scalar:(Fn.non effect_free) sc)
           in
           effect_free v1 ->
        Some (unroll_pow ~base:v1 ~exp:(Float.to_int c), prec)
    | Binop (Add, (Binop (Mul, llv1, llv2), _), llv3)
    | Binop (Add, llv3, (Binop (Mul, llv1, llv2), _))
      when contract ->
        Some (Ternop (FMA, llv1, llv2, llv3), prec)
    | _ -> None
  in
  Option.filter candidate ~f:(fun (replacement, _) ->
      preserves_scalar_replacement ~eval ~preserve_c_type ~orig:llsc ~replacement)

(* Exact canonicalization: every rewrite here preserves IEEE results. The licensed floating-point
   algebra runs once, on the raw lowering ({!Fp_algebra}, gh-ocannl-998); here [fp_algebra_step]
   runs unlicensed, which still canonicalizes integer arithmetic. *)
let rec rendered_store_prec ~comp_prec ~store_prec (llsc : scalar_t) =
  match llsc with
  | Get _ | Get_dynamic _ | Get_merge_buffer _ | Get_local _ | Local_scope _ | Constant _
  | Constant_bits _ | Embed_index _ ->
      store_prec
  (* Check before peeling a projection to preserve the pin for the whole expression. *)
  | _ when mentions_rng_conversion llsc -> store_prec
  | Unop (Ops.Identity, (v, _)) | Binop (Ops.Arg1, (v, _), _) | Binop (Ops.Arg2, _, (v, _)) ->
      rendered_store_prec ~comp_prec ~store_prec v
  (* The explicit conversion is followed only by a copy, as in the scope it replaces. *)
  | Round_read _ -> store_prec
  | Unop _ | Binop _ | Ternop _ -> comp_prec store_prec

(* The value a projection passes on: [Identity], [Arg1] and [Arg2] compute nothing. *)
let rec strip_projections = function
  | Unop (Identity, (v, _)) | Binop (Arg1, (v, _), _) | Binop (Arg2, _, (v, _)) ->
      strip_projections v
  | v -> v

(* The precision of the stored value [llsc] reads: a tensor's or a merge buffer's load, a local's
   read, the scope computing a local (which holds its value at its node's precision), or a rounding,
   which reads as what it rounded to. [None] for anything computed. *)
let stored_read_prec (llsc : scalar_t) =
  match llsc with
  | Get (tn, _)
  | Get_dynamic { tn; _ }
  | Get_merge_buffer (tn, _)
  | Get_local { tn; _ }
  | Local_scope { id = { tn; _ }; _ } ->
      Some (Lazy.force tn.Tn.storage_prec)
  | Round_read (_, from) -> Some from
  | _ -> None

(* Whether a value stored at [from] changes when converted to [to_]. A packed integer is not a
   number the conversion rounds. *)
let narrows_into ~to_ ~from =
  (match Ops.prec_family from with Packed_integer -> false | _ -> true)
  && not (Ops.widens_exactly ~from ~to_)

let narrowing_read ~scope_prec (llsc : scalar_t) =
  Ops.is_narrow_float scope_prec
  && Option.exists
       (stored_read_prec (strip_projections llsc))
       ~f:(fun from -> narrows_into ~from ~to_:scope_prec)

let fold_read_roundings llc ~init ~f =
  let open Access_fold in
  let policy =
    {
      discarded_operands = Visit;
      gated_operands = Visit;
      dead_loops = Visit;
      local_scopes = Visit;
      guards = Ignore;
      scan_implicit = Visit;
    }
  in
  let rec read_node = function
    | Read_get (read, _) -> Some (read, None)
    | Read_get_dynamic { tn = read; dyn_value = v, _; _ } -> Some (read, Some v)
    | Read_round (inner, _) -> read_node inner
    | Read_local_scope _ | Read_local _ | Read_merge_buffer _ | Read_constant _
    | Read_constant_bits _ ->
        None
  in
  let rec scalar _ acc (sc : scalar_t) =
    match sc with
    | Round_read (inner, t) -> (
        match read_node inner with
        | Some (read, dyn_opt) ->
            let acc = f acc read t in
            let acc =
              match dyn_opt with
              | None -> acc
              | Some dyn -> fold_scalar ~policy ~hooks:{ (hooks ()) with scalar } ~init:acc dyn
            in
            Prune acc
        | None -> Continue acc)
    | _ -> Continue acc
  in
  fold ~policy ~hooks:{ (hooks ()) with scalar } ~init llc

let rounded_read_prec llc tn =
  fold_read_roundings llc ~init:None ~f:(fun acc read prec ->
      if Tn.equal read tn then Some prec else acc)

(* True when every integer in [iv] is represented exactly and distinctly at precision [q] -- no
   modular wrap-around for integers, and strictly below [float_exact_int_limit] for floats (so no
   out-of-range integer can round onto an in-range value either). Shared by [integer_scope_exact]
   (gh-ocannl-1884) and [match_one_hot_cmpeq] (gh-ocannl-2374). *)
let interval_fits_exact_in (q : Ops.prec) (iv : Interval.t) =
  iv.integral && iv.exact
  &&
  match (Ops.integer_range q, Ops.float_exact_int_limit q) with
  | Some (lo, hi), _ -> Float.(lo <= iv.lo && iv.hi <= hi)
  | None, Some limit -> Float.(abs iv.lo < limit && abs iv.hi < limit)
  | None, None -> false

(* gh-ocannl-1884: whether collapsing a [Local_scope] of integer precision [scope_prec], over [v],
   into a slot evaluating at [eval] leaves its value alone. A collapse drops two things: the
   conversion to the scope's precision, where C's integer promotion computes byte and uint16
   arithmetic in [int] (a byte [a + b] holds 44 where the expression gives 300), and the evaluation
   at it, since the body renders at the slot's precision instead (a byte [a / b] in a float slot
   gives 3.5 where the scope gives 3). The materialized node is the oracle, and a kept scope already
   is its rounded form, so what cannot be proven stays a scope.

   Same type: at [eval = scope_prec], unpromoted, it is the same expression of the same type -- the
   leaves render through a conversion to the precision -- unless it holds a truth, which C types
   [int] (Metal [bool]) at any precision: [Cmplt(Neg(c1), Neg(c2))] at uint32 compares signed
   collapsed and unsigned kept. Such a value falls through to the walk.

   Otherwise [value q v] is the exact integer interval of [v]'s machine value when rendered at [q],
   or [None]. It is not {!interval_of}: that bounds a value as if the operands were exact, so at
   double it misses a leaf's conversion to byte (an embedded index of 256 compares equal to 0), and
   a final bound does not say that no operator wrapped on the way. Each leaf must convert to [q]
   without changing value, and each operator's result must fit what [q] computes in. Exact integers
   then compute the same in C integer arithmetic and in float. The operators are a list, not a
   default: a range says nothing of an operator's domain ([FMA] has a range and no integer spelling,
   an integer [Div] truncates).

   A comparison at a float [q] also holds with one operand exact there and the other an integer read
   converted once: the exact one lies strictly inside [float_exact_int_limit], and an integer past
   the limit rounds monotonically to at least the limit, so no decision flips. That is the gh-343
   one-hot comparison, a uint32 [ids] against an embedded class index in a single product, whose
   collapse the gather rewrite depends on.

   Only precisions and loop extents are read: a decision resting on a node's bounds candidate would
   have to settle it, and a collapse is not worth refusing a later upload. *)
let integer_scope_exact ~ienv ~(scope_prec : Ops.prec) ~(eval : Ops.prec) (v : scalar_t) =
  let holds = interval_fits_exact_in in
  let read q ~from =
    let iv = Interval.dtype_range from in
    Option.some_if (Ops.is_integer from && (holds q iv || Ops.widens_exactly ~from ~to_:q)) iv
  in
  let integer_read = function
    | Get (tn, _) | Get_merge_buffer (tn, _) | Get_dynamic { tn; _ } -> Ops.is_integer (tn_prec tn)
    | Get_local { tn; _ } | Local_scope { id = { tn; _ }; _ } -> Ops.is_integer (tn_prec tn)
    | _ -> false
  in
  let rec value q v =
    let result iv = Option.some_if (holds (Ops.operator_prec q) iv) iv in
    let unary rule a = Option.bind (value q a) ~f:(fun i -> result (rule i)) in
    let binary rule a b =
      match (value q a, value q b) with Some i, Some j -> result (rule i j) | _ -> None
    in
    let truth operands =
      Option.some_if
        (List.for_all operands ~f:(fun a -> Option.is_some (value q a)))
        Interval.bool_range
    in
    let comparison a b =
      match (value q a, value q b) with
      | Some _, Some _ -> Some Interval.bool_range
      | Some _, None when Ops.is_float q && integer_read b -> Some Interval.bool_range
      | None, Some _ when Ops.is_float q && integer_read a -> Some Interval.bool_range
      | _ -> None
    in
    match v with
    | Constant c ->
        let iv = Interval.point c in
        Option.some_if (holds q iv) iv
    | Embed_index idx ->
        let iv = interval_of_index ienv idx in
        Option.some_if (holds q iv) iv
    | Get (tn, _) | Get_merge_buffer (tn, _) | Get_dynamic { tn; _ } | Get_local { tn; _ } ->
        read q ~from:(tn_prec tn)
    | Local_scope { id; body; _ } -> (
        (* Top-down simplification still sees an inner scope here. Its local holds the body's value
           where that fits, and otherwise something of its own precision. *)
        let from = tn_prec id.tn in
        let held =
          match body with
          | Set_local (id2, w) when equal_scope_id id id2 && Ops.is_integer from ->
              Option.filter (value from w) ~f:(holds from)
          | _ -> None
        in
        match held with Some iv -> Option.some_if (holds q iv) iv | None -> read q ~from)
    | Unop (op, (a, _)) -> (
        match op with
        | Identity | Trunc -> value q a
        | Neg -> unary Interval.neg a
        | Relu -> unary Interval.relu a
        | Satur01 -> unary Interval.satur01 a
        | Not -> truth [ a ]
        | Exp | Log | Exp2 | Log2 | Sin | Cos | Sqrt | Recip | Recip_sqrt | Tanh_approx
        | Uint4x32_to_prec_uniform1 ->
            None)
    | Round_read _ -> None
    | Binop (op, (a, _), (b, _)) -> (
        match op with
        | Arg1 -> value q a
        | Arg2 -> value q b
        | Add -> binary Interval.add a b
        | Sub -> binary Interval.sub a b
        | Mul -> binary Interval.mul a b
        | Max -> binary Interval.max_ a b
        | Min -> binary Interval.min_ a b
        | Mod -> binary Interval.mod_ a b
        | Cmplt | Cmple | Cmpeq | Cmpne -> comparison a b
        | And | Or -> truth [ a; b ]
        | Div | Relu_gate | Satur01_gate | ToPowOf | Threefry4x32_crypto | Threefry4x32_light
        | Uint4x32_to_prec_uniform_lane ->
            None)
    | Ternop (Where, _, (a, _), (b, _)) -> binary Interval.join a b
    | Ternop ((FMA | Mul3), _, _, _) | Constant_bits _ -> None
  in
  let rec holds_a_truth v =
    match v with
    | Unop (op, _) when Ops.(equal_integer_valuation (unop_integer_valuation op) Truth) -> true
    | Binop (op, _, _) when Ops.(equal_integer_valuation (binop_integer_valuation op) Truth) -> true
    | Ternop (Where, _, (a, _), (b, _)) -> holds_a_truth a || holds_a_truth b
    | Local_scope _ | Get_dynamic _ -> false
    | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:holds_a_truth v
  in
  let fits q = Option.exists (value q v) ~f:(holds q) in
  (Ops.equal_prec eval scope_prec && (not (Ops.promoted_to_int scope_prec)) && not (holds_a_truth v))
  || (fits scope_prec && fits eval)

exception
  Unrepresentable_integer_constant of {
    tn : Tn.t option;
    scope : Tn.t option;
    prec : Ops.prec;
    value : float;
  }

let () =
  Stdlib.Printexc.register_printer (function
    | Unrepresentable_integer_constant { tn; scope; prec; value } ->
        let p = Ops.prec_string prec in
        let range =
          match Ops.integer_range prec with
          | Some (lo, hi) -> Printf.sprintf "[%.0f, %.0f]" lo hi
          | None -> "(none)"
        in
        Some
          (Printf.sprintf
             "Low_level.Unrepresentable_integer_constant: the constant %s renders at %s %s%s, but \
              %s; C's conversion is then undefined and the backends drop the store or produce \
              garbage (gh-ocannl-2085). Use a value whose truncation toward zero lies in %s's \
              range %s, or give %s a precision that holds it"
             (Float.to_string value) p
             (match tn with
             | Some tn ->
                 Stdlib.Format.asprintf "in the value stored to tensor node %a" Tn.Debug_name.pp
                   (Tn.debug_name tn)
             | None -> "in a guard condition")
             (match scope with
             | Some scope ->
                 Stdlib.Format.asprintf " (in the inlined computation of %a)" Tn.Debug_name.pp
                   (Tn.debug_name scope)
             | None -> "")
             (if Float.is_finite value then "its truncation toward zero is outside the range"
              else "it is not finite")
             p range
             (match tn with
             | Some tn ->
                 Stdlib.Format.asprintf "tensor node %a" Tn.Debug_name.pp (Tn.debug_name tn)
             | None -> "the operand"))
    | _ -> None)

(* Top-down algebraic simplification and interval-driven comparison folding (pass 1 of
   {!simplify_llc}). *)
let fold_llc static_indices llc =
  let licence = Fp_licence.exact in
  let positive_zero c = Float.(c = 0.) && not (Stdlib.Float.sign_bit c) in
  let negative_zero c = Float.(c = 0.) && Stdlib.Float.sign_bit c in
  (* Exact IEEE unit/signed-zero identities that drop a typed constant operand: [x * 1 = x], [x / 1
     = x], [x - (+0) = x], and [x + (-0) = x]. [x + (+0)] is not one ([-0 + 0 = +0]): it is
     [fp_finite_math]'s. *)
  let strip_exact_identity = function
    | Binop (Mul, llv, (Constant 1., _))
    | Binop (Div, llv, (Constant 1., _))
    | Binop (Mul, (Constant 1., _), llv) ->
        Some llv
    | Binop (Sub, llv, (Constant c, _)) when positive_zero c -> Some llv
    | Binop (Add, llv, (Constant c, _)) when negative_zero c -> Some llv
    | Binop (Add, (Constant c, _), llv) when negative_zero c -> Some llv
    | _ -> None
  in
  (* gh-ocannl-2258, gh-ocannl-2551: a [Local_scope] whose [id] is read or written outside its own
     body (e.g. by a sibling operand's inlined computation) must not collapse away its binder,
     matching [C_syntax.collapse_exact_scopes]'s [get_local_read_ids] guard. *)
  let externally_referenced_locals =
    let refs = Hash_set.create (module Scope_id) in
    let note owner id =
      if not (Option.exists owner ~f:(equal_scope_id id)) then Hash_set.add refs id
    in
    let rec walk_proc owner (c : t) =
      (match c with Set_local (id, _) -> note owner id | _ -> ());
      fold_stmt_children
        ~stmt:(fun () b -> walk_proc owner b)
        ~scalar:(fun () s -> walk_scalar owner s)
        ~init:() c
    and walk_scalar owner (sc : scalar_t) =
      match sc with
      | Get_local id -> note owner id
      | Local_scope { id; body; _ } -> walk_proc (Some id) body
      | _ ->
          fold_scalar_children
            ~stmt:(fun () b -> walk_proc owner b)
            ~scalar:(fun () s -> walk_scalar owner s)
            ~init:() sc
    in
    walk_proc None llc;
    refs
  in
  let unreferenced_externally id = not (Hash_set.mem externally_referenced_locals id) in
  (* Implements top-down rewriting. The interval environment [ienv] tracks every in-scope symbol's
     bounds (seeded from the static indices, extended per [For_loop]) for the interval-driven
     comparison folds. *)
  let rec loop_proc ~ienv (llc : t) : t =
    let loop = loop_proc ~ienv in
    (* Every scalar a statement holds is rendered at the precision it is simplified at here: a
       store's value at its target's storage precision, a scope local's at its scope's. A
       statement's slot is also evaluated there, and a heterogeneous slot (a guard, a dynamic index,
       a vector argument) at its own annotation (gh-ocannl-1788). *)
    let loop_scalar ((_, prec) as arg) =
      loop_scalar ~ienv ~render:prec ~eval:prec ~divided:false ~preserve_c_type:false arg
    in
    match llc with
    | Noop -> Noop
    | Seq (c1, c2) ->
        let c1 = loop c1 in
        let c2 = loop c2 in
        Seq (c1, c2)
    | For_loop for_config ->
        For_loop
          {
            for_config with
            body =
              loop_proc
                ~ienv:
                  (ienv_extend ienv for_config.index ~from_:for_config.from_ ~to_:for_config.to_)
                for_config.body;
          }
    | Scan_loop ({ index; from_; to_; carried; body; _ } as scan_config) ->
        Scan_loop
          {
            scan_config with
            carried =
              List.map carried ~f:(fun c ->
                  { c with init = fst (loop_scalar (c.init, Lazy.force c.prev.tn.Tn.storage_prec)) });
            body = loop_proc ~ienv:(ienv_extend ienv index ~from_ ~to_) body;
          }
    | Zero_out _ -> llc
    | Set { tn; idcs; llsc; debug } ->
        let store_prec = Lazy.force tn.Tn.storage_prec in
        let llsc =
          match fst (loop_scalar (llsc, store_prec)) with
          (* gh-ocannl-1975: the store rounds it, in the one step a [Round_read] stands for, so this
             is the materialized copy's text. The one place a slot's precision discharges one, since
             a store is the one slot that cannot render wider than its node. *)
          | Round_read (r, t) when Ops.equal_prec t store_prec -> scalar_of_read r
          | llsc -> llsc
        in
        Set { tn; idcs; llsc; debug }
    | Set_dynamic { tn; idcs; dyn_axis; dyn_value; llsc; debug } ->
        (* gh-466: reached via [Schedule.apply]'s simplify of post-rewrite code. The scatter itself
           is never folded; its index value and RHS are. *)
        Set_dynamic
          {
            tn;
            idcs;
            dyn_axis;
            dyn_value = loop_scalar dyn_value;
            llsc = fst (loop_scalar (llsc, Lazy.force tn.Tn.storage_prec));
            debug;
          }
    | Set_from_vec { tn; idcs; length; vec_unop; arg; debug } ->
        Set_from_vec { tn; idcs; length; vec_unop; arg = loop_scalar arg; debug }
    | Set_local (id, llsc) ->
        Set_local (id, fst (loop_scalar (llsc, Lazy.force id.tn.Tn.storage_prec)))
    | Declare_local _ -> llc
    | Comment _ -> llc
    | Staged_compilation _ -> llc
    | Workgroup_barrier -> llc
    (* The base indices and block extents are already static; only the scalar fallback benefits from
       simplification. The statement itself is never folded. *)
    | Tile_mma ({ fallback; _ } as tm) -> Tile_mma { tm with fallback = loop fallback }
    | If { cond = c, cprec; body } -> (
        (* Construct-then-fold (axis-types proposal §2): a guard whose condition the interval
           environment decides is erased -- provably true folds to the body, provably false to
           [Noop]. The comparison folds happen inside [loop_scalar]. *)
        let c', _ = loop_scalar (c, cprec) in
        match c' with
        | Constant f when Float.(f = 0.) -> Noop
        | Constant _ -> loop body
        | _ ->
            (* gh-ocannl-566: a surviving guard is a fact about its body -- narrow the environment
               with it, so the interval queries inside can discharge what only it proves. *)
            If
              {
                cond = (c', cprec);
                body = loop_proc ~ienv:(ienv_narrow_from_cond ienv ~cprec c') body;
              })
  and loop_scalar ~ienv ~render ~eval ~divided ~preserve_c_type ((llsc, prec) : scalar_t * Ops.prec)
      : scalar_t * Ops.prec =
    (* [prec] is the operand's annotation, [eval] the precision its slot evaluates it at: the
       enclosing homogeneous operator's evaluation precision, or a heterogeneous slot's own
       annotation (gh-ocannl-1788). A homogeneous child keeps [eval]; a heterogeneous one is
       evaluated at its own annotation. [render] is the enclosing store's precision, whatever the
       slot (gh-ocannl-1769). [divided]: the slot is under a [Div] with no conversion between
       (gh-ocannl-1958). [preserve_c_type]: an enclosing operator or sibling can observe the
       difference between a narrower C type ({!c_int_typed} / non-[renders_no_wider_at_slot]) and a
       slot-typed [Constant] at [eval] (gh-ocannl-2946). *)
    let own ?(preserve_c_type = false) ((_, p) as arg) =
      loop_scalar ~ienv ~render ~eval:p ~divided:false ~preserve_c_type arg
    in
    let divided = divided || match llsc with Binop (Div, _, _) -> true | _ -> false in
    let at_precision ~preserve_c_type p arg =
      loop_scalar ~ienv ~render ~eval:p
        ~divided:(divided && Ops.equal_prec p eval)
        ~preserve_c_type arg
    in
    let loop_scalar = loop_scalar ~ienv ~render ~eval ~divided ~preserve_c_type in
    let loop_proc = loop_proc ~ienv in
    (* Structural C-type boundary (gh-ocannl-2946): [preserve_c_type = false] holds only at
       truth-only or direct-conversion boundaries (store roots, [If]/[Where] conditions, [And]/[Or]
       operands, [Not] at float slots) and through transparent wrappers ([Arg1]/[Arg2], [Identity]);
       every other operator sets [preserve_c_type = true] on its operands. *)
    (* gh-ocannl-1498: in a [uint4x32] slot the SOURCE precision of what renders there picks the
       conversion, so a rewrite that hands a child the wrapper's place -- a projection, an
       [Identity], a decided [Where], a unit or signed-zero identity, a [Where] branch or a
       homogeneous operand -- simplifies the child at the slot, where the renderer reads it, not at
       the child's own annotation ([mk_binop] annotates an embedded index at the index precision).
       Arithmetic at [uint4x32] has no rendering, so its folds are out of this rule's scope. *)
    let packed = match Ops.prec_family prec with Packed_integer -> true | _ -> false in
    let at_slot ((v, p) : scalar_arg) : scalar_arg = if packed then (v, prec) else (v, p) in
    (* A scope converts its value into its own precision before the slot converts it again; in a
       [uint4x32] slot, collapsing a scope of another precision would drop that step and re-key the
       conversion. *)
    let collapsible (id : scope_id) (v : scalar_t) =
      let scope_prec = Lazy.force id.tn.Tn.storage_prec in
      let exact_load =
        match v with
        | Get (tn, _) | Get_merge_buffer (tn, _) | Get_dynamic { tn; _ } ->
            Ops.widens_exactly ~from:(Lazy.force tn.Tn.storage_prec) ~to_:scope_prec
        | _ -> false
      in
      ((not packed) || Ops.equal_prec scope_prec prec)
      (* gh-ocannl-1788: a scope also rounds its value to its own precision. Collapsing it is exact
         only when the slot evaluates at that same precision, or when the value is a load whose
         storage precision the scope's widens exactly -- the rounding is then the identity.
         Otherwise a narrow scope collapsed into a wider slot would skip its rounding (a bfloat16
         cast read in a single sum, wherever the scope's local is declared narrow: the GPU backends,
         and cc under [narrow_compute_f32=false]), and a wide scope collapsed into a narrower slot
         would evaluate its arithmetic narrow. This clause covers a float scope; an integer scope
         has its own, last.

         gh-ocannl-1785 extends the rule to a float scope read where the slot evaluates at an
         INTEGER precision: collapsed, its arithmetic would be evaluated at the integer precision,
         every operand converted first ([(uchar)0.5 + (uchar)0.75] where the scope holds 1.25);
         kept, it is computed in float and converted once, where it is read. *)
      && ((not (Ops.is_float scope_prec && (Ops.is_float eval || Ops.is_integer eval)))
         || Ops.equal_prec scope_prec eval || exact_load)
      (* gh-ocannl-1785: an integer scope holding a float-valued value ({!float_valued}) rounds it
         to the scope's precision, as the materialized node's store would. Collapsed, the value
         would reach its consumer unrounded wherever the consumer computes in float -- under an
         operator following its operands, [3 * sqrt(8)] gives 8 where the scope gives [3 * 2] -- and
         the simplifier cannot see which kind of consumer the slot is. *)
      && (not (Ops.is_integer scope_prec && float_valued v))
      (* gh-ocannl-1866: the first clause's [equal_prec scope_prec eval] is a statement about the
         slot's annotation. A narrow slot can render wider ([compute_prec], which lowered code must
         not depend on: gh-ocannl-568), where it would read a collapsed cast unrounded while the
         materialized node holds the rounded value. So a narrowing read stays a scope on every
         backend, and {!C_syntax} rounds it. Only a read: narrow ARITHMETIC computes wide on purpose
         (gh-ocannl-517). *)
      && (not (narrowing_read ~scope_prec v))
      (* gh-ocannl-1958: agreeing precisions are not a typed value. Where the rendering is wider,
         the local's declaration is the conversion, and the arithmetic around a collapsed value
         would run wider. A truth converts exactly, so only a division can tell. *)
      && ((not (Ops.is_float scope_prec))
         || (renders_no_wider ~prec:scope_prec v && not (divided && int_typed v)))
      (* gh-ocannl-1884: an integer scope collapses only where the value provably stays the same. *)
      && ((not (Ops.is_integer scope_prec))
         || exact_load
         || integer_scope_exact ~ienv ~scope_prec ~eval v)
    in
    (* gh-ocannl-1769: an RNG conversion renders at the precision of the store holding it
       ({!is_rng_conversion}), and a scope body is a store at the scope's precision -- the one a
       virtualized packed uniform's lane-extract form ([instantiate_computations]) sized its lane
       index for. Collapsed into a store of another precision, the conversion would re-render there:
       another generator, and past a narrower-laned block an out-of-bounds lane read -- an f16 draw
       (8 lanes) collapsed into an f32 store read lanes 4..7 of a 4-lane block, garbage that x86/gcc
       turned into infinite losses. *)
    let rng_collapsible (id : scope_id) v =
      (not (mentions_rng_conversion v)) || Ops.equal_prec (Lazy.force id.tn.Tn.storage_prec) render
    in
    let preserves_where_fold ~cond ~kept ~dropped =
      preserves_elision_types ~prec:eval kept dropped
      && ((not (mentions_rng_conversion (fst cond))) || mentions_rng_conversion (fst kept))
      && renders_no_wider_at_slot ~prec:eval (fst kept)
      && ((not (c_int_typed ~strict:false ~prec:eval (fst kept)))
         || c_int_typed ~strict:true ~prec:eval (fst dropped))
    in
    let preserve_where_arm ~orig ~simp =
      if
        preserves_scalar_replacement ~eval ~preserve_c_type:true ~orig:(fst orig)
          ~replacement:(fst simp)
      then simp
      else orig
    in
    let local_scope_body, llsc' =
      match llsc with
      | Local_scope opts ->
          (opts.body, Local_scope { opts with body = unflat_lines (nonempty_stmts opts.body) })
      | _ -> (Noop, llsc)
    in
    match llsc' with
    | Constant _ -> (llsc, prec)
    | Constant_bits _ -> (llsc, prec)
    (* gh-ocannl-1788: a leaf keeps its annotation. Re-annotating a load at its storage precision
       erased a request an as-written routine carried before codegen's exit gate could judge it
       ({!validate_operand_precisions}), and in a heterogeneous slot -- where the annotation is the
       evaluation precision -- it changed what the renderer computes. *)
    | Get _ -> (llsc, prec)
    | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
        (* gh-343: defensive -- simplify runs before the one-hot rewrite, so this is unreachable in
           practice; still simplify the dynamic index sub-expression and never fold to a
           constant. *)
        (Get_dynamic { tn; idcs; dyn_axis; dyn_value = own dyn_value }, prec)
    (* Collapsing a single-assignment scope into the enclosing expression demotes its hoisted reads
       to in-expression reads, i.e. moves them relative to any sibling scope body's effects. That is
       unconditionally sound under scope purity (gh-ocannl-584, {!validate_scope_bodies}): sibling
       bodies touch only their own locals, so no read can observe where it was placed. *)
    (* The collapsed value takes the scope's place, so it keeps the scope's annotation: the
       semantics in a heterogeneous slot, and in a homogeneous one the slot's precision or the
       scope's -- the latter, when the two differ, describes neither the value nor the slot, which
       {!describe_operand_precisions} repairs downstream. *)
    | Local_scope { id; body = Set_local (id2, v); _ }
      when equal_scope_id id id2 && unreferenced_externally id && collapsible id v
           && rng_collapsible id v ->
        (fst (loop_scalar (v, Lazy.force id.tn.Tn.storage_prec)), prec)
    | Local_scope ({ id; body = Seq (Set_local (id1, v1), Set_local (id2, v2)); _ } as opts)
      when equal_scope_id id id1 && equal_scope_id id id2 && unreferenced_externally id
           && collapsible id v1 && rng_collapsible id v1 && rng_collapsible id v2 -> (
        match substitute_unrounded_local ~id ~value:v1 v2 with
        | Some result when collapsible id result ->
            (fst (loop_scalar (result, Lazy.force id.tn.Tn.storage_prec)), prec)
        | Some _ | None -> (Local_scope { opts with body = loop_proc local_scope_body }, prec))
    (* gh-ocannl-1975: a narrowing read the clause above refuses to collapse rounds in-expression,
       so the schedule's recognizers and the vectorizer see a read of the enclosing statement. Only
       a plain load, or a cast of one: what else [narrowing_read] accepts reaches no tile or lane,
       and stays the scope [C_syntax] pins. A [uint4x32] slot keys its conversion on what renders
       there, so it keeps the scope too. *)
    | Local_scope ({ id; body = Set_local (id2, v); _ } as opts)
      when equal_scope_id id id2 && unreferenced_externally id && (not packed)
           && narrowing_read ~scope_prec:(Lazy.force id.tn.Tn.storage_prec) v -> (
        let scope_prec = Lazy.force id.tn.Tn.storage_prec in
        match fst (own (v, scope_prec)) with
        | Get (tn, idcs) -> (Round_read (Read_get (tn, idcs), scope_prec), prec)
        | Round_read (r, t) -> (Round_read (Read_round (r, t), scope_prec), prec)
        | _ -> (Local_scope { opts with body = loop_proc local_scope_body }, prec))
    | Local_scope opts -> (Local_scope { opts with body = loop_proc local_scope_body }, prec)
    | Get_local _ -> (llsc, prec)
    | Get_merge_buffer _ -> (llsc, prec)
    | Round_read (r, t) ->
        let rec loop_read ~eval (r : read) : read =
          match r with
          | Read_constant _ | Read_constant_bits _ | Read_get _ | Read_local _ | Read_merge_buffer _
            ->
              r
          | Read_get_dynamic gd -> Read_get_dynamic { gd with dyn_value = own gd.dyn_value }
          | Read_round (inner, t') -> Read_round (loop_read ~eval:t' inner, t')
          | Read_local_scope opts -> (
              let v' =
                fst
                  (own
                     ( Local_scope
                         {
                           id = opts.id;
                           body = opts.body;
                           orig_indices = opts.orig_indices;
                           mint = opts.mint;
                         },
                       eval ))
              in
              (* gh-ocannl-2809, gh-ocannl-2871: a collapse the slot's precision permits (rounding
                 to the scope's own precision, say) can yield arithmetic, which cannot sit in a
                 [read]: keep the scope. *)
              match read_of_scalar v' with
              | Some r' -> r'
              | None -> Read_local_scope { opts with body = loop_proc opts.body })
        in
        (Round_read (loop_read ~eval:t r, t), prec)
    (* gh-ocannl-1468: an index embedded into a [uint4x32] slot stays an index. The renderer picks
       the conversion by its SOURCE precision -- [int32_to_uint4x32] spreads an index over four
       words, [double_to_uint4x32] copies a double's bit pattern -- so folding it to a [Constant]
       re-keys the conversion and changes the random bits drawn from it. Inlined beneath a threefry
       or materialized, a counter reaches this arm at its [uint4x32] slot (gh-ocannl-1498), so both
       placements keep the [int32] conversion every default random stream was drawn with. Into a
       scalar precision both conversions convert the index's value, so the fold stays there. *)
    | Embed_index (Fixed_idx _ | Sub_axis)
      when match Ops.prec_family prec with Packed_integer -> true | _ -> false ->
        (llsc, prec)
    (* gh-ocannl-2018: an index past an integer slot's range converts from an integer, modularly. A
       [Constant] would convert from a double, where that is undefined. *)
    | Embed_index (Fixed_idx i)
      when Ops.is_integer eval && not (Ops.integer_leaf_holds eval (Float.of_int i)) ->
        (llsc, prec)
    | Embed_index (Fixed_idx i) -> (Constant (Float.of_int i), prec)
    | Embed_index Sub_axis -> (Constant 0., prec)
    | Embed_index (Iterator _) -> (llsc, prec)
    | Embed_index (Affine _) -> (llsc, prec) (* Cannot simplify affine expressions to constants *)
    | Embed_index (Concat _) -> (llsc, prec) (* Cannot simplify concat to constants *)
    | Binop (Arg1, llv1, (discarded, _)) ->
        let v1 = loop_scalar (at_slot llv1) in
        (strip_or_pin_projection ~op:Ops.Arg1 ~kept_arg:v1 ~discarded, prec)
    | Binop (Arg2, (discarded, _), llv2) ->
        let v2 = loop_scalar (at_slot llv2) in
        (strip_or_pin_projection ~op:Ops.Arg2 ~kept_arg:v2 ~discarded, prec)
    (* gh-ocannl-1498: an RNG binop is never folded itself ([Ops.interpret_binop] has no reading of
       it on doubles), but its operands are simplified like any others. So a producer inlined
       beneath a threefry goes through the same rewrites as its materialized setter, whose
       right-hand side the [Set] arm simplifies at the node's own precision. Each operand is
       simplified into the slot the renderer converts it to: a threefry renders both operands at the
       slot's precision ([uint4x32] in well-typed code), the lane conversion each operand at the
       operand's own. *)
    | Binop
        ( ((Threefry4x32_crypto | Threefry4x32_light | Uint4x32_to_prec_uniform_lane) as op),
          (v1, prec1),
          (v2, prec2) ) ->
        let ps = operand_eval_precisions ~eval (Ops.Binop op) [| prec1; prec2 |] in
        ( Binop (op, own ~preserve_c_type:true (v1, ps.(0)), own ~preserve_c_type:true (v2, ps.(1))),
          prec )
    | Binop (ToPowOf, (Constant _, prec1), (Constant exponent, prec2))
      when Ops.is_float (Ops.promote_prec prec1 prec2)
           && Float.is_finite exponent && Float.is_integer exponent ->
        (* Host-float folding would multiply at f64, unlike the target's f32 helper for single and
           narrow storage. Keep integer powers for codegen so constants and materialized bases share
           the same multiplication and reciprocal rounding. *)
        (llsc, prec)
    (* gh-ocannl-1785: at an integer evaluation precision the renderer converts each constant
       operand to the integer precision first, so folding in double agrees with it only over
       integral constants -- [10 rem 2.83] would fold to 1.51 where [Mod] converts its operand and
       gives [10 % 2].

       gh-ocannl-2018: and only where a leaf can hold the result. [(uchar)300.0] is undefined, so a
       byte [200 + 100] stays an operator: the store converts its [int] 300 to 44, and [Min] reads
       300, which no wrapped fold would give. A uint32 [3 - 5] stays too, wrapping in the kernel. An
       out-of-range operand needs no check: its conversion is undefined as written, so a fold to a
       value that fits is a refinement. An integer [Div] truncates, and a double quotient can round
       onto a neighboring integer, so it folds only where it divides exactly. *)
    | Binop (op, (Constant c1, _), (Constant c2, _))
      when Ops.is_integer eval
           && not
                (Float.is_integer c1 && Float.is_integer c2
                && Ops.integer_leaf_holds eval (Ops.interpret_binop op c1 c2)
                && ((not (Ops.equal_binop op Div)) || Float.(Stdlib.Float.rem c1 c2 = 0.))) ->
        (llsc, prec)
    | Binop (op, (Constant c1, _), (Constant c2, _)) ->
        (* Folded in double and rounded once, to its slot's precision by the closing walk at a
           narrow float (gh-ocannl-2046) and by the literal's parse otherwise. For operands
           representable at the target precision (f32, f16, bf16) that is the target's correctly
           rounded result: 53 >= 2p + 2 bits, so double rounding is innocuous. A constant that is
           not representable there is rounded once after folding, where a kernel would round each
           operand first -- the documented choice. Decline when folding would change an observable C
           type (e.g. a C-[int] comparison becoming a float literal under [Div] or beside
           [Tanh_approx], gh-ocannl-2946). *)
        let folded = Constant (Ops.interpret_binop op c1 c2) in
        if preserves_scalar_replacement ~eval ~preserve_c_type ~orig:llsc ~replacement:folded then
          (folded, prec)
        else (llsc, prec)
    | Binop (ToPowOf, llv1, llv2) -> (
        let ps = operand_eval_precisions ~eval (Ops.Binop ToPowOf) [| snd llv1; snd llv2 |] in
        let v1 = at_precision ~preserve_c_type:true ps.(0) llv1 in
        let v2 = at_precision ~preserve_c_type:true ps.(1) llv2 in
        let result = (Binop (ToPowOf, v1, v2), prec) in
        match fp_algebra_step ~eval ~preserve_c_type licence result with
        | Some r -> (fst (loop_scalar r), prec)
        | None -> result)
    | Binop (op, llv1, llv2) -> (
        match strip_exact_identity llsc with
        | Some llv
          when preserves_scalar_replacement ~eval ~preserve_c_type ~orig:llsc ~replacement:(fst llv)
          ->
            (* Keep the replaced [Binop]'s annotation [prec] so heterogeneous consumers such as a
               [Where] condition keep evaluating at [prec] (gh-ocannl-2946). *)
            (fst (loop_scalar (at_slot llv)), prec)
        | Some _ | None -> (
            match fp_algebra_step ~eval ~preserve_c_type licence (llsc, prec) with
            | Some rewritten -> (fst (loop_scalar rewritten), prec)
            | None ->
                let ps = operand_eval_precisions ~eval (Ops.Binop op) [| snd llv1; snd llv2 |] in
                let child_preserve = match op with Ops.And | Ops.Or -> false | _ -> true in
                let v1 = at_precision ~preserve_c_type:child_preserve ps.(0) llv1 in
                let v2 = at_precision ~preserve_c_type:child_preserve ps.(1) llv2 in
                let result = (Binop (op, v1, v2), prec) in
                if
                  Ops.equal_binop op Ops.And
                  && is_pure_index_conjunction (fst result)
                  && index_comparisons_total ~ienv ~prec (fst result)
                  && ((not preserve_c_type)
                     || c_int_typed ~strict:true ~prec:eval (fst v1)
                        && c_int_typed ~strict:true ~prec:eval (fst v2))
                then
                  (* Two total pure comparisons yield 0/1; their product is an eager conjunction.
                     [Where] still gates its arms, so an unmatched solved index never reads a
                     tensor. *)
                  loop_scalar (Binop (Ops.Mul, v1, v2), prec)
                else if equal_scalar_arg llv1 v1 && equal_scalar_arg llv2 v2 then
                  (* At the rewriting fixpoint, try the interval-driven comparison fold. *)
                  match try_interval_fold ~ienv ~prec:eval ~preserve_c_type (fst result) with
                  | Some c -> (c, prec)
                  | None -> result
                else loop_scalar result))
    | Ternop
        (Where, ((Binop (Cmpeq, (Embed_index a, _), (Embed_index b, _)), _) as cond), then_, else_)
      when Indexing.equal_axis_index a b && preserves_where_fold ~cond ~kept:then_ ~dropped:else_ ->
        (* gh-133 Stage A: a repeated-symbol equality guard whose two embedded indices are
           syntactically identical is always taken; fold it to its then-branch when dropping the
           dead arm preserves integer-slot typing, C-type promotion, and store-width RNG pinning.
           Keep the replaced [Where]'s annotation [prec] so a heterogeneous consumer still evaluates
           the folded expression at [prec]. *)
        let orig = at_slot then_ in
        let v = preserve_where_arm ~orig ~simp:(loop_scalar orig) in
        (fst v, prec)
    | Ternop (op, llv1, llv2, llv3) ->
        (* A [Where]'s branches, and every operand of a homogeneous ternop, render at its slot. *)
        let ps = operand_eval_precisions ~eval (Ops.Ternop op) [| snd llv1; snd llv2; snd llv3 |] in
        let llv1 = match op with Ops.Where -> llv1 | _ -> at_slot llv1 in
        let llv2 = at_slot llv2 and llv3 = at_slot llv3 in
        let v1, v2, v3 =
          match op with
          | Ops.Where ->
              (* A condition is independent of an enclosing division, even at the same precision. *)
              let v1 =
                let simp = own (fst llv1, ps.(0)) in
                if mentions_rng_conversion (fst llv1) && not (mentions_rng_conversion (fst simp))
                then llv1
                else simp
              in
              let v2 =
                preserve_where_arm ~orig:llv2 ~simp:(at_precision ~preserve_c_type:true ps.(1) llv2)
              in
              let v3 =
                preserve_where_arm ~orig:llv3 ~simp:(at_precision ~preserve_c_type:true ps.(2) llv3)
              in
              (v1, v2, v3)
          | Ops.FMA | Ops.Mul3 ->
              ( at_precision ~preserve_c_type:true ps.(0) llv1,
                at_precision ~preserve_c_type:true ps.(1) llv2,
                at_precision ~preserve_c_type:true ps.(2) llv3 )
        in
        let result = (Ternop (op, v1, v2, v3), prec) in
        if equal_scalar_arg llv1 v1 && equal_scalar_arg llv2 v2 && equal_scalar_arg llv3 v3 then
          match op with
          | Ops.Where -> (
              (* Interval-decided condition: fold to the taken branch, settling any tensor-node
                 bounds the decision consumed (binding constraint 2), provided dropping the dead arm
                 and the condition preserves integer-slot typing, C-type promotion, and store-width
                 RNG pinning. Keep the replaced [Where]'s annotation [prec] for heterogeneous
                 consumers. *)
              match unanimous_truth ~ienv ~prec:(snd v1) (fst v1) with
              | None -> result
              | Some c ->
                  let kept, dropped =
                    if Interval.definitely_true c.ival then (v2, v3) else (v3, v2)
                  in
                  if preserves_where_fold ~cond:v1 ~kept ~dropped then (
                    settle_srcs c;
                    (fst kept, prec))
                  else result)
          | _ -> result
        else loop_scalar result
    | Unop (Identity, llsc) -> (fst (loop_scalar (at_slot llsc)), prec)
    (* Packed random bits have no float interpretation, even for a literal seed. *)
    | Unop (Uint4x32_to_prec_uniform1, (Constant _, _)) -> (llsc, prec)
    (* gh-ocannl-1785: at an integer evaluation precision a real-valued operator yields a float the
       renderer carries in float to its conversion point, where a folded [Constant] would be
       converted wherever it is read -- [2 * sin(1)] would fold its sine to 0.84 and render [2 *
       (uchar)0.84]. A non-integral operand is converted first by the renderer, unlike the fold. As
       for a binop, a leaf must also hold the result (gh-ocannl-2018): uint32 [Neg 3] compares above
       zero, where a fold to -3 compared below it. *)
    | Unop (op, (Constant c, _))
      when Ops.is_integer eval
           && (Ops.equal_integer_valuation (Ops.unop_integer_valuation op) Ops.Real_valued
              || (not (Float.is_integer c))
              || not (Ops.integer_leaf_holds eval (Ops.interpret_unop op c))) ->
        (llsc, prec)
    (* cc computes double Tanh_approx through tanhf. Even a truth-only consumer observes underflow
       of its argument to float, so this width matters outside arithmetic too. *)
    | Unop (Tanh_approx, (Constant _, _)) when not (renders_no_wider_at_slot ~prec:eval llsc) ->
        (llsc, prec)
    | Unop (op, (Constant c, _)) ->
        let folded = Constant (Ops.interpret_unop op c) in
        if preserves_scalar_replacement ~eval ~preserve_c_type ~orig:llsc ~replacement:folded then
          (folded, prec)
        else (llsc, prec)
    | Unop (op, llsc) ->
        let ps = operand_eval_precisions ~eval (Ops.Unop op) [| snd llsc |] in
        let child_preserve = match op with Ops.Not -> not (Ops.is_float eval) | _ -> true in
        let v = at_precision ~preserve_c_type:child_preserve ps.(0) llsc in
        let result = (Unop (op, v), prec) in
        if equal_scalar_arg llsc v then result else loop_scalar result
  in
  loop_proc ~ienv:(ienv_of_static_indices static_indices) llc

(* Constant closing (pass 2 of {!simplify_llc}): checks every constant against its evaluation slot's
   integer range and FP16 cutoff, and rounds narrow-float constants to their slot's precision. Reads
   nothing from {!fold_llc}. *)
let close_constants (llc : t) : t =
  (* gh-ocannl-2112: a constant is checked at the precision its slot evaluates it at, by the same
     discipline [fold_llc]'s [loop_scalar] simplifies under (gh-ocannl-1788): a store's value at its
     node's storage precision, kept by every homogeneous operator, while a heterogeneous slot (a
     [Where] condition, a dynamic index, a vector argument, a [Round_prec] or uint4x32 conversion
     operand) evaluates its operand at the operand's own annotation. An index bound -- [Stage]'s
     edge guard [Where (idx < extent, load, 0)], a launch or fringe guard -- is evaluated at index
     precision, so however far past the cutoff its extent lies it is no fp16 constant. The node's
     storage precision must be narrow as well: the refusal's remedy is to widen that node, which
     does nothing for a narrow slot inside a wide node's statement. [fp16_tn] is the node that check
     names: the statement's, or the inlined computation's within it; [None] in a guard. *)
  let check_fp16 fp16_tn ~eval c =
    match fp16_tn with
    | None -> ()
    | Some tn ->
        if
          Ops.exceeds_fp16_cutoff c && Ops.is_up_to_fp16 eval
          && Ops.is_up_to_fp16 (Lazy.force tn.Tn.storage_prec)
        then
          raise
          @@ Utils.User_error
               (Stdlib.Format.asprintf
                  "Constant %s is too big for FP16 aka. half precision, risk of overflow; increase \
                   precision of tensor node %a"
                  (Float.to_string c) Tn.Debug_name.pp (Tn.debug_name tn))
  in
  (* gh-ocannl-2085: at the same slot precision, and whatever the fp16 cutoff says, a constant whose
     conversion to a scalar integer [eval] is undefined is refused. [tn] is the statement's
     destination, the node a user acts on, and [scope] the innermost inlined computation. *)
  let check_constant ~tn ~scope ~eval c =
    if Option.is_some (Ops.integer_range eval) && not (Ops.integer_constant_converts eval c) then
      raise (Unrepresentable_integer_constant { tn; scope; prec = eval; value = c });
    check_fp16 (match scope with Some _ -> scope | None -> tn) ~eval c
  in
  (* gh-ocannl-2046: a constant is a value of its slot's precision. At a narrow float evaluation
     precision every GPU renderer converts the literal to it, and a materialized node's store rounds
     it, while a backend computing that format wider ([narrow_compute_f32] on cc, fp8 on Metal) kept
     it unrounded in a virtual node or in narrow arithmetic. Rounding here, after every fold, gives
     every backend and placement the one value, at no run-time cost: a folded constant is rounded
     once, the fold arm's documented choice, and rounding is idempotent, so a later simplify keeps
     it. The checks read the UNROUNDED value: a literal past fp16's range rounds to an infinity,
     which [Ops.exceeds_fp16_cutoff] passes on purpose (reduction identities, gh-ocannl-547). The
     fp16 cutoff reads the rounded value too, which is what a later simplify (a schedule's) sees: a
     literal just below the cutoff can round onto it, and accepting it here would refuse it
     there. *)
  let close_constant ~tn ~scope ~eval c =
    check_constant ~tn ~scope ~eval c;
    if Ops.is_narrow_float eval then (
      let rounded = Ops.round_to_prec eval c in
      check_fp16 (match scope with Some _ -> scope | None -> tn) ~eval rounded;
      Constant rounded)
    else Constant c
  in
  (* An integer exponent of a float power is no value of the slot: [C_syntax.integer_power_doc]
     renders it as repeated multiplication, so rounding it would change the operator (fp8 [x ** 9]
     would become [x ** 8]). It is still checked. *)
  let integer_exponent ~eval c = Ops.is_float eval && Float.is_finite c && Float.is_integer c in
  (* [within] is [Some dest] inside an inlined computation: the refusal still names the statement's
     destination [dest]. The walk checks each constant and returns the code with each constant at
     its slot's value. *)
  let rec round_proc ~within llc =
    let loop = round_proc ~within in
    let at_storage tn llsc =
      round_float ~tn:(Some tn) ~scope:None ~eval:(Lazy.force tn.Tn.storage_prec) llsc
    in
    match llc with
    (* No scalar child: the map only walks the statement children, in order. *)
    | Seq _ | For_loop _ | Tile_mma _ | Zero_out _ | Declare_local _ | Noop | Comment _
    | Staged_compilation _ | Workgroup_barrier ->
        map_stmt_bodies ~stmt:loop llc
    | Scan_loop ({ carried; body; _ } as scan_config) ->
        let carried =
          List.map carried ~f:(fun c -> { c with init = at_storage c.prev.tn c.init })
        in
        Scan_loop { scan_config with carried; body = loop body }
    | Set ({ tn; llsc; _ } as set) -> Set { set with llsc = at_storage tn llsc }
    | Set_dynamic ({ tn; dyn_value = v, p; llsc; _ } as set) ->
        let v = round_float ~tn:(Some tn) ~scope:None ~eval:p v in
        Set_dynamic { set with dyn_value = (v, p); llsc = at_storage tn llsc }
    | Set_from_vec ({ tn; vec_unop; arg = arg_scalar, p; _ } as set) ->
        let arg_scalar =
          if Ops.is_homogeneous_prec_vec_unop vec_unop then at_storage tn arg_scalar
          else round_float ~tn:(Some tn) ~scope:None ~eval:p arg_scalar
        in
        Set_from_vec { set with arg = (arg_scalar, p) }
    | Set_local (id, llsc) -> (
        match within with
        | Some dest ->
            Set_local
              ( id,
                round_float ~tn:dest ~scope:(Some id.tn)
                  ~eval:(Lazy.force id.tn.Tn.storage_prec)
                  llsc )
        | None -> Set_local (id, at_storage id.tn llsc))
    | If { cond = _, p; _ } ->
        (* A guard feeds no node: the fp16 check passes it, and it is rounded at its own precision,
           before the body. *)
        map_stmt_children ~stmt:loop ~scalar:(round_float ~tn:None ~scope:None ~eval:p) llc
  and round_float ~tn ~scope ~eval llsc =
    let loop = round_float ~tn ~scope ~eval in
    let own (v, p) = (round_float ~tn ~scope ~eval:p v, p) in
    let at_eval (v, p) = (loop v, p) in
    let operands op args =
      let ps = operand_eval_precisions ~eval op (Array.map args ~f:snd) in
      Array.mapi args ~f:(fun i (v, p) -> (round_float ~tn ~scope ~eval:ps.(i) v, p))
    in
    match llsc with
    | Constant c -> close_constant ~tn ~scope ~eval c
    | Constant_bits _ -> llsc (* An int64 literal: its integer conversions are defined. *)
    | Local_scope ({ body; _ } as opts) ->
        Local_scope { opts with body = round_proc ~within:(Some tn) body }
    | Ternop (op, v1, v2, v3) ->
        let vs = operands (Ops.Ternop op) [| v1; v2; v3 |] in
        Ternop (op, vs.(0), vs.(1), vs.(2))
    | Binop (Ops.ToPowOf, v1, (Constant c, p2)) when integer_exponent ~eval c ->
        check_constant ~tn ~scope ~eval c;
        Binop (Ops.ToPowOf, at_eval v1, (Constant c, p2))
    | Binop (op, v1, v2) ->
        let vs = operands (Ops.Binop op) [| v1; v2 |] in
        Binop (op, vs.(0), vs.(1))
    | Unop (op, v) -> Unop (op, (operands (Ops.Unop op) [| v |]).(0))
    (* An index converts from an integer, which is defined: only the fp16 check judges it. *)
    | Embed_index (Indexing.Fixed_idx i) ->
        check_fp16 (match scope with Some _ -> scope | None -> tn) ~eval (Float.of_int i);
        llsc
    | Get_dynamic ({ dyn_value; _ } as get) -> Get_dynamic { get with dyn_value = own dyn_value }
    | Round_read (r, t) -> Round_read (round_read ~tn ~scope ~eval:t r, t)
    | Embed_index _ | Get_local _ | Get_merge_buffer (_, _) | Get (_, _) -> llsc
  and round_read ~tn ~scope ~eval (r : read) : read =
    let own ((v, p) : scalar_arg) = (round_float ~tn ~scope ~eval:p v, p) in
    match r with
    | Read_constant c -> (
        match close_constant ~tn ~scope ~eval c with
        | Constant c' -> Read_constant c'
        | _ -> assert false)
    | Read_constant_bits _ | Read_local _ | Read_merge_buffer _ | Read_get _ -> r
    | Read_local_scope ({ body; _ } as opts) ->
        Read_local_scope { opts with body = round_proc ~within:(Some tn) body }
    | Read_get_dynamic ({ dyn_value; _ } as get) ->
        Read_get_dynamic { get with dyn_value = own dyn_value }
    | Read_round (inner, t) -> Read_round (round_read ~tn ~scope ~eval:t inner, t)
  in
  round_proc ~within:None llc

let simplify_llc static_indices llc = llc |> fold_llc static_indices |> close_constants

exception Impure_scope of string

(** gh-ocannl-584: the scope-purity contract. A [Local_scope] body's ONLY effect is on the locals it
    owns — its own scope id, plus ids [Declare_local]d lexically within it. Raises
    [Invalid_argument] on anything else inside a body, at any nesting depth: a tensor-node write
    ([Set], [Set_from_vec], [Set_dynamic], [Zero_out], [Tile_mma]); a [Set_local] of a sibling or
    enclosing scope's local; a [Workgroup_barrier]; and a [Staged_compilation], whose callback emits
    code this cannot inspect.

    The rule exists because a scope body does not execute where it is written. [C_syntax.pp_scalar]
    returns it as a local definition, which [pp_local_defs] emits ahead of the enclosing statement,
    in its own order rather than by the operand's syntactic position (a short-circuiting [Where]
    arm's under the select's condition, gh-ocannl-2145); [simplify_llc] collapses a
    single-assignment scope into the expression, moving its reads the other way; and
    [hoist_cross_statement_cse] lifts a body shared by sibling statements out of the statement
    altogether, to run ONCE ahead of the first user. An effect in a body is therefore placed by none
    of the rules a reader of the expression would expect. Confining bodies to the locals they own
    makes all three placements unobservable to everything OUTSIDE the body, which is what
    {!Affine.read_covered_before} already assumes when it declines to order sibling [Arg] positions,
    and what makes the collapse sound.

    Purity is about a body's effects, and it is not on its own enough for the hoist, which also
    needs the body's INPUTS unchanged across the statements it is lifted over — the obligation of
    [hoist_shared_locals]'s hazard check, which covers tensor reads and scope locals alike
    ({!scope_body_inputs}, over the body's {!affine_relations}).

    The statement match is deliberately exhaustive with no catch-all: a new {!t} constructor breaks
    this build until someone classifies it as body-legal or not.

    The optimizer satisfies the contract by construction: [inline_computation] drops the inlined
    computation's [Set]s and [Zero_out]s, rewriting only the setters of the node being inlined, and
    into [Set_local] of the scope's own id. So this binds hand-built and future-pass IR, at both
    ends of the pipeline — [optimize_proc] on the way in (before any pass can launder a violation
    into a shape later gates would accept) and [C_syntax.compile_proc] on the way out (catching
    anything a later pass constructs). The raw analysis entry points [analyze_proc] and
    [specialize_proc] deliberately do NOT validate: they are the probes that must stay conservative
    on IR they may not trust (see [test/operations/affine_extraction.ml]). *)

let scope_purity_violation_gen (root : [ `Proc of t | `Scalar of scalar_t ]) : string option =
  let reject scope what =
    raise
      (Impure_scope
         (Stdlib.Format.asprintf
            "%s inside the body of local scope v%d_%a -- a scope body is hoisted out of the \
             position it is written in, so its only effect may be on the locals it owns \
             (gh-ocannl-584)"
            what scope.scope_id Tn.Debug_name.pp (Tn.debug_name scope.tn)))
  in
  let wrote construct tn () =
    Stdlib.Format.asprintf "%s writes the tensor node %a" construct Tn.Debug_name.pp
      (Tn.debug_name tn)
  in
  (* [owned] carries the ids the enclosing body may write, extended lexically by [Declare_local];
     [proc] threads it along a [Seq] and returns it. Declarations inside a loop or guard body do not
     escape it. Membership is by whole {!scope_id} ([equal_scope_id]), not by the [scope_id]
     integer: hand-built IR can mint two locals sharing an integer but naming different tensor
     nodes, and codegen renders those as DIFFERENT C variables ([pp_scope_id] concatenates both), so
     an integer-keyed set would let a body write a local it does not own. A list is the right shape
     here -- a body owns one id plus whatever it declares. *)
  let owns owned id = List.mem owned id ~equal:equal_scope_id in
  let rec proc ~scope ~owned (llc : t) : scope_id list =
    let ban what = Option.iter scope ~f:(fun s -> reject s (what ())) in
    match llc with
    | Seq (a, b) -> proc ~scope ~owned:(proc ~scope ~owned a) b
    | For_loop { body; _ } ->
        ignore (proc ~scope ~owned body : scope_id list);
        owned
    | Scan_loop { carried; body; _ } ->
        (* gh-ocannl-696: the carried pair is declared by the construct, so the body's [Set_local]s
           of a [next] are the scan's own; the declarations do not escape the scan. *)
        List.iter carried ~f:(fun c -> scalar ~scope ~owned c.init);
        let owned' = List.fold carried ~init:owned ~f:(fun acc c -> c.next :: c.prev :: acc) in
        ignore (proc ~scope ~owned:owned' body : scope_id list);
        owned
    | If { cond = c, _; body } ->
        scalar ~scope ~owned c;
        ignore (proc ~scope ~owned body : scope_id list);
        owned
    | Declare_local { id; _ } -> id :: owned
    | Set_local (id, llsc) ->
        if Option.is_some scope && not (owns owned id) then
          ban (fun () ->
              Stdlib.Format.asprintf "a Set_local of %s%a, a local the body does not own,"
                (scope_local_prefix id.scope_id) Tn.Debug_name.pp (Tn.debug_name id.tn));
        scalar ~scope ~owned llsc;
        owned
    | Zero_out tn ->
        ban (wrote "Zero_out" tn);
        owned
    | Set { tn; llsc; _ } ->
        ban (wrote "Set" tn);
        scalar ~scope ~owned llsc;
        owned
    | Set_dynamic { tn; dyn_value = v, _; llsc; _ } ->
        ban (wrote "Set_dynamic" tn);
        scalar ~scope ~owned v;
        scalar ~scope ~owned llsc;
        owned
    | Set_from_vec { tn; arg = a, _; _ } ->
        ban (wrote "Set_from_vec" tn);
        scalar ~scope ~owned a;
        owned
    | Tile_mma { d = d_tn, _; fallback; _ } ->
        ban (wrote "Tile_mma" d_tn);
        ignore (proc ~scope ~owned fallback : scope_id list);
        owned
    (* Neither is scope-local state, and neither can be placed by the hoisting rules: a barrier is a
       synchronization effect, and a staged callback emits code this walk cannot see. *)
    | Workgroup_barrier ->
        ban (fun () -> "a Workgroup_barrier, a synchronization effect,");
        owned
    | Staged_compilation _ ->
        ban (fun () -> "a Staged_compilation, whose callback emits code that cannot be inspected,");
        owned
    | Noop | Comment _ -> owned
  and scalar ~scope ~owned (llsc : scalar_t) : unit =
    match llsc with
    (* A nested body starts from its own id alone: it owns neither its parent's local nor a
       sibling's, so it cannot make their emission order observable. *)
    | Local_scope { id; body; _ } ->
        ignore (proc ~scope:(Some id) ~owned:[ id ] body : scope_id list)
    | Get_dynamic { dyn_value = v, _; _ } -> scalar ~scope ~owned v
    | Ternop (_, (s1, _), (s2, _), (s3, _)) ->
        scalar ~scope ~owned s1;
        scalar ~scope ~owned s2;
        scalar ~scope ~owned s3
    | Binop (_, (s1, _), (s2, _)) ->
        scalar ~scope ~owned s1;
        scalar ~scope ~owned s2
    | Unop (_, (s, _)) -> scalar ~scope ~owned s
    | Round_read (r, _) -> scalar ~scope ~owned (scalar_of_read r)
    | Get_local _ | Get _ | Get_merge_buffer _ | Constant _ | Constant_bits _ | Embed_index _ -> ()
  in
  match
    match root with
    | `Proc llc -> ignore (proc ~scope:None ~owned:[] llc : scope_id list)
    | `Scalar llsc -> scalar ~scope:None ~owned:[] llsc
  with
  | () -> None
  | exception Impure_scope msg -> Some msg

let scope_purity_violation (llc : t) : string option = scope_purity_violation_gen (`Proc llc)

(** The scalar form: pass a [Local_scope] to ask whether ITS body is pure — [scope_purity_violation]
    on a bare body would walk it with no enclosing scope and find nothing. *)
let scope_purity_violation_scalar (llsc : scalar_t) : string option =
  scope_purity_violation_gen (`Scalar llsc)

let validate_scope_bodies (llc : t) : unit =
  Option.iter (scope_purity_violation llc) ~f:(fun msg ->
      invalid_arg ("Low_level.validate_scope_bodies: " ^ msg))

(** Alpha-equivalence comparison for CSE: compare two [scalar_t] trees ignoring concrete [scope_id]
    integers and fresh iterator symbols BOUND WITHIN the compared trees, but verifying
    cross-reference consistency via renaming maps. Symbols and scope ids that are free in the
    compared trees (e.g. enclosing loop iterators) must be exactly equal: renaming them would
    conflate distinct runtime values -- the backward stale-local bug (a nested recomputation of a
    virtual node at inner loop indices was judged equal to the enclosing iteration's recomputation
    and replaced by a [Get_local] of the outer, stale local). *)
let cse_equal_scalar s1 s2 =
  let _, equal_scalar, _ = alpha_comparators () in
  equal_scalar s1 s2

let eliminate_common_subexpressions llc =
  (* CSE operates within a single scalar expression tree per statement. *)
  let cse_scalar llsc =
    (* Association list: (representative Local_scope scalar, its scope_id) *)
    let seen : (scalar_t * scope_id) list ref = ref [] in
    let with_saved_seen f =
      let saved = !seen in
      let res = f () in
      seen := saved;
      res
    in
    (* gh-ocannl-2052: the child maps visit operands left to right, so the first alpha-equal scope
       in program order is kept and later operands read the definition on their left. Pin:
       [operand_walk_order]. *)
    let rec loop_read (r : read) : read =
      match r with
      | Read_local_scope { id; body; orig_indices; mint } -> (
          (* First CSE within the body (bottom-up: inner scopes first); discard inner definitions so
             they do not leak to sibling subtrees. *)
          let body = with_saved_seen (fun () -> loop_proc body) in
          let result_read = Read_local_scope { id; body; orig_indices; mint } in
          let result_scalar = Local_scope { id; body; orig_indices; mint } in
          (* Search for an alpha-equivalent Local_scope already seen at this level *)
          let found =
            List.find_map !seen ~f:(fun (prev_scalar, prev_id) ->
                if cse_equal_scalar prev_scalar result_scalar then Some prev_id else None)
          in
          match found with
          | Some existing_id -> Read_local existing_id
          | None ->
              seen := (result_scalar, id) :: !seen;
              result_read)
      | _ -> map_read_children ~stmt:loop_proc ~scalar:loop_scalar ~read:loop_read r
    and loop_scalar (llsc : scalar_t) : scalar_t =
      match llsc with
      | Local_scope { id; body; orig_indices; mint } ->
          scalar_of_read (loop_read (Read_local_scope { id; body; orig_indices; mint }))
      | _ -> map_scalar_children ~stmt:loop_proc ~scalar:loop_scalar ~read:loop_read llsc
    (* Each statement gets its own scope: codegen wraps in { } when local defs exist, so sibling
       statements can't reference each other's Local_scope declarations. A scan's init and a guard's
       condition are each their own statement for scope-sharing purposes, like a [Set_local]; the
       guarded body is walked after the condition's definitions are dropped. Only these can occur in
       a scope body: a tensor write there ([Set_dynamic] included) is impure, refused by
       {!validate_scope_bodies} (ahrefs/ocannl#2744). *)
    and own_scope (llsc : scalar_t) : scalar_t = with_saved_seen (fun () -> loop_scalar llsc)
    and loop_proc (llc : t) : t =
      match llc with
      | Tile_mma _ -> llc (* Opaque: no CSE into the cooperative statement or its fallback. *)
      | _ -> map_stmt_children ~stmt:loop_proc ~scalar:own_scope llc
    in
    loop_scalar llsc
  in
  (* A [Set_dynamic]'s index and value get a scope each, though C_syntax renders their definitions
     in one block (ahrefs/ocannl#2744). The one-hot scatter's read-back gather repeats the scatter's
     index scope under the same id, which {!Scope_order.plan} defines once, so sharing would save no
     computation; it would only turn the gather's copy into a [Get_local], and the gather is the
     scatter's own read-modify-write only while the two indices are structurally equal
     ({!stmt_write_for_read}, gh-ocannl-1244). *)
  let rec loop_proc (llc : t) : t =
    match llc with
    | Tile_mma _ -> llc
    | _ -> map_stmt_children ~stmt:loop_proc ~scalar:cse_scalar llc
  in
  loop_proc llc

(** Collect all top-level [Local_scope] nodes from a scalar expression tree. Returns a list of
    [(local_scope_scalar, scope_id)] pairs. Does not recurse into nested [Local_scope] bodies. *)
let collect_local_scopes_in_scalar (llsc : scalar_t) : (scalar_t * scope_id) list =
  let rec loop acc (llsc : scalar_t) =
    match llsc with
    | Local_scope { id; _ } -> (llsc, id) :: acc
    | _ -> fold_scalar_children ~stmt:(fun acc _ -> acc) ~scalar:loop ~init:acc llsc
  in
  List.rev (loop [] llsc)

(** The ids of the [Local_scope]s [collect_local_scopes_in_scalar] reports that sit outside every
    [Where] arm: C_syntax renders an arm's definitions under the select's condition
    (gh-ocannl-2145), and a gate's ahead of the statement. *)
let unconditional_scope_ids_in_scalar (llsc : scalar_t) : scope_id list =
  let rec loop acc (llsc : scalar_t) =
    match llsc with
    | Local_scope { id; _ } -> id :: acc
    | Ternop (op, (s1, _), _, _) -> (
        match Ops.ternop_conditionality op with
        | Ops.Cond_and_one_arm -> loop acc s1
        | Ops.All_three -> fold_scalar_children ~stmt:(fun acc _ -> acc) ~scalar:loop ~init:acc llsc
        )
    | _ -> fold_scalar_children ~stmt:(fun acc _ -> acc) ~scalar:loop ~init:acc llsc
  in
  loop [] llsc

(** Collect all [Local_scope] candidates from a statement's scalar trees. *)
let collect_local_scopes_in_stmt (stmt : t) : (scalar_t * scope_id) list =
  match stmt with
  | Set { llsc; _ } -> collect_local_scopes_in_scalar llsc
  | Set_from_vec { arg = arg_scalar, _; _ } -> collect_local_scopes_in_scalar arg_scalar
  | Set_local (_, llsc) -> collect_local_scopes_in_scalar llsc
  | _ -> []

(** Replace all [Local_scope] nodes alpha-equivalent to [target] with [Get_local replacement] in a
    scalar expression tree. Also remaps [Get_local] nodes whose [scope_id] is in [stale_ids] to
    point to [replacement], since their original [Local_scope] is being hoisted -- inside the bodies
    of the scopes that stay as well: CSE replaces a copy nested in a sibling's body with a read of
    the statement's own scope, and left behind, such a read names a local nothing declares
    (gh-ocannl-1895). Only the reads move: a nested scope alpha-equivalent to [target] keeps its
    copy, like any nested scope [collect_local_scopes_in_scalar] does not report. *)
let replace_local_scope_in_scalar ~target ~(replacement : scope_id) ~(stale_ids : scope_id list)
    (llsc : scalar_t) : scalar_t =
  let remap_reads body =
    List.fold stale_ids ~init:body ~f:(fun body stale ->
        substitute_local_id_proc ~from:stale ~to_:replacement body)
  in
  let rec loop_read (r : read) : read =
    match r with
    | Read_local_scope _ when cse_equal_scalar (scalar_of_read r) target -> Read_local replacement
    | Read_local id when List.exists stale_ids ~f:(fun stale -> equal_scope_id id stale) ->
        Read_local replacement
    | _ -> map_read_children ~stmt:remap_reads ~scalar:loop ~read:loop_read r
  and loop (llsc : scalar_t) : scalar_t =
    match llsc with
    | Local_scope _ when cse_equal_scalar llsc target -> Get_local replacement
    | Get_local id when List.exists stale_ids ~f:(fun stale -> equal_scope_id id stale) ->
        Get_local replacement
    (* A surviving scope's body only has its reads remapped: [loop] is not re-entered there. *)
    | _ -> map_scalar_children ~stmt:remap_reads ~scalar:loop ~read:loop_read llsc
  in
  loop llsc

(** Replace matching [Local_scope] nodes in a statement's scalar children, and remap stale
    [Get_local] references. *)
let replace_local_scope_in_stmt ~target ~replacement ~stale_ids (stmt : t) : t =
  let repl = replace_local_scope_in_scalar ~target ~replacement ~stale_ids in
  match stmt with
  | Set { tn; idcs; llsc; debug } -> Set { tn; idcs; llsc = repl llsc; debug }
  | Set_from_vec { tn; idcs; length; vec_unop; arg = arg_scalar, arg_prec; debug } ->
      Set_from_vec { tn; idcs; length; vec_unop; arg = (repl arg_scalar, arg_prec); debug }
  | Set_local (id, llsc) -> Set_local (id, repl llsc)
  | other -> other

(* gh-ocannl-1050: [hoist_shared_locals]' hazard check is two queries over {!affine_relations} —
   what a hoisted body reads, and what a statement it is lifted over changes — rather than the four
   hand-rolled walkers it used to share with [Online_softmax]'s write census. *)

let scope_id_of_local (l : Tn.t Affine.local) : scope_id =
  { tn = l.local_tn; scope_id = l.local_id }

(** A [Local_scope] body's inputs: the tensor nodes it reads (a merge-buffer read counting as a read
    of its source node) and the scope locals it reads, at any depth — both halves, since a write to
    either between the hoist point and a later user would make that user read a stale value
    (gh-ocannl-584 review round 2). Over-approximate on purpose: the locals include those the body
    itself owns, which no sibling statement can write, and an enlarged input set only narrows
    hoisting. A projection's dead operand is never evaluated and contributes nothing. *)
let scope_body_inputs (body : t) : Set.M(Tn).t * scope_id list =
  let accs, effs = affine_relations body in
  let reads =
    List.fold accs
      ~init:(Set.empty (module Tn))
      ~f:(fun reads (a : _ Affine.access) -> if a.a_write then reads else Set.add reads a.a_tn)
  in
  List.fold effs ~init:(reads, []) ~f:(fun (reads, locals) (e : _ Affine.statement_effect) ->
      match e.e_kind with
      | Affine.Merge_read tn -> (Set.add reads tn, locals)
      | Affine.Local_read l -> (reads, scope_id_of_local l :: locals)
      | Affine.Local_write _ | Affine.Local_declare _ | Affine.Scope_body | Affine.Barrier
      | Affine.Staged | Affine.Mma ->
          (reads, locals))

(** What a statement changes that a hoisted body could read: the tensor nodes it writes, at any
    depth, and the scope locals it writes at STATEMENT level — [Set_local]s and a scan's carried
    [prev] (its initialization and rotation), inside loop, scan and guard bodies alike. A
    [Local_scope] body's local writes are left out, and must be: scope purity confines them to
    locals the body owns, which no other statement shares (gh-ocannl-584) — while the hoisted body's
    own copy in its first user writes exactly the locals its over-approximate input set names.
    [None] when the statement holds code the hazard check cannot see through or must not move work
    across: [Staged_compilation] (whose accesses are not enumerated), a barrier or a [Tile_mma] (the
    barrier split in [hoist_shared_locals] already keeps those out of a segment). *)
let statement_changes (stmt : t) : (Set.M(Tn).t * scope_id list) option =
  let accs, effs = affine_relations stmt in
  let writes =
    List.fold accs
      ~init:(Set.empty (module Tn))
      ~f:(fun writes (a : _ Affine.access) -> if a.a_write then Set.add writes a.a_tn else writes)
  in
  List.fold effs
    ~init:(Some (writes, []))
    ~f:(fun acc (e : _ Affine.statement_effect) ->
      Option.bind acc ~f:(fun (writes, locals) ->
          match e.e_kind with
          | Affine.Local_write l when not (Affine.in_scope_body e.e_path) ->
              Some (writes, scope_id_of_local l :: locals)
          | Affine.Staged | Affine.Barrier | Affine.Mma -> None
          | Affine.Local_write _ | Affine.Local_read _ | Affine.Local_declare _ | Affine.Scope_body
          | Affine.Merge_read _ ->
              Some (writes, locals)))

let local_reads (llc : t) : int list =
  let open Access_fold in
  let policy =
    {
      discarded_operands = Skip;
      gated_operands = Visit;
      dead_loops = Visit;
      local_scopes = Visit;
      guards = Ignore;
      scan_implicit = Visit;
    }
  in
  let scalar _ reads = function
    | Get_local id -> Continue (id.scope_id :: reads)
    | _ -> Continue reads
  in
  fold ~policy ~hooks:{ (hooks ()) with scalar } ~init:[] llc
  |> List.dedup_and_sort ~compare:Int.compare

(* gh-ocannl-2213: the order a statement's scope definitions are emitted in, shared by the renderer
   ([C_syntax.pp_local_defs] renders {!Scope_order.plan}) and by [Access_fold]'s [Emitted] mode
   ({!Scope_order.emission}). See the interface. *)
module Scope_order = struct
  type key =
    | Select of { cond : scalar_t; prec : Ops.prec; unconverted : bool }
    | Gate of { op : Ops.binop; prec : Ops.prec; first : scalar_t; first_prec : Ops.prec }

  (* Structural, but a float constant by its bits: [0.0] and [-0.0] compare equal as floats yet can
     decide a condition differently ([x / -0.0 > 0]), so they are different conditions (Codex review
     of the gh-ocannl-2213 PR). A key holds no [Local_scope] ({!arms}' and {!gate}'s [cond_defs]
     rule), so a leaf without a nested expression compares as {!equal_scalar_t} does. *)
  let rec equal_cond ~comp_prec ~eval (a : scalar_t) (b : scalar_t) =
    (* An operator's operands as [C_syntax.pp_scalar_op_at] renders them: at the precisions
       {!operand_eval_precisions} gives after [comp_prec] normalizes storage annotations, so an
       annotation overridden by a homogeneous operator or widened by the backend does not tell
       conditions apart (gh-ocannl-2241). [Round_prec] deliberately retains its exact target below.
       Projections use {!Ops.binop_conditionality}, as [Access_fold]'s discarded-operand policy
       does, and compare only the rendered operand at [eval], ignoring both annotations. *)
    let args op xs ys =
      let ps =
        operand_eval_precisions ~eval op
          (Array.of_list (List.map xs ~f:(fun (_, p) -> comp_prec p)))
      in
      let qs =
        operand_eval_precisions ~eval op
          (Array.of_list (List.map ys ~f:(fun (_, p) -> comp_prec p)))
      in
      Array.for_all2_exn ps qs ~f:Ops.equal_prec
      && List.for_alli xs ~f:(fun k (x, _) ->
          equal_cond ~comp_prec ~eval:ps.(k) x (fst (List.nth_exn ys k)))
    in
    match (a, b) with
    | Constant x, Constant y -> Int64.equal (Int64.bits_of_float x) (Int64.bits_of_float y)
    | Round_read (r1, p), Round_read (r2, q) ->
        Ops.equal_prec p q && equal_cond ~comp_prec ~eval:p (scalar_of_read r1) (scalar_of_read r2)
    | Unop (o, x), Unop (o', y) -> Ops.equal_unop o o' && args (Ops.Unop o) [ x ] [ y ]
    | Binop (o, x1, x2), Binop (o', y1, y2) -> (
        Ops.equal_binop o o'
        &&
        match Ops.binop_conditionality o with
        | Only_first -> equal_cond ~comp_prec ~eval (fst x1) (fst y1)
        | Only_second -> equal_cond ~comp_prec ~eval (fst x2) (fst y2)
        | Both_operands | Gated_second -> args (Ops.Binop o) [ x1; x2 ] [ y1; y2 ])
    | Ternop (o, x1, x2, x3), Ternop (o', y1, y2, y3) ->
        Ops.equal_ternop o o' && args (Ops.Ternop o) [ x1; x2; x3 ] [ y1; y2; y3 ]
    | Get_dynamic x, Get_dynamic y ->
        Ops.equal_prec (snd x.dyn_value) (snd y.dyn_value)
        && equal_cond ~comp_prec ~eval:(snd x.dyn_value) (fst x.dyn_value) (fst y.dyn_value)
        && equal_scalar_t
             (Get_dynamic { x with dyn_value = (Constant 0., snd x.dyn_value) })
             (Get_dynamic { y with dyn_value = (Constant 0., snd x.dyn_value) })
    | _ -> equal_scalar_t a b

  let equal_key ?(comp_prec = Fn.id) a b =
    match (a, b) with
    | Select a, Select b ->
        Ops.equal_prec a.prec b.prec
        && Bool.equal a.unconverted b.unconverted
        && equal_cond ~comp_prec ~eval:a.prec a.cond b.cond
    | Gate a, Gate b ->
        Ops.equal_binop a.op b.op && Ops.equal_prec a.prec b.prec
        && Ops.equal_prec a.first_prec b.first_prec
        && equal_cond ~comp_prec ~eval:a.first_prec a.first b.first
    | Select _, Gate _ | Gate _, Select _ -> false

  type 'p lit = { key : key; holds : bool; anywhere : bool; payload : 'p }
  type ('p, 'd) entry = { scope : int; guard : 'p lit list; def : 'd option }

  let same_cond x y = equal_key x.key y.key

  (* [same]: whether two literals test one condition, polarity aside -- {!same_cond} by default; the
     renderer passes its own (see {!plan}). *)
  let equal_lit ?(same = same_cond) x y = same x y && Bool.equal x.holds y.holds
  let equal_guard ~same a b = List.equal (equal_lit ~same) a b

  let equal_paths ~same a b =
    List.length a = List.length b
    && List.for_all a ~f:(fun p -> List.mem b p ~equal:(equal_guard ~same))

  (* The conditions a definition runs under, as a disjunction of [paths] (each a conjunction,
     outermost first), simplified: a path another one is a prefix of is absorbed, and two paths
     differing only in their last condition's polarity merge into their common prefix. [[[]]] is
     unconditional. *)
  let rec normalize_guards ~same paths =
    let equal_guard = equal_guard ~same in
    let paths =
      List.fold paths ~init:[] ~f:(fun acc p ->
          if List.mem acc p ~equal:equal_guard then acc else acc @ [ p ])
    in
    let rec is_prefix a b =
      match (a, b) with
      | [], _ -> true
      | x :: a, y :: b -> equal_lit ~same x y && is_prefix a b
      | _, [] -> false
    in
    let absorbed =
      List.filter paths ~f:(fun p ->
          not (List.exists paths ~f:(fun q -> (not (equal_guard p q)) && is_prefix q p)))
    in
    let complementary p q =
      match (List.rev p, List.rev q) with
      | x :: rp, y :: rq -> same x y && Bool.equal x.holds (not y.holds) && equal_guard rp rq
      | _ -> false
    in
    match
      List.find_map absorbed ~f:(fun p ->
          Option.map (List.find absorbed ~f:(complementary p)) ~f:(fun q -> (p, q)))
    with
    | None -> absorbed
    | Some (p, q) ->
        let prefix = List.drop_last_exn p in
        normalize_guards ~same
          (prefix :: List.filter absorbed ~f:(fun r -> not (equal_guard r p || equal_guard r q)))

  let rec evaluable_anywhere (s : scalar_t) =
    match s with
    | Get _ | Get_dynamic _ | Get_merge_buffer _ | Get_local _ | Local_scope _
    | Binop ((Ops.Div | Ops.Mod), _, _) ->
        false
    | _ -> not (exists_scalar_children ~stmt:(Fn.const false) ~scalar:(Fn.non evaluable_anywhere) s)

  let only_anywhere entries =
    List.map entries ~f:(fun d -> { d with guard = List.filter d.guard ~f:(fun l -> l.anywhere) })

  let arms ~key ~payload ~(v1 : scalar_t) ~cond_defs d_then d_else =
    if List.is_empty d_then && List.is_empty d_else then []
    else if not (List.is_empty cond_defs) then only_anywhere (d_then @ d_else)
    else
      let anywhere = evaluable_anywhere v1 in
      let under holds =
        List.map ~f:(fun d -> { d with guard = { key; holds; anywhere; payload } :: d.guard })
      in
      under true d_then @ under false d_else

  let gate ~key ~payload ~(v1 : scalar_t) ~cond_defs d2 =
    if not (List.exists d2 ~f:(fun d -> not (List.is_empty d.guard))) then d2
    else if not (List.is_empty cond_defs) then only_anywhere d2
    else
      let lit = { key; holds = true; anywhere = evaluable_anywhere v1; payload = payload () } in
      List.map d2 ~f:(fun d ->
          if List.is_empty d.guard then d else { d with guard = lit :: d.guard })

  type ('p, 'd) plan = {
    unconditional : (int * 'd) list;
    conditional : (int * 'd) list;
    groups : ('p lit list list * (int * 'd) list) list;
  }

  let plan ?(same = same_cond) ~(reads : 'd -> int list) (entries : ('p, 'd) entry list) :
      ('p, 'd) plan =
    let normalize_guards = normalize_guards ~same and equal_paths = equal_paths ~same in
    let defs = List.filter_map entries ~f:(fun d -> Option.map d.def ~f:(fun s -> (d.scope, s))) in
    let sorted = List.dedup_and_sort defs ~compare:(fun (a, _) (b, _) -> Int.compare a b) in
    let by_scope = Hashtbl.create (module Int) in
    List.iter sorted ~f:(fun (scope, def) -> Hashtbl.set by_scope ~key:scope ~data:def);
    (* Each definition's conditions, a disjunction ({!normalize_guards}). *)
    let guards = Hashtbl.create (module Int) in
    List.iter entries ~f:(fun d ->
        if Hashtbl.mem by_scope d.scope then Hashtbl.add_multi guards ~key:d.scope ~data:d.guard);
    Hashtbl.map_inplace guards ~f:normalize_guards;
    let changed = ref true in
    while !changed do
      changed := false;
      List.iter sorted ~f:(fun (scope, def) ->
          let g = Hashtbl.find_exn guards scope in
          List.iter (reads def) ~f:(fun r ->
              match Hashtbl.find guards r with
              | Some gr when r <> scope ->
                  let gr' = normalize_guards (gr @ g) in
                  if not (equal_paths gr gr') then (
                    Hashtbl.set guards ~key:r ~data:gr';
                    changed := true)
              | _ -> ()))
    done;
    let unconditional, conditional =
      List.partition_tf sorted ~f:(fun (s, _) ->
          match Hashtbl.find_exn guards s with [ [] ] -> true | _ -> false)
    in
    (* The definitions [group], in ascending scope id except that one follows the sibling
       definitions of [group] its body reads (gh-ocannl-1895). *)
    let ordered group =
      let in_group = Hash_set.of_list (module Int) (List.map group ~f:fst) in
      let emitted = Hash_set.create (module Int) in
      let rec emit acc (scope, def) =
        if Hash_set.mem emitted scope then acc
        else (
          Hash_set.add emitted scope;
          let siblings =
            List.filter_map (reads def) ~f:(fun r ->
                if Hash_set.mem in_group r then
                  Option.map (Hashtbl.find by_scope r) ~f:(fun d -> (r, d))
                else None)
          in
          (scope, def) :: List.fold siblings ~init:acc ~f:emit)
      in
      List.rev (List.fold group ~init:[] ~f:emit)
    in
    (* The conditional definitions in one dependency order across all their conditions, and
       consecutive ones under the same conditions in one group. *)
    let groups =
      List.fold (ordered conditional) ~init:[] ~f:(fun acc (scope, def) ->
          let paths = Hashtbl.find_exn guards scope in
          match acc with
          | (paths', defs) :: rest when equal_paths paths paths' ->
              (paths', (scope, def) :: defs) :: rest
          | _ -> (paths, [ (scope, def) ]) :: acc)
      |> List.rev_map ~f:(fun (paths, defs) -> (paths, List.rev defs))
    in
    { unconditional = ordered unconditional; conditional; groups }

  let order (p : _ plan) : (int * Access_fold.placement) list =
    List.map p.unconditional ~f:(fun (s, _) -> (s, Access_fold.Unconditional))
    @ List.concat_mapi p.groups ~f:(fun i (_, defs) ->
        List.map defs ~f:(fun (s, _) -> (s, Access_fold.Conditional i)))

  let same_plan ?(same_a = same_cond) ?(same_b = same_cond) (a : ('p, 'd) plan) (b : ('q, 'e) plan)
      =
    (* The groups' literals, position by position: the same shape and polarities, and one condition
       on one side exactly where it is one condition on the other. *)
    let lits groups = List.concat_map groups ~f:(fun (paths, _) -> List.concat paths) in
    let shape groups =
      List.map groups ~f:(fun (paths, _) -> List.map paths ~f:(List.map ~f:(fun l -> l.holds)))
    in
    let la = lits a.groups and lb = lits b.groups in
    List.equal (fun (x, px) (y, py) -> x = y && Poly.equal px py) (order a) (order b)
    && List.equal Int.equal (List.map a.conditional ~f:fst) (List.map b.conditional ~f:fst)
    && Poly.equal (shape a.groups) (shape b.groups)
    && List.for_all2_exn la lb ~f:(fun x y ->
        List.for_all2_exn la lb ~f:(fun x' y' -> Bool.equal (same_a x x') (same_b y y')))

  type oracle = {
    short_circuits : prec:Ops.prec -> scalar_t -> bool;
    comp_prec : Ops.prec -> Ops.prec;
    int_math_prec : Ops.prec;
    root_precs : t -> Ops.prec list;
  }

  let is_op : scalar_t -> bool = function Unop _ | Binop _ | Ternop _ -> true | _ -> false

  (* The renderer's entries of [s] rendered at [prec]: [C_syntax.pp_scalar]'s descent, its operator
     arms ([pp_scalar_op_at], and [integer_op] at an integer compute precision) followed operand by
     operand, with their precisions and their short-circuit decisions. *)
  let rec entries o prec (s : scalar_t) : (unit, int list Lazy.t) entry list =
    match s with
    | Local_scope { id; body; _ } ->
        [ { scope = id.scope_id; guard = []; def = Some (lazy (local_reads body)) } ]
    | Get_local id -> [ { scope = id.scope_id; guard = []; def = None } ]
    | Get_dynamic { dyn_value = iv, iprec; _ } -> entries o iprec iv
    | Round_read (r, t) -> entries o t (scalar_of_read r)
    | Get _ | Get_merge_buffer _ | Constant _ | Constant_bits _ | Embed_index _ -> []
    | Unop _ | Binop _ | Ternop _ ->
        if Ops.is_integer prec then integer_op o prec s else op_at o prec s

  and op_at o prec s =
    let cp = o.comp_prec in
    match s with
    | Ternop (op, (v1, p1), (v2, p2), (v3, p3)) ->
        let ps = operand_eval_precisions ~eval:prec (Ops.Ternop op) [| cp p1; cp p2; cp p3 |] in
        let d1 = entries o ps.(0) v1 in
        let d2 = entries o ps.(1) v2 in
        let d3 = entries o ps.(2) v3 in
        if Ops.equal_ternop op Ops.Where && o.short_circuits ~prec s then
          d1
          @ arms
              ~key:(Select { cond = v1; prec = ps.(0); unconverted = false })
              ~payload:() ~v1 ~cond_defs:d1 d2 d3
        else List.concat [ d1; d2; d3 ]
    | Binop (Ops.ToPowOf, (base, _), (Constant exponent, _))
      when Ops.is_float prec && Float.is_finite exponent && Float.is_integer exponent ->
        entries o prec base
    | Binop (op, (v1, p1), (v2, p2)) -> (
        match Ops.binop_conditionality op with
        | Ops.Only_first -> entries o prec v1
        | Ops.Only_second -> entries o prec v2
        | Ops.Both_operands | Ops.Gated_second -> (
            let ps = operand_eval_precisions ~eval:prec (Ops.Binop op) [| cp p1; cp p2 |] in
            let d1 = entries o ps.(0) v1 in
            let d2 = entries o ps.(1) v2 in
            let blended =
              match op with
              | Ops.Relu_gate | Ops.Satur01_gate -> not (o.short_circuits ~prec s)
              | _ -> false
            in
            match Ops.binop_conditionality op with
            | Ops.Gated_second when not blended ->
                d1
                @ gate
                    ~key:(Gate { op; prec; first = v1; first_prec = ps.(0) })
                    ~payload:(fun () -> ())
                    ~v1 ~cond_defs:d1 d2
            | _ -> d1 @ d2))
    | Unop (op, (v, vp)) ->
        let ps = operand_eval_precisions ~eval:prec (Ops.Unop op) [| cp vp |] in
        entries o ps.(0) v
    | _ -> invalid_arg "Low_level.Scope_order.entries: not an operator node"

  and integer_op o p s =
    let fv = float_valued in
    let sub v = if is_op v then integer_op o p v else entries o p v in
    let table () = op_at o p s in
    match s with
    | Unop (op, (v, _)) -> (
        match Ops.unop_integer_valuation op with
        | Real_valued -> sub v
        | (Follows_operands | Truth) when fv v -> sub v
        | Follows_operands | Truth | Integer_only | Projection | Integer_table -> table ())
    | Binop (op, (v1, _), (v2, _)) -> (
        let any = fv v1 || fv v2 in
        let both ~at =
          let d1 = sub v1 in
          let d2 = sub v2 in
          match Ops.binop_conditionality op with
          | Ops.Gated_second ->
              d1
              @ gate
                  ~key:(Gate { op; prec = at; first = v1; first_prec = p })
                  ~payload:(fun () -> ())
                  ~v1 ~cond_defs:d1 d2
          | Ops.Both_operands | Ops.Only_first | Ops.Only_second -> d1 @ d2
        in
        match Ops.binop_integer_valuation op with
        | Real_valued -> both ~at:o.int_math_prec
        | (Follows_operands | Truth) when any -> both ~at:o.int_math_prec
        | Integer_only when any -> both ~at:p
        | Projection -> (
            match Ops.binop_conditionality op with
            | Ops.Only_first -> sub v1
            | Ops.Only_second -> sub v2
            | Ops.Both_operands | Ops.Gated_second -> table ())
        | Follows_operands | Truth | Integer_only | Integer_table -> table ())
    | Ternop (op, (v1, v1_prec), (v2, _), (v3, _)) -> (
        match (Ops.ternop_integer_valuation op, op) with
        | Follows_operands, Ops.Where ->
            let v1_prec = o.comp_prec v1_prec in
            let d1 =
              if Ops.is_integer v1_prec && is_op v1 then integer_op o v1_prec v1
              else entries o v1_prec v1
            in
            let d2 = sub v2 in
            let d3 = sub v3 in
            d1
            @ arms
                ~key:
                  (Select
                     {
                       cond = v1;
                       prec = v1_prec;
                       unconverted = Ops.is_integer v1_prec && is_op v1 && fv v1;
                     })
                ~payload:() ~v1 ~cond_defs:d1 d2 d3
        | Follows_operands, _ when fv v1 || fv v2 || fv v3 -> List.concat [ sub v1; sub v2; sub v3 ]
        | (Real_valued | Follows_operands | Truth | Integer_only | Projection | Integer_table), _ ->
            table ())
    | _ -> invalid_arg "Low_level.Scope_order.entries: not an operator node"

  let statement_entries o (roots : (Ops.prec * scalar_t) list) =
    List.concat_map roots ~f:(fun (prec, s) -> entries o prec s)

  let derived_plan o roots =
    plan
      ~same:(fun x y -> equal_key ~comp_prec:o.comp_prec x.key y.key)
      ~reads:Lazy.force (statement_entries o roots)

  let emission o : Access_fold.emission =
    {
      order =
        (fun unit roots ->
          let precs = o.root_precs unit in
          if List.length precs <> List.length roots then
            invalid_arg
              "Low_level.Scope_order.emission: the oracle's root precisions do not match the \
               statement's scalars";
          order (derived_plan o (List.zip_exn precs roots)));
    }
end

let reads_scope_before_set (target : scope_id) (body : t) : bool =
  let rec scalar_has_read (llsc : scalar_t) : bool =
    match llsc with
    | Get_local id -> equal_scope_id id target
    | _ -> exists_scalar_children ~stmt:proc_has_read ~scalar:scalar_has_read llsc
  and proc_has_read (llc : t) : bool =
    exists_stmt_children ~stmt:proc_has_read ~scalar:scalar_has_read llc
  in
  (* Three-valued scan: Read (found a get before first definite set), Written (found a definite set
     before any get), Neither. *)
  let rec scan (llc : t) : [ `Read | `Written | `Neither ] =
    match llc with
    | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Declare_local _ | Workgroup_barrier ->
        `Neither
    | Set { llsc; _ } -> if scalar_has_read llsc then `Read else `Neither
    | Set_dynamic { dyn_value = v, _; llsc; _ } ->
        if scalar_has_read v || scalar_has_read llsc then `Read else `Neither
    | Set_from_vec { arg = s, _; _ } -> if scalar_has_read s then `Read else `Neither
    | Set_local (id, llsc) ->
        if scalar_has_read llsc then `Read
        else if equal_scope_id id target then `Written
        else `Neither
    | Tile_mma { fallback; _ } -> if proc_has_read fallback then `Read else `Neither
    | Seq (a, b) -> (
        match scan a with `Read -> `Read | `Written -> `Written | `Neither -> scan b)
    | For_loop { body; from_; to_; _ } -> (
        match scan body with
        | `Read -> `Read
        | `Written -> if from_ <= to_ then `Written else `Neither
        | `Neither -> `Neither)
    | Scan_loop { carried; body; from_; to_; _ } -> (
        if List.exists carried ~f:(fun c -> scalar_has_read c.init) then `Read
        else
          match scan body with
          | `Read -> `Read
          | `Written -> if from_ <= to_ then `Written else `Neither
          | `Neither -> `Neither)
    | If { cond = c, _; body } -> (
        if
          (* A guarded write is never a definite write. *)
          scalar_has_read c
        then `Read
        else match scan body with `Read -> `Read | `Written | `Neither -> `Neither)
  in
  match scan body with `Written -> false | `Read | `Neither -> true

(** Shared walk for {!contains_barrier} and {!contains_explicit_barrier}: whether a statement tree
    contains a [Workgroup_barrier] anywhere (including inside [For_loop] bodies and [Local_scope]
    bodies of its scalar expressions), optionally treating [Tile_mma] itself as barrier-strength. *)
let rec contains_barrier_aux ~tile_mma_is_barrier (llc : t) : bool =
  match llc with
  | Workgroup_barrier -> true
  (* A cooperative tile statement is barrier-strength for code motion and [validate_parallel], while
     [contains_explicit_barrier] recurses only into [fallback] so bare CPU register-tiled schedules
     stay on the fork-join path. *)
  | Tile_mma _ when tile_mma_is_barrier -> true
  | _ ->
      exists_stmt_children
        ~stmt:(contains_barrier_aux ~tile_mma_is_barrier)
        ~scalar:(scalar_contains_barrier_aux ~tile_mma_is_barrier)
        llc

and scalar_contains_barrier_aux ~tile_mma_is_barrier (llsc : scalar_t) : bool =
  exists_scalar_children
    ~stmt:(contains_barrier_aux ~tile_mma_is_barrier)
    ~scalar:(scalar_contains_barrier_aux ~tile_mma_is_barrier)
    llsc

let contains_explicit_barrier (llc : t) : bool = contains_barrier_aux ~tile_mma_is_barrier:false llc
let contains_barrier (llc : t) : bool = contains_barrier_aux ~tile_mma_is_barrier:true llc

let rec contains_if (llc : t) : bool =
  match llc with
  | If _ -> true
  | _ -> exists_stmt_children ~stmt:contains_if ~scalar:scalar_contains_if llc

and scalar_contains_if (llsc : scalar_t) : bool =
  exists_scalar_children ~stmt:contains_if ~scalar:scalar_contains_if llsc

(* Whether the tree carries a read-modify-write accumulation: some [Set] (resp. [Set_local]) reads
   its own target — a loop-carried dependency through memory when the written cell does not vary
   with an enclosing loop. Conservative: [Local_scope] contents count as reading anything, and
   [Tile_mma] accumulates by construction. Used by the autotune menu and by codegen fallbacks that
   must not assert iteration independence (e.g. vectorization pragmas) over an accumulating body
   (gh-ocannl-468). *)
let has_accumulation (llc : t) : bool =
  let rec scalar_reads ~read (sc : scalar_t) =
    match sc with
    | Get (tn2, _) -> ( match read with `Tn tn -> Tnode.equal tn tn2 | `Local _ -> false)
    | Get_local id2 -> ( match read with `Local id -> equal_scope_id id id2 | `Tn _ -> false)
    | Local_scope _ -> true (* Conservative: opaque nested computation. *)
    | Get_dynamic { tn = tn2; _ }
      when match read with `Tn tn -> Tnode.equal tn tn2 | `Local _ -> false ->
        true
    | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:(scalar_reads ~read) sc
  in
  let rec loop (c : t) : bool =
    match classify_statement c with
    (* gh-ocannl-696: a loop-carried dependency by construction; gh-466: a dynamic scatter
       accumulates by construction; [Tile_mma] accumulates by construction. *)
    | Scan | Dynamic_write _ | Cooperative_write _ -> true
    | Indexed_write (tn, _) -> (
        match c with Set { llsc; _ } -> scalar_reads ~read:(`Tn tn) llsc | _ -> false)
    | Local_write -> (
        match c with Set_local (id, sc) -> scalar_reads ~read:(`Local id) sc | _ -> false)
    | Zero_write _ | Benign | Structural | Local_decl | Guard | Sync_effect | Opaque_effect ->
        exists_stmt_children ~stmt:loop ~scalar:(Fn.const false) c
  in
  loop llc

type binder_position = {
  bp_blocks : int list;
  bp_loops : Access_fold.binder list;
  bp_guards : scalar_arg list;
  bp_scopes : scope_id list;
  bp_order : int;
}

type scope_binder_entry = {
  sb_scopes : scope_id list;
  sb_blocks : int list;
  sb_owner : (scope_id * scope_mint) option;
}

type lexical_binder_entry = { lb_pos : binder_position; lb_desc : string }

type local_access_entry = {
  la_what : string;
  la_id : scope_id;
  la_scope : (scope_id * scope_mint) option;
  la_pos : binder_position;
}

type collected_local_binders = {
  clb_bound : Hash_set.M(Scope_id).t;
  clb_scope_binders : (scope_id, scope_binder_entry list) Hashtbl.t;
  clb_lexical : (scope_id, lexical_binder_entry list) Hashtbl.t;
  clb_accesses : local_access_entry list;
}

(* A statement containing scalar definitions renders them in a block shared by its operands. Do not
   give each Local_scope its own block: sibling definitions can read each other's locals. *)
let opens_lexical_block = function
  | For_loop _ | Scan_loop _ | If _ | Tile_mma _ | Set _ | Set_local _ | Set_dynamic _
  | Set_from_vec _ ->
      true
  | Seq _ | Declare_local _ | Noop | Comment _ | Staged_compilation _ | Zero_out _
  | Workgroup_barrier ->
      false

let rec has_guard_tail guards ~tail =
  phys_equal guards tail || match guards with [] -> false | _ :: rest -> has_guard_tail rest ~tail

(* Pass 1 of {!unbound_local_violation}: walks [llc] under [Access_fold] to collect every
   [Local_scope], [Declare_local] and [Scan_loop] binder together with every [Get_local] /
   [Set_local] access in program order. *)
let collect_local_binders_and_accesses ?emission (llc : t) : collected_local_binders =
  let open Access_fold in
  let policy =
    {
      discarded_operands = Skip;
      gated_operands = Visit;
      dead_loops = Visit;
      local_scopes = (match emission with Some e -> Emitted e | None -> Visit);
      guards = Track;
      (* Initializer definitions live in the synthetic Set_local's block. *)
      scan_implicit = Visit;
    }
  in
  let bound = Hash_set.create (module Scope_id) in
  (* gh-ocannl-2258: each [Local_scope] binder's enclosing bodies, innermost first, the statement
     blocks it renders in (gh-ocannl-2743), and the innermost body's mint, for the diagnostic. *)
  let scope_binders = Hashtbl.create (module Scope_id) in
  let lexical = Hashtbl.create (module Scope_id) in
  let blocks = ref [] and next_block = ref 0 in
  (* Body declarations cannot be seen by a scan's inits or a guard's condition, even when those
     headers contain loops/guards of their own. Keep the enclosing binders, not their depths. Guard
     lists share their tails in Access_fold: physical ancestry distinguishes separate guards even
     when they test the very same scalar. *)
  (* Innermost first: the scopes whose bodies enclose the walk's position. *)
  let enclosing = ref [] in
  (* The walk's order, shared by binders and accesses (gh-ocannl-2100). *)
  let next_order = ref 0 in
  let order () =
    Int.incr next_order;
    !next_order
  in
  let position ctx : binder_position =
    {
      bp_blocks = !blocks;
      bp_loops = ctx.loops;
      bp_guards = ctx.guards;
      bp_scopes = List.map !enclosing ~f:fst;
      bp_order = order ();
    }
  in
  (* Innermost first: every loop, scan and guard statement the walk is inside, whether at its body
     or at its header. [bind] keeps the ones whose body encloses the binder -- its [ctx] lists those
     -- which recovers the nesting order the separate [ctx.loops] and [ctx.guards] lists lose. *)
  let nest = ref [] in
  let bind ctx ~by id =
    Hash_set.add bound id;
    let in_body = function
      | `Loop s | `Scan s ->
          List.exists ctx.loops ~f:(fun (b : binder) -> Indexing.equal_symbol b.index s)
      | `Guard cond -> List.exists ctx.guards ~f:(phys_equal cond)
    in
    let body = function
      | `Loop _ -> "a loop body"
      | `Scan _ -> "a scan body"
      | `Guard _ -> "a guard body"
    in
    let where =
      match List.filter !nest ~f:in_body with
      | [] when ctx.scope_depth > 0 -> "in a Local_scope body"
      | [] -> "at statement level"
      | bodies -> "in " ^ String.concat ~sep:" inside " (List.map bodies ~f:body)
    in
    Hashtbl.add_multi lexical ~key:id ~data:{ lb_pos = position ctx; lb_desc = by ^ " " ^ where }
  in
  let accesses = ref [] in
  let access ctx la_what la_id =
    accesses :=
      { la_what; la_id; la_scope = List.hd !enclosing; la_pos = position ctx } :: !accesses
  in
  let statement ctx () stmt =
    if opens_lexical_block stmt then (
      Int.incr next_block;
      blocks := !next_block :: !blocks);
    match stmt with
    | Declare_local { id; _ } ->
        bind ctx ~by:"Declare_local" id;
        Continue ()
    | Scan_loop { carried; index; _ } ->
        List.iter carried ~f:(fun c ->
            bind ctx ~by:"Scan_loop carried pair" c.prev;
            bind ctx ~by:"Scan_loop carried pair" c.next);
        nest := `Scan index :: !nest;
        Continue ()
    | For_loop { index; _ } ->
        nest := `Loop index :: !nest;
        Continue ()
    | If { cond; _ } ->
        nest := `Guard cond :: !nest;
        Continue ()
    | Set_local (id, _) when Option.is_none emission ->
        access ctx "Set_local" id;
        Continue ()
    | _ -> Continue ()
  in
  let after_statement ctx () stmt =
    (* Under [Emitted], the target is named where it renders: after the definitions hoisted from its
       value, which the walk has just visited, inside the statement's block. *)
    (match stmt with
    | Set_local (id, _) when Option.is_some emission -> access ctx "Set_local" id
    | _ -> ());
    if opens_lexical_block stmt then blocks := List.tl_exn !blocks;
    match stmt with For_loop _ | Scan_loop _ | If _ -> nest := List.tl_exn !nest | _ -> ()
  in
  (* gh-ocannl-2213: under [Emitted], the definitions of one conditional group render in the block
     of its [if], one per group of the statement whose block is innermost. *)
  let group_blocks = Hashtbl.Poly.create () in
  let opens_group_block ctx =
    match ctx.placement with
    | Some (Conditional g) when Option.is_some emission -> Some g
    | Some (Conditional _ | Unconditional) | None -> None
  in
  let scalar ctx () = function
    | Local_scope { id; mint; _ } ->
        Hash_set.add bound id;
        (* The blocks before a conditional group's: the group's [if] is what the definition renders
           in, not what declares it to the statement's other readers. *)
        Hashtbl.add_multi scope_binders ~key:id
          ~data:
            {
              sb_scopes = List.map !enclosing ~f:fst;
              sb_blocks = !blocks;
              sb_owner = List.hd !enclosing;
            };
        (* Only at the node's definition position: [Emitted] shows it to no other. *)
        Option.iter (opens_group_block ctx) ~f:(fun g ->
            let key = (List.hd !blocks, g) in
            let block =
              Hashtbl.find_or_add group_blocks key ~default:(fun () ->
                  Int.incr next_block;
                  !next_block)
            in
            blocks := block :: !blocks);
        enclosing := (id, mint) :: !enclosing;
        Continue ()
    | Get_local id ->
        access ctx "Get_local" id;
        Continue ()
    | _ -> Continue ()
  in
  let after_scalar ctx () = function
    | Local_scope _ ->
        enclosing := List.tl_exn !enclosing;
        if Option.is_some (opens_group_block ctx) then blocks := List.tl_exn !blocks
    | _ -> ()
  in
  fold ~policy
    ~hooks:{ (hooks ()) with statement; after_statement; scalar; after_scalar }
    ~init:() llc;
  {
    clb_bound = bound;
    clb_scope_binders = scope_binders;
    clb_lexical = lexical;
    clb_accesses = List.rev !accesses;
  }

(* Pass 2 of {!unbound_local_violation}: judges each collected access in program order against the
   collected binders and formats the first stranded-access violation. *)
let judge_unbound_local_accesses ?emission (collected : collected_local_binders) : string option =
  let local (id : scope_id) =
    Stdlib.Format.asprintf "%s%a" (scope_local_prefix id.scope_id) Tn.Debug_name.pp
      (Tn.debug_name id.tn)
  in
  List.find_map collected.clb_accesses
    ~f:(fun { la_what = what; la_id = id; la_scope = scope; la_pos } ->
      let declarations = Hashtbl.find_multi collected.clb_lexical id in
      let in_scope { lb_pos; _ } =
        List.is_suffix la_pos.bp_blocks ~suffix:lb_pos.bp_blocks ~equal:Int.equal
        && List.is_suffix la_pos.bp_loops ~suffix:lb_pos.bp_loops
             ~equal:(fun (a : Access_fold.binder) (b : Access_fold.binder) ->
               Indexing.equal_symbol a.index b.index)
        && has_guard_tail la_pos.bp_guards ~tail:lb_pos.bp_guards
      in
      (* gh-ocannl-2100: a declaration in a hoisted definition the access is outside of renders
         ahead of the access's statement whatever the walk's order, so only the others are
         ordered. *)
      let precedes { lb_pos; _ } =
        lb_pos.bp_order < la_pos.bp_order
        || Option.is_none emission
           && not (List.is_suffix la_pos.bp_scopes ~suffix:lb_pos.bp_scopes ~equal:equal_scope_id)
      in
      (* gh-ocannl-2258: a [Local_scope]'s definition renders inside the C block of every body
         enclosing it, and of its statement (gh-ocannl-2743), wherever [pp_local_defs] orders it, so
         it serves only an access those enclose too: containment, never order (gh-ocannl-584).
         Judged on the tree that renders, under [emission]: before [C_syntax.collapse_exact_scopes],
         a single-assignment scope's body still encloses definitions that render where the scope
         stands. *)
      let scopes = Hashtbl.find_multi collected.clb_scope_binders id in
      let in_bodies binder =
        List.is_suffix la_pos.bp_scopes ~suffix:binder.sb_scopes ~equal:equal_scope_id
      in
      let contains binder =
        in_bodies binder
        && List.is_suffix la_pos.bp_blocks ~suffix:binder.sb_blocks ~equal:Int.equal
      in
      let visible =
        (if Option.is_some emission then List.exists scopes ~f:contains
         else not (List.is_empty scopes))
        || List.exists declarations ~f:(fun d -> in_scope d && precedes d)
      in
      let found () = String.concat ~sep:"; " (List.map declarations ~f:(fun d -> d.lb_desc)) in
      if visible then None
      else
        let where =
          match scope with
          | None -> "at statement level"
          | Some (s, mint) ->
              "inside the body of local scope " ^ local s ^ " ("
              ^ Sexp.to_string (sexp_of_scope_mint mint)
              ^ ")"
        in
        let near =
          Hash_set.find collected.clb_bound ~f:(fun b -> b.scope_id = id.scope_id)
          |> Option.value_map ~default:"" ~f:(fun b ->
              "; " ^ local b ^ " shares its integer but names another node, a different local")
        in
        let body_of binder =
          let body =
            Option.map binder.sb_owner ~f:(fun (s, mint) ->
                "the body of local scope " ^ local s ^ " ("
                ^ Sexp.to_string (sexp_of_scope_mint mint)
                ^ ")")
          in
          match (in_bodies binder, body) with
          | true, None -> "in another statement"
          | true, Some body -> "in another statement of " ^ body
          | false, Some body -> "inside " ^ body
          | false, None -> "at statement level"
        in
        if List.is_empty declarations && not (List.is_empty scopes) then
          Some
            ("a " ^ what ^ " of " ^ local id ^ " " ^ where ^ " accesses a local defined only "
            ^ String.concat ~sep:"; " (List.map scopes ~f:body_of)
            ^ ": a Local_scope's definition is visible only to its statement and the bodies \
               enclosing it, and renders inside their C blocks, so the backend compiler would \
               report an undeclared identifier "
            ^ if List.exists scopes ~f:in_bodies then "(gh-ocannl-2743)" else "(gh-ocannl-2258)")
        else if List.exists declarations ~f:in_scope then
          Some
            ("a " ^ what ^ " of " ^ local id ^ " " ^ where
           ^ " accesses a local ahead of its declaration: the binder in scope of it renders after \
              it; found binder: " ^ found () ^ " (gh-ocannl-2100)")
        else if Hash_set.mem collected.clb_bound id then
          Some
            ("a " ^ what ^ " of " ^ local id ^ " " ^ where
           ^ " accesses a local outside its lexical scope; found binder: " ^ found ()
           ^ " (gh-ocannl-2050)")
        else
          Some
            ("a " ^ what ^ " of " ^ local id ^ " " ^ where
           ^ " names a local the routine never binds: no Local_scope, Declare_local or Scan_loop \
              carried pair declares it" ^ near
           ^ " -- the pass that removed or renamed its binder left this access behind \
              (gh-ocannl-1973)"))

(** gh-ocannl-1973: every scope local the rendered code reads or writes has a binder somewhere in
    the routine -- a [Local_scope] of that id, a [Declare_local], or a [Scan_loop]'s carried pair. A
    local without one renders as an identifier nothing declares, which reaches the user as the
    backend compiler's "undeclared identifier" on a kernel they did not write.

    [Declare_local] and scan-carried locals additionally require lexical visibility
    (gh-ocannl-2050). Their enclosing statement blocks must enclose the access too. Under
    [emission], on the tree that renders, a [Local_scope] definition is held to containment only
    (gh-ocannl-2258): the scope bodies enclosing it, and the statement rendering it
    (gh-ocannl-2743), must enclose the access, since the renderer declares it inside each of their C
    blocks however it orders it -- an [If]'s condition renders in the block enclosing its body, a
    scan's initializer in its own [Set_local]'s block, closed ahead of the loop; without [emission],
    to existence only, since a single-assignment scope the collapse turns into an expression no
    longer encloses anything, and its definitions then render in an outer statement. Never to order:
    [C_syntax.pp_local_defs] orders those definitions, and replicating that order here caused false
    rejections (gh-ocannl-584). Within one statement's block, any definition of the id serves.

    A visible explicit declaration must also precede the access in rendering order (gh-ocannl-2100):
    C declares a [Declare_local] where it stands, so a read or write ahead of it in the same block
    names an identifier not yet declared. Given the backend's [emission] (gh-ocannl-2213, as
    [C_syntax.compile_proc] passes it), the walk is [Access_fold]'s [Emitted] one, whose order is
    the rendering's across hoisted definitions too, so precedence is plain walk order, and a
    conditional definition's body is a block of its own (its [if]'s, shared by its group). Without
    it the walk is in operand order, where a declaration inside a [Local_scope] body that does not
    enclose the access renders with that definition, ahead of the statement, wherever the walk met
    it, so it keeps the visibility-only rule. This is still not a definite-initialization check.

    Both sides follow the rendering: a projection's discarded operand is skipped, since
    [C_syntax.pp_scalar] never renders it -- a read there strands nothing, and a binder there
    declares nothing. Identity is the whole {!scope_id}, as in {!scope_purity_violation}: codegen
    spells a local from both the integer and the node, so a binder sharing only the integer is a
    different C variable. A [Staged_compilation] callback's text is not inspected; IR locals are
    bound by IR constructs. *)
let unbound_local_violation ?emission (llc : t) : string option =
  llc |> collect_local_binders_and_accesses ?emission |> judge_unbound_local_accesses ?emission

let validate_local_binders ?(site = "Low_level.validate_local_binders") ?emission (llc : t) : unit =
  Option.iter (unbound_local_violation ?emission llc) ~f:(fun msg ->
      invalid_arg (site ^ ": " ^ msg))

let exact_index_interval ienv (idx : Indexing.axis_index) =
  match idx with
  | Indexing.Sub_axis | Concat _ -> None
  | Fixed_idx _ | Iterator _ | Affine _ ->
      let iv = interval_of_index ienv idx in
      if iv.Interval.exact && iv.integral && Float.is_finite iv.lo && Float.is_finite iv.hi then
        Some (Float.to_int iv.lo, Float.to_int iv.hi)
      else None

(* The first axis a read provably leaves, as a description. *)
let out_of_range_read env tn idcs =
  match Lazy.force tn.Tn.dims with
  | exception _ -> None
  | dims when Array.length dims <> Indexing.Index_vec.length idcs -> None
  | dims ->
      (* Buffer coordinates: lowering has already shifted a padded node's semantic index by its left
         margin ([Assignments]' [apply_padding_offset]), so the margins are in range. A component
         after a run of [Sub_axis] is a flattened index over the run's extents and its own
         ([Indexing.Sub_axis]). *)
      let extent k =
        let rec run j acc =
          if j >= 0 && Indexing.equal_axis_index (Indexing.Index_vec.get idcs j) Sub_axis then
            run (j - 1) (dims.(j) * acc)
          else acc
        in
        Some (0, run (k - 1) dims.(k) - 1)
      in
      Indexing.Index_vec.find_mapi idcs ~f:(fun k idx ->
          Option.bind
            (Option.both (exact_index_interval env idx) (extent k))
            ~f:(fun ((lo, hi), (first, last)) ->
              if lo < first || hi > last then
                Some
                  (Printf.sprintf
                     "axis %d of its index %s spans [%d, %d] over its loops, outside its extent \
                      [%d, %d]"
                     k
                     (Sexp.to_string ([%sexp_of: Indexing.Index_vec.t] idcs))
                     lo hi first last)
              else None))

(* Kept exhaustive on [scalar_t] alongside the main [unguarded_read_violation] walk so a new index-
   or local-reading scalar forces a guard-protection decision rather than failing open. *)
let rec guard_mentions_index (s : scalar_t) =
  match s with
  | Embed_index _ -> true
  | Get _ | Get_local _ | Get_merge_buffer _ | Local_scope _ | Constant _ | Constant_bits _ -> false
  | Get_dynamic { dyn_value = v, _; _ } -> guard_mentions_index v
  | Round_read (r, _) -> guard_mentions_index (scalar_of_read r)
  | Unop (_, (a, _)) -> guard_mentions_index a
  | Binop (op, (a, _), (b, _)) -> (
      match Ops.binop_conditionality op with
      | Ops.Only_first -> guard_mentions_index a
      | Ops.Only_second -> guard_mentions_index b
      | Ops.Both_operands | Ops.Gated_second -> guard_mentions_index a || guard_mentions_index b)
  | Ternop (_, (a, _), (b, _), (c, _)) ->
      guard_mentions_index a || guard_mentions_index b || guard_mentions_index c

let rec guard_reads_local (s : scalar_t) =
  match s with
  | Local_scope _ | Get_local _ -> true
  | Embed_index _ | Get _ | Get_merge_buffer _ | Constant _ | Constant_bits _ -> false
  | Get_dynamic { dyn_value = v, _; _ } -> guard_reads_local v
  | Round_read (r, _) -> guard_reads_local (scalar_of_read r)
  | Unop (_, (a, _)) -> guard_reads_local a
  | Binop (op, (a, _), (b, _)) -> (
      match Ops.binop_conditionality op with
      | Ops.Only_first -> guard_reads_local a
      | Ops.Only_second -> guard_reads_local b
      | Ops.Both_operands | Ops.Gated_second -> guard_reads_local a || guard_reads_local b)
  | Ternop (_, (a, _), (b, _), (c, _)) ->
      guard_reads_local a || guard_reads_local b || guard_reads_local c

let is_index_guard c = guard_mentions_index c && not (guard_reads_local c)

(* The locals some [Get_local] reads: a scope one of them names is shared, never collapsed. *)
let collect_read_locals (llc : t) : Hash_set.M(Scope_id).t =
  let read_locals = Hash_set.create (module Scope_id) in
  let rec collect_reads () (s : scalar_t) =
    match s with
    | Get_local id -> Hash_set.add read_locals id
    | Local_scope { body; _ } -> collect_stmt () body
    | Constant _ | Constant_bits _ | Embed_index _ | Get _ | Get_merge_buffer _ -> ()
    | Get_dynamic { dyn_value = v, _; _ } | Unop (_, (v, _)) -> collect_reads () v
    | Round_read (r, _) -> collect_reads () (scalar_of_read r)
    | Binop (_, (a, _), (b, _)) ->
        collect_reads () a;
        collect_reads () b
    | Ternop (_, (a, _), (b, _), (c, _)) ->
        collect_reads () a;
        collect_reads () b;
        collect_reads () c
  and collect_stmt () (code : t) =
    fold_stmt_children ~stmt:collect_stmt ~scalar:collect_reads ~init:() code
  in
  collect_stmt () llc;
  read_locals

(* [inline]: the position's inline reads are protected; [def]: a definition or use here is;
   [anywhere_only]: an enclosing condition of this body reads a local, so a new guard protects
   definitions only if evaluable anywhere; [why]: the constructs around the position that do not
   protect it, innermost first. *)
module Guard_state = struct
  type t = { inline : bool; def : bool; anywhere_only : bool; why : string list }

  let fresh = { inline = false; def = false; anywhere_only = false; why = [] }

  let guarded (st : t) c =
    let def = st.def || (not st.anywhere_only) || Scope_order.evaluable_anywhere c in
    {
      st with
      inline = true;
      def;
      why =
        (if def then st.why
         else
           "under an index guard not evaluable anywhere (a division, a modulo or a memory read), \
            which protects no definition under a condition reading a scope local: the renderer \
            drops it wherever that select short-circuits (gh-ocannl-2311)" :: st.why);
    }
end

(** gh-ocannl-2258: the invariant [speculable_select] and [C_syntax]'s [gate_entries] rely on, as a
    check -- a tensor read the loop ranges can place outside its node sits under an index guard that
    still protects it where it renders. Lowering emits a read that can be out of range only under a
    select of its own (the inliner's guarded replay, padding and concatenation guards), and the
    renderer is free to evaluate everything else eagerly: a select on a value may blend (both arms
    run), and a gated operator's definitions that no select holds run ahead of its test. A pass that
    produced [relu_gate(1 - i, (m < 1 ? k : off))] would read [off]'s cells off the buffer at every
    iteration the gate rejects (a SIGBUS on cc, values correct-looking elsewhere).

    What it reads, and what it deliberately does not:
    - "Out of range" is PROVED, never presumed: each component of a [Get]'s index, as an exact
      integer interval over the enclosing [For_loop] / [Scan_loop] ranges (those inside scope bodies
      included) and the declared [static_range]s, against the node's buffer extent [[0, dim - 1]]
      (low-level indices are buffer coordinates, a padded node's margins included: lowering shifts
      them by the left margin), a component after a run of [Sub_axis] against the run's flattened
      extent. An unknown component ([Concat], a symbol with no declared range), an index of another
      length than the node's dims, or a dead loop gives no verdict and is accepted. [Get_dynamic]'s
      indices (its dynamic slot is a placeholder) and merge-buffer reads are not judged; its
      [dyn_value] is walked as any scalar. Tensor-node bounds candidates are never consulted.
    - Protection is STRUCTURAL: whether a guard implies the range (its polarity, its bound) is not
      checked. An index guard is a condition that mentions an index (outside discarded projection
      operands) and reads no scope local (gh-ocannl-2145: a condition reading a scope local guards
      nothing). An [If] whose condition mentions an index protects its body, local reads included:
      it is a real C [if], which nothing is hoisted past or blended through. A [Where] on an index
      guard protects its arms -- inline reads and definitions; under an enclosing select or gate
      whose condition reads a local, the renderer keeps such a guard on a definition only when it is
      evaluable anywhere ({!Scope_order.evaluable_anywhere}), and so does this check. A select or
      gated operator ([Relu_gate], [Satur01_gate], [And], [Or]) whose condition mentions an index at
      all, local reads included, never blends ([speculable_select]), so it short-circuits on every
      backend and protects the INLINE reads of what it selects, the conditions of the selects inside
      it included -- a gate only while routine logging is off, since [C_syntax.debug_float] prints
      its operands under the guard around it. A gate protects no definition: [gate_entries] hoists
      every definition no select holds ahead of the statement. A condition that mentions no index
      protects nothing: a backend may blend it.
    - A [Local_scope] body's reads are protected as far as its definition is, relative to the
      innermost enclosing body. A definition is unprotected when any occurrence is -- its own, or a
      [Get_local] of its local (a CSE'd copy), directly or inside another unprotected body: a least
      fixpoint, the disjunction [C_syntax.pp_local_defs] runs a definition under. A read inside a
      body makes the definition it reads run wherever that body's does, whatever guards sit inside
      the body ([Scope_order.plan] follows [local_reads]); at statement level a use carries its own
      select conditions.
    - At [C_syntax.compile_proc] it reads the tree that renders, after [collapse_exact_scopes]: a
      single-assignment scope renders inline, where the operator around it short-circuits it.
    - A projection's discarded operand is skipped, as the renderer skips it. *)
let unguarded_read_violation ?(inline_single_assignments = false)
    ?(static_indices : Indexing.static_symbol list = []) (llc : t) : string option =
  (* The loop and static ranges, as the interval machinery holds them ({!ienv_of_static_indices},
     {!ienv_extend}); a tensor node's bounds candidate never enters a verdict. *)
  let static_env = ienv_of_static_indices ~node_bounds:false static_indices in
  let read_locals =
    if inline_single_assignments then collect_read_locals llc else Hash_set.create (module Scope_id)
  in
  (* Routine logging prints a gated operator's operands under the guard around it, not behind the
     operator's own test ([C_syntax.debug_float]), so with it on a gate protects no inline read. *)
  let logging = Utils.debug_log_from_routines () in
  (* A select or gate whose condition mentions an index anywhere (as [speculable_select] reads it,
     discarded operands and local reads included) never blends: it short-circuits on every backend,
     so it protects the inline reads of what it selects, whatever else its condition tests. *)
  let never_blends = cond_mentions_index in
  (* Occurrences of each scope: (protected, innermost enclosing scope, why). *)
  let occurrences = Hashtbl.create (module Int) in
  let mints = Hashtbl.create (module Int) in
  let reads = ref [] in
  let occur ~kind (st : Guard_state.t) owner (id : scope_id) =
    Hashtbl.add_multi occurrences ~key:id.scope_id ~data:(st.def, owner, (kind, st.why))
  in
  let rec scalar env (st : Guard_state.t) owner (s : scalar_t) =
    match s with
    | Constant _ | Constant_bits _ | Embed_index _ | Get_merge_buffer _ -> ()
    | Get (tn, idcs) ->
        if not st.inline then
          Option.iter (out_of_range_read env tn idcs) ~f:(fun what ->
              reads := (tn, what, owner, st.why) :: !reads)
    | Get_dynamic { dyn_value = v, _; _ } -> scalar env st owner v
    | Get_local id ->
        (* Inside a body, a read of another local makes that definition run wherever the reader's
           does: [Scope_order.plan] follows [local_reads], which no guard inside the body narrows.
           At statement level, a use carries its own select conditions. *)
        let st = if Option.is_some owner then { st with Guard_state.def = false } else st in
        occur ~kind:"read" st owner id
    | Local_scope { id; body = Set_local (id', value); _ }
      when inline_single_assignments && equal_scope_id id id' && not (Hash_set.mem read_locals id)
      ->
        (* Before [C_syntax.collapse_exact_scopes], a single assignment no local reads may render
           inline where it stands, so it is judged as its value there. A superset of what collapses:
           the exit gate judges what survives as a definition. *)
        scalar env st owner value
    | Local_scope { id; body; mint; _ } ->
        occur ~kind:"defined" st owner id;
        Hashtbl.set mints ~key:id.scope_id ~data:(id, mint);
        stmt env Guard_state.fresh (Some id.scope_id) body
    | Round_read (r, _) -> scalar env st owner (scalar_of_read r)
    | Unop (_, (a, _)) -> scalar env st owner a
    | Binop (op, (a, _), (b, _)) -> (
        match Ops.binop_conditionality op with
        | Ops.Both_operands ->
            scalar env st owner a;
            scalar env st owner b
        | Ops.Only_first -> scalar env st owner a
        | Ops.Only_second -> scalar env st owner b
        | Ops.Gated_second ->
            scalar env st owner a;
            let name = Sexp.to_string (Ops.sexp_of_binop op) in
            let st' =
              {
                st with
                Guard_state.inline = st.inline || (never_blends a && not logging);
                anywhere_only = st.anywhere_only || guard_reads_local a;
                why =
                  (if never_blends a then
                     "in the second operand of " ^ name
                     ^ ", whose definitions no select holds render ahead of its test: a gate \
                        guards no definition"
                   else
                     "in the second operand of " ^ name
                     ^ ", whose first operand tests no index: a backend may blend it, and its \
                        definitions no select holds render ahead of its test")
                  :: st.why;
              }
            in
            scalar env st' owner b)
    | Ternop (op, (a, _), (b, _), (c, _)) -> (
        scalar env st owner a;
        match Ops.ternop_conditionality op with
        | Ops.All_three ->
            scalar env st owner b;
            scalar env st owner c
        | Ops.Cond_and_one_arm ->
            let st' =
              if is_index_guard a then Guard_state.guarded st a
              else
                {
                  st with
                  Guard_state.inline = st.inline || never_blends a;
                  anywhere_only = st.anywhere_only || guard_reads_local a;
                  why =
                    (if never_blends a then
                       "in an arm of a select whose condition reads a scope local, which guards no \
                        definition"
                     else
                       "in an arm of a select whose condition tests no index: a backend may \
                        evaluate both arms (a blend)")
                    :: st.why;
                }
            in
            scalar env st' owner b;
            scalar env st' owner c)
  and stmt env (st : Guard_state.t) owner (code : t) =
    match code with
    | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Declare_local _ | Workgroup_barrier ->
        ()
    | Seq (a, b) ->
        stmt env st owner a;
        stmt env st owner b
    | For_loop { index; from_; to_; body; _ } ->
        if from_ <= to_ then stmt (ienv_extend env index ~from_ ~to_) st owner body
    | Scan_loop { index; from_; to_; carried; body; _ } ->
        List.iter carried ~f:(fun c -> scalar env st owner c.init);
        if from_ <= to_ then stmt (ienv_extend env index ~from_ ~to_) st owner body
    | If { cond = c, _; body } ->
        scalar env st owner c;
        (* A real C [if] around its whole body: nothing in it is hoisted past the test or blended,
           so a condition mentioning an index guards it even when it reads a local. *)
        stmt env
          (if never_blends c then { st with Guard_state.inline = true; def = true } else st)
          owner body
    | Tile_mma { fallback; _ } -> stmt env st owner fallback
    | Set { llsc; _ } | Set_local (_, llsc) -> scalar env st owner llsc
    | Set_from_vec { arg = a, _; _ } -> scalar env st owner a
    | Set_dynamic { dyn_value = v, _; llsc; _ } ->
        scalar env st owner v;
        scalar env st owner llsc
  in
  stmt static_env Guard_state.fresh None llc;
  (* The least fixpoint: a scope runs unprotected when some occurrence of it does. Each keeps the
     occurrence that decided it, whose owner was decided strictly earlier: the diagnostic's
     chain. *)
  let unprotected = Hashtbl.create (module Int) in
  let runs_unprotected = function None -> true | Some s -> Hashtbl.mem unprotected s in
  let changed = ref true in
  while !changed do
    changed := false;
    Hashtbl.iteri occurrences ~f:(fun ~key ~data ->
        if not (Hashtbl.mem unprotected key) then
          List.rev data
          |> List.find ~f:(fun (def, owner, _) -> (not def) && runs_unprotected owner)
          |> Option.iter ~f:(fun (_, owner, how) ->
              Hashtbl.set unprotected ~key ~data:(owner, how);
              changed := true))
  done;
  let why = function
    | [] -> "with no index guard (a Where or If testing an index) around it"
    | constructs -> String.concat ~sep:", " constructs
  in
  let local s =
    match Hashtbl.find mints s with
    | Some (id, mint) ->
        Stdlib.Format.asprintf "%s%a (%s)" (scope_local_prefix s) Tn.Debug_name.pp
          (Tn.debug_name id.tn)
          (Sexp.to_string (sexp_of_scope_mint mint))
    | None -> Int.to_string s
  in
  (* Why a scope runs unprotected: the first such occurrence's construct, outermost scope last. *)
  let rec placement s =
    match Hashtbl.find unprotected s with
    | None -> ""
    | Some (owner, (kind, constructs)) -> (
        "; local scope " ^ local s ^ " is " ^ kind ^ " " ^ why constructs
        ^
        match owner with
        | Some o -> " inside the body of local scope " ^ local o ^ placement o
        | None -> " at statement level")
  in
  List.rev !reads
  |> List.find_map ~f:(fun (node, what, owner, constructs) ->
      if not (runs_unprotected owner) then None
      else
        let where =
          match owner with
          | None -> " " ^ why constructs
          | Some s -> " in the body of local scope " ^ local s ^ placement s
        in
        Some
          (Stdlib.Format.asprintf
             "a read of %a can be out of range -- %s -- and no index guard protects it where it \
              renders:%s. Lowering emits a read that can leave its node only under an index guard \
              of its own (gh-ocannl-2258)"
             Tn.Debug_name.pp (Tn.debug_name node) what where))

let validate_guarded_reads ?(site = "Low_level.validate_guarded_reads") ?inline_single_assignments
    ?static_indices (llc : t) : unit =
  Option.iter (unguarded_read_violation ?inline_single_assignments ?static_indices llc)
    ~f:(fun msg -> invalid_arg (site ^ ": " ^ msg))

type launch_dims = { grid : int array; block : int array } [@@deriving sexp_of, equal]

let hardware_kind_of_axis = function
  | Grid -> Some `Grid
  | Workgroup | Workgroup_reduce -> Some `Workgroup
  | Serial | Unrolled | Vectorized -> None

let hardware_kind_label = function `Grid -> "Grid" | `Workgroup -> "Workgroup"

(* Max nesting depth of [kind]-annotated loops within [llc]. Statement tree only: annotated loops
   inside [Local_scope] bodies are rejected by [validate_parallel]. *)
let rec hardware_depth kind (llc : t) : int =
  match llc with
  | For_loop { axis; body; _ } ->
      let d = hardware_depth kind body in
      if Option.value_map (hardware_kind_of_axis axis) ~default:false ~f:(Poly.equal kind) then
        d + 1
      else d
  | Tile_mma _ -> 0
  | _ ->
      fold_stmt_children
        ~stmt:(fun acc s -> max acc (hardware_depth kind s))
        ~scalar:(fun acc _ -> acc)
        ~init:0 llc

type hardware_axis_info = {
  ha_index : Indexing.symbol;
  ha_kind : [ `Grid | `Workgroup ];
  ha_axis : axis_type;
  ha_slot : int;
  ha_from_ : int;
  ha_extent : int;
}

let hardware_axes (llc : t) : hardware_axis_info list =
  List.rev
    (fold_statement_positions ~init:[] llc ~statement:(fun _ acc stmt ->
         let acc =
           match stmt with
           | For_loop { axis; body; index; from_; to_; _ } -> (
               match hardware_kind_of_axis axis with
               | None -> acc
               | Some kind ->
                   {
                     ha_index = index;
                     ha_kind = kind;
                     ha_axis = axis;
                     ha_slot = hardware_depth kind body;
                     ha_from_ = from_;
                     ha_extent = to_ - from_ + 1;
                   }
                   :: acc)
           | _ -> acc
         in
         Access_fold.Continue acc))

let slot_max_extent axes kind slot =
  List.fold axes ~init:1 ~f:(fun m a ->
      if Poly.equal a.ha_kind kind && a.ha_slot = slot then max m a.ha_extent else m)

let launch_dims (llc : t) : launch_dims =
  let axes = hardware_axes llc in
  let grid = [| 1; 1; 1 |] and block = [| 1; 1; 1 |] in
  let max_grid_slot =
    List.fold axes ~init:(-1) ~f:(fun m a ->
        match a.ha_kind with `Grid -> max m a.ha_slot | `Workgroup -> m)
  in
  List.iter axes ~f:(fun a ->
      match a.ha_kind with
      | `Grid -> if a.ha_slot < 2 then grid.(a.ha_slot) <- max grid.(a.ha_slot) a.ha_extent
      | `Workgroup -> if a.ha_slot < 3 then block.(a.ha_slot) <- max block.(a.ha_slot) a.ha_extent);
  for s = 2 to max_grid_slot do
    grid.(2) <- grid.(2) * slot_max_extent axes `Grid s
  done;
  { grid; block }

let launch_block_threads (launch : launch_dims) : int = Array.fold launch.block ~init:1 ~f:( * )

let grid_fold (axes : hardware_axis_info list) ~(slot : int) : int * int option =
  assert (slot >= 2);
  let stride = ref 1 in
  for s = 2 to slot - 1 do
    stride := !stride * slot_max_extent axes `Grid s
  done;
  let has_higher =
    List.exists axes ~f:(fun a ->
        match a.ha_kind with `Grid -> a.ha_slot > slot | `Workgroup -> false)
  in
  (!stride, if has_higher then Some (slot_max_extent axes `Grid slot) else None)

(* The first hardware-annotated loop inside a [Local_scope] body within [llc]'s scalars (at any
   nesting depth), with the scope whose body holds it. One predicate for the compile gate
   ([validate_parallel] below) and the schedule-op check that refuses the op putting it there
   (gh-ocannl-1467). *)
let scope_hardware_loop (llc : t) : (Indexing.symbol * axis_type * scope_id) option =
  let rec go_stmt acc (c : t) =
    if Option.is_some acc then acc
    else fold_stmt_children ~stmt:go_stmt ~scalar:go_scalar ~init:None c
  and go_scalar acc (s : scalar_t) =
    if Option.is_some acc then acc
    else
      match s with
      | Local_scope { id; body; _ } -> (
          match hardware_axes body with
          | a :: _ -> Some (a.ha_index, a.ha_axis, id)
          | [] -> go_stmt None body)
      | _ -> fold_scalar_children ~stmt:go_stmt ~scalar:go_scalar ~init:None s
  in
  go_stmt None llc

let scalar_scopes_have_annotated (llc : t) : bool = Option.is_some (scope_hardware_loop llc)

(* Construct-then-fold: extents are non-negative ints at the signed index width, so every emitted
   conjunct is exact without folding. *)
let guard_annotated_extents ~(should_guard : [ `Grid | `Workgroup ] -> bool) (llc : t) : t =
  let axes = hardware_axes llc in
  let iprec = Ops.index_prec () in
  let rec walk llc =
    match llc with
    | For_loop ({ axis; index; to_; body; _ } as fc) -> (
        let body = walk body in
        match hardware_kind_of_axis axis with
        | Some kind when should_guard kind ->
            let slot = hardware_depth kind body in
            let m = slot_max_extent axes kind slot in
            if to_ + 1 < m then
              let cond =
                Binop
                  ( Ops.Cmplt,
                    (Embed_index (Indexing.Iterator index), iprec),
                    (Constant (Float.of_int (to_ + 1)), iprec) )
              in
              For_loop { fc with body = If { cond = (cond, iprec); body } }
            else For_loop { fc with body }
        | _ -> For_loop { fc with body })
    (* A tile's fallback loops are fresh serial symbols, never annotated. *)
    | Tile_mma _ -> llc
    | _ -> map_stmt_bodies ~stmt:walk llc
  in
  walk llc

(* Peel any leading vacuous launch guard(s) [If (index < extent)] so recognition stays consistent
   before and after {!guard_annotated_extents}, including when an as-written loop already carries
   the guard and {!guard_annotated_extents} wraps another (gh-ocannl-1463). *)
let strip_launch_guard ~index ~extent (body : t) : t list =
  let rec peel stmts =
    match stmts with
    | [
     If
       {
         cond = Binop (Ops.Cmplt, (Embed_index (Indexing.Iterator s), _), (Constant c, _)), _;
         body = guarded;
       };
    ]
      when Indexing.equal_symbol s index && Float.equal c (Float.of_int extent) ->
        peel (nonempty_stmts guarded)
    | _ -> stmts
  in
  peel (nonempty_stmts body)

(* [hoist_cross_statement_cse] over one flat list of sibling statements. *)
let rec hoist_shared_locals (stmts : t list) : t list =
  (* No code motion across a barrier: hoist within each barrier-delimited segment separately. The
     hazard check below refuses a barrier among the statements a body is lifted over, but not one
     inside the last user, whose shared computation can sit after it — so splitting here is what
     enforces the barrier's full-fence contract for cross-statement CSE. A statement merely
     *containing* a barrier (e.g. a loop with a barrier in its body) is a boundary too: hoisting a
     shared computation from after it to before it would move work across the barrier. *)
  match List.findi stmts ~f:(fun _ stmt -> contains_barrier stmt) with
  | Some (i, _) ->
      let before, rest = List.split_n stmts i in
      let boundary = List.hd_exn rest in
      hoist_shared_locals_segment before @ (boundary :: hoist_shared_locals (List.tl_exn rest))
  | None -> hoist_shared_locals_segment stmts

and hoist_shared_locals_segment (stmts : t list) : t list =
  (* Step 1: Collect all Local_scope candidates with their statement indices *)
  let candidates =
    List.concat_mapi stmts ~f:(fun stmt_idx stmt ->
        List.map (collect_local_scopes_in_stmt stmt) ~f:(fun (scalar, id) -> (stmt_idx, scalar, id)))
  in
  (* Step 2: Group by alpha-equivalence *)
  (* Each group is: (representative_scalar, representative_id, list of stmt indices,
     all scope_ids in the group) *)
  let groups : (scalar_t * scope_id * int list * scope_id list) list ref = ref [] in
  List.iter candidates ~f:(fun (stmt_idx, scalar, cand_id) ->
      let found =
        List.find_mapi !groups ~f:(fun group_idx (rep_scalar, _rep_id, _indices, _all_ids) ->
            if cse_equal_scalar rep_scalar scalar then Some group_idx else None)
      in
      match found with
      | Some group_idx ->
          groups :=
            List.mapi !groups ~f:(fun i (s, id, idxs, all_ids) ->
                if i = group_idx then (s, id, stmt_idx :: idxs, cand_id :: all_ids)
                else (s, id, idxs, all_ids))
      | None -> groups := (scalar, cand_id, [ stmt_idx ], [ cand_id ]) :: !groups);
  (* gh-ocannl-2145: the hoisted body runs unconditionally ahead of the first user, so a group is
     lifted only where some member runs unconditionally in its own statement too: its reads are then
     in range in this iteration anyway. A group living only in [Where] arms, which C_syntax renders
     under their conditions, stays where it is. *)
  let unconditional =
    List.concat_map stmts ~f:(function
      | Set { llsc; _ } | Set_local (_, llsc) | Set_from_vec { arg = llsc, _; _ } ->
          unconditional_scope_ids_in_scalar llsc
      | _ -> [])
  in
  (* Keep only groups with 2+ members *)
  let shared_groups =
    List.filter_map !groups ~f:(fun (scalar, id, indices, all_ids) ->
        let indices = List.dedup_and_sort indices ~compare:Int.compare in
        if
          List.length indices >= 2
          && List.exists all_ids ~f:(fun id -> List.mem unconditional id ~equal:equal_scope_id)
        then Some (scalar, id, indices, all_ids)
        else None)
  in
  if List.is_empty shared_groups then stmts
  else
    (* Step 3: Safety check + rewrite *)
    let stmts = Array.of_list stmts in
    let insertions : (int * t list) list ref = ref [] in
    List.iter shared_groups ~f:(fun (target_scalar, canonical_id, user_indices, all_ids) ->
        let first_user = List.hd_exn user_indices in
        let last_user = List.last_exn user_indices in
        (* Collect reads of the Local_scope body -- tensor nodes AND scope locals. Both are inputs
           to the body, so a write to either between the hoist point and a later user would make
           that user read a stale value (gh-ocannl-584 review round 2: the pipeline does produce
           bodies reading a local declared outside them, e.g. layer_norm_divided_mean, via
           [eliminate_common_subexpressions] and this pass's own [Get_local] rewrites). *)
        let body_reads, body_local_reads =
          match target_scalar with
          | Local_scope { body; _ } -> scope_body_inputs body
          | _ -> (Set.empty (module Tn), [])
        in
        (* Check for writes between first_user and last_user that could invalidate hoisting. Include
           writes from ALL statements (including user statements) from first_user up to but not
           including last_user. User statements perform tensor writes after evaluating their
           Local_scope, so earlier users' writes can affect what later users would read. *)
        (* gh-ocannl-584 review round 3: the pass guards its OWN precondition rather than trusting a
           gate at every door into it. This is the one pass that can move an effect out of a
           [Local_scope] -- lifting the body to a top-level [Declare_local] + body -- so an impure
           body reaching it would be laundered into a shape the codegen gate no longer recognizes,
           and the routine would compile silently changed (the write executing once ahead of the
           first user instead of once per user). Declining to hoist leaves the impure body inside
           its scope, where the exit gate refuses it: the program is REJECTED, never rewritten. This
           keeps the raw [analyze_proc] / [specialize_proc] probes usable on out-of-contract IR,
           which is why they do not validate. *)
        let pure_body = Option.is_none (scope_purity_violation_scalar target_scalar) in
        let safe =
          List.for_all (List.range first_user last_user) ~f:(fun i ->
              match statement_changes stmts.(i) with
              | None -> false
              | Some (writes, local_writes) ->
                  Set.is_empty (Set.inter body_reads writes)
                  && not
                       (List.exists local_writes ~f:(fun w ->
                            List.mem body_local_reads w ~equal:equal_scope_id)))
        in
        if safe && pure_body then (
          (* Extract body from canonical Local_scope *)
          let body =
            match target_scalar with Local_scope { body; _ } -> body | _ -> assert false
          in
          (* Replace all occurrences in all user statements, also remapping stale Get_local
             references that were created by intra-statement CSE pointing at Local_scope nodes that
             are now being hoisted away. *)
          List.iter user_indices ~f:(fun idx ->
              stmts.(idx) <-
                replace_local_scope_in_stmt ~target:target_scalar ~replacement:canonical_id
                  ~stale_ids:all_ids stmts.(idx));
          (* Record insertion: Declare_local + body before first user *)
          let needs_init = reads_scope_before_set canonical_id body in
          insertions :=
            (first_user, [ Declare_local { id = canonical_id; needs_init }; body ]) :: !insertions));
    (* Apply insertions (sorted by position, last first to preserve indices) *)
    let insertions = List.sort !insertions ~compare:(fun (a, _) (b, _) -> Int.descending a b) in
    let result = Array.to_list stmts in
    let result =
      List.fold insertions ~init:result ~f:(fun acc (pos, prefix) ->
          let before = List.take acc pos in
          let after = List.drop acc pos in
          before @ prefix @ after)
    in
    result

let hoist_cross_statement_cse llc =
  let rec loop_proc (llc : t) : t =
    match llc with
    | Seq _ ->
        let stmts = flat_lines [ llc ] in
        let stmts = List.map stmts ~f:loop_proc in
        hoist_shared_locals stmts |> unflat_lines
    (* gh-ocannl-696: hoisting within a scan body is the per-iteration case of the loop-body one;
       the rotation assigns the carried [prev]s after every body statement, so no statement of the
       body can be lifted across such a write. *)
    | For_loop _ | Scan_loop _ -> map_stmt_bodies ~stmt:loop_proc llc
    (* Never a guarded body (guard-relative simplification relies on it), a tile's fallback, or a
       scope body inside a scalar. *)
    | If _ | Tile_mma _ | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Set _
    | Set_dynamic _ | Set_from_vec _ | Set_local _ | Declare_local _ | Workgroup_barrier ->
        llc
  in
  loop_proc llc

let input_and_output_nodes optimized =
  let plc = optimized.optimize_ctx.placements in
  ( Map.fold optimized.traced_store
      ~init:(Set.empty (module Tn), Set.empty (module Tn))
      ~f:(fun ~key ~data (inputs, outputs) ->
        let materialized =
          Tn.Placements.is_materialized_force plc key (Site "50:routine-interface")
        in
        let inputs =
          if
            materialized
            && (not (Tn.Placements.known_constant plc key))
            && (data.read_only || data.read_before_write)
          then Set.add inputs key
          else inputs
        in
        let outputs =
          if materialized && (data.zeroed_out || data.has_assignment) then Set.add outputs key
          else outputs
        in
        (inputs, outputs)),
    optimized.merge_node )

let loop_ranges (llc : t) : Affine.Loop_ranges.t =
  let open Access_fold in
  let hooks =
    {
      (hooks ()) with
      statement =
        (fun _ acc stmt ->
          Continue
            (match stmt with
            | For_loop { index; from_; to_; _ } | Scan_loop { index; from_; to_; _ } ->
                Affine.Loop_ranges.bind acc index (from_, to_)
            | _ -> acc));
    }
  in
  fold ~policy:structural ~hooks ~init:Affine.Loop_ranges.empty llc

(** Calls [touch] on every tnode whose context buffer the statement reads or writes, [on_opaque] on
    [Staged_compilation] (its accesses cannot be enumerated). Scope-local reads/writes
    ([Get_local]/[Set_local]) own no buffer and are skipped; [Local_scope] bodies are descended
    into, since inlined virtual computations read materialized nodes; [Get_merge_buffer] reads the
    merge buffer, not the node's context buffer. The single source of buffer-access truth for the
    gh-ocannl-489 liveness passes ({!buffer_access_spans}, {!sink_zero_outs}). *)
let iter_buffer_accesses ~(touch : Tn.t -> unit) ~(on_opaque : unit -> unit) (c : t) : unit =
  let open Access_fold in
  let statement _ () stmt =
    (match classify_statement stmt with
    | Zero_write tn | Indexed_write (tn, _) | Dynamic_write tn -> touch tn
    | Cooperative_write { d; a; b } ->
        (* Touch header operands in write-then-read order; [Access_fold] descends into [fallback]
           next. *)
        touch d;
        touch a;
        touch b
    | Opaque_effect -> on_opaque ()
    | Benign | Structural | Local_write | Local_decl | Guard | Scan | Sync_effect -> ());
    Continue ()
  in
  let scalar _ () sc =
    Option.iter (direct_read sc) ~f:(fun (tn, _, _) -> touch tn);
    Continue ()
  in
  fold ~policy:structural ~hooks:{ (hooks ()) with statement; scalar } ~init:() c

let buffer_access_spans ~stmt_serial (segments : t list) : (Tn.t, int * int) Base.Hashtbl.t option =
  let spans = Hashtbl.create (module Tn) in
  let opaque = ref false in
  let pos = ref 0 in
  let touch tn =
    Hashtbl.update spans tn ~f:(function None -> (!pos, !pos) | Some (lo, _) -> (lo, !pos))
  in
  List.iter segments ~f:(fun seg ->
      List.iter (flat_lines [ seg ]) ~f:(fun line ->
          iter_buffer_accesses ~touch ~on_opaque:(fun () -> opaque := true) line;
          if stmt_serial then Int.incr pos);
      if not stmt_serial then Int.incr pos);
  if !opaque then None else Some spans

(* Uses [iter_buffer_accesses] so sinking and [buffer_access_spans] agree on buffer accesses. *)
let sink_zero_outs (llc : t) : t =
  let lines = Array.of_list (flat_lines [ llc ]) in
  let n = Array.length lines in
  let accesses =
    Array.map lines ~f:(fun line ->
        let s = ref (Set.empty (module Tn)) in
        let opaque = ref false in
        iter_buffer_accesses line
          ~touch:(fun tn -> s := Set.add !s tn)
          ~on_opaque:(fun () -> opaque := true);
        (!s, !opaque || contains_barrier line))
  in
  let barrier i = snd accesses.(i) in
  (* [inserts.(j)]: sunk [Zero_out] lines re-emitted just before line [j], in original order. *)
  let inserts = Array.create ~len:(n + 1) [] in
  let moved = Array.create ~len:n false in
  Array.iteri lines ~f:(fun i line ->
      match line with
      | Zero_out tn -> (
          let rec find j =
            if j >= n then None
            else if Set.mem (fst accesses.(j)) tn || barrier j then Some j
            else find (j + 1)
          in
          match find (i + 1) with
          | Some j when j > i + 1 ->
              moved.(i) <- true;
              inserts.(j) <- line :: inserts.(j)
          | _ -> ())
      | _ -> ());
  if not (Array.exists moved ~f:Fn.id) then llc
  else
    unflat_lines
      (List.concat
         (List.init (n + 1) ~f:(fun j ->
              List.rev inserts.(j) @ if j < n && not moved.(j) then [ lines.(j) ] else [])))

(* gh-ocannl-2374: true when every integer in [from_, to_] is represented exactly and distinctly in
   [prec] -- no modular wrap-around for integers, and strictly below [float_exact_int_limit] for
   floats (so no out-of-range integer can round down onto a class index either). *)
let one_hot_range_exact_in (prec : Ops.prec) ~from_ ~to_ =
  from_ >= 0 && from_ <= to_ && interval_fits_exact_in prec (Interval.of_int_range from_ to_)

(* Match a Cmpeq comparing [Embed_index (Iterator k)] against an index expression free of [k].
   Returns the index expression (with its precision). Uses [is_embedded_range_iterator] defined
   above, sharing the recognition logic with [is_one_hot_selector_assignment]. An index float-valued
   at an integer annotation is no match (gh-ocannl-1957): the comparison holds at no [k] where it is
   not integral, and no precision re-evaluates it as written for the guards and the dynamic index --
   an integer one converts its float result, a float one drops its leaves' conversions. *)
let match_one_hot_cmpeq ~ienv ~cmpeq_prec ~from_ ~to_ (k : Indexing.symbol) :
    scalar_t -> scalar_arg option =
  let index ((v, p) as arg : scalar_arg) =
    Option.some_if (not (Ops.is_integer p && float_valued v)) arg
  in
  let scoped_index ~id ~scope_prec (v : scalar_t) : scalar_arg option =
    if scalar_reads_scope ~id v then None
    else
      let read_exact ~from =
        if
          Ops.widens_exactly ~from ~to_:scope_prec
          || (Ops.is_integer from && Ops.is_float scope_prec)
        then Some (v, from)
        else None
      in
      match v with
      | Get (tn, _)
      | Get_merge_buffer (tn, _)
      | Get_dynamic { tn; _ }
      | Get_local { tn; _ }
      | Local_scope { id = { tn; _ }; _ } ->
          read_exact ~from:(Lazy.force tn.Tn.storage_prec)
      | Constant c ->
          Option.some_if (interval_fits_exact_in scope_prec (Interval.point c)) (v, scope_prec)
      | Embed_index idx ->
          Option.some_if
            (interval_fits_exact_in scope_prec (interval_of_index ienv idx))
            (v, Ops.index_prec ())
      | _ ->
          (* Compound expressions are only exact to unwrap when [scope_prec] already equals the
             guard precision ([guard_conjuncts] widens narrower types), and not float-valued at an
             integer precision (gh-ocannl-1957). *)
          let is_guard_prec =
            match scope_prec with
            | Ops.Uint64_prec _ | Ops.Int64_prec _ | Ops.Double_prec _ -> true
            | _ -> false
          in
          Option.some_if
            (is_guard_prec && not (Ops.is_integer scope_prec && float_valued v))
            (v, scope_prec)
  in
  function
  | Binop (Ops.Cmpeq, (a, pa), (b, pb)) when one_hot_range_exact_in cmpeq_prec ~from_ ~to_ ->
      if is_embedded_range_iterator k a && not (scalar_mentions_symbol k b) then index (b, pb)
      else if is_embedded_range_iterator k b && not (scalar_mentions_symbol k a) then index (a, pa)
      else None
  | Local_scope { id; body = Set_local (id', Binop (Ops.Cmpeq, (a, _), (b, _))); _ }
    when equal_scope_id id id' ->
      let scope_prec = Lazy.force id.tn.Tn.storage_prec in
      if not (one_hot_range_exact_in scope_prec ~from_ ~to_) then None
      else if is_embedded_range_iterator k a && not (scalar_mentions_symbol k b) then
        scoped_index ~id ~scope_prec b
      else if is_embedded_range_iterator k b && not (scalar_mentions_symbol k a) then
        scoped_index ~id ~scope_prec a
      else None
  | _ -> None

(* gh-343: recognize the in-range guard's reduction body. Matches the two semantically-equivalent
   one-hot selectors over loop variable [k]: - [Where (Cmpeq (Embed_index (Iterator k), index_expr),
   table_get, Constant 0.)] (either operand order of [Cmpeq]); - the multiply form [Binop (Mul,
   <cmpeq 0/1>, table_get)] (either factor order). gh-ocannl-2374: the table read may be wrapped in
   precision conversions ([Round_prec] or a single-assignment float cast [Local_scope]), which are
   kept on the gathered value; and the [Cmpeq] may remain inside its [Local_scope] (e.g. a uint32
   selector inside a bfloat16 product with vocab >= 256, which [simplify_llc] keeps uncollapsed per
   gh-ocannl-1884). On success returns [Some (table, table_idcs, rounds, index_expr)] where [rounds]
   is the innermost-first list of conversion targets and [index_expr] is the dynamic index. *)
let match_one_hot_contribution ~ienv ~eval_prec ~from_ ~to_ (k : Indexing.symbol)
    (contribution : scalar_t) : (Tn.t * Indexing.Index_vec.t * Ops.prec list * scalar_arg) option =
  (* gh-ocannl-2374: look through precision conversions wrapping the table read -- [Round_prec]
     (from [simplify_llc]'s narrowing-read fold, gh-ocannl-1975) and single-assignment float cast
     [Local_scope]s (e.g. f64 -> f32) -- preserving the conversion chain innermost-first. *)
  let rec as_table_get = function
    | Get (table, table_idcs) -> Some (table, table_idcs, [])
    | Round_read (inner, t) ->
        Option.map
          (as_table_get (scalar_of_read inner))
          ~f:(fun (table, table_idcs, rounds) -> (table, table_idcs, rounds @ [ t ]))
    | Local_scope { id; body = Set_local (id', inner); _ } when equal_scope_id id id' ->
        let scope_prec = Lazy.force id.tn.Tn.storage_prec in
        if not (Ops.is_float scope_prec) then None
        else
          Option.bind (as_table_get inner) ~f:(fun (table, table_idcs, rounds) ->
              let prev_prec =
                match List.last rounds with Some p -> p | None -> Lazy.force table.Tn.storage_prec
              in
              match Ops.prec_family prev_prec with
              | Packed_integer -> None
              | _ ->
                  let rounds =
                    if Ops.equal_prec prev_prec scope_prec then rounds else rounds @ [ scope_prec ]
                  in
                  Some (table, table_idcs, rounds))
    | _ -> None
  in
  match contribution with
  | Ternop (Ops.Where, (cond_sc, cond_prec), (then_, _), (Constant 0., _)) -> (
      (* A [Where] condition evaluates at its own annotation [cond_prec], not the accumulator's
         [eval_prec]. *)
      match
        (match_one_hot_cmpeq ~ienv ~cmpeq_prec:cond_prec ~from_ ~to_ k cond_sc, as_table_get then_)
      with
      | Some index_expr, Some (table, table_idcs, rounds) ->
          Some (table, table_idcs, rounds, index_expr)
      | _ -> None)
  | Binop (Ops.Mul, (a, _), (b, _)) -> (
      let match_cmpeq = match_one_hot_cmpeq ~ienv ~cmpeq_prec:eval_prec ~from_ ~to_ k in
      (* one factor is the comparison, the other is the table read *)
      match (match_cmpeq a, as_table_get b) with
      | Some index_expr, Some (table, table_idcs, rounds) ->
          Some (table, table_idcs, rounds, index_expr)
      | _ -> (
          match (match_cmpeq b, as_table_get a) with
          | Some index_expr, Some (table, table_idcs, rounds) ->
              Some (table, table_idcs, rounds, index_expr)
          | _ -> None))
  | _ -> None

(* gh-466: recognize the transposed one-hot contribution — the embedding-table gradient. Matches the
   same two selector forms as [match_one_hot_contribution], but where the selected operand is an
   arbitrary scalar [g] (the incoming gradient) instead of a table read: - [Where (Cmpeq
   (Embed_index (Iterator k), index_expr), g, Constant 0.)]; - the multiply form [Binop (Mul, <cmpeq
   0/1>, g)] (either factor order). On success returns [Some (index_expr, g_arg)]; the caller checks
   that [g] is free of [k] and does not read the written tensor. *)
let match_transposed_one_hot_contribution ~ienv ~eval_prec ~from_ ~to_ (k : Indexing.symbol)
    (contribution : scalar_t) : (scalar_arg * scalar_arg) option =
  match contribution with
  | Ternop (Ops.Where, (cond_sc, cond_prec), then_, (Constant 0., _)) ->
      Option.map (match_one_hot_cmpeq ~ienv ~cmpeq_prec:cond_prec ~from_ ~to_ k cond_sc)
        ~f:(fun index_expr -> (index_expr, then_))
  | Binop (Ops.Mul, a, b) -> (
      let match_cmpeq = match_one_hot_cmpeq ~ienv ~cmpeq_prec:eval_prec ~from_ ~to_ k in
      match match_cmpeq (fst a) with
      | Some index_expr -> Some (index_expr, b)
      | None -> Option.map (match_cmpeq (fst b)) ~f:(fun index_expr -> (index_expr, a)))
  | _ -> None

(* gh-343: in-range guard conjuncts for the dynamic index of a gather ([build_guarded_gather]) or,
   gh-466, a scatter ([build_guarded_scatter]). [class_count] is the size of the table axis being
   dynamically indexed.

   The guard is constructed generically -- a lower-bound conjunct, an upper-bound conjunct, and an
   integrality conjunct -- and interval analysis erases each conjunct it can prove
   (docs/design/interval-analysis-scalar-t.md, the designated re-expression target). The precision
   facts alone reproduce the previous hand-written flavors as emergent behavior: an unsigned index
   precision proves the lower bound (its machine range starts at 0), and any integer precision
   proves integrality. Settled [Tnode] bounds can additionally discharge the upper bound (and the
   lower bound for signed indices), leaving a bare gather.

   Fail-safe construction (binding constraint 1): folding is an optimization, never a correctness
   obligation. Every conjunct that can be emitted is correct unfolded at its guard precision, at
   every guard precision -- no conjunct depends on being folded away.

   Guard precision by index flavor (unchanged from the hand-written version): unsigned compares in
   uint64 (zero-extension is lossless; casting to int64 instead could map huge values to negatives
   and pass the upper bound); signed compares in int64 (exact and native on all backends, including
   Metal which lacks double); float compares in double (exact for the integer-valued indices in
   scope). Guards take one canonical shape per role: the lower bound is a direct [0 <= idx], the
   upper bound the strict [idx < class_count]; integrality is [idx == trunc(idx)] (the backend casts
   [idx] to int when gathering, so for non-integer indices, where every [k == idx] is false and the
   reduction is 0, the gather must not fire). *)
let guard_facts ~ienv ~(index_expr : scalar_arg) ~class_count : Ops.prec * bool * bool * bool =
  let iv, iprec = index_expr in
  let guard_prec, unsigned_guard, prec_proves_integral =
    match iprec with
    | Ops.Byte_prec _ | Ops.Uint16_prec _ | Ops.Uint32_prec _ | Ops.Uint64_prec _ ->
        (Ops.uint64, true, true)
    | Ops.Int32_prec _ | Ops.Int64_prec _ -> (Ops.int64, false, true)
    | _ -> (Ops.double, false, false)
  in
  (* Bounds of the index value as evaluated at the guard precision (the conjuncts are homogeneous
     binops, so this is exactly what the comparisons see). *)
  let ivr = interval_of ~ienv ~prec:guard_prec iv in
  let lower_proved =
    Float.(ivr.ival.Interval.lo >= 0.)
    (* outward endpoints: sound *)
  in
  (* The gather compares against [class_count], an exact small integer. *)
  let upper_proved = Float.(ivr.ival.Interval.hi < Float.of_int class_count) in
  let integral_proved = prec_proves_integral || ivr.ival.Interval.integral in
  (* An unsigned guard precision proves the lower bound by construction (its machine range starts at
     0), so the lower conjunct is always erased there rather than emitted vacuously. *)
  assert ((not unsigned_guard) || lower_proved);
  let dropped_any = lower_proved || upper_proved || integral_proved in
  (* Any conjunct erased while tensor-node bounds narrowed the interval settles those bounds
     (binding constraint 2; over-settling when a drop was justified by the precision alone is
     harmless -- it only locks in bounds that later writers must respect). *)
  if dropped_any && not (Set.is_empty ivr.srcs) then settle_srcs ivr;
  (guard_prec, lower_proved, upper_proved, integral_proved)

let build_guard_conjuncts ~guard_prec ~lower_proved ~upper_proved ~integral_proved ~class_count
    (iv : scalar_t) : scalar_t list =
  let lower =
    if lower_proved then None
    else Some (Binop (Ops.Cmple, (Constant 0., guard_prec), (iv, guard_prec)))
  in
  let upper =
    if upper_proved then None
    else
      Some (Binop (Ops.Cmplt, (iv, guard_prec), (Constant (Float.of_int class_count), guard_prec)))
  in
  let is_integral =
    if integral_proved then None
    else
      Some (Binop (Ops.Cmpeq, (iv, guard_prec), (Unop (Ops.Trunc, (iv, guard_prec)), guard_prec)))
  in
  List.filter_opt [ lower; upper; is_integral ]

let guard_conjuncts ~ienv ~(index_expr : scalar_arg) ~class_count : scalar_t list * Ops.prec =
  let guard_prec, lower_proved, upper_proved, integral_proved =
    guard_facts ~ienv ~index_expr ~class_count
  in
  ( build_guard_conjuncts ~guard_prec ~lower_proved ~upper_proved ~integral_proved ~class_count
      (fst index_expr),
    guard_prec )

let conjoin ~guard_prec conjuncts =
  match conjuncts with
  | [] -> None
  | first :: rest ->
      Some
        (List.fold rest ~init:first ~f:(fun acc c ->
             Binop (Ops.And, (acc, guard_prec), (c, guard_prec))))

let build_guarded_gather ~ienv ~table ~table_idcs ~dyn_axis ~(index_expr : scalar_arg) ~class_count
    ~(rounds : Ops.prec list) ~value_prec : scalar_t =
  let gathered =
    match rounds with
    | [] -> Get_dynamic { tn = table; idcs = table_idcs; dyn_axis; dyn_value = index_expr }
    | first :: rest ->
        let init =
          Read_get_dynamic { tn = table; idcs = table_idcs; dyn_axis; dyn_value = index_expr }
        in
        let inner, last =
          List.fold rest ~init:(init, first) ~f:(fun (acc, prev) prec ->
              (Read_round (acc, prev), prec))
        in
        Round_read (inner, last)
  in
  let conjuncts, guard_prec = guard_conjuncts ~ienv ~index_expr ~class_count in
  match conjoin ~guard_prec conjuncts with
  | None -> gathered (* Fully discharged: the (settled) bounds prove every access in range. *)
  | Some in_range ->
      Ternop (Ops.Where, (in_range, guard_prec), (gathered, value_prec), (Constant 0., value_prec))

(* gh-ocannl-2816: single-precision carrier nodes for hoisted narrow-float scatter index scopes,
   memoized weakly per source node so sibling specializations share one stable node without
   retaining dropped graphs (gh-ocannl-1859). Keeping the carrier at [Ops.single] preserves a
   widened narrow-float accumulator's f32 result across the [Set_local] without rounding it back to
   storage precision before the guard and scatter read it, while widening unwidened narrow results
   losslessly. *)
let scatter_index_carrier_namespace = "scatter_idx"

let fresh_scatter_index_carrier_id =
  let c = Stdlib.Atomic.make (-1) in
  fun () -> Stdlib.Atomic.fetch_and_add c 1 + 1

let scatter_index_carrier_memo : Tn.t Tn.Weak_table.t = Tn.Weak_table.create 16
let clear_scatter_index_carrier_memo () = Tn.Weak_table.reset scatter_index_carrier_memo
let () = Tn.register_before_accessibility_snapshot clear_scatter_index_carrier_memo

let scatter_index_carrier ~(like : Tn.t) : Tn.t =
  match Tn.Weak_table.find_opt scatter_index_carrier_memo like with
  | Some tn -> tn
  | None ->
      let tn =
        Tn.create ~namespace:scatter_index_carrier_namespace (Tn.Specified Ops.single)
          ~id:(fresh_scatter_index_carrier_id ())
          ~label:(Tn.Label.cons "scatter_idx" like.Tn.label)
          ~unpadded_dims:(lazy [| 1 |])
          ~padding:(lazy None)
          ()
      in
      Tn.update_memory_mode tn Tn.Virtual (Site "2816:scatter-index-carrier");
      Tn.Weak_table.replace scatter_index_carrier_memo like tn;
      tn

(* gh-ocannl-2816: bind pure, unconditional top-level [Local_scope] / [Read_local_scope]
   computations in a guarded scatter's index expression once ahead of the [If], via a fresh
   [Declare_local] + [Set_local] holding the original [Local_scope], and read that local in both the
   guard and the scatter (whose write and read-back gather keep structurally equal dynamic indices,
   gh-ocannl-1244). Keeping the computation inside [Local_scope] on the [Set_local] RHS preserves
   [C_syntax.scope_census]'s accumulator classification (so a narrow-float index reduction keeps its
   widened accumulator residency instead of being disqualified by the [If] condition reading its
   local) and isolates any inner declarations inside the scope's block. For narrow-float scopes, the
   binding uses {!scatter_index_carrier} at [Ops.single] so a widened accumulator's f32 result is
   preserved without a premature narrowing conversion before the guard and scatter read it.

   Deliberately does not bind: non-scope expressions (plain [Get] / arithmetic without a scope, so
   materialized-id scatters keep their shape for {!Schedule.scatter_packet_site}); scopes inside
   [Where] arms or discarded/gated binary operands (short-circuiting / guarded-read safety,
   gh-ocannl-2077 / gh-ocannl-2145); impure scopes (never move an impure scope out of the scatter,
   gh-ocannl-584); scopes read directly via [Get_local] / [Read_local] elsewhere in the statement;
   or scopes whose body reads a local bound by another [Local_scope] in the statement. *)
let hoist_scatter_index_scopes ~(grad : scalar_t) (iv : scalar_t) : t list * scalar_t =
  let collect_all_binders_and_reads ~binders ~reads (sc : scalar_t) =
    let rec walk_stmt (llc : t) =
      fold_stmt_children
        ~stmt:(fun () c -> walk_stmt c)
        ~scalar:(fun () s -> walk_scalar s)
        ~init:() llc
    and walk_scalar (s : scalar_t) =
      (match s with
      | Local_scope { id; _ } -> Hash_set.add binders id
      | Get_local id -> Hash_set.add reads id
      | _ -> ());
      fold_scalar_children
        ~stmt:(fun () c -> walk_stmt c)
        ~scalar:(fun () s -> walk_scalar s)
        ~init:() s
    in
    walk_scalar sc
  in
  let grad_binders = Hash_set.create (module Scope_id)
  and grad_reads = Hash_set.create (module Scope_id) in
  collect_all_binders_and_reads ~binders:grad_binders ~reads:grad_reads grad;
  let candidates = ref []
  and conditional_binders = Hash_set.create (module Scope_id)
  and non_candidate_reads = Hash_set.create (module Scope_id) in
  let rec scan_read (r : read) =
    match r with
    | Read_local_scope { id; body; _ } -> candidates := (scalar_of_read r, id, body) :: !candidates
    | Read_local id -> Hash_set.add non_candidate_reads id
    | Read_round (inner, _) -> scan_read inner
    | Read_get_dynamic { dyn_value = v, _; _ } -> scan_scalar v
    | Read_constant _ | Read_constant_bits _ | Read_get _ | Read_merge_buffer _ -> ()
  and scan_scalar (s : scalar_t) =
    match s with
    | Local_scope { id; body; _ } -> candidates := (s, id, body) :: !candidates
    | Get_local id -> Hash_set.add non_candidate_reads id
    | Round_read (r, _) -> scan_read r
    | Ternop (op, (s1, _), (s2, _), (s3, _)) -> (
        match Ops.ternop_conditionality op with
        | Ops.Cond_and_one_arm ->
            scan_scalar s1;
            collect_all_binders_and_reads ~binders:conditional_binders ~reads:non_candidate_reads s2;
            collect_all_binders_and_reads ~binders:conditional_binders ~reads:non_candidate_reads s3
        | Ops.All_three ->
            scan_scalar s1;
            scan_scalar s2;
            scan_scalar s3)
    | Binop (op, (s1, _), (s2, _)) -> (
        match Ops.binop_conditionality op with
        | Ops.Only_first ->
            scan_scalar s1;
            collect_all_binders_and_reads ~binders:conditional_binders ~reads:non_candidate_reads s2
        | Ops.Only_second ->
            collect_all_binders_and_reads ~binders:conditional_binders ~reads:non_candidate_reads s1;
            scan_scalar s2
        | Ops.Gated_second ->
            scan_scalar s1;
            collect_all_binders_and_reads ~binders:conditional_binders ~reads:non_candidate_reads s2
        | Ops.Both_operands ->
            scan_scalar s1;
            scan_scalar s2)
    | _ ->
        fold_scalar_children ~stmt:(fun () _ -> ()) ~scalar:(fun () s -> scan_scalar s) ~init:() s
  in
  scan_scalar iv;
  let candidates = List.rev !candidates in
  if List.is_empty candidates then ([], iv)
  else
    let free_reads_of_body ~own_id (body : t) : Scope_id.t Hash_set.t =
      let free = Hash_set.create (module Scope_id) in
      let rec walk_stmt bound (llc : t) =
        match llc with
        | Declare_local { id; _ } -> Set.add bound id
        | Seq (a, b) ->
            let bound = walk_stmt bound a in
            walk_stmt bound b
        | Scan_loop { carried; body; _ } ->
            List.iter carried ~f:(fun c -> walk_scalar bound c.init);
            let inner_bound =
              List.fold carried ~init:bound ~f:(fun b c -> Set.add (Set.add b c.prev) c.next)
            in
            ignore (walk_stmt inner_bound body : Set.M(Scope_id).t);
            bound
        | For_loop { body; _ } ->
            ignore (walk_stmt bound body : Set.M(Scope_id).t);
            bound
        | If { cond = c, _; body } ->
            walk_scalar bound c;
            ignore (walk_stmt bound body : Set.M(Scope_id).t);
            bound
        | Tile_mma _ -> bound
        | _ ->
            fold_stmt_children
              ~stmt:(fun () c -> ignore (walk_stmt bound c : Set.M(Scope_id).t))
              ~scalar:(fun () s -> walk_scalar bound s)
              ~init:() llc;
            bound
      and walk_scalar bound (s : scalar_t) =
        match s with
        | Get_local id -> if not (Set.mem bound id) then Hash_set.add free id
        | Local_scope { id; body; _ } ->
            ignore (walk_stmt (Set.add bound id) body : Set.M(Scope_id).t)
        | _ ->
            fold_scalar_children
              ~stmt:(fun () c -> ignore (walk_stmt bound c : Set.M(Scope_id).t))
              ~scalar:(fun () s -> walk_scalar bound s)
              ~init:() s
      in
      ignore (walk_stmt (Set.singleton (module Scope_id) own_id) body : Set.M(Scope_id).t);
      free
    in
    let all_stmt_scope_binders = Hash_set.create (module Scope_id) in
    Hash_set.iter grad_binders ~f:(Hash_set.add all_stmt_scope_binders);
    Hash_set.iter conditional_binders ~f:(Hash_set.add all_stmt_scope_binders);
    List.iter candidates ~f:(fun (_, id, _) -> Hash_set.add all_stmt_scope_binders id);
    let candidate_body_by_id = Hashtbl.create (module Scope_id) in
    let conflicting_ids = Hash_set.create (module Scope_id) in
    List.iter candidates ~f:(fun (sc, id, _) ->
        match Hashtbl.find candidate_body_by_id id with
        | None -> Hashtbl.set candidate_body_by_id ~key:id ~data:sc
        | Some prev_sc -> if not (equal_scalar_t prev_sc sc) then Hash_set.add conflicting_ids id);
    let candidate_free_reads =
      List.map candidates ~f:(fun (sc, id, body) ->
          (sc, id, body, free_reads_of_body ~own_id:id body))
    in
    let read_outside_self target_id =
      Hash_set.mem grad_reads target_id
      || Hash_set.mem non_candidate_reads target_id
      || List.exists candidate_free_reads ~f:(fun (_, id, _, free) ->
          (not (equal_scope_id id target_id)) && Hash_set.mem free target_id)
    in
    let already_lifted : (scalar_t * scope_id) list ref = ref [] in
    let replace_map = Hashtbl.create (module Scope_id) in
    let prefix_stmts = ref [] in
    List.iter candidate_free_reads ~f:(fun (scope_sc, id, _body, free_reads) ->
        if Hashtbl.mem replace_map id then ()
        else
          let safe =
            (not (Hash_set.mem conflicting_ids id))
            && Option.is_none (scope_purity_violation_scalar scope_sc)
            && (not (read_outside_self id))
            && not (Hash_set.exists free_reads ~f:(Hash_set.mem all_stmt_scope_binders))
          in
          if safe then
            let dedup =
              List.find_map !already_lifted ~f:(fun (prev_sc, prev_id) ->
                  if cse_equal_scalar prev_sc scope_sc then Some prev_id else None)
            in
            match dedup with
            | Some prev_id -> Hashtbl.set replace_map ~key:id ~data:prev_id
            | None ->
                let carrier_tn =
                  if Ops.is_narrow_float (Lazy.force id.tn.Tn.storage_prec) then
                    scatter_index_carrier ~like:id.tn
                  else id.tn
                in
                let bound_id = get_scope carrier_tn in
                Hashtbl.set replace_map ~key:id ~data:bound_id;
                already_lifted := (scope_sc, bound_id) :: !already_lifted;
                prefix_stmts :=
                  Set_local (bound_id, scope_sc)
                  :: Declare_local { id = bound_id; needs_init = false }
                  :: !prefix_stmts);
    if Hashtbl.is_empty replace_map then ([], iv)
    else
      let rec rewrite_read (r : read) : read =
        match r with
        | Read_local_scope { id; _ } -> (
            match Hashtbl.find replace_map id with Some target -> Read_local target | None -> r)
        | Read_round (inner, p) -> Read_round (rewrite_read inner, p)
        | Read_get_dynamic ({ dyn_value = v, vp; _ } as gd) ->
            Read_get_dynamic { gd with dyn_value = (rewrite_scalar v, vp) }
        | Read_constant _ | Read_constant_bits _ | Read_local _ | Read_get _ | Read_merge_buffer _
          ->
            r
      and rewrite_scalar (s : scalar_t) : scalar_t =
        match s with
        | Local_scope { id; _ } -> (
            match Hashtbl.find replace_map id with Some target -> Get_local target | None -> s)
        | Round_read (r, p) -> Round_read (rewrite_read r, p)
        | Ternop (op, (s1, p1), a2, a3) -> (
            match Ops.ternop_conditionality op with
            | Ops.Cond_and_one_arm -> Ternop (op, (rewrite_scalar s1, p1), a2, a3)
            | Ops.All_three ->
                let s2, p2 = a2 and s3, p3 = a3 in
                Ternop
                  (op, (rewrite_scalar s1, p1), (rewrite_scalar s2, p2), (rewrite_scalar s3, p3)))
        | Binop (op, (s1, p1), (s2, p2)) -> (
            match Ops.binop_conditionality op with
            | Ops.Only_first | Ops.Gated_second -> Binop (op, (rewrite_scalar s1, p1), (s2, p2))
            | Ops.Only_second -> Binop (op, (s1, p1), (rewrite_scalar s2, p2))
            | Ops.Both_operands -> Binop (op, (rewrite_scalar s1, p1), (rewrite_scalar s2, p2)))
        | _ -> map_scalar_children ~stmt:Fn.id ~scalar:rewrite_scalar ~read:rewrite_read s
      in
      (List.rev !prefix_stmts, rewrite_scalar iv)

(* gh-466: build the guarded scatter-accumulate replacing a matched transposed one-hot reduction:
   [if in_range(e) then tn[.., e @dyn_axis, ..] += g]. The write reads back its own cell via
   [Get_dynamic] (an explicit read-modify-write), so the accumulation is visible to read-tracking
   and [has_accumulation]. When interval analysis discharges every guard conjunct the [If] wrapper
   is omitted. When a guard is emitted, pure unconditional [Local_scope]s in [index_expr] are bound
   once ahead of the [If] (gh-ocannl-2816) so the index is computed once per position while keeping
   the scatter's and gather's dynamic indices structurally equal (gh-ocannl-1244). *)
let build_guarded_scatter ~ienv ~tn ~idcs ~dyn_axis ~(index_expr : scalar_arg)
    ~(grad_arg : scalar_arg) ~class_count ~debug : t =
  let value_prec = Lazy.force tn.Tn.storage_prec in
  let make_scatter index_expr =
    let gather = Get_dynamic { tn; idcs; dyn_axis; dyn_value = index_expr } in
    Set_dynamic
      {
        tn;
        idcs;
        dyn_axis;
        dyn_value = index_expr;
        llsc = Binop (Ops.Add, (gather, value_prec), grad_arg);
        debug;
      }
  in
  let guard_prec, lower_proved, upper_proved, integral_proved =
    guard_facts ~ienv ~index_expr ~class_count
  in
  if lower_proved && upper_proved && integral_proved then make_scatter index_expr
  else
    let prefix_stmts, bound_iv = hoist_scatter_index_scopes ~grad:(fst grad_arg) (fst index_expr) in
    let bound_index_expr = (bound_iv, snd index_expr) in
    let conjuncts =
      build_guard_conjuncts ~guard_prec ~lower_proved ~upper_proved ~integral_proved ~class_count
        bound_iv
    in
    let scatter = make_scatter bound_index_expr in
    let guarded =
      match conjoin ~guard_prec conjuncts with
      | None -> assert false
      | Some in_range -> If { cond = (in_range, guard_prec); body = scatter }
    in
    unflat_lines (prefix_stmts @ [ guarded ])

(* gh-343: peel a possible zero-initializer off a reduction body, returning the inner [For_loop]. *)
let strip_zero_init_for_local (id : scope_id) (body : t) : t option =
  match body with
  | Seq (Set_local (id', Constant 0.), (For_loop _ as fl)) when equal_scope_id id id' -> Some fl
  | For_loop _ -> Some body
  | _ -> None

(* gh-ocannl-1473, audit LL-17: the nodes {!code_mentions_tn} [~merge_buffer:false] reports, each
   once, in the order the code first touches them (a write before the reads of its own right-hand
   side). Delegates to {!iter_buffer_accesses} so buffer-access order has one owner across kernel
   parameters, liveness and layout planning. *)
let touched_tns_in_order (llc : t) : Tn.t list =
  let seen = Hash_set.create (module Tn) in
  let acc = ref [] in
  iter_buffer_accesses llc ~on_opaque:Fn.id ~touch:(fun tn ->
      if not (Hash_set.mem seen tn) then (
        Hash_set.add seen tn;
        acc := tn :: !acc));
  List.rev !acc

(* gh-ocannl-639: the accumulation-update statement shape [tn[idcs] = op(tn[idcs], contrib)] (or its
   FMA form) over an associative-commutative [op], with [contrib] free of [tn]. The single source of
   truth for [C_syntax]'s widened renderings (the serial-fallback nest rewrite and its siblings) and
   for [Schedule.Unroll ~materialize:true]'s scope-form unrolling — sharing it is what keeps "what
   counts as an accumulation" from drifting between the schedule transform and the emission that
   must honor it. *)
let is_reduce_binop = function Ops.Add | Ops.Mul | Ops.Max | Ops.Min -> true | _ -> false

let accum_parts ~(is_acc : scalar_t -> bool) ~(op_ok : Ops.binop -> bool)
    ~(contrib_ok : scalar_t -> bool) (llsc : scalar_t) : (Ops.binop * scalar_t) option =
  match llsc with
  | Binop (op, (a, _), (b, _)) when op_ok op && is_acc a && contrib_ok b -> Some (op, b)
  | Binop (op, (a, _), (b, _)) when op_ok op && is_acc b && contrib_ok a -> Some (op, a)
  | Ternop (Ops.FMA, (a, pa), (b, pb), (c, _))
    when op_ok Ops.Add && is_acc c && contrib_ok a && contrib_ok b ->
      Some (Ops.Add, Binop (Ops.Mul, (a, pa), (b, pb)))
  | _ -> None

let accum_update_parts ~tn ~idcs (llsc : scalar_t) : (Ops.binop * scalar_t) option =
  accum_parts ~is_acc:(is_get_cell ~tn ~idcs) ~op_ok:is_reduce_binop
    ~contrib_ok:(Fn.non (scalar_mentions_tn ~merge_buffer:false tn))
    llsc

(* gh-ocannl-1116: whether an update of [tn[idcs]] is one whose accumulator code generation holds at
   the backend's accumulator residency rather than narrowing it per step — the per-update half of
   the width decision ({!decide_accum_width} with {!accum_decision_widens}, below): a recognized
   accumulation ({!accum_update_parts}), not pinned to storage by an RNG conversion, and not under
   routine logging (which keeps the traceable per-step form). A [Schedule.Privatize] tile widens
   exactly when every update it takes over passes. *)
let accum_update_widens ~tn ~idcs (llsc : scalar_t) =
  (not (Utils.debug_log_from_routines ()))
  && Option.is_some (accum_update_parts ~tn ~idcs llsc)
  && not (mentions_rng_conversion llsc)

(* The base half of the width decision ({!accum_decision_widens} over {!decide_accum_width}, below)
   for a nest [peel_accum_nest] accepted (gh-ocannl-1116): a raw update widens by
   {!accum_update_widens}; a scope-form base widens unless routine logging keeps the per-step form
   or an RNG conversion reaches one of its scope local's assignments (the codegen census that pins
   such a scope to storage). *)
let accum_base_widens ~tn ~idcs = function
  | `Update llsc -> accum_update_widens ~tn ~idcs llsc
  | `Scope (id, (updates : t list)) ->
      let rec rng_in (llc : t) =
        match llc with
        | Set_local (id', v) ->
            (equal_scope_id id id' && mentions_rng_conversion v) || rng_in_scalar v
        | Seq (a, b) -> rng_in a || rng_in b
        | For_loop { body; _ } | If { body; _ } -> rng_in body
        | _ -> false
      and rng_in_scalar (v : scalar_t) =
        match v with Local_scope { body; _ } -> rng_in body | _ -> false
      in
      (not (Utils.debug_log_from_routines ())) && not (List.exists updates ~f:rng_in)

(* Retarget an accumulation update's read of [tn[idcs]] to the scope local [id] — the shapes
   [accum_update_parts] admits only carry the accumulator read as a direct operand of the top
   operator. *)
let subst_accum_read ~tn ~idcs ~id (llsc : scalar_t) : scalar_t =
  let subst ((s, p) : scalar_arg) : scalar_arg =
    if is_get_cell ~tn ~idcs s then (Get_local id, p) else (s, p)
  in
  match llsc with
  | Binop (op, a, b) -> Binop (op, subst a, subst b)
  | Ternop (op, a, b, c) -> Ternop (op, subst a, subst b, subst c)
  | _ ->
      (* [accum_update_parts] admits only the two shapes above. *)
      assert false

(* A guard reading only embedded indices and constants — the gh-490 symbolic-extent shape [If (i <
   s)] and its constant-bound sibling (Schedule.Pad's leaf guards). Such a guard commutes with an
   accumulator's init and store: it gates which updates run, and for a cell whose guard never fires
   a widen/narrow round-trip is exact on every narrow-float value. Data-dependent guards are NOT of
   this shape and stay opaque to the peel below. *)
let pure_index_guard (llsc : scalar_t) =
  let operand = function Embed_index _ | Constant _ -> true | _ -> false in
  match llsc with
  | Binop ((Ops.Cmplt | Ops.Cmple), (a, _), (b, _)) -> operand a && operand b
  | _ -> false

(* The reduce-shaped update of a scope LOCAL: [local = op(local, contrib)] (or its FMA form) with
   [contrib] free of the local — [subst_accum_read]'s output shape. The [`Scope] arm of the peel
   below accepts a base only when every update fits this grammar, because hoisting an enclosing loop
   into a scope is licensed by the reduction reading alone: a general recurrence through the local
   (a subtraction, a scaled update) narrows per enclosing iteration by the source's own semantics,
   and holding it wide would change values outside the accumulator-width policy. *)
let accum_local_update_parts ~id (llsc : scalar_t) =
  accum_parts
    ~is_acc:(function Get_local id' -> Scope_id.equal id id' | _ -> false)
    ~op_ok:is_reduce_binop
    ~contrib_ok:(Fn.non (scalar_reads_scope ~id))
    llsc

type lane_all_reduce_site = {
  lar_index : Indexing.symbol;
  lar_extent : int;
  lar_local : scope_id;
  lar_cross_simdgroup : bool;
}

(* A scalar reading only embedded indices and constants — the semantic notion behind
   {!pure_index_guard}, closed over the index arithmetic ([And]-joined range conditions, [Cmpeq]
   unit-solve conditions) that virtualization's guarded reads build. Such an expression cannot
   observe any precision residency. *)
let rec index_only_scalar (llsc : scalar_t) =
  match llsc with
  | Get _ | Get_local _ | Get_merge_buffer _ | Get_dynamic _ | Local_scope _ -> false
  | _ -> not (exists_scalar_children ~stmt:(Fn.const false) ~scalar:(Fn.non index_only_scalar) llsc)

(* The reduction operator of a scope-local update in EITHER spelling: the plain
   [accum_local_update_parts] form, or virtualization's guarded-read form — [Set_local (id, Where
   (index-only cond, update, Get_local id))], possibly nested per condition ([inline_computation]
   folds one [Where] per range/unit-solve guard). The guarded form is a reduction for RESIDENCY
   purposes (gh-ocannl-663): the condition observes no precision, the off-condition arm carries the
   accumulator through unchanged, and the on-condition arm is the reduce-shaped update — so the
   accumulator-scope census accepts it where treating the guarded self-read as a recurrence would
   leave a virtualized reduction narrow while its materialized serial twin widens
   (placement-dependent width). Deliberately NOT merged into {!accum_local_update_parts}: its [(op,
   contrib)] decomposition licenses consumers (the SIMD folding, [subst_accum_read]-style rewrites)
   to rebuild an unguarded [op(local, contrib)], which the guarded form is not; and not into
   {!scope_updates_reduce_op}: that is the HOIST license, and hoisting a guarded update across
   further levels is a separate question from what width its accumulator resides at. *)
let accum_local_update_op ~id (llsc : scalar_t) : Ops.binop option =
  let rec go llsc =
    match llsc with
    | Ternop (Ops.Where, (c, _), (t, _), (Get_local id', _))
      when Scope_id.equal id id' && index_only_scalar c ->
        go t
    | _ -> Option.map (accum_local_update_parts ~id llsc) ~f:fst
  in
  go llsc

(* Whether a scope body's update statements (everything after the opening init) fit the grammar the
   scope-form mint emits: Serial/[Unrolled]/[Vectorized] loops, pure-index-guarded [If]s, comments,
   and reduce-shaped [Set_local]s of the scope's own local — all carrying ONE reduction operator
   (the FMA form counting as [Add]). Anything else — another node's write, a nested scope, a
   non-reduction recurrence, or individually-valid updates under MIXED operators (e.g. [local += x;
   local *= y], which is not a reduction and whose per-iteration narrowing is the source's
   semantics) — disqualifies the base from hoisting. Returns the uniform operator. *)
let scope_updates_reduce_op ~id (llc : t) : Ops.binop option =
  let rec go op_acc llc =
    match llc with
    | Noop | Comment _ -> Some op_acc
    | Seq (a, b) -> Option.bind (go op_acc a) ~f:(fun acc -> go acc b)
    | For_loop { body; axis = Serial | Unrolled | Vectorized; _ } -> go op_acc body
    | If { cond = gc, _; body } -> if pure_index_guard gc then go op_acc body else None
    | Set_local (id', v) when Scope_id.equal id id' -> (
        match accum_local_update_parts ~id v with
        | Some (op, _) -> (
            match op_acc with
            | None -> Some (Some op)
            | Some op0 -> if Ops.equal_binop op0 op then Some op_acc else None)
        | None -> None)
    | _ -> None
  in
  match go None llc with Some (Some op) -> Some op | _ -> None

(* The scope-form accumulation base {!peel_accum_nest} recognizes: a [Local_scope] over [tn.idcs]
   whose body OPENS by loading that very cell into the scope local, whose remaining statements carry
   one reduction operator, and which touches the node nowhere else. Returns those statements, which
   are what a consumer re-wraps. Factored out so that the census's notion of a reduction site
   (gh-ocannl-733) is the peel's own, and cannot drift from it. *)
let scope_accum_updates ~tn ~idcs ~id sbody =
  match nonempty_stmts sbody with
  | Set_local (id', Get (tn', idcs')) :: (_ :: _ as rest)
    when Scope_id.equal id id'
         && same_cell (tn, idcs) (tn', idcs')
         && (not (List.exists rest ~f:(code_mentions_tn ~merge_buffer:false tn)))
         && Option.is_some (scope_updates_reduce_op ~id (unflat_lines rest)) ->
      Some rest
  | _ -> None

(* Whether a value reads the cell [tn[idcs]] — the recurrence test of {!has_accumulating_cell}. *)
let rec reads_cell ~tn ~idcs (sc : scalar_t) =
  let arg (s, _prec) = reads_cell ~tn ~idcs s in
  match sc with
  | Get (tn', idcs') -> same_cell (tn, idcs) (tn', idcs')
  (* The runtime slot cannot prove disjointness, but unequal fixed slots elsewhere can
     (gh-ocannl-960). Symbolic slots may alias even when their expressions differ; a rank mismatch
     is unknown too. The selector can read the written cell independently of the gathered cell. *)
  | Get_dynamic { tn = tn'; idcs = idcs'; dyn_axis; _ }
    when Tnode.equal tn tn'
         && (Indexing.Index_vec.length idcs <> Indexing.Index_vec.length idcs'
            || not
                 (Indexing.Index_vec.existsi idcs ~f:(fun k a ->
                      k <> dyn_axis
                      &&
                      match (a, Indexing.Index_vec.get idcs' k) with
                      | Indexing.Fixed_idx x, Indexing.Fixed_idx y -> x <> y
                      | _ -> false))) ->
      true
  | Binop (op, a, b) -> (
      (* A projection's discarded operand is never rendered, hence never reads the cell (the same
         rule [computation_reads_merge]'s [discarded_operands = Skip] applies); a gated second
         operand may evaluate. *)
      match Ops.binop_conditionality op with
      | Ops.Only_first -> arg a
      | Ops.Only_second -> arg b
      | Ops.Both_operands | Ops.Gated_second -> arg a || arg b)
  (* A scope NESTED inside a larger value — [a[i] = f(scope { … a[i] … })] — is descended into via
     [stmt_reads_cell]; the scope that IS the written value is handled by
     [has_accumulating_cell]. *)
  | _ -> exists_scalar_children ~stmt:(stmt_reads_cell ~tn ~idcs) ~scalar:(reads_cell ~tn ~idcs) sc

and stmt_reads_cell ~tn ~idcs (llc : t) =
  match llc with
  (* [stmt_reads_cell] runs only on nested [Local_scope] bodies, which are scope-pure and never hold
     scatters, vector stores, or cooperative tiles; keep them skipped to match the base
     predicate. *)
  | Set_dynamic _ | Set_from_vec _ | Tile_mma _ -> false
  (* [exists_stmt_children] descends into [If] conditions and [Scan_loop] carried initializers as
     well as bodies: both read the cell before/during the scope's write-back. *)
  | _ -> exists_stmt_children ~stmt:(stmt_reads_cell ~tn ~idcs) ~scalar:(reads_cell ~tn ~idcs) llc

(* gh-ocannl-733: whether a tree holds a SELF-RECURRENCE — some [Set] whose value reads the very
   cell it writes. This is the census's notion of "localization was a live question here", and it is
   deliberately narrower than {!has_accumulation} in two ways: the recurrence is on the CELL rather
   than on the node, and a [Local_scope] counts only when its body actually reads that cell, where
   [has_accumulation] counts every scope by conservative assumption (it must, being the predicate
   that decides whether iteration independence may be asserted). Censusing on the conservative one
   recorded every non-reduction virtualized scope in a loop as a declined reduction site, which
   inflates the decline count and lets a "the census is non-empty and nothing localized" claim pass
   over a routine with no reduction in it (Codex P2, round 2). *)
let has_accumulating_cell (llc : t) : bool =
  let rec loop (llc : t) =
    match llc with
    (* A scope over the written cell is judged by {!scope_accum_updates}, not by whether it reads
       that cell: EVERY scope opens by loading the cell it will write back, so a plain virtualized
       computation reads its own cell in its initializer and would count as a recurrence on that
       basis alone (Codex P2, round 3). What makes it one is the rest of the body carrying a
       scope-local accumulation, which is exactly what the recognizer asks. *)
    | Set { tn; idcs; llsc = Local_scope { id; body = sbody; orig_indices = _; mint = _ }; _ } ->
        Option.is_some (scope_accum_updates ~tn ~idcs ~id sbody)
    | Set { tn; idcs; llsc; _ } -> reads_cell ~tn ~idcs llsc
    | Scan_loop _ | Tile_mma _ -> false
    | _ -> exists_stmt_children ~stmt:loop ~scalar:(Fn.const false) llc
  in
  loop llc

(* gh-ocannl-959: the legality of a hardware binding, as a query on the written cell. Binding a
   loop's index to a hardware register makes its iterations threads, and thread identity is one
   coordinate per ACTIVE slot — a (kind, slot) of the launch some bound loop of extent above one
   occupies; cc's pool renders one outermost Grid loop at a time as chunks, a binding whose threads
   exist only under that loop. A store under a binding to storage the threads share is race-free
   exactly when no two threads own the same cell: every active slot must have a bound loop enclosing
   the store (a slot without one executes the store on each of its coordinates —
   [validate_parallel]'s coverage rule, here for workgroup-shared storage too), and the cell's index
   map must SEPARATE the enclosing thread symbols ({!Affine.separates}: two instances of the
   statement, varying every loop symbol in scope independently, address a common cell only if they
   agree on every thread symbol). Mentioning a thread symbol is not separating it: [acc[i + j]]
   mentions both of two bound axes and [(0, 1)] and [(1, 0)] share [acc[1]] (the issue's example),
   and [acc[i + k]] under a bound [i] and a serial [k] collides the same way — which is why every
   loop symbol in scope is concurrent, not only the bound ones. What separates a thread symbol is
   the injectivity the engine proves ([acc[2 * i + j]] with [j < 2]), or the guards the store sits
   under: the environment is narrowed by each enclosing [If] exactly as gh-ocannl-566's simplifier
   narrows it ({!ienv_narrow_from_cond}: conjunctions of affine comparisons), so [If (i < 16)]
   shrinks [i]'s range for the radix argument and [If (i == 0)] PINS [i] to a width-one range, which
   the engine already reads as one thread along that axis — and along that axis alone, since the
   other active slots keep their coordinates. The six ways a pin was found not to be one thread on
   staging#674 are each another coordinate the cell must still separate: a grid of blocks is a bound
   [Grid] axis (of device storage; workgroup-shared storage is per block, so [Grid] axes are not its
   threads), a second workgroup dimension is a bound [Workgroup] axis, a pin to a loop index or a
   memory read narrows nothing.

   What this judges is the store's OWN threads. The cell a pinned store writes may be read or
   written by other threads from OTHER statements — the tensorized pipeline zeroes its output on
   every lane and stores the tile back from lane 0, ordered by the barrier the intrinsic block ends
   with — and whether such a pair is ordered is dependence analysis over barrier regions: the
   schedule's obligation where it mints the pin ([Stage], [Tensorize]) and the annotating pass's
   where it mints the binding, exactly as for every unpinned store before this rule existed. It is
   deliberately not modelled here.

   Reads play no part: a plain store every thread performs to one cell is a write-write race whether
   or not the values agree, so the sound single-thread form is a pinned store or a per-thread cell.
   A dead level ([to_ < from_]) and a statically false guard execute nothing. A [Set_dynamic] is
   judged by its static slots (the dynamic one is an unknown coordinate of the store's
   {!Affine.view}, separating nothing). A [Set_from_vec] is a run of [length] flat cells from its
   base: where the base's minor coordinate is a multiple of [length] and the runs cannot spill into
   an outer coordinate, the runs are aligned blocks and the quotient is what must separate,
   otherwise the minor coordinate (or, for a possibly spilling run, the whole map) is unknown and
   what remains must ({!Affine.Blocks}). A [Zero_out] is a store of every cell. A [Tile_mma] is
   judged through its [fallback] — the scalar nest that spells the tile's stores — with its own
   cooperating [lane] excused (the tile is jointly owned by that axis and by construction mentions
   it nowhere), so a tile whose base omits an outer bound axis is refused where the plain store
   would be (gh-ocannl-960). [Set_local] and [Declare_local] are thread-private by nature.

   [active] is the launch's slots; [thread s] says whether the loop [s] is bound and to which slot;
   [deferred s] marks a bound loop whose separation another call judges (a [Workgroup_reduce] lane
   the warp shuffle may still own) — it covers its slot like any bound loop but is not a symbol a
   store must separate here; [storage] classifies a node as device-resident, workgroup-shared or
   thread-private. The whole kernel is walked, so every loop symbol a store can mention is in scope.
   Returns the first offending store's node and cell with the reason. *)
type thread_storage = [ `Device | `Shared | `Thread ]
type thread_slot = [ `Grid | `Workgroup ] * int [@@deriving sexp_of, equal]

let unseparated_thread_write ~(active : thread_slot list)
    ~(thread : Indexing.symbol -> thread_slot option) ~(deferred : Indexing.symbol -> bool)
    ~(storage : Tnode.t -> thread_storage) (kernel : t) :
    (Tnode.t * Indexing.Index_vec.t * string) option =
  let equal_slot (k1, s1) (k2, s2) = Poly.equal k1 k2 && s1 = s2 in
  let slot_matters cls (kind, _) =
    match (cls, kind) with
    | `Shared, `Grid -> false
    | (`Device | `Shared), (`Grid | `Workgroup) -> true
  in
  let describe (kind, slot) =
    (match kind with `Grid -> "Grid" | `Workgroup -> "Workgroup") ^ " slot " ^ Int.to_string slot
  in
  (* [threads]: the bound loops enclosing the store, innermost first; [excused]: the cooperating
     lanes of the tiles it sits in. [?dyn_axis]/[?vec] are what the store's map does not say
     statically (gh-ocannl-1162): they go to the coordinate view, never into the map — a dynamic
     slot is an unknown coordinate, a vector store is judged by the aligned quotient of its runs
     ({!Affine.Blocks}). *)
  let judge ~env ~threads ~excused ?dyn_axis ?vec tn idcs =
    match storage tn with
    | `Thread -> None
    | (`Device | `Shared) as cls -> (
        let covering = List.filter threads ~f:(fun (_, sl) -> slot_matters cls sl) in
        match
          List.find active ~f:(fun sl ->
              slot_matters cls sl
              && not (List.exists covering ~f:(fun (_, sl') -> equal_slot sl sl')))
        with
        | Some sl ->
            Some
              ( tn,
                idcs,
                "no enclosing bound loop of " ^ describe sl
                ^ " tells its threads apart: every coordinate of the slot executes the store" )
        | None ->
            let syms =
              List.filter_map covering ~f:(fun (s, _) ->
                  if deferred s || List.mem excused s ~equal:Indexing.equal_symbol then None
                  else Some s)
            in
            (* A Grid symbol is shared by the threads of one block, hence equal across two instances
               on workgroup-shared storage. *)
            let concurrent s =
              Map.mem env.sym_env s
              && (Poly.equal cls `Device
                 || not (Option.exists (thread s) ~f:(fun (k, _) -> Poly.equal k `Grid)))
            in
            let range = sym_int_bounds env.sym_env in
            let coords = Affine.view ~range ?dyn_axis ?vec ~dims:(Lazy.force tn.Tn.dims) idcs in
            Option.map (Affine.separation_failure ~range ~concurrent ~syms ~coords) ~f:(fun why ->
                (tn, idcs, why)))
  in
  let rec go ~env ~threads ~excused (st : t) =
    let go' = go ~env ~threads ~excused in
    let judge = judge ~env ~threads ~excused in
    let enter index ~from_ ~to_ body =
      let threads = match thread index with Some sl -> (index, sl) :: threads | None -> threads in
      go ~env:(ienv_extend env index ~from_ ~to_) ~threads ~excused body
    in
    match st with
    | Seq (a, b) -> ( match go' a with Some _ as r -> r | None -> go' b)
    | (For_loop { from_; to_; _ } | Scan_loop { from_; to_; _ }) when to_ < from_ -> None
    | If { cond = Constant c, _; _ } when Float.equal c 0. -> None
    | For_loop { index; from_; to_; body; _ } | Scan_loop { index; from_; to_; body; _ } ->
        enter index ~from_ ~to_ body
    | If { cond = c, cprec; body } ->
        go ~env:(ienv_narrow_from_cond env ~cprec c) ~threads ~excused body
    | Set { tn; idcs; _ } -> judge tn idcs
    | Set_dynamic { tn; idcs; dyn_axis; _ } -> judge ~dyn_axis tn idcs
    | Set_from_vec { tn; idcs; length; _ } -> judge ~vec:(Affine.Blocks length) tn idcs
    | Zero_out tn -> judge tn Indexing.Index_vec.empty
    | Tile_mma { lane; fallback; _ } -> go ~env ~threads ~excused:(lane :: excused) fallback
    | Noop | Comment _ | Staged_compilation _ | Set_local _ | Declare_local _ | Workgroup_barrier ->
        None
  in
  go
    ~env:
      {
        sym_env = Map.empty (module Indexing.Symbol);
        memo = Phys_memo.create 16;
        node_bounds = true;
      }
    ~threads:[] ~excused:[] kernel

type peel_guard_verdict = Guard_confined | Guard_lane_private | Guard_lane_private_unresolved
[@@deriving sexp, equal, compare]

type peel_refusal =
  | Refused_not_a_nest
  | Refused_dead_level
  | Refused_guard_fixed of string
  | Refused_cell_varies
  | Refused_cell_shared
[@@deriving sexp, equal, compare]

type peel_report = { levels : int; guards : peel_guard_verdict list; refusal : peel_refusal option }
[@@deriving sexp_of]

(* A dominating split mask can bound a cell coordinate even when the independent loop hulls include
   padding lanes. Compare the primitive linear forms: e.g. [owner < n] also bounds [stride * owner +
   residue]. Only signed, total comparisons can supply such a bound. *)
let within_accum_box ~loop_ranges ~dominating_guards coords =
  let range = Affine.Loop_ranges.find loop_ranges in
  if Affine.within_box ~range coords then true
  else if List.is_empty dominating_guards then false
  else
    let ip = Ops.index_prec () in
    let env =
      List.fold (Affine.Loop_ranges.to_alist loop_ranges)
        ~init:(ienv_of_static_indices ~node_bounds:false []) ~f:(fun env (s, (from_, to_)) ->
          ienv_extend env s ~from_ ~to_)
    in
    let primitive terms =
      if List.exists terms ~f:(fun (c, _) -> c = Int.min_value) then None
      else
        let scale = List.fold terms ~init:0 ~f:(fun g (c, _) -> Utils.gcd g c) in
        if scale = 0 then None else Some (List.map terms ~f:(fun (c, s) -> (c / scale, s)), scale)
    in
    let guards =
      List.filter_map dominating_guards ~f:(fun (cond, prec) ->
          match cond with
          | Binop (((Ops.Cmplt | Ops.Cmple) as op), (a, pa), (b, pb))
            when List.for_all [ prec; pa; pb ] ~f:(Ops.equal_prec ip)
                 && index_comparisons_total ~ienv:env ~prec cond -> (
              let strict = if Ops.equal_binop op Ops.Cmplt then 1 else 0 in
              match (affine_terms_of_scalar a, affine_terms_of_scalar b) with
              | Some (terms, off), Some ([], stop) ->
                  Option.map (primitive terms) ~f:(fun (terms, scale) ->
                      (terms, `Upper (fdiv_int (stop - off - strict) scale)))
              | Some ([], start), Some (terms, off) ->
                  Option.map (primitive terms) ~f:(fun (terms, scale) ->
                      (terms, `Lower (cdiv_int (start - off + strict) scale)))
              | _ -> None)
          | _ -> None)
    in
    let equal_terms = List.equal (fun (c, s) (c', s') -> c = c' && Indexing.equal_symbol s s') in
    Array.for_all coords ~f:(function
      | Affine.Unknown _ -> false
      | Affine.Known { size; terms; offset; _ } -> (
          let index = Indexing.affine ~symbols:terms ~offset in
          let iv = interval_of_index env index in
          let lower = Float.(iv.lo >= 0.) and upper = Float.(iv.hi < of_int size) in
          (lower && upper)
          ||
          match primitive terms with
          | None -> false
          | Some (terms, scale) ->
              let restrict (lo, hi) (guard_terms, bound) =
                if not (equal_terms terms guard_terms) then (lo, hi)
                else
                  match bound with
                  | `Lower v -> (lo || v >= cdiv_int (-offset) scale, hi)
                  | `Upper v -> (lo, hi || v <= fdiv_int (size - 1 - offset) scale)
              in
              (* These subtractions must be exact before a guard can prove a bound. *)
              let limit = Int.max_value / 4 in
              offset >= -limit && offset <= limit && size <= limit
              && axis_index_total ~prec:ip ~sym_interval:(interval_of_symbol env) index
              &&
              let lo, hi = List.fold guards ~init:(lower, upper) ~f:restrict in
              lo && hi))

(* gh-ocannl-639: peel a single-statement reduction nest down to its accumulation base. Levels are
   Serial/[Unrolled] loops and {!pure_index_guard}ed [If]s, each containing nothing else (comments
   aside); the base is either a raw accumulation update ([`Update]: an {!accum_update_parts}-shaped
   [Set] whose cell is invariant across the peeled levels) or the scope form a previous rewrite
   minted ([`Scope]: a [Set] whose value is a [Local_scope] opening with the init [Set_local (id,
   Get (tn, idcs))], returned as the id and the update statements after the init — reusing the id is
   what lets a consumer hoist the scope through further levels). Returns [(tn, idcs, base, debug,
   rebuild)] where [rebuild] re-wraps a replacement base statement in the peeled levels. The ONE
   definition shared by [C_syntax]'s widened serial fallback and the scope-form mints of
   [Schedule.Unroll ~materialize:true] and [Schedule.Partition], so the transforms and the emission
   cannot drift in what nests they recognize. Guard legality — whether the peeled levels may include
   a given [If] at all — is asked of {!Affine.peel_guard} and {!Affine.separates} rather than
   decided here (gh-ocannl-722); [loop_ranges] is {!loop_ranges} of the enclosing program, which is
   what classifies a guard symbol as an enclosing level, a peeled one, or an index bound outside
   every loop.

   Deliberately single-statement: a fused body updating several distinct accumulators is out of
   scope — no lowering or schedule op produces one (each [Assignments] accumulation lowers to its
   own nest; [Fuse_epilogue] folds elementwise tails, not sibling reductions), so no candidate pair
   can diverge on it; and a multi-accumulator hoist could not be a [Local_scope] value at all (scope
   purity forbids a sibling [Set] inside a scope body) — it would need the [Declare_local] statement
   form. A transform that starts minting fused reduction bodies must extend this peel alongside. *)
let peel_accum_nest_reported ?(extra_level = fun _ _ -> false) ?(dominating_guards = [])
    ~loop_ranges ~free_of body :
    (Tn.t
    * Indexing.Index_vec.t
    * [ `Update of scalar_t | `Scope of scope_id * t list ]
    * string
    * (t -> t))
    option
    * peel_report =
  let idx_mentions sym (idx : Indexing.axis_index) =
    match idx with
    | Indexing.Iterator s -> Indexing.equal_symbol s sym
    | Indexing.Affine { symbols; _ } ->
        List.exists symbols ~f:(fun (_, s) -> Indexing.equal_symbol s sym)
    | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> false
  in
  (* Guard legality is {!Affine.peel_guard}'s, not this function's (gh-ocannl-722). [rebuild] keeps
     a guard around the accumulating update only, so the localized form performs its opening load
     and its closing store OUTSIDE it; the engine states, in one place, when that matches the
     original and when it invents accesses or races an enclosing lane. Five review rounds of
     gh-ocannl-693 re-derived the rule here as an ad hoc predicate before it moved there.

     Two halves of the answer arrive at different times. What the guard mentions is known on the way
     DOWN, so {!Affine.peel_guard} is asked at each guard and rejects there; the enclosing loop
     symbols it can only admit conditionally are carried in [pending] until the base, where the
     accumulated cell is finally in hand and {!Affine.separates} decides whether each of those
     instances owns a distinct cell. *)
  let range = Affine.Loop_ranges.find loop_ranges in
  let loop_bound s = Option.is_some (range s) in
  let peeled ~free_of s = List.exists free_of ~f:(Indexing.equal_symbol s) in
  let guard_symbols (llsc : scalar_t) =
    let of_index (idx : Indexing.axis_index) =
      match idx with
      | Indexing.Iterator s -> [ s ]
      | Indexing.Affine { symbols; _ } -> List.map symbols ~f:snd
      | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> []
    in
    let rec go acc (s : scalar_t) =
      match s with
      | Embed_index idx -> of_index idx @ acc
      | Binop (_, (a, _), (b, _)) -> go (go acc a) b
      | Unop (_, (a, _)) -> go acc a
      | Round_read (r, _) -> go acc (scalar_of_read r)
      | Ternop (_, (a, _), (b, _), (c, _)) -> go (go (go acc a) b) c
      | _ -> acc
    in
    go [] llsc
  in
  (* The deferred half, in two parts. [concurrent] is every non-peeled loop symbol rather than only
     the [pending] ones: two instances may differ in ANY of them, and holding one equal would let a
     cell like [acc[w1 + w2]] "prove" a separation it does not have.

     And separation is distinctness, not validity. The guard being hoisted past may be what keeps
     the cell IN BOUNDS -- with a one-element [acc] and [If (w + k < 1) (acc[w] += ...)], [acc[w]]
     separates [w] while lanes 1-3 address cells that do not exist -- so the cell must also sit
     inside the node's box over the enclosing symbols' full ranges, judged without the guard. Only
     the escape needs this: a confined guard mentions no symbol the cell mentions. *)
  let cell_admits ~free_of ~pending tn idcs =
    List.is_empty pending
    ||
    let coords = Affine.view ~dims:(Lazy.force tn.Tn.dims) idcs in
    Affine.separates ~range
      ~concurrent:(fun s -> loop_bound s && not (peeled ~free_of s))
      ~syms:pending ~coords
    && within_accum_box ~loop_ranges ~dominating_guards coords
  in
  let cell_invariant ~free_of idcs =
    not
      (Indexing.Index_vec.exists idcs ~f:(fun idx ->
           List.exists free_of ~f:(fun s -> idx_mentions s idx)))
  in
  (* A DEAD level ([to_ < from_]) is never peeled. Its body performs no accesses at all — the
     interface walker propagates [live:(live && to_ >= from_)], so a node reached only under a dead
     loop is absent from the routine's parameters and may not even be allocated — while the
     localized form this peel licenses reads and writes the accumulator cell OUTSIDE the level,
     unconditionally. Hoisting there would invent accesses the program does not make, on an
     identifier the interface never declared. Refusing here covers every consumer at once: codegen's
     localization and [Schedule]'s [Unroll ~materialize:true] / [Partition] mints. The level then
     renders as the plain (access-free) dead loop it is. *)
  (* Every exit reports what it decided as well as whether it succeeded (gh-ocannl-733): the levels
     peeled so far, the verdict of each guard peeled through, and the refusal where there is one.
     [guards] is accumulated innermost-first and reversed at the exit, so a reader sees the nest
     order. *)
  let rec peel ~free_of ~pending ~levels ~guards ~rebuild body =
    (* A [Lane_private_if_separated] guard is only ADMITTED once the base's cell has been shown to
       separate the enclosing symbols it mentions, and that check happens at the base — so on a
       refusal the guard's own question was never settled, and reporting it as admitted beside a
       refusal would make the report contradict itself (Codex P2, round 1). The descent carries the
       optimistic tag and each exit resolves it: the base resolves it to admitted, every refusal to
       {!Guard_lane_private_unresolved}. *)
    let unresolved =
      List.map ~f:(function
        | Guard_lane_private -> Guard_lane_private_unresolved
        | (Guard_confined | Guard_lane_private_unresolved) as g -> g)
    in
    let refuse refusal =
      (None, { levels; guards = unresolved (List.rev guards); refusal = Some refusal })
    in
    let reached result = (Some result, { levels; guards = List.rev guards; refusal = None }) in
    match nonempty_stmts body with
    | [ For_loop ({ index; body = ibody; axis; _ } as r) ]
      when match axis with Serial | Unrolled | Vectorized -> true | _ -> extra_level index axis ->
        (* [Vectorized] levels ride into the scope: the SIMD reduction rendering recognizes the
           [Set_local] update form and folds its chains into the scope local, so the whole nest
           keeps one accumulator residency even when an inner reduction axis is vectorized (autotune
           proposes Retype-[Vectorized] over reductions); where that rendering declines, the loop
           renders serially over the scope local — same values either way.

           Beyond those annotation-free kinds are the levels the CALLER vouches for: codegen passes
           a predicate accepting a hardware-annotated reduction loop its backend will serialize (no
           hardware index for the slot), so e.g. a nested [Workgroup_reduce] on cc keeps the
           whole-nest residency. The schedule mints pass nothing: wrapping a hardware-annotated loop
           in a scope at transform time would break the schedule on backends that do bind the
           hardware dimension. *)
        if r.to_ < r.from_ then refuse Refused_dead_level
        else
          peel ~free_of:(index :: free_of) ~pending ~levels:(levels + 1) ~guards
            ~rebuild:(fun b -> rebuild (For_loop { r with body = b }))
            ibody
    | [ If { cond = gc, gp; body = gbody } ] when pure_index_guard gc -> (
        let rebuild b = rebuild (If { cond = (gc, gp); body = b }) in
        match
          Affine.peel_guard ~loop_bound ~peeled:(peeled ~free_of) ~guard_syms:(guard_symbols gc)
        with
        | Affine.Not_peelable why -> refuse (Refused_guard_fixed why)
        | Affine.Confined_to_peel ->
            peel ~free_of ~pending ~levels ~guards:(Guard_confined :: guards) ~rebuild gbody
        | Affine.Lane_private_if_separated enclosing ->
            peel ~free_of ~pending:(enclosing @ pending) ~levels
              ~guards:(Guard_lane_private :: guards) ~rebuild gbody)
    | [ Set { tn; idcs; llsc; debug } ] -> (
        (* The base's SHAPE is settled first, and only then the cell (Codex P2, round 2). The cell
           refusals describe an accumulation base — a cell that varies across the peeled levels, a
           cell the lanes an admitted guard selects among share — and a statement that is not an
           accumulation at all has neither property: reporting [Refused_cell_varies] for an ordinary
           [out[k] = x[k]] would hand a consumer of the report a reason its own contract denies.
           Which of the three it was is precisely what a form claim cannot see (gh-ocannl-733), so
           the three stay distinct once the shape admits them. *)
        let base =
          match llsc with
          | Local_scope { id; body = sbody; orig_indices = _; mint = _ } ->
              Option.map (scope_accum_updates ~tn ~idcs ~id sbody) ~f:(fun rest ->
                  `Scope (id, rest))
          | _ when Option.is_some (accum_update_parts ~tn ~idcs llsc) -> Some (`Update llsc)
          | _ -> None
        in
        match base with
        | None -> refuse Refused_not_a_nest
        | Some base ->
            if not (cell_invariant ~free_of idcs) then refuse Refused_cell_varies
            else if not (cell_admits ~free_of ~pending tn idcs) then refuse Refused_cell_shared
            else reached (tn, idcs, base, debug, rebuild))
    | _ -> refuse Refused_not_a_nest
  in
  peel ~free_of ~pending:[] ~levels:0 ~guards:[] ~rebuild:(fun b -> b) body

let peel_accum_nest ?extra_level ?dominating_guards ~loop_ranges ~free_of body =
  fst (peel_accum_nest_reported ?extra_level ?dominating_guards ~loop_ranges ~free_of body)

(* gh-ocannl-1151: the accumulator-width decision of one reduction level, extracted from code
   generation's [decide_accum_width] (c_syntax.ml, gh-ocannl-754) so that code generation and
   [Schedule.Privatize] ask ONE question. Before, the schedule side re-derived a subset of it
   ([peel_accum_nest] over a rebuilt nest plus {!accum_base_widens}) and drifted: no dead-level
   decline, no serialized hardware level. *)
type accum_skip = Skip_debug_logging | Skip_dead_level | Skip_accum_pinned

type accum_decision =
  | Accum_not_a_nest of peel_refusal
  | Accum_base of {
      tn : Tn.t;
      idcs : Indexing.Index_vec.t;
      base : [ `Update of scalar_t | `Scope of scope_id * t list ];
      debug : string;
      rebuild : t -> t;
      report : peel_report;
      pinned : accum_skip option;
    }

let decide_accum_width ?dominating_guards ~extra_level ~loop_ranges ~index ~from_ ~to_ body =
  match
    peel_accum_nest_reported ~extra_level ?dominating_guards ~loop_ranges ~free_of:[ index ] body
  with
  | None, report ->
      Accum_not_a_nest
        (match report.refusal with
        | Some refusal -> refusal
        | None ->
            (* A [None] result carries a refusal; this arm exists only so a census cannot invent a
               verdict. *)
            Refused_not_a_nest)
  | Some (tn, idcs, base, debug, rebuild), report ->
      (* The declines, in the order the serial rendering has always applied them: routine logging
         keeps the node-addressed per-step [Set] trace (C_syntax.try_localize_serial_reduce says
         why, gh-ocannl-2111); a dead level performs no accesses (the peel's own refusal covers the
         levels BELOW this one, whose bounds it sees, and this is the same refusal for the level
         being decided); an update mentioning an RNG conversion renders at storage precision, so
         localizing it would change the draw, not move it (gh-ocannl-517, gh-ocannl-682). *)
      let pinned =
        if Utils.debug_log_from_routines () then Some Skip_debug_logging
        else if to_ < from_ then Some Skip_dead_level
        else
          match base with
          | `Update llsc when mentions_rng_conversion llsc -> Some Skip_accum_pinned
          | `Update _ | `Scope _ -> None
      in
      Accum_base { tn; idcs; base; debug; rebuild; report; pinned }

(** Whether the decision holds the accumulator at the backend's residency: a base the level
    localizes ([pinned = None]) that {!accum_base_widens}. A scope-form base whose scope local an
    RNG conversion reaches is localized at storage width — codegen's census types that scope at
    storage — so it localizes without widening. *)
let accum_decision_widens = function
  | Accum_base { tn; idcs; base; pinned = None; _ } -> accum_base_widens ~tn ~idcs base
  | Accum_base { pinned = Some _; _ } | Accum_not_a_nest _ -> false

(* gh-ocannl-1151: the accumulating writes of [tn] in program order — a [Set] reading its own cell
   (raw or scope-form), an accumulating [Set_dynamic] — through the statement positions
   {!serial_accum_widths} walks: loops, guards and sequences, never a [Tile_mma] or a scope body. *)
let is_accumulating_write ~tn (llc : t) =
  match llc with
  | Set { tn = tn'; _ } -> Tn.equal tn tn' && has_accumulating_cell llc
  | Set_dynamic { tn = tn'; llsc; _ } ->
      Tn.equal tn tn' && scalar_mentions_tn ~merge_buffer:false tn llsc
  | _ -> false

let accumulating_writes ~tn (llc : t) : t list =
  List.rev
  @@ fold_statement_positions ~init:[] llc ~statement:(fun _ acc stmt ->
      Access_fold.Continue (if is_accumulating_write ~tn stmt then stmt :: acc else acc))

type serial_accum = { sa_level : Indexing.symbol option; sa_widens : bool }

(* gh-ocannl-1151: what the serial rendering of [llc] does with each accumulating write of [tn] (one
   entry per {!accumulating_writes} member, in the same order), asked of {!decide_accum_width}
   exactly where code generation asks it. [C_syntax.pp_ll] recurses top-down and decides at every
   level whose rendering can localize — Serial, [Unrolled] and [Vectorized] always, a [Workgroup] /
   [Workgroup_reduce] level only where the backend renders it serially ([serialized]), a [Grid]
   level never (its fallback is the plain serial loop) — and the first level whose decision is a
   base localizes that base, at the residency when its base widens. The peel descends
   single-statement levels only, so a localized level holds exactly one accumulating write. A write
   reached with no level localizing keeps its storage cell's width, narrowing per step, except a
   scope-form base, whose scope local codegen's census types at the residency anyway. *)
let serial_accum_widths ~serialized ~tn (llc : t) : serial_accum list =
  let loop_ranges = loop_ranges llc in
  let extra_level index axis = equal_axis_type axis Workgroup_reduce && serialized index axis in
  List.rev
  @@ fold_statement_positions ~track_guards:true ~init:[] llc ~statement:(fun ctx acc (llc : t) ->
      match llc with
      | For_loop { index; from_; to_; body; axis } -> (
          let asks =
            match axis with
            | Serial | Unrolled | Vectorized -> true
            | Workgroup | Workgroup_reduce -> serialized index axis
            | Grid -> false
          in
          let decision =
            if asks then
              Some
                (decide_accum_width ~dominating_guards:ctx.Access_fold.guards ~extra_level
                   ~loop_ranges ~index ~from_ ~to_ body)
            else None
          in
          match decision with
          | Some (Accum_base { tn = tn'; pinned = None; _ } as d) ->
              (* Localized here. Another node's base sits at the end of a single-statement chain,
                 which holds no write of [tn]. *)
              Access_fold.Prune
                (if Tn.equal tn tn' then
                   { sa_level = Some index; sa_widens = accum_decision_widens d } :: acc
                 else acc)
          | Some (Accum_base { pinned = Some _; _ } | Accum_not_a_nest _) | None ->
              Access_fold.Continue acc)
      | _ when is_accumulating_write ~tn llc ->
          let widens =
            match peel_accum_nest ~loop_ranges ~free_of:[] llc with
            | Some (_, idcs, (`Scope _ as base), _, _) -> accum_base_widens ~tn ~idcs base
            | Some (_, _, `Update _, _, _) | None -> false
          in
          Access_fold.Continue ({ sa_level = None; sa_widens = widens } :: acc)
      | _ -> Access_fold.Continue acc)

(* gh-ocannl-1168 / gh-ocannl-1238. The [Workgroup_reduce] sites the renderer owns the communication
   of, and whether workgroup-uniform control reaches each: the lane all-reduce into a reassociable
   scope local ([C_syntax.try_lane_all_reduce]) and the warp-shuffle tree into a cell
   ([C_syntax.try_warp_reduce]). Both stage per-simdgroup partials between barriers past one
   simdgroup, and every lane of the workgroup must reach those barriers. Uniform is judged
   conservatively: no enclosing workgroup loop, and every enclosing [If] condition built from
   constants and index symbols no workgroup loop binds -- a scope local or a memory read could carry
   a lane-dependent value ([flag := lane < 32; if flag { ... }]), so either makes it non-uniform.

   gh-ocannl-1334: a site rendered within ONE warp inserts no barrier, but its [ocannl_shfl_xor]
   calls still need every lane of the warp: a full-mask [__shfl_xor_sync] with a lane missing is
   undefined on CUDA, and HIP's [__shfl_xor] and Metal's [simd_shuffle_xor] read undefined values
   from an inactive lane. Those sites answer to WARP uniformity ([wr_warp_uniform]): the same rule
   with the warp as the span. Both renderings bind the site to the workgroup's [.x] slot, require
   its extent to be the whole [.x] dimension and a multiple of the warp, so every warp lies within
   one [.x] row: a workgroup symbol at a slot above 0 (an enclosing workgroup loop always sits above
   the site's slot 0, and its own launch guard reads its symbol) is the same in every lane of a
   warp. Only a slot-0 workgroup symbol, a scope local or a memory read can part a warp's lanes. A
   site failing those rendering preconditions does not shuffle at all, so judging it as if it met
   them over-approximates only by statements that never render.

   Uniformity is decided per loop SYMBOL, not per occurrence: a materializing [Unroll] or a
   [Partition] copies a body with its nested loop symbols, so one symbol can name a copy under
   uniform control and a copy under a lane-dependent guard (staging#1028 review round 2). The
   renderer meets a loop by its symbol, so every copy counts as uniform only when every copy is. *)
type workgroup_reduce_form = Wr_scope_local of scope_id | Wr_cell of Tn.t

type workgroup_reduce_site = {
  wr_index : Indexing.symbol;
  wr_from : int;
  wr_extent : int;
  wr_form : workgroup_reduce_form;
  wr_uniform : bool;
  wr_warp_uniform : bool;
}

(* The warp-shuffle rendering's base: ONE accumulation statement at the level itself, no level or
   guard between -- code generation's [statement_accumulation] of its [decide_accum_width] (both
   local to the [pp_ll] group in c_syntax.ml, over {!decide_accum_width}), asked of the same peel. A
   single [Set] body reaches [peel_accum_nest]'s base directly, so no level, guard or loop bound
   enters the answer. *)
let warp_reduce_cell_statement ~index (stmts : t list) : Tn.t option =
  match stmts with
  | [ (Set { tn; _ } as st) ] -> (
      match peel_accum_nest ~loop_ranges:Affine.Loop_ranges.empty ~free_of:[ index ] st with
      | Some (_, _, `Update _, _, _) -> Some tn
      | Some (_, _, `Scope _, _, _) | None -> None)
  | _ -> None

(* The ONE recognizer for a licensed reassociable lane all-reduce into a scope local
   (gh-ocannl-1124, gh-ocannl-1463), shared by [workgroup_reduce_sites], [check_parallel], and
   [serialize_workgroup_barriers]. *)
let lane_all_reduce_local_stmts ~(reassociable : Tn.t -> bool) (stmts : t list) : scope_id option =
  match stmts with
  | [ Set_local (id, llsc) ]
    when reassociable id.tn && Option.is_some (accum_local_update_parts ~id llsc) ->
      Some id
  | _ -> None

let lane_all_reduce_local ~(reassociable : Tn.t -> bool) ~index ~extent (body : t) : scope_id option
    =
  lane_all_reduce_local_stmts ~reassociable (strip_launch_guard ~index ~extent body)

let workgroup_reduce_sites ~(reassociable : Tn.t -> bool) (llc : t) : workgroup_reduce_site list =
  let axes = hardware_axes llc in
  (* [lane]: the symbols that can differ across a workgroup; [warp_lane]: across one warp's lanes (a
     slot-0 workgroup symbol in any copy, see the comment above). *)
  let lane s =
    List.exists axes ~f:(fun a ->
        Poly.equal a.ha_kind `Workgroup && Indexing.equal_symbol a.ha_index s)
  in
  let warp_lane s =
    List.exists axes ~f:(fun a ->
        Poly.equal a.ha_kind `Workgroup && a.ha_slot = 0 && Indexing.equal_symbol a.ha_index s)
  in
  let index_uniform ~lane : Indexing.axis_index -> bool = function
    | Fixed_idx _ | Sub_axis -> true
    | Iterator s -> not (lane s)
    | Affine { symbols; _ } -> not (List.exists symbols ~f:(fun (_, s) -> lane s))
    | Concat syms -> not (List.exists syms ~f:lane)
  in
  let rec uniform_scalar ~lane (sc : scalar_t) =
    match sc with
    | Local_scope _ | Get_local _ | Get _ | Get_dynamic _ | Get_merge_buffer _ -> false
    | _ ->
        not
          (exists_scalar_children ~stmt:(Fn.const false)
             ~scalar:(Fn.non (uniform_scalar ~lane))
             ~idx:(Fn.non (index_uniform ~lane))
             sc)
  in
  let sites = ref [] in
  let rec walk ~uniform ~warp_uniform llc =
    match llc with
    | For_loop { index; from_; to_; axis; body; _ } -> (
        let extent = to_ - from_ + 1 in
        (* The loop's own launch guard ([guard_annotated_extents]) is vacuous with respect to its
           iteration space; both renderers strip the same shape via [strip_launch_guard]. *)
        let stmts = strip_launch_guard ~index ~extent body in
        let site wr_form =
          sites :=
            {
              wr_index = index;
              wr_from = from_;
              wr_extent = extent;
              wr_form;
              wr_uniform = uniform;
              wr_warp_uniform = warp_uniform;
            }
            :: !sites
        in
        let lane_local =
          match axis with
          | Workgroup_reduce -> lane_all_reduce_local_stmts ~reassociable stmts
          | _ -> None
        in
        let cell =
          match axis with Workgroup_reduce -> warp_reduce_cell_statement ~index stmts | _ -> None
        in
        match (lane_local, cell) with
        | Some id, _ -> site (Wr_scope_local id)
        | None, Some tn -> site (Wr_cell tn)
        | None, None ->
            let lanes_diverge =
              Option.equal Poly.equal (hardware_kind_of_axis axis) (Some `Workgroup)
            in
            walk ~uniform:(uniform && not lanes_diverge)
              ~warp_uniform:(warp_uniform && not (lanes_diverge && warp_lane index))
              body)
    | If { cond = c, _; body } ->
        walk
          ~uniform:(uniform && uniform_scalar ~lane c)
          ~warp_uniform:(warp_uniform && uniform_scalar ~lane:warp_lane c)
          body
    | Tile_mma _ -> ()
    | _ ->
        fold_stmt_children
          ~stmt:(fun () s -> walk ~uniform ~warp_uniform s)
          ~scalar:(fun () _ -> ())
          ~init:() llc
  in
  walk ~uniform:true ~warp_uniform:true llc;
  let failing judged =
    List.filter_map !sites ~f:(fun site -> Option.some_if (not (judged site)) site.wr_index)
  in
  let divergent = failing (fun site -> site.wr_uniform)
  and warp_divergent = failing (fun site -> site.wr_warp_uniform) in
  let any_copy syms site = List.mem syms site.wr_index ~equal:Indexing.equal_symbol in
  List.rev_map !sites ~f:(fun site ->
      {
        site with
        wr_uniform = site.wr_uniform && not (any_copy divergent site);
        wr_warp_uniform = site.wr_warp_uniform && not (any_copy warp_divergent site);
      })

(* The lane all-reduce's sites (gh-ocannl-1168), and which of them may stage partials between
   barriers: besides workgroup-uniform control, the site must cover the whole [.x] dimension of a
   one-dimensional workgroup. Admission is all-or-none per symbol, like uniformity above. *)
let lane_all_reduce_sites_of ~axes (sites : workgroup_reduce_site list) : lane_all_reduce_site list
    =
  let slot_max = slot_max_extent axes `Workgroup 0 in
  let one_dimensional =
    List.for_all axes ~f:(fun a ->
        match a.ha_kind with `Workgroup -> a.ha_slot = 0 | `Grid -> true)
  in
  let sites =
    List.filter_map sites ~f:(fun site ->
        match site.wr_form with
        | Wr_cell _ -> None
        | Wr_scope_local id ->
            Some
              {
                lar_index = site.wr_index;
                lar_extent = site.wr_extent;
                lar_local = id;
                lar_cross_simdgroup =
                  site.wr_uniform && site.wr_from = 0 && site.wr_extent = slot_max
                  && one_dimensional;
              })
  in
  let refused =
    List.filter_map sites ~f:(fun site ->
        Option.some_if (not site.lar_cross_simdgroup) site.lar_index)
  in
  List.map sites ~f:(fun site ->
      if List.mem refused site.lar_index ~equal:Indexing.equal_symbol then
        { site with lar_cross_simdgroup = false }
      else site)

let lane_all_reduce_sites ~(reassociable : Tn.t -> bool) (llc : t) : lane_all_reduce_site list =
  lane_all_reduce_sites_of ~axes:(hardware_axes llc) (workgroup_reduce_sites ~reassociable llc)

type inserted_collective_form =
  | Lane_all_reduce_partials
  | Warp_reduce_partials
  | Lane_all_reduce_butterfly
  | Warp_reduce_shuffle
[@@deriving sexp_of, equal]

(** The two [_partials] forms; the other two insert warp shuffles only. *)
let inserts_barrier = function
  | Lane_all_reduce_partials | Warp_reduce_partials -> true
  | Lane_all_reduce_butterfly | Warp_reduce_shuffle -> false

type inserted_collective = {
  ic_index : Indexing.symbol;
  ic_extent : int;
  ic_form : inserted_collective_form;
  ic_uniform : bool;
}

(* gh-ocannl-1238 / gh-ocannl-1334. The statements whose rendering emits a lane collective the IR
   does not contain -- a workgroup barrier, or warp shuffles -- ONE notion, read by
   [validate_parallel] (which refuses such a collective under control flow that is not uniform
   across the lanes it spans, before anything renders) and by the renderer of each form. A backend
   without warp shuffles ([warp_size <= 0], the C backends) renders none of them.

   - The lane all-reduce shuffles only where its admission holds -- the butterfly within one
   simdgroup where every lane of the warp reaches the site ([wr_warp_uniform], gh-ocannl-1334), the
   staged partials past one simdgroup where [lar_cross_simdgroup] holds -- and elsewhere renders the
   serial loop in every lane, which needs neither a barrier nor a shuffle. Its entries are listed
   exactly where the admission holds, and the renderer shuffles exactly for a listed entry, so under
   divergent control this form declines to the serial loop and the validator refuses none of its
   entries. Each still carries the walk's own uniformity, so that the validator sees every
   collective the renderer inserts rather than only the ones known to be at risk.

   - The warp-shuffle tree into a cell has neither a barrier-free nor a shuffle-free fallback:
   binding the index instead would race every lane's read-modify-write of the one cell. So its
   entries carry the walk's uniformity, and a non-uniform one is a refusal: past one warp the
   per-warp partials between barriers answer to workgroup uniformity, within one warp the shuffles
   to warp uniformity. Listed whatever else the renderer requires of it (whole warps, a power-of-two
   count, slot 0, the whole [.x] dimension, a wide residency): a site failing those is refused by
   the renderer anyway, so the list over-approximates only by statements that never render. *)
let inserted_collectives ~(reassociable : Tn.t -> bool) ~(warp_size : int) (llc : t) :
    inserted_collective list =
  if warp_size <= 0 then []
  else
    let sites = workgroup_reduce_sites ~reassociable llc in
    let scope_sites =
      List.filter sites ~f:(fun site ->
          match site.wr_form with Wr_scope_local _ -> true | Wr_cell _ -> false)
    in
    let lane =
      List.filter_map
        (List.zip_exn scope_sites (lane_all_reduce_sites_of ~axes:(hardware_axes llc) sites))
        ~f:(fun (site, lar) ->
          let entry ic_form ic_uniform =
            Some { ic_index = lar.lar_index; ic_extent = lar.lar_extent; ic_form; ic_uniform }
          in
          if site.wr_from = 0 && lar.lar_extent = warp_size && site.wr_warp_uniform then
            entry Lane_all_reduce_butterfly site.wr_warp_uniform
          else if
            lar.lar_cross_simdgroup
            && lar.lar_extent % warp_size = 0
            && lar.lar_extent / warp_size > 1
          then entry Lane_all_reduce_partials site.wr_uniform
          else None)
    in
    let cell =
      List.filter_map sites ~f:(fun site ->
          match site.wr_form with
          | Wr_cell _ ->
              let ic_form, ic_uniform =
                if site.wr_extent > warp_size then (Warp_reduce_partials, site.wr_uniform)
                else (Warp_reduce_shuffle, site.wr_warp_uniform)
              in
              Some { ic_index = site.wr_index; ic_extent = site.wr_extent; ic_form; ic_uniform }
          | Wr_scope_local _ -> None)
    in
    lane @ cell

type warp_reduce_cell_site = { wrc_index : Indexing.symbol; wrc_extent : int; wrc_cell : Tn.t }

(* gh-ocannl-1452: the cell-form entries of [inserted_collectives] with their cells, at every extent
   (the backend's [warp_reduce_workgroup_bytes] says which extents stage partials): the statements
   [C_syntax.try_warp_reduce] renders as a warp-shuffle tree, read by [Schedule]'s workgroup-memory
   estimate. *)
let warp_reduce_cell_sites ~(reassociable : Tn.t -> bool) (llc : t) : warp_reduce_cell_site list =
  List.filter_map (workgroup_reduce_sites ~reassociable llc) ~f:(fun site ->
      match site.wr_form with
      | Wr_cell wrc_cell ->
          Some { wrc_index = site.wr_index; wrc_extent = site.wr_extent; wrc_cell }
      | Wr_scope_local _ -> None)

type parallel_violation =
  | Nonzero_start of { index : Indexing.symbol; from_ : int }
  | Too_many_workgroup_slots of { index : Indexing.symbol; slot : int }
  | Annotated_loop_in_local_scope
  | Barrier_workgroup_extent_mismatch of { slot : int; extent : int; max_extent : int }
  | Barrier_under_guard
  | Non_uniform_inserted_collective of {
      index : Indexing.symbol;
      form : inserted_collective_form;
      extent : int;
      warp_size : int;
    }
  | Outer_local_write_in_hardware_loop of {
      loop : Indexing.symbol;
      axis : axis_type;
      local : scope_id;
    }
  | Uncovered_materialized_write of {
      tn : Tn.t;
      missing : thread_slot list;
      is_host_constant : bool;
    }
  | Zero_out_in_parallel of { tn : Tn.t }
  | Tile_mma_lane_not_enclosing_workgroup of { lane : Indexing.symbol }
  | Tile_mma_base_mentions_lane of { lane : Indexing.symbol }
[@@deriving sexp_of, equal, variants]

let parallel_violation_message = function
  | Nonzero_start { index; from_ } ->
      "annotated loop " ^ Indexing.symbol_ident index ^ " must start at 0, starts at "
      ^ Int.to_string from_
  | Too_many_workgroup_slots { index; slot } ->
      "more than 3 " ^ hardware_kind_label `Workgroup ^ " axes in one kernel (loop "
      ^ Indexing.symbol_ident index ^ " needs slot " ^ Int.to_string slot ^ ")"
  | Annotated_loop_in_local_scope -> "hardware-annotated loop inside a Local_scope body"
  | Barrier_workgroup_extent_mismatch { slot; extent; max_extent } ->
      "kernel contains barriers but workgroup extents differ at slot " ^ Int.to_string slot
      ^ " (a barrier under divergent control flow is UB): " ^ Int.to_string extent ^ " vs "
      ^ Int.to_string max_extent
  | Barrier_under_guard -> "barrier under an If guard is divergent"
  | Non_uniform_inserted_collective { index; form; extent; warp_size } ->
      let renders =
        match form with
        | Warp_reduce_partials -> "the multi-warp warp-shuffle reduction into a cell"
        | Lane_all_reduce_partials -> "the cross-simdgroup lane all-reduce"
        | Warp_reduce_shuffle -> "the single-warp warp-shuffle reduction into a cell"
        | Lane_all_reduce_butterfly -> "the single-simdgroup lane butterfly"
      in
      Printf.sprintf "Workgroup_reduce loop %s renders as %s " (Indexing.symbol_ident index) renders
      ^
      if inserts_barrier form then
        Printf.sprintf
          "(extent %d past %d-lane warps), whose inserted workgroup barrier is under control flow \
           that is not workgroup-uniform (an enclosing workgroup loop, or a guard reading a scope \
           local, memory, or a workgroup symbol): lanes taking the other side would skip the \
           barrier the rest wait at"
          extent warp_size
      else
        Printf.sprintf
          "(extent %d within one %d-lane warp), whose inserted warp shuffles are under control \
           flow that is not uniform across a warp (a guard reading a scope local, memory, or a \
           slot-0 workgroup symbol): lanes taking the other side would leave the rest shuffling \
           with inactive lanes, undefined on every GPU backend"
          extent warp_size
  | Outer_local_write_in_hardware_loop { loop; axis; local } ->
      Stdlib.Format.asprintf
        "hardware-annotated loop %s (%s) writes scope local %a (scope %d) bound outside it: \
         binding the loop to hardware threads breaks loop-carried and escaping scalar state \
         (declare the local inside the loop, keep the loop Serial, or use a reassociable \
         Workgroup_reduce lane all-reduce)"
        (Indexing.symbol_ident loop)
        (Sexp.to_string (sexp_of_axis_type axis))
        Tn.Debug_name.pp (Tn.debug_name local.tn) local.scope_id
  | Uncovered_materialized_write { tn; missing; is_host_constant } ->
      let describe_pair (kind, slot) = hardware_kind_label kind ^ " slot " ^ Int.to_string slot in
      Stdlib.Format.asprintf
        "write to materialized node %a is not nested under annotated loops covering all active \
         hardware dimensions (missing: %s): every hardware index of an uncovered dimension \
         executes it, racing or repeating the update"
        Tn.Debug_name.pp (Tn.debug_name tn)
        (String.concat ~sep:", " (List.map missing ~f:describe_pair))
      ^
      (* gh-ocannl-633: a constant's in-kernel init normally moves to a link-time [Host_inits]
         upload before this check ([hosted_constant_inits_to_link_time]); when a bail-out kept it
         (e.g. a padded constant), name the actual culprit — the schedule is not at fault.
         [Broadcast] host-init data preserves scalar shape inference, so the escape also reaches
         one-element literals (gh-ocannl-641). *)
      if is_host_constant then
        ". The write is the in-kernel initialization of a constant that could not be moved to link \
         time; for ndarray literals, --ocannl_limit_constant_fill_size=0 forces host-side \
         initialization"
      else ""
  | Zero_out_in_parallel { tn } ->
      Stdlib.Format.asprintf
        "Zero_out of materialized node %a in a multi-threaded kernel: whole-node zeroing is not \
         distributed across hardware threads; zero via per-element writes under the annotated \
         loops instead (Schedule.Expand_zero expands the init into a loop nest the same geometry \
         ops can annotate)"
        Tn.Debug_name.pp (Tn.debug_name tn)
  | Tile_mma_lane_not_enclosing_workgroup { lane } ->
      "Tile_mma lane " ^ Indexing.symbol_ident lane
      ^ " must be bound by an enclosing Workgroup-typed loop"
  | Tile_mma_base_mentions_lane { lane } ->
      "Tile_mma base indices must not mention the lane axis " ^ Indexing.symbol_ident lane
      ^ " (the tile is jointly owned)"

(* Fast path for the outer-local check in {!check_parallel}: only a kernel holding at least one
   [Set_local] can write a scope local bound outside a hardware loop ([Scan_loop]'s implicit writes
   always target its own carried [prev] local). *)
let rec has_set_local (llc : t) =
  match llc with
  | Set_local _ -> true
  | _ -> exists_stmt_children ~stmt:has_set_local ~scalar:scalar_has_set_local llc

and scalar_has_set_local (sc : scalar_t) =
  exists_scalar_children ~stmt:has_set_local ~scalar:scalar_has_set_local sc

(* The walk of {!parallel_violation}. It raises [Parallel_violation] for a program the
   hardware-annotation rules refuse, and for nothing else, so that a failure beneath it -- a Base
   [_exn] in an analysis it calls, the internal-invariant [invalid_arg] below -- propagates as the
   bug it is instead of reading as a refused schedule. *)
exception Parallel_violation of parallel_violation

let outer_local_write_in_hardware_loop ~(reassociable : Tn.t -> bool)
    ~(active_loop :
       index:Indexing.symbol -> axis:axis_type -> from_:int -> to_:int -> body:t -> axis_type option)
    (llc : t) : (Indexing.symbol * axis_type * scope_id) option =
  if not (has_set_local llc) then None
  else
    let unlicensed_axis : axis_type Hashtbl.M(Scope_id).t Hashtbl.M(Indexing.Symbol).t =
      Hashtbl.create (module Indexing.Symbol)
    in
    let record_unlicensed ~loop_sym ~axis id =
      let per_loop =
        Hashtbl.find_or_add unlicensed_axis loop_sym ~default:(fun () ->
            Hashtbl.create (module Scope_id))
      in
      ignore (Hashtbl.add per_loop ~key:id ~data:axis)
    in
    let hooks =
      {
        (Access_fold.hooks ()) with
        statement =
          (fun _ctx stack stmt ->
            match classify_statement stmt with
            | Local_write -> (
                match stmt with
                | Set_local (id, _) ->
                    List.iter stack ~f:(function
                      | Some (loop_sym, axis, licensed_id)
                        when not (Option.equal Scope_id.equal licensed_id (Some id)) ->
                          record_unlicensed ~loop_sym ~axis id
                      | Some _ | None -> ());
                    Access_fold.Continue stack
                | _ -> Access_fold.Continue stack)
            | Structural -> (
                match stmt with
                | For_loop { index; from_; to_; axis; body; _ } ->
                    if to_ < from_ then Access_fold.Prune stack
                    else
                      let entry =
                        match active_loop ~index ~axis ~from_ ~to_ ~body with
                        | Some effective_axis ->
                            let licensed_id =
                              match effective_axis with
                              | Workgroup_reduce ->
                                  lane_all_reduce_local ~reassociable ~index
                                    ~extent:(to_ - from_ + 1)
                                    body
                              | Grid | Workgroup | Serial | Unrolled | Vectorized -> None
                            in
                            Some (index, effective_axis, licensed_id)
                        | None -> None
                      in
                      Access_fold.Continue (entry :: stack)
                | _ -> Access_fold.Continue stack)
            | Benign | Local_decl | Guard | Scan | Sync_effect | Opaque_effect | Zero_write _
            | Indexed_write _ | Dynamic_write _ | Cooperative_write _ ->
                Access_fold.Continue stack);
        after_statement =
          (fun _ctx stack stmt ->
            match stmt with
            | For_loop _ -> ( match stack with _ :: rest -> rest | [] -> [])
            | _ -> stack);
      }
    in
    ignore (Access_fold.fold ~policy:Access_fold.live ~hooks ~init:[] llc);
    if Hashtbl.is_empty unlicensed_axis then None
    else
      let _, effects = affine_relations llc in
      let binders = local_binders_of_effects effects in
      List.find_map effects ~f:(fun (e : _ Affine.statement_effect) ->
          match e.Affine.e_kind with
          | Affine.Local_write { local_tn; local_id } when Affine.loops_live e.Affine.e_loops ->
              let id = { tn = local_tn; scope_id = local_id } in
              List.find_map (Affine.Loop_chain.to_alist e.Affine.e_loops) ~f:(fun (sym, _) ->
                  match Hashtbl.find unlicensed_axis sym with
                  | Some by_id -> (
                      match Hashtbl.find by_id id with
                      | Some axis when not (local_bound_in_loop binders ~loop_index:sym id) ->
                          Some (sym, axis, id)
                      | _ -> None)
                  | None -> None)
          | Affine.Local_write _ | Affine.Local_declare _ | Affine.Local_read _ | Affine.Scope_body
          | Affine.Merge_read _ | Affine.Barrier | Affine.Staged | Affine.Mma ->
              None)

let check_parallel ~warp_size ~reassociable ~fork_join plc (llc : t) : unit =
  let violation v = raise (Parallel_violation v) in
  let axes = hardware_axes llc in
  if not (List.is_empty axes) then (
    List.iter axes ~f:(fun a ->
        if a.ha_from_ <> 0 then violation (Nonzero_start { index = a.ha_index; from_ = a.ha_from_ });
        (* Grid slots [>= 2] fold onto the hardware [.z] dimension (see the hardware-axis section
           comment), so any number of grid axes is renderable; workgroup slots stay capped at the
           three threadgroup dimensions. *)
        if a.ha_slot > 2 && Poly.equal a.ha_kind `Workgroup then
          violation (Too_many_workgroup_slots { index = a.ha_index; slot = a.ha_slot }));
    if scalar_scopes_have_annotated llc then violation Annotated_loop_in_local_scope;
    if contains_barrier llc then (
      List.iter axes ~f:(fun a ->
          match a.ha_kind with
          | `Workgroup ->
              let m = slot_max_extent axes `Workgroup a.ha_slot in
              if a.ha_extent <> m then
                violation
                  (Barrier_workgroup_extent_mismatch
                     { slot = a.ha_slot; extent = a.ha_extent; max_extent = m })
          | `Grid -> ());
      fold_statement_positions ~init:() llc ~statement:(fun _ () stmt ->
          match stmt with
          | If { body; _ } ->
              if contains_barrier body then violation Barrier_under_guard;
              Access_fold.Prune ()
          | _ -> Access_fold.Continue ()));
    (* gh-ocannl-1238 / gh-ocannl-1334: the guarded-barrier rule for the lane collectives the IR
       does not contain, inserted barriers and warp shuffles alike. An inserted collective is not
       held to the rule above -- no [If] at all -- but to uniformity over the lanes it spans, the
       question its renderer asks: the lane all-reduce keeps its cross-simdgroup form under a guard
       on a serial query symbol (gh-ocannl-1168), a [Workgroup_reduce] reduction under a padding or
       symbolic-extent guard on a [Grid] or serial symbol has every lane of the workgroup on one
       side of it, and a single-warp shuffle under a guard on an enclosing workgroup row (a slot
       above 0) has every lane of each warp on one side. Nor to the extent rule: an inserted
       collective sits inside its own loop's rendering, which covers the whole [.x] dimension, never
       under a guarded sibling workgroup loop. *)
    List.iter (inserted_collectives ~reassociable ~warp_size llc) ~f:(fun ic ->
        if not ic.ic_uniform then
          violation
            (Non_uniform_inserted_collective
               { index = ic.ic_index; form = ic.ic_form; extent = ic.ic_extent; warp_size }));
    (* Launch dimensions are global to the kernel, so a materialized write must be nested under
       annotated loops covering EVERY active (non-unit) hardware dimension -- a statement covering
       only some of them executes once per hardware index of each uncovered dimension, racing or
       repeating read-modify-write updates (PR #89 review). A whole-node [Zero_out] is never
       distributed across threads by nesting, so in a multi-threaded kernel it is rejected outright;
       distribute zeroing as ordinary per-element [Set]s instead. *)
    let pair_equal (k1, s1) (k2, s2) = Poly.equal k1 k2 && s1 = s2 in
    let active =
      List.filter_map axes ~f:(fun a ->
          if slot_max_extent axes a.ha_kind a.ha_slot > 1 then Some (a.ha_kind, a.ha_slot) else None)
      |> List.dedup_and_sort ~compare:Poly.compare
    in
    (* gh-ocannl-1463: under hardware-thread execution ([not fork_join]), an active
       ([slot_max_extent > 1]), live ([to_ >= from_]) hardware loop writing a scope local bound
       outside it breaks loop-carried and escaping scalar state — except for a [Workgroup_reduce]
       loop recognized by the shared lane all-reduce predicate ({!lane_all_reduce_local}). Extract
       [affine_relations] at most once for the kernel, and only when the kernel contains a
       [Set_local]. Under [fork_join], cc keeps its serial [Grid_scope_local_escapes] fallback and
       serial nested-Grid / Workgroup loops. *)
    if (not fork_join) && not (List.is_empty active) then
      Option.iter
        (outer_local_write_in_hardware_loop ~reassociable
           ~active_loop:(fun ~index:_ ~axis ~from_:_ ~to_:_ ~body ->
             match hardware_kind_of_axis axis with
             | Some kind ->
                 let slot = hardware_depth kind body in
                 if List.mem active (kind, slot) ~equal:pair_equal then Some axis else None
             | None -> None)
           llc)
        ~f:(fun (loop, axis, local) ->
          violation (Outer_local_write_in_hardware_loop { loop; axis; local }));
    let slot_of_index = List.map axes ~f:(fun a -> (a.ha_index, (a.ha_kind, a.ha_slot))) in
    let check_covered_write ~covered tn =
      let missing = List.filter active ~f:(fun p -> not (List.mem covered p ~equal:pair_equal)) in
      if
        (not (List.is_empty missing))
        && Tn.Placements.is_materialized_force plc tn (Site "160:parallel-validation")
      then
        violation
          (Uncovered_materialized_write
             { tn; missing; is_host_constant = Tn.known_host_constant tn })
    in
    (* [fork_join] (gh-ocannl-1458, gh-ocannl-1843): the C backends launch nothing. They run each
       pool-parallel [Grid] loop as one synchronous dispatch joined before the next statement, and
       everything outside [Grid] loops once, on the calling thread. A write nested under no [Grid]
       loop therefore executes once, in program order, whatever loops are annotated elsewhere.

       A write under a [Grid] loop has exactly one concurrent dimension on such a renderer: its
       dispatch, the OUTERMOST [Grid] loop enclosing it -- the only loop of a statement path the
       renderer's pool collection considers (it does not descend into a [Grid] loop's body, and a
       loop it declines renders serial). Every other annotated loop renders serially: a nested
       [Grid] loop and a [Workgroup] or [Tile_mma] lane loop inside the chunk, and those of another
       nest in that nest's own dispatch. So no write executes once per index of an uncovered
       dimension, the only failure the coverage rule detects -- which is why it exists for
       kernel-global launch dimensions alone -- and the slot a fork-join write could miss is its own
       dispatch, which encloses it by definition. Under [fork_join] the coverage rule therefore
       counts nothing, for any write ([gpu_coverage_rule]). What stays: a whole-node [Zero_out]
       under a [Grid] loop (every iteration zeroes the whole node, a real race), and every
       structural rule above and in [Tile_mma]'s arm. Iteration independence within a dispatch was
       never this function's to prove: the annotating pass's hazard proof, [parallel_grid_safe] and
       the renderer's store-separation check decide it. *)
    let gpu_coverage_rule = not fork_join in
    (* [Access_fold] shares the same [ctx.loops] list across sibling statements in a nest, so
       caching by physical identity computes hardware-slot coverage once per loop context. *)
    let cached_loops = ref [] in
    let cached_covered = ref [] in
    let covered_for (loops : Access_fold.binder list) =
      if not (phys_equal loops !cached_loops) then (
        cached_loops := loops;
        cached_covered :=
          List.filter_map loops ~f:(fun (b : Access_fold.binder) ->
              if Option.is_some b.axis then
                List.Assoc.find slot_of_index ~equal:Indexing.equal_symbol b.index
              else None));
      !cached_covered
    in
    let check_writes () =
      fold_statement_positions ~init:() llc ~statement:(fun ctx () stmt ->
          match classify_statement stmt with
          | Zero_write tn ->
              let in_grid =
                List.exists ctx.loops ~f:(fun (b : Access_fold.binder) ->
                    Option.equal equal_axis_type b.axis (Some Grid))
              in
              if
                (in_grid || gpu_coverage_rule)
                && (not (List.is_empty active))
                && Tn.Placements.is_materialized_force plc tn (Site "160:parallel-validation")
              then violation (Zero_out_in_parallel { tn });
              Access_fold.Continue ()
          | Indexed_write (tn, _) | Dynamic_write tn ->
              if gpu_coverage_rule then check_covered_write ~covered:(covered_for ctx.loops) tn;
              Access_fold.Continue ()
          | Cooperative_write { d = d_tn; _ } ->
              (match stmt with
              | Tile_mma { d = _, d_idcs; a = _, a_idcs; b = _, b_idcs; lane; _ } ->
                  (* The cooperating [lane] axis must be a real enclosing [Workgroup]-typed loop:
                     the launch needs its threads, hardware backends reach the intrinsic on all of
                     them together, and serial renderers key their once-per-simdgroup guard off its
                     index. *)
                  (match List.Assoc.find slot_of_index ~equal:Indexing.equal_symbol lane with
                  | Some (`Workgroup, _)
                    when List.exists ctx.loops ~f:(fun (b : Access_fold.binder) ->
                             Indexing.equal_symbol b.index lane) ->
                      ()
                  | _ -> violation (Tile_mma_lane_not_enclosing_workgroup { lane }));
                  (* The tile is jointly owned by the simdgroup: per-lane element ownership is
                     architecture-opaque, so no base index may mention the lane. *)
                  Indexing.Index_vec.iter
                    (Indexing.Index_vec.concat [ d_idcs; a_idcs; b_idcs ])
                    ~f:(fun idx ->
                      if axis_index_mentions_symbol lane idx then
                        violation (Tile_mma_base_mentions_lane { lane }));
                  (* The tile store covers the lane slot by decree (the statement is nested under
                     the lane loop, adding its slot to [covered]); under hardware-thread mode the
                     other active slots follow the ordinary rule, and under [fork_join] none is
                     counted. *)
                  if gpu_coverage_rule then
                    check_covered_write ~covered:(covered_for ctx.loops) d_tn
              | _ ->
                  (* [classify_statement] maps only [Tile_mma] to [Cooperative_write]: reaching this
                     arm is a bug in that classification, not a violation of the program. *)
                  invalid_arg
                    "Low_level.validate_parallel: unexpected non-Tile_mma Cooperative_write");
              Access_fold.Prune ()
          | Benign | Structural | Local_write | Local_decl | Guard | Scan | Sync_effect
          | Opaque_effect ->
              Access_fold.Continue ())
    in
    check_writes ())

let parallel_violation ?(warp_size = 0) ?(reassociable = fun _ -> false) ?(fork_join = false) plc
    (llc : t) : parallel_violation option =
  match check_parallel ~warp_size ~reassociable ~fork_join plc llc with
  | () -> None
  | exception Parallel_violation v -> Some v

let validate_parallel ?warp_size ?reassociable ?fork_join plc (llc : t) : unit =
  Option.iter (parallel_violation ?warp_size ?reassociable ?fork_join plc llc) ~f:(fun v ->
      invalid_arg ("Low_level.validate_parallel: " ^ parallel_violation_message v))

let validate_parallel_classified ~warp_size ~reassociable ~fork_join plc llc =
  Option.iter (parallel_violation ~warp_size ~reassociable ~fork_join plc llc) ~f:(fun v ->
      raise
        (Schedule_outcome.Cause_at
           ( Schedule_outcome.Backend_codegen,
             Schedule_outcome.Illegal_schedule
               {
                 check = "Low_level.validate_parallel";
                 detail = "Low_level.validate_parallel: " ^ parallel_violation_message v;
               } )))

(* Whether [body] contains an effect whose buffer accesses or ordering are deliberately opaque to
   the affine access list. A zero store may not move through either one. [Tile_mma] is rejected as a
   unit even though its fallback has an affine footprint: the selected intrinsic need not execute
   that fallback's scalar closing store. *)
let has_opaque_zero_forwarding_effect ~allow_workgroup_barriers (body : t) =
  let rec stmt c =
    match classify_statement c with
    | Opaque_effect | Cooperative_write _ -> true
    | Sync_effect -> not allow_workgroup_barriers
    | Guard -> exists_stmt_children ~stmt ~scalar:(Fn.const false) c
    | Benign | Structural | Zero_write _ | Indexed_write _ | Dynamic_write _ | Local_write
    | Local_decl | Scan ->
        exists_stmt_children ~stmt ~scalar c
  and scalar sc = exists_scalar_children ~stmt ~scalar sc in
  stmt body

let zero_seed_candidate ?(allow_workgroup_barriers = false) (tn : Tn.t) (next : t) :
    (Tn.t Affine.access * Indexing.symbol list) option =
  (* gh-ocannl-1975: a [Round_prec] holds a read, and forwarding the zero would put a [Where] there.
     What it rounds is no accumulator either, any more than the scope it replaces. *)
  if
    has_opaque_zero_forwarding_effect ~allow_workgroup_barriers next
    || Option.is_some (rounded_read_prec next tn)
  then None
  else
    let same_map = Indexing.Index_vec.equal in
    let accesses =
      affine_accesses next |> List.filter ~f:(fun access -> Tn.equal access.Affine.a_tn tn)
    in
    match accesses with
    | [ ({ Affine.a_write = false; _ } as read); ({ a_write = true; _ } as write) ]
      when write.a_rmw && (not read.a_guarded) && (not write.a_guarded)
           && Option.is_none read.a_dyn_axis && Option.is_none write.a_dyn_axis
           && (not read.a_whole) && (not write.a_whole) && (not read.a_vec_last)
           && (not write.a_vec_last)
           && Affine.same_statement read.a_path write.a_path
           && Option.exists read.a_stmt_write ~f:(same_map write.a_map)
           && same_map read.a_map write.a_map ->
        let range symbol = Affine.Loop_chain.find write.a_loops symbol in
        if not (Affine.loops_live write.a_loops) then None
        else if Affine.covers_box ~range (Affine.view ~dims:(Lazy.force tn.Tn.dims) write.a_map)
        then
          let repeated =
            List.filter_map (Affine.Loop_chain.to_alist write.a_loops) ~f:(fun (symbol, (lo, hi)) ->
                Option.some_if
                  (hi > lo
                  && not
                       (Indexing.Index_vec.exists write.a_map
                          ~f:(Indexing.axis_index_mentions_symbol symbol)))
                  symbol)
          in
          Some (write, repeated)
        else None
    | _ -> None

(* The whole-node zero or its Expand_zero form, with no effects beside the covering store. Hardware
   annotations do not change the iteration box; guards do, and are refused here. *)
let zero_initializer_target (stmt : t) : Tn.t option =
  let rec leaf = function
    | Zero_out tn -> Some tn
    | For_loop { from_; to_; body; _ } when to_ >= from_ -> leaf body
    | Seq _ as body -> ( match nonempty_stmts body with [ st ] -> leaf st | _ -> None)
    | Set { tn; llsc = Constant z; _ } when Int64.equal (Stdlib.Int64.bits_of_float z) 0L -> Some tn
    | _ -> None
  in
  Option.bind (leaf stmt) ~f:(fun tn ->
      match stmt with
      | Zero_out _ -> Some tn
      | _ -> (
          match affine_accesses stmt with
          | [ { Affine.a_write = true; a_guarded = false; a_loops; a_map; _ } ] ->
              let range sym = Affine.Loop_chain.find a_loops sym in
              Option.some_if
                (Affine.covers_box ~range (Affine.view ~dims:(Lazy.force tn.Tn.dims) a_map))
                tn
          | _ -> None))

(* gh-ocannl-1257: {!zero_initializer_target}, plus the launch-extent guards a lane-planned zero
   nest carries once a schedule has mapped it to hardware ([gid.x < 1] where the union launch is
   wider than the node). A guard [s < c] or [s <= c] over an enclosing loop's own symbol, or a
   conjunction of such, only trims that loop's range, so the covering query runs over the trimmed
   box. Any other guard is refused. *)
let zero_fill_target (stmt : t) : Tn.t option =
  match zero_initializer_target stmt with
  | Some _ as found -> found
  | None ->
      let const = function
        | Constant c when Float.is_integer c -> Some (Float.to_int c)
        | Embed_index (Indexing.Fixed_idx c) -> Some c
        | _ -> None
      in
      let rec trims (c : scalar_t) : (Indexing.symbol * int) list option =
        match c with
        | Binop (Ops.And, (a, _), (b, _)) -> (
            match (trims a, trims b) with Some x, Some y -> Some (x @ y) | _ -> None)
        | Binop (Ops.Cmplt, (Embed_index (Indexing.Iterator s), _), (k, _)) ->
            Option.map (const k) ~f:(fun k -> [ (s, k - 1) ])
        | Binop (Ops.Cmple, (Embed_index (Indexing.Iterator s), _), (k, _)) ->
            Option.map (const k) ~f:(fun k -> [ (s, k) ])
        | _ -> None
      in
      let trim ranges (s, hi') =
        Option.bind ranges ~f:(fun ranges ->
            match List.Assoc.find ranges s ~equal:Indexing.equal_symbol with
            | Some (lo, hi) when Int.min hi hi' >= lo ->
                Some (List.Assoc.add ranges s (lo, Int.min hi hi') ~equal:Indexing.equal_symbol)
            | _ -> None)
      in
      let rec leaf ranges = function
        | For_loop { index; from_; to_; body; _ } when to_ >= from_ ->
            leaf ((index, (from_, to_)) :: ranges) body
        | If { cond = c, _; body } ->
            Option.bind (trims c) ~f:(fun ts ->
                Option.bind (List.fold ts ~init:(Some ranges) ~f:trim) ~f:(fun ranges ->
                    leaf ranges body))
        | Seq _ as body -> ( match nonempty_stmts body with [ st ] -> leaf ranges st | _ -> None)
        | Set { tn; idcs; llsc = Constant z; _ } when Int64.equal (Stdlib.Int64.bits_of_float z) 0L
          ->
            let range s = List.Assoc.find ranges s ~equal:Indexing.equal_symbol in
            Option.some_if
              (Affine.covers_box ~range (Affine.view ~dims:(Lazy.force tn.Tn.dims) idcs))
              tn
        | _ -> None
      in
      leaf [] stmt

(* gh-ocannl-1257: [stmt], the first statement to touch [tn] after a covering positive zero of it,
   rewritten so that its accumulation into [tn] no longer needs that zero: on every cell, the read
   that the first execution of the accumulation makes is a read of the zero, and the rewrite
   supplies the zero itself. {!zero_seed_candidate} proves the shape: one unconditional same-cell
   read-modify-write pair, covering the node, with nothing else in [stmt] touching [tn]. The forms
   are value-identical to the zero-then-accumulate original (the zero a [Zero_out] stores is the
   positive zero, which is what [Constant 0.] reads as at any precision), the accumulator's
   residency included, since that decides narrow-format results. The sign of a zero result is kept
   where the backend compiler honours signed zeros; one compiling under a no-signed-zeros licence
   (HIP's [-ffast-math]) may fold the seeded [0 + x] to [x], changing only the sign of a zero
   result, as that licence already allows for every other addition of a zero.

   Where no loop repeats a cell, the read becomes [Constant 0.]. Where code generation would
   localize the accumulator ([try_localize_serial_reduce]: the outermost serial loop at which
   {!peel_accum_nest} reaches the update, under the widening decision {!accum_update_widens}), the
   nest becomes that localized scope form with its opening supplied: zero where every repeating loop
   is inside the scope, otherwise the cell's value guarded by the first iteration of the repeating
   loops outside it. The localization level is asked of the peel twice, vouching for no hardware
   level and for every one, since which hardware levels a backend serializes is code generation's
   knowledge; where the two answers differ, [None]. Where no level localizes, or the decision pins
   the per-step update, the read itself is guarded by the first iteration of the repeating loops,
   [where (sum r <= sum from) 0 tn[..]].

   Every repeating loop must be [Serial] or [Unrolled]: the first iteration is a program-order
   notion, which a hardware-mapped or vectorized repeating loop does not have. The guard is a
   short-circuiting ternary on every backend, so the opening read never executes, and it is placed
   only where it pays (the cost model at [pays]). [None] when the proof, a form's precondition or
   the cost model fails: the caller then keeps the zero. *)
let seed_first_write ~(tn : Tn.t) (stmt : t) : t option =
  match zero_seed_candidate tn stmt with
  | None -> None
  | Some (write, repeated) -> (
      (* The statement's binders at statement positions ({!write_demand}). A symbol is program
         ordered when it has a binder and every binder of it -- siblings may rebind one -- is a
         [Serial] or [Unrolled] loop (a scan binder's [axis] is [None]). *)
      let stmt_binders = (write_demand stmt).binders in
      let every_binder s ~f =
        match
          List.filter stmt_binders ~f:(fun (b : Access_fold.binder) ->
              Indexing.equal_symbol b.index s)
        with
        | [] -> false
        | bs -> List.for_all bs ~f:(fun (b : Access_fold.binder) -> f b.axis)
      in
      let program_ordered =
        every_binder ~f:(function Some (Serial | Unrolled) -> true | _ -> false)
      in
      (* Every rewrite replaces the one self-read {!zero_seed_candidate} found; [rewrite] refuses a
         statement where the walk reached a different number of reads (a construct it does not
         descend into would otherwise keep its read while the zero went). *)
      let substituted = ref 0 in
      let rec map_reads ~(seed : scalar_arg -> scalar_arg) (llc : t) : t =
        let rec scalar ((s, p) as arg : scalar_arg) : scalar_arg =
          match s with
          | Get (tn', _) when Tn.equal tn tn' ->
              Int.incr substituted;
              seed arg
          | Ternop (op, a, b, c) -> (Ternop (op, scalar a, scalar b, scalar c), p)
          | Binop (op, a, b) -> (Binop (op, scalar a, scalar b), p)
          | Unop (op, a) -> (Unop (op, scalar a), p)
          | _ -> arg
        in
        match llc with
        | Set ({ tn = tn'; llsc; _ } as r) when Tn.equal tn tn' ->
            Set { r with llsc = fst (scalar (llsc, Lazy.force tn.Tn.storage_prec)) }
        | Tile_mma _ -> llc
        (* Statement positions only: other stores, guard conditions and scan inits keep their
           reads. *)
        | _ -> map_stmt_bodies ~stmt:(map_reads ~seed) llc
      in
      let rewrite ~seed =
        substituted := 0;
        let stmt = map_reads ~seed stmt in
        Option.some_if (!substituted = 1) stmt
      in
      let iprec = Ops.index_prec () in
      (* The first iteration of the loops [syms] repeat a cell over: each at its lower bound, i.e.
         their sum at the sum of the bounds, since none can be below its own. *)
      let first_of syms =
        let from_ s =
          Option.value_map ~default:0 ~f:fst (Affine.Loop_chain.find write.Affine.a_loops s)
        in
        Binop
          ( Ops.Cmple,
            ( Embed_index (Indexing.affine ~symbols:(List.map syms ~f:(fun s -> (1, s))) ~offset:0),
              iprec ),
            (Embed_index (Indexing.Fixed_idx (List.sum (module Int) syms ~f:from_)), iprec) )
      in
      let guarded syms ((_, p) as read : scalar_arg) : scalar_arg =
        (Ternop (Ops.Where, (first_of syms, iprec), (Constant 0., p), read), p)
      in
      (* The guard's cost model: a guard over the loops [syms] is evaluated on every one of their
         iterations for every cell, [cells * trips] evaluations, while what it saves is one pass
         over the cells (the zero's store and the first read). So a guard is placed only where
         [trips <= cells]. The attention gradients' short reductions (32 to 256 steps over large
         nodes) pass. A parameter gradient reduced over the whole batch does not: its node is a few
         hundred cells and its reduction tens of thousands of steps, and on CUDA (gpt2_mini_train
         b256, staging#1113) guarding those reductions cost 27 ms of kernel time to save a
         negligible zero. *)
      let pays syms =
        let trips =
          List.fold syms ~init:1 ~f:(fun acc s ->
              match Affine.Loop_chain.find write.Affine.a_loops s with
              | Some (lo, hi) -> acc * (hi - lo + 1)
              | None -> acc)
        in
        trips <= Array.fold (Lazy.force tn.Tn.dims) ~init:1 ~f:( * )
      in
      let guarded_rewrite syms = if pays syms then rewrite ~seed:(guarded syms) else None in
      let writes_tn llc =
        List.exists (affine_accesses llc) ~f:(fun a -> a.Affine.a_write && Tn.equal a.a_tn tn)
      in
      (* Where code generation would localize the accumulator: the outermost loop on the path to the
         write at which [peel_accum_nest] reaches it ([try_localize_serial_reduce]'s question), with
         [extra] deciding the hardware-annotated levels. Code generation vouches for the hardware
         levels its backend serializes, which this pass cannot know, so it asks twice: accepting no
         hardware level and accepting every one. Where the two answers agree, so does code
         generation's. *)
      let rec level ~extra ~bounds ~guards (llc : t) =
        match llc with
        | For_loop { index; from_; to_; body; _ } -> (
            let bounds = Affine.Loop_ranges.bind bounds index (from_, to_) in
            match
              peel_accum_nest ~extra_level:extra ~loop_ranges:bounds ~dominating_guards:guards
                ~free_of:[ index ] body
            with
            | Some (tn', _, _, _, _) when Tn.equal tn tn' -> Some index
            | _ -> level ~extra ~bounds ~guards body)
        | Scan_loop { index; from_; to_; body; _ } ->
            level ~extra ~bounds:(Affine.Loop_ranges.bind bounds index (from_, to_)) ~guards body
        | If { cond; body } -> level ~extra ~bounds ~guards:(cond :: guards) body
        | Seq (a, b) -> level ~extra ~bounds ~guards (if writes_tn a then a else b)
        | _ -> None
      in
      (* The localized form at the loop binding [l], as [try_localize_serial_reduce] renders it,
         with its opening supplied: zero where every repeating loop is inside the scope, otherwise
         the cell's value guarded by the first iteration of the repeating loops outside it.
         [`Pinned] where code generation would keep the per-step update instead (logging, an RNG
         conversion), [`Refused] for a base this pass does not rebuild. *)
      let rec scope_at ~l ~bounds ~guards (llc : t) =
        let under ?(bounds = bounds) ?(guards = guards) f body =
          match scope_at ~l ~bounds ~guards body with `Scoped b -> `Scoped (f b) | r -> r
        in
        match llc with
        | For_loop ({ index; from_; to_; body; _ } as r) -> (
            let bounds = Affine.Loop_ranges.bind bounds index (from_, to_) in
            if not (Indexing.equal_symbol index l) then
              under ~bounds (fun body -> For_loop { r with body }) body
            else
              match
                peel_accum_nest ~loop_ranges:bounds ~dominating_guards:guards ~free_of:[ index ]
                  body
              with
              | Some (tn', idcs, `Update llsc, debug, rebuild) when Tn.equal tn tn' ->
                  if not (accum_update_widens ~tn ~idcs llsc) then `Pinned
                  else
                    let inside =
                      index
                      :: List.map (write_demand body).binders ~f:(fun (b : Access_fold.binder) ->
                          b.index)
                    in
                    let outer =
                      List.filter repeated ~f:(fun s ->
                          not (List.mem inside s ~equal:Indexing.equal_symbol))
                    in
                    if not (pays outer) then `Unprofitable
                    else
                      let p = Lazy.force tn.Tn.storage_prec in
                      let opening =
                        if List.is_empty outer then Constant 0.
                        else fst (guarded outer (Get (tn, idcs), p))
                      in
                      let id = get_scope tn in
                      let update = Set_local (id, subst_accum_read ~tn ~idcs ~id llsc) in
                      let body =
                        Seq (Set_local (id, opening), For_loop { r with body = rebuild update })
                      in
                      `Scoped
                        (Set
                           {
                             tn;
                             idcs;
                             llsc =
                               Local_scope { id; body; orig_indices = idcs; mint = Schedule_minted };
                             debug;
                           })
              | _ -> `Refused)
        | Scan_loop ({ index; from_; to_; body; _ } as r) ->
            under
              ~bounds:(Affine.Loop_ranges.bind bounds index (from_, to_))
              (fun body -> Scan_loop { r with body })
              body
        | If r -> under ~guards:(r.cond :: guards) (fun body -> If { r with body }) r.body
        | Seq (a, b) ->
            if writes_tn a then under (fun a -> Seq (a, b)) a else under (fun b -> Seq (a, b)) b
        | _ -> `Refused
      in
      match repeated with
      | [] -> rewrite ~seed:(fun (_, p) -> (Constant 0., p))
      | _ when not (List.for_all repeated ~f:program_ordered) -> None
      | _ -> (
          match
            ( level ~extra:(fun _ _ -> false) ~bounds:Affine.Loop_ranges.empty ~guards:[] stmt,
              level ~extra:(fun _ _ -> true) ~bounds:Affine.Loop_ranges.empty ~guards:[] stmt )
          with
          | None, None -> guarded_rewrite repeated
          | Some l, Some l'
            when Indexing.equal_symbol l l'
                 && every_binder l ~f:(function Some Serial -> true | _ -> false) -> (
              match scope_at ~l ~bounds:Affine.Loop_ranges.empty ~guards:[] stmt with
              | `Scoped stmt -> Some stmt
              | `Pinned -> guarded_rewrite repeated
              | `Refused | `Unprofitable -> None)
          | _ -> None))

(* gh-ocannl-1257: drop every covering positive zero whose node's next access, in the order the
   kernels run, is an accumulation {!seed_first_write} can open from zero itself -- [segments] are a
   routine's kernel bodies in launch order. The [(b, h, s, s)] attention gradients of a composed
   backward were the motivating case: each is zeroed in a zero kernel and then accumulated, so the
   zero kernel's bandwidth and the accumulation's first read of every cell were both pure overhead.
   A zero is kept when anything opaque ([Staged_compilation], a top-level [Workgroup_barrier]) lies
   between it and that next access, or when the access is not such an accumulation. Each result is
   [None] for a segment left with no statement, which the caller drops. *)
let elide_covered_zeros (segments : t list) : t option list =
  let lines =
    Array.of_list
      (List.concat_mapi segments ~f:(fun si seg ->
           List.map (flat_lines [ seg ]) ~f:(fun line -> (si, line))))
  in
  let n = Array.length lines in
  let dropped = Array.create ~len:n false and rewritten = Array.create ~len:n false in
  let next_access tn i =
    let rec go j =
      if j >= n then None
      else
        let line = snd lines.(j) in
        match classify_statement line with
        | Sync_effect | Opaque_effect -> None
        | Zero_write _ | Indexed_write _ | Dynamic_write _ | Cooperative_write _ | Benign
        | Structural | Local_write | Local_decl | Guard | Scan ->
            let touched = ref false and opaque = ref false in
            iter_buffer_accesses line
              ~touch:(fun tn' -> if Tn.equal tn tn' then touched := true)
              ~on_opaque:(fun () -> opaque := true);
            if !opaque then None else if !touched then Some j else go (j + 1)
    in
    go (i + 1)
  in
  for i = 0 to n - 1 do
    Option.iter
      (zero_fill_target (snd lines.(i)))
      ~f:(fun tn ->
        Option.iter (next_access tn i) ~f:(fun j ->
            Option.iter
              (seed_first_write ~tn (snd lines.(j)))
              ~f:(fun line ->
                lines.(j) <- (fst lines.(j), line);
                rewritten.(j) <- true;
                dropped.(i) <- true)))
  done;
  let touched si =
    Array.existsi lines ~f:(fun k (s, _) -> s = si && (dropped.(k) || rewritten.(k)))
  in
  List.mapi segments ~f:(fun si seg ->
      if not (touched si) then Some seg
      else
        let kept =
          Array.to_list
            (Array.filter_mapi lines ~f:(fun k (s, l) ->
                 Option.some_if (s = si && not dropped.(k)) l))
        in
        if List.for_all kept ~f:(function Noop | Comment _ -> true | _ -> false) then None
        else Some (unflat_lines kept))

(* gh-343: extract the per-iteration one-hot contribution from an accumulation [acc] in which the
   running total is recognized by [acc_is]. Handles the [Binop (Add, total, contribution)] form
   (either operand order) and the fused [Ternop (FMA, a, b, total)] form, where FMA(a,b,total) = a*b
   + total so the contribution is the product [a*b]. *)
let accumulation_contribution ~(acc_is : scalar_t -> bool) (acc : scalar_t) : scalar_t option =
  Option.map ~f:snd
    (accum_parts ~is_acc:acc_is
       ~op_ok:(function Ops.Add -> true | _ -> false)
       ~contrib_ok:(Fn.const true) acc)

(* gh-343: shared core -- given a reduction over [k] with bounds [\[from_, to_\]] and a
   per-iteration [contribution], check the narrow one-hot side conditions and build the guarded
   gather. *)
let gather_of_reduction ~ienv ~eval_prec ~(k : Indexing.symbol) ~from_ ~to_
    (contribution : scalar_t) : scalar_t option =
  Option.bind (match_one_hot_contribution ~ienv ~eval_prec ~from_ ~to_ k contribution)
    ~f:(fun (table, table_idcs, rounds, index_expr) ->
      let count, axis, only_plain = count_plain_iterator k table_idcs in
      match if count = 1 && only_plain then axis else None with
      | None -> None
      | Some dyn_axis ->
          let class_count = from_ + (Lazy.force table.Tn.dims).(dyn_axis) in
          (* the loop must span exactly [0, class_count) over the gathered axis, and the index
             expression must be free of the reduction variable *)
          if (not (from_ = 0)) || to_ <> class_count - 1 then None
          else if scalar_mentions_symbol k (fst index_expr) then None
          else
            let value_prec =
              Option.value (List.last rounds) ~default:(Lazy.force table.Tn.storage_prec)
            in
            (* Neutralize the now-dead loop symbol at the dynamic axis. *)
            let table_idcs =
              Indexing.Index_vec.with_axis table_idcs dyn_axis (Indexing.Fixed_idx 0)
            in
            Some
              (build_guarded_gather ~ienv ~table ~table_idcs ~dyn_axis ~index_expr ~class_count
                 ~rounds ~value_prec))

(* gh-343: scalar-local form -- Local_scope { id; body = [init;] For k { Set_local (id, acc) } }. *)
let try_rewrite_local_scope ~ienv (id : scope_id) (body : t) : scalar_t option =
  match strip_zero_init_for_local id body with
  | Some (For_loop { index = k; from_; to_; body = Set_local (id', acc); _ })
    when equal_scope_id id id' ->
      let acc_is = function Get_local id' -> equal_scope_id id id' | _ -> false in
      let eval_prec = Lazy.force id.tn.Tn.storage_prec in
      Option.bind (accumulation_contribution ~acc_is acc) ~f:(fun contribution ->
          gather_of_reduction ~ienv ~eval_prec ~k ~from_ ~to_ contribution)
  | _ -> None

(* gh-343: materialized form -- a reduction loop [For k { Set lhs idcs acc }] at any nesting depth,
   where [acc] accumulates the one-hot contribution into [lhs\[idcs\]] (and [k] does not index
   [lhs]). The loop is replaced with a single read-accumulate of the guarded gather, dropping the
   vocabulary loop. Reading-and-adding [lhs\[idcs\]] keeps the rewrite sound regardless of any
   preceding zero-init: sum_k contribution == gather, so [lhs += gather] equals the original [lhs +
   sum_k contribution]. *)
let try_rewrite_materialized_loop ~ienv (llc : t) : t option =
  match llc with
  | For_loop { index = k; from_; to_; body = Set { tn; idcs; llsc; _ }; _ }
    when not (Indexing.Index_vec.exists idcs ~f:(axis_index_mentions_symbol k)) ->
      let acc_is = is_get_cell ~tn ~idcs in
      let eval_prec = tn_prec tn in
      Option.bind (accumulation_contribution ~acc_is llsc) ~f:(fun contribution ->
          Option.map (gather_of_reduction ~ienv ~eval_prec ~k ~from_ ~to_ contribution)
            ~f:(fun gather ->
              Set
                {
                  tn;
                  idcs;
                  llsc = Binop (Ops.Add, (Get (tn, idcs), eval_prec), (gather, eval_prec));
                  debug = "";
                }))
  | _ -> None

(* gh-466: transposed (scatter) form -- the embedding-table gradient. A loop [For k { Set { tn;
   idcs; llsc } }] where [k] indexes [tn] itself (once, as a plain [Iterator] -- the table axis) and
   each iteration accumulates the one-hot-selected contribution into its own row:

   for k in [0, class_count): tn[.., k, ..] += (k == e) * g

   with [e] and [g] free of [k] and [g] not touching [tn]. Every iteration adds 0 except [k = e]
   (when [e] is in range and integral -- one-hot semantics), so the loop equals a single guarded
   scatter-accumulate at the dynamic row [e]:

   if in_range(e): tn[.., e, ..] += g

   -- O(1) rows touched per position instead of O(class_count), llm.c's deterministic no-atomics
   encoder backward (docs/research/llmc-lessons.md B5). Enclosing position loops execute in their
   original serial order, so for every cell the accumulation order matches the dense form. Like the
   forward rewrite, contributions that the dense form multiplies by 0 are dropped rather than added
   (a NaN/Inf [g] at a non-selected or out-of-range position no longer poisons the table). *)
let try_rewrite_transposed_loop ~ienv (llc : t) : t option =
  match llc with
  | For_loop { index = k; from_; to_; body = Set { tn; idcs; llsc; _ }; _ } -> (
      let count, axis, only_plain = count_plain_iterator k idcs in
      match if count = 1 && only_plain then axis else None with
      | None -> None
      | Some dyn_axis ->
          let acc_is = is_get_cell ~tn ~idcs in
          let eval_prec = tn_prec tn in
          Option.bind (accumulation_contribution ~acc_is llsc) ~f:(fun contribution ->
              Option.bind
                (match_transposed_one_hot_contribution ~ienv ~eval_prec ~from_ ~to_ k contribution)
                ~f:(fun (index_expr, grad_arg) ->
                  let class_count = from_ + (Lazy.force tn.Tn.dims).(dyn_axis) in
                  (* The loop must span exactly [0, class_count) over the written axis; the index
                     expression is free of [k] by construction ([match_one_hot_cmpeq]); the
                     contribution must be loop-invariant and must not read (or re-write, via a
                     [Local_scope]) the scattered tensor, else dropping the per-row iterations could
                     change what it observes. *)
                  if from_ <> 0 || to_ <> class_count - 1 then None
                  else if scalar_mentions_symbol k (fst grad_arg) then None
                  else if scalar_mentions_tn ~merge_buffer:true tn (fst grad_arg) then None
                  else if scalar_mentions_tn ~merge_buffer:true tn (fst index_expr) then None
                  else
                    (* Neutralize the now-dead loop symbol at the dynamic axis. *)
                    let idcs = Indexing.Index_vec.with_axis idcs dyn_axis (Indexing.Fixed_idx 0) in
                    Some
                      (build_guarded_scatter ~ienv ~tn ~idcs ~dyn_axis ~index_expr ~grad_arg
                         ~class_count ~debug:""))))
  | _ -> None

let rewrite_one_hot_reductions ?(static_indices = []) (llc : t) : t =
  (* Keep the accumulator-shaped scope for both rounded ([Read_local_scope], gh-ocannl-2871) and
     unrounded ([Local_scope], gh-ocannl-2924) gathers: 1. Preserves accumulator residency
     ([C_syntax.scope_census] marks [id] in [accum], not [narrowing]) and scope precision narrowing
     whether bounds discharge the [Where] guard or not. 2. Preserves IEEE signed-zero semantics
     ([+0.0 + (-0.0) = +0.0]) matching the original zero-initialized reduction loop without
     depending on backend fast-math settings or settling table bounds. 3. Preserves the scope binder
     [id] for any sibling [Get_local id] reader. *)
  let accum_scope_body (id : scope_id) (gather : scalar_t) : t =
    let eval_prec = tn_prec id.tn in
    Seq
      ( Set_local (id, Constant 0.),
        Set_local (id, Binop (Ops.Add, (Get_local id, eval_prec), (gather, eval_prec))) )
  in
  let rec loop_proc ~ienv (llc : t) : t =
    match try_rewrite_materialized_loop ~ienv llc with
    | Some replacement -> replacement
    | None -> (
        match try_rewrite_transposed_loop ~ienv llc with
        | Some replacement -> replacement
        | None -> loop_unmatched ~ienv llc)
  and loop_unmatched ~ienv (llc : t) : t =
    match llc with
    | For_loop { index; from_; to_; _ } | Scan_loop { index; from_; to_; _ } ->
        (* The body sees the loop's binder; a scan's carried inits are outside it. *)
        let body_ienv = ienv_extend ienv index ~from_ ~to_ in
        map_stmt_children ~stmt:(loop_proc ~ienv:body_ienv) ~scalar:(loop_scalar ~ienv) llc
    | Tile_mma _ -> llc
    | _ -> map_stmt_children ~stmt:(loop_proc ~ienv) ~scalar:(loop_scalar ~ienv) llc
  and loop_read ~ienv (r : read) : read =
    match r with
    | Read_local_scope ({ id; body; _ } as scope) -> (
        (* Recurse into the body first so inner reductions are handled, then rewrite this scope.
           Under a rounding, a guarded gather ([Where]) or narrowing gather cannot replace the scope
           directly: keep the scope with its vocabulary loop replaced by [Set_local]. *)
        let body = loop_proc ~ienv body in
        match try_rewrite_local_scope ~ienv id body with
        | None -> Read_local_scope { scope with body }
        | Some gather -> Read_local_scope { scope with body = accum_scope_body id gather })
    | _ ->
        map_read_children ~stmt:(loop_proc ~ienv) ~scalar:(loop_scalar ~ienv)
          ~read:(loop_read ~ienv) r
  and loop_scalar ~ienv (llsc : scalar_t) : scalar_t =
    match llsc with
    | Local_scope ({ id; body; _ } as scope) -> (
        (* Recurse into the body first so inner reductions are handled, then rewrite this scope
           while keeping its accumulator shape (see [accum_scope_body]). *)
        let body = loop_proc ~ienv body in
        match try_rewrite_local_scope ~ienv id body with
        | None -> Local_scope { scope with body }
        | Some gather -> Local_scope { scope with body = accum_scope_body id gather })
    | _ ->
        map_scalar_children ~stmt:(loop_proc ~ienv) ~scalar:(loop_scalar ~ienv)
          ~read:(loop_read ~ienv) llsc
  in
  loop_proc ~ienv:(ienv_of_static_indices static_indices) llc

(* Phase B v1 execution anchoring (interval-analysis proposal, binding constraint 3): every tensor
   node written by compiled code has its bounds candidate pinned to top at lowering time, BEFORE any
   interval consultation, so guard folds only ever rely on host-initialized, never-device-written
   data -- sidestepping the writer-runs-never/-later/-repeatedly hazards and read-modify-write
   cycles wholesale. Pinning a node whose bounds a previously-compiled reader already settled (to a
   non-top interval) raises, as required: that reader's generated code discharged an in-range guard
   the new writer could invalidate. Walks the unoptimized code so writes that later become virtual
   are included (conservative). *)
let rec pin_device_written_bounds (llc : t) : unit =
  Option.iter (direct_write llc) ~f:(Tn.pin_bounds_top ~what:"compiled device write");
  fold_stmt_children
    ~stmt:(fun () c -> pin_device_written_bounds c)
    ~scalar:(fun () s -> pin_scalar_written_bounds s)
    ~init:() llc

and pin_scalar_written_bounds (llsc : scalar_t) : unit =
  fold_scalar_children
    ~stmt:(fun () c -> pin_device_written_bounds c)
    ~scalar:(fun () s -> pin_scalar_written_bounds s)
    ~init:() llsc

(* The [inline_complex_computations] read-modify-write exemption over access records: a read at its
   enclosing statement's write position (same {!same_position} map as the write the read is
   subordinate to — [a_stmt_write] — whichever nodes are involved) is a self-read of the statement's
   own store, not a visit — exactly the reads the retired concrete tracer never recorded. A dynamic
   coordinate is a position only when read and write share it: a gather inside a static write, a
   static read inside a scatter, or a gather of another runtime row than the scatter's records no
   [a_stmt_write], and is never exempt (gh-ocannl-1244). Statement subordination, not program-path
   matching: an [If] condition's read shares its path with the guarded body's write but executes
   before it, so it is never exempt. Shared by {!reads_covered_query} and {!read_multiplicity_query}
   — but the two consumers read it differently (gh-ocannl-618): for per-cell visit counting the
   exemption is always right (the statement's own store is not a visit), while for the routine
   INTERFACE it is not a coverage fact — the cells an exempt read touches still carry their incoming
   values unless a prior write definitely covers them, so the coverage query reports
   exemption-dependent coverage as its own verdict rather than folding it into [`Covered]. *)
let rmw_exempt ~statics_set (r : _ Affine.access) =
  (virtualize_settings ()).inline_complex_computations
  && Option.exists r.Affine.a_stmt_write ~f:(fun w ->
      (* [a_stmt_write] is recorded only where the read's dynamic coordinate agrees with the write's
         ({!stmt_write_for_read}), so a dynamic read's own slot is the agreed row on both sides — a
         placeholder in each map, compared by neither. *)
      same_position ?dyn_axis:r.a_dyn_axis ~statics_set w r.a_map)

(* Whether every [If] guard enclosing [write] also encloses [read]: the write's path prefix up to
   its LAST [Body] component is a prefix of the read's path, so whenever the read executes, every
   guard admitting the write held (review round 8). Positional before-ness is the coverage query's
   separate job. *)
let write_guards_dominate ~(write : Tn.t Affine.access) ~(read : Tn.t Affine.access) : bool =
  match
    List.foldi write.Affine.a_path ~init:None ~f:(fun i acc comp ->
        match comp with Affine.Body -> Some i | _ -> acc)
  with
  | None -> true
  | Some i ->
      let prefix = List.take write.Affine.a_path (i + 1) in
      List.is_prefix read.Affine.a_path ~prefix ~equal:Affine.equal_path_comp

(* gh-494 waypoint 2 / gh-554: the read-before-write fact of the retired concrete-index tracer (its
   [Recurrent] classification), computed as containment queries — every read covered by prior
   writes. The tracer's semantics is mirrored: [If] guards are taken (guarded writes count as
   assignments, as the tracer traced [If] bodies unconditionally); a read at the enclosing
   statement's write position is exempt ({!rmw_exempt}); and static symbols are universalized over
   their declared ranges — the query is exact where the tracer sampled (loops truncated at the
   retired [virtualize_max_tracing_dim], statics pinned to 0).

   [affine_accesses] is not exhaustive on [Staged_compilation] (opaque), so in its presence the
   verdicts describe the visible accesses only — the same blindness the tracer had: a write hidden
   in staged code makes the query decline coverage (pessimize — the safe direction), a hidden read
   is invisible to both analyses. A node without affine accesses is vacuously covered
   ([affine_accesses] and [trace_node_facts] walk the same tree, so such a node has no traced reads
   either). *)
let reads_covered_query ?(guards_dominate = false) (static_indices : Indexing.static_symbol list)
    (accs : Tn.t Affine.access list) :
    Tn.t -> [ `Covered | `Covered_rmw_exempt of string | `Unknown of string ] =
  let by_tn = Hashtbl.create (module Tn) in
  List.iter accs ~f:(fun a -> Hashtbl.add_multi by_tn ~key:a.Affine.a_tn ~data:a);
  let statics_set = Indexing.statics_set static_indices in
  let static_range = static_bounds static_indices in
  (* The three-way verdict is the gh-ocannl-618 split, decided in one pass: [`Covered] holds without
     leaning on the read-modify-write exemption; [`Covered_rmw_exempt] means the only uncovered
     reads are {!rmw_exempt} ones — covered for the tracer-mirroring placement and multiplicity
     consumers, NOT covered for the routine interface ([read_before_write]), where a same-position
     read is a genuine read-modify-write whose cells require their entry values unless a prior
     definite write covers them (review round 6 of the gh-610/611 PR established this reading for
     spliced reads; the raw-side split followed). A strictly-uncovered read dominates an
     exemption-dependent one. *)
  fun tn ->
    match Hashtbl.find by_tn tn with
    | None -> `Covered
    | Some accs ->
        let accs = List.rev accs in
        let writes = List.filter accs ~f:(fun a -> a.Affine.a_write) in
        let exempt_witness = ref None in
        let rec go = function
          | [] -> ( match !exempt_witness with None -> `Covered | Some w -> `Covered_rmw_exempt w)
          | r :: rest when r.Affine.a_write -> go rest
          | r :: rest -> (
              let writes =
                if guards_dominate then
                  List.filter writes ~f:(fun w ->
                      (not w.Affine.a_guarded) || write_guards_dominate ~write:w ~read:r)
                else writes
              in
              match
                Affine.read_covered_before ~static_range ~dims:(Lazy.force tn.Tn.dims) ~read:r
                  ~writes ()
              with
              | `Covered -> go rest
              | `Unknown w when rmw_exempt ~statics_set r ->
                  if Option.is_none !exempt_witness then exempt_witness := Some w;
                  go rest
              | `Unknown w -> `Unknown w)
        in
        go accs

(* gh-554: per-cell read multiplicity upper bound — the abstract replacement for the retired
   tracer's sampled per-cell visit counts ([Visits i > max_visits]). A read site's own per-cell
   contribution is bounded by {!Affine.fiber_cardinality_ub} over its loop box; sites that can touch
   a common cell ({!Affine.may_touch_same_cell}) can stack, so a cell's total is bounded by a site's
   own bound plus the bounds of every site overlapping it — maximized over sites. Exemptions mirror
   the tracer: reads at the enclosing statement's write position are skipped ({!rmw_exempt});
   dynamic reads are skipped like the tracer's defensive [Get_dynamic] arm (the construct postdates
   this analysis); guarded reads count (guards-taken). The bound over-approximates where the engine
   cannot prove per-site exactness or pairwise disjointness — erring toward materialization, the
   safe direction for the visit cap. *)
let read_multiplicity_query (static_indices : Indexing.static_symbol list)
    (accs : Tn.t Affine.access list) : Tn.t -> int =
  let statics_set = Indexing.statics_set static_indices in
  let static_range = static_bounds static_indices in
  let exempt = rmw_exempt ~statics_set in
  let reads_by_tn = Hashtbl.create (module Tn) in
  List.iter accs ~f:(fun a ->
      if (not a.Affine.a_write) && Option.is_none a.a_dyn_axis && not (exempt a) then
        Hashtbl.add_multi reads_by_tn ~key:a.a_tn ~data:a);
  fun tn ->
    match Hashtbl.find reads_by_tn tn with
    | None -> 0
    | Some sites ->
        let sites = Array.of_list sites in
        let bounds =
          Array.map sites ~f:(fun a ->
              let domain =
                List.map (Affine.Loop_chain.to_alist a.Affine.a_loops) ~f:(fun (s, (lo, hi)) ->
                    (s, hi - lo + 1))
              in
              match Affine.fiber_cardinality_ub ~domain a.a_map with `Exact n | `At_most n -> n)
        in
        Array.foldi sites ~init:0 ~f:(fun i acc a ->
            let total =
              Array.foldi sites ~init:bounds.(i) ~f:(fun j acc' b ->
                  if
                    j = i
                    || not
                         (Affine.may_touch_same_cell ~static_range ~dims:(Lazy.force tn.Tn.dims) a b)
                  then acc'
                  else acc' + bounds.(j))
            in
            max acc total)

(* An access under a dead loop ([to_ < from_]: the body never executes) never happens: drop it from
   the metric views, like the retired tracer, which never enumerated such loops — a dead write must
   not supply coverage and a dead read must not demand it or count as a visit. *)
let drop_dead_loop_accesses (accs : Tn.t Affine.access list) : Tn.t Affine.access list =
  List.filter accs ~f:(fun a -> Affine.loops_live a.Affine.a_loops)

(* The same convention for the effect rows of {!affine_relations}. *)
let drop_dead_loop_effects (effs : Tn.t Affine.statement_effect list) :
    Tn.t Affine.statement_effect list =
  List.filter effs ~f:(fun e -> Affine.loops_live e.Affine.e_loops)

(** gh-ocannl-616: whether every read of a node in this routine can be served from footprint-scoped
    scratch — a fresh routine-private node shaped like the READER's iteration box (one axis per
    enclosing loop the read's index vector mentions), filled by a prologue instantiating the node's
    stored template at the read's indices over that box — right after the producer's last top-level
    write for a local producer, ahead of the reader's statement for an inherited template — with the
    read rewritten to the scratch cell. The payload of [Footprint_cells] is the total scratch cell
    count over the read sites — equally the number of template instantiations the prologues perform
    — which the policy weighs against the node's element count: the footprint form is strictly
    cheaper than a full-domain materialization exactly when the readers touch a proper sub-image (a
    diagonal, a slice, a single cell read under a loop the index does not mention).

    A read qualifies when its index vector mentions only zero-based enclosing loops and static
    indices (the scratch box is those loops' box), it is unguarded and statically indexed (the
    prologue replays the instantiation over the whole box, unconditionally: a guard the read sits
    under — a symbolic-extent or clamped-window guard — could be what keeps an instance legal, the
    gh-651 lesson), and its top-level statement writes no node but the reader's own target: the
    prologue is hoisted ahead of that statement, so a write inside it — a shared-loop sibling —
    could be one the template depends on. A read inside the node's own setter statement is a
    read-modify-write self-read, part of the template rather than a read site. *)
type footprint_eligibility =
  | Footprint_cells of { cells : int; per_cell : int; readers : Set.M(Tn).t }
      (** [cells]: the scratch cells over the read sites — the instantiations the prologues perform,
          what the policy weighs against the node's element count; [per_cell]: those instantiations
          per distinct read cell, the sum over the sites of their read map's fiber cardinality (1
          for an injective site) — the same per-cell basis the inlined reading's multiplicity is on,
          so the two readings price alike; [readers]: the nodes the readers' statements write — what
          a template must not read, for a form whose prologue runs ahead of the reader rather than
          at the producer. *)
  | Not_footprintable of string
[@@deriving sexp_of]

(* A top-level statement's identity in an access path ({!Affine.stmt_head}): [None] is the routine's
   one statement when its root is not a sequence, ordered before every [Some] (gh-ocannl-1451). *)
module Stmt_key = struct
  type t = int option [@@deriving compare, sexp_of, hash]

  include Comparator.Make (struct
    type nonrec t = t

    let compare = compare
    let sexp_of_t = sexp_of_t
  end)
end

let footprint_eligibility_query (static_indices : Indexing.static_symbol list)
    (accs : Tn.t Affine.access list) (effs : Tn.t Affine.statement_effect list) :
    Tn.t -> footprint_eligibility =
  let statics_set = Indexing.statics_set static_indices in
  (* The top-level statements (indexed as the access paths index them) carrying any effect —
     [effectful] — and those carrying a LOCAL effect — [local_effects]: a [Set_local] between two of
     a producer's components is a snapshot hazard exactly like a tensor write there. Both are
     queries over the routine's relations (gh-ocannl-1016), which the caller passes with dead loops
     dropped: a dead loop has no effect, and a local write inside the producer's own statement is a
     hazard too — the template replays it from the local's state at the prologue, not from the value
     the materialized producer saw at each iteration. Only STATEMENT-level effects count: a
     [Local_scope] body's rows sit under its [Arg] path, and what such a body writes is either a
     tensor (a write access, counted by [writers_by_stmt] below) or a scope-private local no
     template outside the scope can read. *)
  let effectful, local_effects =
    let statement_level path = not (Affine.in_scope_body path) in
    let empty = Set.empty (module Stmt_key) in
    let from_writes =
      List.fold accs ~init:empty ~f:(fun eff (a : _ Affine.access) ->
          if a.a_write && statement_level a.a_path then Set.add eff (Affine.stmt_head a.a_path)
          else eff)
    in
    List.fold effs ~init:(from_writes, empty) ~f:(fun (eff, loc) (e : _ Affine.statement_effect) ->
        let s = Affine.stmt_head e.e_path in
        if not (statement_level e.e_path) then (eff, loc)
        else
          match e.e_kind with
          | Affine.Local_write _ | Affine.Local_declare _ -> (Set.add eff s, Set.add loc s)
          | Affine.Barrier | Affine.Staged | Affine.Mma -> (Set.add eff s, loc)
          (* A scope occurrence is no effect of its own (its body's rows are), and a merge-buffer or
             local read changes nothing. *)
          | Affine.Scope_body | Affine.Merge_read _ | Affine.Local_read _ -> (eff, loc))
  in
  let reads_by_tn = Hashtbl.create (module Tn) in
  let writes_by_tn = Hashtbl.create (module Tn) in
  let writers_by_stmt = Hashtbl.create (module Stmt_key) in
  List.iter accs ~f:(fun a ->
      if a.Affine.a_write then (
        Hashtbl.add_multi writes_by_tn ~key:a.a_tn ~data:a;
        Hashtbl.update writers_by_stmt (Affine.stmt_head a.a_path) ~f:(fun s ->
            Set.add (Option.value s ~default:(Set.empty (module Tn))) a.a_tn))
      else Hashtbl.add_multi reads_by_tn ~key:a.a_tn ~data:a);
  let symbols_of (idx : Indexing.axis_index) =
    match idx with
    | Indexing.Iterator s -> Ok [ s ]
    | Indexing.Affine { symbols; _ } -> Ok (List.map symbols ~f:snd)
    | Indexing.Fixed_idx _ -> Ok []
    | Indexing.Sub_axis -> Error "sub-axis index position"
    | Indexing.Concat _ -> Error "concatenated index position"
  in
  fun tn ->
    let own_writes = Hashtbl.find writes_by_tn tn |> Option.value ~default:[] in
    (* A read under a SCALAR gate — a [Where] arm, a gated binary operand ([a_gated]; [a_guarded] is
       the [If] statement) — short-circuits, while the prologue instantiates the template
       unconditionally over the whole box, where the gate may be exactly what kept an instance in
       range. Node-wide: any gated read of the node declines it, a self-read inside the producer's
       own statement included. *)
    let gated_node =
      Hashtbl.find reads_by_tn tn |> Option.value ~default:[]
      |> List.exists ~f:(fun (a : _ Affine.access) -> a.a_gated)
    in
    (* The prologue of a LOCAL producer runs right after the producer's last top-level statement —
       the position the materialized producer would have run at, so the scratch snapshots exactly
       what its buffer would have held — which a reader placed earlier could not see. *)
    (* [None] when the producer writes nothing here -- distinct from a headless statement's [None]
       key, which is a statement like any other (the routine's only one). *)
    let own_span =
      match List.map own_writes ~f:(fun w -> Affine.stmt_head w.Affine.a_path) with
      | [] -> None
      | h :: rest ->
          Some
            (List.fold rest ~init:(h, h) ~f:(fun (lo, hi) s ->
                 ( (if Stmt_key.compare s lo < 0 then s else lo),
                   if Stmt_key.compare s hi > 0 then s else hi )))
    in
    (* Between the producer's first and last top-level write statements, inclusive, every statement
       either writes exactly the producer or has no effect at all: the prologue replays every stored
       component after the last write, so anything mutated in that span — a shared loop's sibling
       write after the producer, a tensor or a LOCAL written between two accumulating components —
       would reach components the materialized execution ran before the mutation. *)
    let producer_span_clean =
      match own_span with
      | None -> true
      | Some (own_first, own_last) ->
          Set.for_all effectful ~f:(fun s ->
              Stmt_key.compare s own_first < 0
              || Stmt_key.compare s own_last > 0
              || (not (Set.mem local_effects s))
                 && Set.equal
                      (Hashtbl.find writers_by_stmt s
                      |> Option.value ~default:(Set.empty (module Tn)))
                      (Set.singleton (module Tn) tn))
    in
    let site (a : _ Affine.access) =
      if List.exists own_writes ~f:(fun w -> Affine.same_statement w.Affine.a_path a.a_path) then
        Ok (0, 0, Set.empty (module Tn))
      else if Option.is_some a.a_dyn_axis then Error "dynamically indexed read"
      else if a.a_guarded then Error "guarded read"
      else if gated_node then Error "read under a scalar gate"
      else if Set.mem local_effects (Affine.stmt_head a.a_path) then
        (* An inherited template's prologue runs ahead of the reader's statement: a local that
           statement writes before the read would be seen by the prologue as it was, by the inlined
           read as updated. *)
        Error "reader statement writes a local"
      else if
        Option.exists own_span ~f:(fun (_, own_last) ->
            Stmt_key.compare (Affine.stmt_head a.a_path) own_last <= 0)
      then Error "reader precedes the producer's last write"
      else if not producer_span_clean then
        Error "another node is written between the producer's first and last writes"
      else
        let writers =
          Hashtbl.find writers_by_stmt (Affine.stmt_head a.a_path)
          |> Option.value ~default:(Set.empty (module Tn))
        in
        if Set.length writers <> 1 || Set.mem writers tn then
          Error "reader statement writes more than its own target"
        else
          match Indexing.Index_vec.to_list a.a_map |> List.map ~f:symbols_of |> Result.all with
          | Error _ as e -> e
          | Ok syms ->
              let syms =
                List.concat syms
                |> List.filter ~f:(fun s -> not (Set.mem statics_set s))
                |> Set.of_list (module Indexing.Symbol)
              in
              let fiber =
                let domain =
                  List.filter_map (Affine.Loop_chain.to_alist a.a_loops) ~f:(fun (s, (lo, hi)) ->
                      Option.some_if (Set.mem syms s) (s, hi - lo + 1))
                in
                match Affine.fiber_cardinality ~domain a.a_map with `Exact f | `At_least f -> f
              in
              Result.map ~f:(fun cells -> (cells, fiber, writers))
              @@ Set.fold_result syms ~init:1 ~f:(fun cells s ->
                  match Affine.Loop_chain.find a.a_loops s with
                  | Some (0, hi) -> Ok (cells * (hi + 1))
                  | Some _ -> Error "enclosing loop is not zero-based"
                  | None -> Error "index symbol bound by no enclosing loop")
    in
    match Hashtbl.find reads_by_tn tn with
    | None -> Not_footprintable "no read of the node"
    | Some sites -> (
        match
          List.fold_result sites
            ~init:(0, 0, Set.empty (module Tn))
            ~f:(fun (cells, per_cell, readers) a ->
              Result.map (site a) ~f:(fun (c, f, w) ->
                  (cells + c, per_cell + f, Set.union readers w)))
        with
        | Ok (0, _, _) -> Not_footprintable "only read-modify-write self-reads"
        | Ok (cells, per_cell, readers) -> Footprint_cells { cells; per_cell; readers }
        | Error reason -> Not_footprintable reason)

(* gh-ocannl-616, the gh-573 corner: the facts the caps consult about a LOCAL producer, read off a
   stored template instead — a node an earlier routine of the lineage committed [Virtual] has no
   setter in this routine, so [trace_node_facts] recorded none. The reduction extent is the same
   fiber cardinality the tracer computes at a setter (the product of the widths of the template's
   loops the setter's index vector does not mention), and complexity the same [is_complex_comp]. *)
let template_facts (traced_store : traced_store) ~self (at : Indexing.Index_vec.t option) (body : t)
    : int * bool =
  let is_scalar_constexpr tn =
    Option.exists (Map.find traced_store tn) ~f:(fun t -> t.is_scalar_constexpr)
  in
  let is_accessing tn = Option.exists (Map.find traced_store tn) ~f:(fun t -> t.is_accessing) in
  let is_complex tn = Option.exists (Map.find traced_store tn) ~f:(fun t -> t.is_complex) in
  fold_statement_positions ~init:(1, false) body ~statement:(fun ctx (extent, complex) stmt ->
      match stmt with
      | Set { tn; idcs; llsc; _ } when Tn.equal tn self -> (
          match at with
          | Some at when not ([%equal: Indexing.Index_vec.t] at idcs) ->
              Access_fold.Continue (extent, complex)
          | _ ->
              let ranges =
                List.fold (List.rev ctx.loops)
                  ~init:(Map.empty (module Indexing.Symbol))
                  ~f:(fun acc (b : Access_fold.binder) ->
                    Map.set acc ~key:b.index ~data:(b.to_ - b.from_ + 1))
              in
              let extent =
                match Affine.fiber_cardinality ~domain:(Map.to_alist ranges) idcs with
                | `Exact n | `At_least n -> max extent n
              in
              Access_fold.Continue
                ( extent,
                  complex || is_complex_comp ~is_scalar_constexpr ~is_accessing ~is_complex llsc ))
      | _ -> Access_fold.Continue (extent, complex))

(* gh-ocannl-616: the materialized nodes a stored template reads once instantiated — its own reads,
   through the templates of the virtual nodes it reads (spliced at instantiation). What a consumer
   routine's footprint prologue, which runs ahead of the reader's statement, must not find written
   by that statement. *)
let template_leaves (optim_ctx : optimize_ctx) (tn : Tn.t) : Set.M(Tnode).t =
  let plc = optim_ctx.placements in
  (* The body's live reads (gh-ocannl-1016: the read accesses of its relations — gated operands
     included, discarded projection operands and dead loops not), minus [self]'s own. *)
  let reads ~self body =
    List.fold (affine_accesses body)
      ~init:(Set.empty (module Tnode))
      ~f:(fun acc (a : _ Affine.access) ->
        if a.a_write || Tn.equal a.a_tn self || not (Affine.loops_live a.a_loops) then acc
        else Set.add acc a.a_tn)
  in
  let visited = Hash_set.create (module Tnode) in
  let rec go acc tn =
    if Hash_set.mem visited tn then acc
    else (
      Hash_set.add visited tn;
      match Map.find optim_ctx.computations tn with
      | None -> Set.add acc tn
      | Some comps ->
          List.fold comps ~init:acc ~f:(fun acc (_, body) ->
              Set.fold (reads ~self:tn body) ~init:acc ~f:(fun acc p ->
                  if Tn.Placements.known_virtual plc p then go acc p else Set.add acc p)))
  in
  go (Set.empty (module Tnode)) tn

(* gh-ocannl-1777: each node's first buffer access in [llc], in {!iter_buffer_accesses}' walk order
   (a statement's write before its reads), numbered from 0 -- a key the program fixes. A node's uid
   is fixed by when it was built: the same program built in another order (hand-built IR, or
   independent subterms constructed in a different sequence) would otherwise hand its equal-cost
   decisions to whichever node happened to be built first. *)
let first_access_positions (llc : t) : (Tn.t, int) Hashtbl.t =
  let first = Hashtbl.create (module Tnode) in
  iter_buffer_accesses llc
    ~on_opaque:(fun () -> ())
    ~touch:(fun tn ->
      if not (Hashtbl.mem first tn) then Hashtbl.set first ~key:tn ~data:(Hashtbl.length first));
  first

(* Program order over [first_access_positions]: nodes the code touches in access order, then the
   rest. A flip candidate is a node the raw code writes, or a footprint-scoped node it reads, so it
   has a position; the identity fallback only keeps the order total for anything else -- two store
   entries the code never accesses, which it lists in the order they were created in
   (gh-ocannl-1974: nothing in the program orders them). Not by label: labels are display, not
   identity (gh-ocannl-1783). *)
let compare_program_order positions a b =
  match (Hashtbl.find positions a, Hashtbl.find positions b) with
  | Some pa, Some pb -> Int.compare pa pb
  | Some _, None -> -1
  | None, Some _ -> 1
  | None, None -> Tn.compare a b

(* gh-ocannl-2051: the layout planners' input order -- program order over the routine's RAW code,
   which every schedule-transform copy inherits, so every record the scorer or the allocator lays
   out derives the same order (see the interface). *)
let layout_order (o : optimized) =
  let positions = first_access_positions o.source in
  compare_program_order positions

(* gh-ocannl-1011: the symbols and scope ids pricing mints. Negative, so never one the counters
   generated code is numbered by ([Indexing.get_symbol], [get_scope]) hands out, and never reset, so
   no two pricing instantiations share one. *)
let pricing_counter = ref 0

let pricing_symbol () =
  Int.decr pricing_counter;
  Indexing.Symbol !pricing_counter

let pricing_scope tn =
  Int.decr pricing_counter;
  { tn; scope_id = !pricing_counter }

(* A guarded update still visits every retained iteration. Divide the remaining budget down the nest
   so its inclusive loop widths and their product cannot overflow. *)
let rec replay_exceeds_reduction_cap budget = function
  | For_loop { from_; to_; body; _ } when from_ <= to_ ->
      let span = Int64.(of_int to_ - of_int from_) in
      let budget =
        if Int64.compare span (Int64.of_int budget) >= 0 then 0
        else budget / (Int64.to_int_exn span + 1)
      in
      replay_exceeds_reduction_cap budget body
  | Seq (a, b) -> replay_exceeds_reduction_cap budget a || replay_exceeds_reduction_cap budget b
  | Set_local _ -> budget = 0
  | _ -> false

(* gh-ocannl-2371: price a single, unconditional affine scatter with at most a whole-node
   initialization before it. Replays of a producer overwritten later can preserve an earlier value
   in a captured consumer, so leave multiple writes to the ordinary placement policy. A dummy setter
   gives the real binder the same write map and loop box without making a template or depending on
   which operands the placement walk will inline. *)
let affine_replay_cap_query ~static_indices ~live_accesses (accesses : Tn.t Affine.access list) =
  let ordinary_scatter (a : _ Affine.access) =
    a.a_write && (not a.a_whole) && (not a.a_vec_last) && Option.is_none a.a_dyn_axis
    && (not a.a_guarded)
    && List.for_all a.a_path ~f:(function Affine.Stmt _ | Write -> true | _ -> false)
    && Indexing.Index_vec.exists a.a_map ~f:(function
      | Indexing.Affine { symbols = _ :: _ :: _; _ } -> true
      | _ -> false)
  in
  let candidates = Hash_set.create (module Tnode) in
  List.iter accesses ~f:(fun a -> if ordinary_scatter a then Hash_set.add candidates a.a_tn);
  let sites =
    lazy
      (List.fold (Lazy.force live_accesses)
         ~init:(Hashtbl.create (module Tnode))
         ~f:(fun sites (a : _ Affine.access) ->
           if Hash_set.mem candidates a.a_tn then Hashtbl.add_multi sites ~key:a.a_tn ~data:a;
           sites))
  in
  let before (a : _ Affine.access) (b : _ Affine.access) =
    List.compare Affine.compare_path_comp a.a_path b.a_path < 0
  in
  let price ~cap ~reads tn (write : _ Affine.access) =
    let range s =
      match Affine.Loop_chain.find write.a_loops s with Some (lo, hi) -> hi - lo + 1 | None -> 1
    in
    Indexing.Index_vec.affine_injective ~symbol_range:range write.a_map
    &&
    let body =
      List.fold_right
        (Affine.Loop_chain.to_alist write.a_loops)
        ~init:(Set { tn; idcs = write.a_map; llsc = Constant 1.; debug = "" })
        ~f:(fun (index, (from_, to_)) body -> For_loop { index; from_; to_; body; axis = Serial })
    in
    let placements = Tn.Placements.create () in
    List.exists reads ~f:(fun (read : _ Affine.access) ->
        Option.is_none read.a_dyn_axis
        && (not
              (Option.equal Int.equal (Affine.stmt_head write.a_path) (Affine.stmt_head read.a_path)))
        && before write read
        &&
        match
          instantiate_computations ~fresh_symbol:pricing_symbol ~placements
            ~call_range:(Affine.Loop_chain.find read.a_loops)
            ~coverage_exempt:false ~id:(pricing_scope tn) tn
            [ (Some write.a_map, body) ]
            static_indices read.a_map
        with
        | Ok { body = replay; _ } -> replay_exceeds_reduction_cap cap replay
        | Error _ -> false)
  in
  fun ~cap tn ->
    Hash_set.mem candidates tn
    &&
    let writes, reads =
      List.partition_tf
        (Hashtbl.find_multi (Lazy.force sites) tn)
        ~f:(fun (a : _ Affine.access) -> a.a_write)
    in
    match List.partition_tf writes ~f:(fun a -> a.a_whole) with
    | [], [ write ] when ordinary_scatter write -> price ~cap ~reads tn write
    | [ init ], [ write ]
      when ordinary_scatter write
           && Affine.Loop_chain.is_empty init.a_loops
           && (not init.a_guarded) && before init write ->
        price ~cap ~reads tn write
    | _ -> false

let is_cap_provenance : Tn.provenance -> bool = function
  | Visit_cap | Inline_reduction_cap | Inline_fanin_cap -> true
  | Observed_reader_reads_local | Read_before_write | Scope_local | Surviving_read | Site _
  | Refined _ ->
      false

(* Total rather than defaulting through a wildcard, so a new cap has to say its key here. *)
let cap_provenance_setting : Tn.provenance -> string option = function
  | Visit_cap -> Some "virtualize_max_visits"
  | Inline_reduction_cap -> Some "virtualize_max_inline_reduction"
  | Inline_fanin_cap -> Some "virtualize_max_inline_fanin"
  | Observed_reader_reads_local | Read_before_write | Scope_local | Surviving_read | Site _
  | Refined _ ->
      None

(* Generic Tarjan strongly connected components over a node-keyed graph, returning components
   dependencies first. [roots] fixes the outer traversal order. *)
let tarjan_scc (type a) (module M : Hashtbl.Key.S with type t = a) ~(roots : a list)
    ~(iter_neighbors : a -> f:(a -> unit) -> unit) : a list list =
  let index = Hashtbl.create (module M) in
  let on_stack = Hash_set.create (module M) in
  let stack = ref [] and finished = ref [] in
  let rec visit node =
    let i = Hashtbl.length index in
    Hashtbl.set index ~key:node ~data:i;
    Hash_set.add on_stack node;
    stack := node :: !stack;
    let low = ref i in
    iter_neighbors node ~f:(fun next ->
        match Hashtbl.find index next with
        | None -> low := Int.min !low (visit next)
        | Some j -> if Hash_set.mem on_stack next then low := Int.min !low j);
    (if !low = i then
       let rec pop members =
         match !stack with
         | [] -> assert false
         | top :: rest ->
             stack := rest;
             Hash_set.remove on_stack top;
             if M.compare top node = 0 then top :: members else pop (top :: members)
       in
       finished := pop [] :: !finished);
    !low
  in
  List.iter roots ~f:(fun node -> if not (Hashtbl.mem index node) then ignore (visit node : int));
  List.rev !finished

(* gh-ocannl-2171: whether a test hits a fan-in tie or a narrower alternative is a grep of this
   line. *)
let log_fanin_alternatives ~entered ~groups tn ~alts ~fanin ~capped =
  (* gh-ocannl-2196: the inlined contributors an evaluation reads at several sites, with the most
     sites any one level reads each at (a materialized one counts once, however many sites read
     it). *)
  let multi =
    let rec go m c =
      let m =
        Map.fold c.sites ~init:m ~f:(fun ~key ~data m ->
            (* An iterated site reads every alternative: ranked above any count. *)
            let k =
              if Set.exists data ~f:(function Read_site.Iterated _ -> true | _ -> false) then
                Int.max_value
              else Set.length data
            in
            if k < 2 || not (entered key) then m
            else Map.update m key ~f:(function None -> k | Some k' -> max k k'))
      in
      List.fold c.selects ~init:m ~f:(fun m s -> List.fold s.arms ~init:m ~f:go)
    in
    List.fold groups ~init:(Map.empty (module Tnode)) ~f:(fun m g -> List.fold g ~init:m ~f:go)
  in
  (* gh-ocannl-2228: the most setters one read replays in sequence. *)
  let sequenced = List.fold groups ~init:1 ~f:(fun k g -> Int.max k (List.length g)) in
  if List.length alts > 1 || sequenced > 1 || not (Map.is_empty multi) then
    Stdio.eprintf "fan-in alternatives: %a keeps %d (own charge %d%s%s%s)\n%!" Tn.Debug_name.output
      (Tn.debug_name tn) (List.length alts) fanin
      (if capped then ", capped" else "")
      (if sequenced > 1 then Printf.sprintf ", sequenced setters %d" sequenced else "")
      (String.concat
         (List.map (Map.to_alist multi) ~f:(fun (q, k) ->
              if k = Int.max_value then
                Stdlib.Format.asprintf ", multi-site %a iterated" Tn.Debug_name.pp (Tn.debug_name q)
              else Stdlib.Format.asprintf ", multi-site %a x%d" Tn.Debug_name.pp (Tn.debug_name q) k)))

type placement_env = {
  optim_ctx : optimize_ctx;
  traced_store : traced_store;
  read_multiplicity : (Tn.t -> int) Lazy.t;
  footprint : (Tn.t -> footprint_eligibility) Lazy.t;
  footprint_scoped : (Tn.t, Tn.provenance option) Hashtbl.t;
  tentative_constexpr : Tn.t Hash_set.t;
  max_visits : int;
  reduction_cap : int;
  footprint_on : bool;
}

(* Unboxed stage tokens enforcing the placement stage order at compile time.

   Stage 1 ([decide_per_node_caps]) classifies local caps, explicit preferences, scalar constexprs,
   read-only inputs and read-before-write nodes.

   Stage 2 ([land_inherited_footprints]) requires [per_node_caps_done]: it checks explicit
   [footprint_scoped] entries recorded by stage 1; [template_facts] is strictly read-only on
   [traced_store].

   Stage 3 ([guard_transitive_fanin]) requires [inherited_footprints_done]: its graph boundary stops
   at nodes materialized or landed on cap-backed footprints by stage 1 and respects tentative
   constexprs and [footprint_scoped] entries. *)
type per_node_caps_done = Per_node_caps_done of placement_env [@@unboxed]
type inherited_footprints_done = Inherited_footprints_done of placement_env [@@unboxed]

let exceeds_reduction_cap env extent = env.reduction_cap >= 0 && extent > env.reduction_cap

let subject_to_visit_cap ~is_complex =
  is_complex || not (virtualize_settings ()).inline_simple_computations

let exceeds_visit_cap env tn = (Lazy.force env.read_multiplicity) tn > env.max_visits

(* gh-ocannl-1735: whether the per-node heuristics still have [tn] to decide -- an unspecified
   placement that is not a scalar constexpr awaiting its deferred commitment. *)
let placement_undecided env tn =
  Option.is_none (Tn.Placements.get env.optim_ctx.placements tn)
  && not (Hash_set.mem env.tentative_constexpr tn)

(* gh-ocannl-616: whether the footprint form is open to the node, and whether it beats a full
   materialization — fewer template instantiations and fewer scratch cells than the node has
   elements, the count comparison the caps' own verdict ("recompute is too expensive") reduces the
   profitability rule to: both forms pay the same per-instantiation cost. *)
let footprint_cells env tn =
  if env.footprint_on then
    match (Lazy.force env.footprint) tn with
    | Footprint_cells { cells; _ } -> Some cells
    | Not_footprintable _ -> None
  else None

(* An inherited node's prologue runs ahead of the reader's statement (there is no producer position
   to run at), so the reader's own write must not feed the template. *)
let inherited_readers_clear env tn =
  match (Lazy.force env.footprint) tn with
  | Footprint_cells { readers; _ } ->
      Set.is_empty (Set.inter readers (template_leaves env.optim_ctx tn))
  | Not_footprintable _ -> false

let footprint_profitable env tn =
  match footprint_cells env tn with Some c -> c < Tn.num_elems tn | None -> false

(* The cheaper landing spot of a cap (gh-ocannl-616): a LOCAL producer a cap would materialize whole
   is footprint-scoped instead when that is profitable — its placement is left undecided, so the
   virtualizer stores its template, and every read is served from scratch; the cap is remembered so
   a read the virtualizer cannot serve that way retracts to exactly the cap's materialization
   ([virtual_llc]). An inherited virtual node has no such retraction: its fallback is the inlining
   it would get anyway. *)
let land_on_cap env traced cap =
  let tn = traced.tn in
  if traced.has_assignment && footprint_profitable env tn then
    Hashtbl.set env.footprint_scoped ~key:tn ~data:(Some cap)
  else Tn.Placements.update env.optim_ctx.placements tn Never_virtual cap

(* task-73617488: one-hot selector producers are exempt from the heuristic caps. The ordinary
   [virtual_llc]/[cleanup_virtual_llc] path will inline them so that [rewrite_one_hot_reductions]
   can fire at default [max_visits = 1]. gh-555: an explicit [Inline] decision
   ([inline_preferences]) is the same kind of exemption, searchable. *)
let cap_exempt env traced =
  (traced.prefers_virtual_one_hot && not traced.has_non_one_hot_setter)
  || Hash_set.mem env.optim_ctx.inline_preferences traced.tn

(* Stage 1 of {!decide_placements}: per-node preferences, constexpr exemption, reduction and visit
   caps, read-only input classification, and read-before-write classification. *)
let decide_per_node_caps ~reads_covered ~affine_replay_cap
    ~(live_local : Tn.t -> [ `Unread | `Covered | `Uncovered ]) (env : placement_env) :
    per_node_caps_done =
  let plc = env.optim_ctx.placements in
  let reduction_capped = env.reduction_cap >= 0 in
  (* gh-ocannl-1620: a node an earlier routine of the lineage placed as routine-local scratch
     ([Local] is only ever that routine's finalization decision). It has no incoming contents, so
     every read the routine EVALUATES must be covered by the routine's own earlier writes, and the
     raw reads [trace_node_facts] and the raw coverage verdicts see include arms the emit walk never
     evaluates (gh-ocannl-1469): its rules judge [live_local] -- the reads of {!live_view} and their
     strict coverage -- instead. A read the routine's writes cover executes on this routine's
     scratch; one they do not is refused here, ahead of the [Local -> On_device] promotion the
     read-before-write rule would otherwise attempt (an inconsistent transition). *)
  let routine_local = routine_local plc in
  let refuse_uncovered_local tn =
    match live_local tn with
    | `Unread | `Covered -> ()
    | `Uncovered -> raise (Utils.User_error (inherited_local_read_rejection tn))
  in
  (* A committed observable writer has no placement fallback if its replay reaches a newly local
     buffer. Keep the whole routine on its existing policy when any such writer is present, since
     the replay cap runs before the transitive load analysis. *)
  let replay_cap_allowed =
    lazy
      (not
         (Map.exists env.traced_store ~f:(fun t ->
              t.has_assignment && Tn.is_observable t.tn && Tn.Placements.known_virtual plc t.tn)))
  in
  Per_node_caps_done
    {
      env with
      traced_store =
        Map.fold env.traced_store ~init:env.traced_store ~f:(fun ~key:tn ~data:traced store ->
            (* Exemption-dependent coverage ([`Covered_rmw_exempt]) is NOT coverage here
               (gh-ocannl-793): its uncovered read is a statement reading its own store position
               before anything in the routine wrote it, i.e. the value the previous invocation left.
               Lowering emits that only from an accumulation that does not initialize -- [=:]
               reading its own lhs, [=+] and the other operators without the [=:] prefix -- since
               the initializing [=:+] family lowers to a plain store when injective and behind a
               neutral fill otherwise. Such a node is read-before-write, persistent state like an
               SGD momentum buffer, and virtualizing it would leave the read nothing to inline. *)
            let covered =
              lazy
                (match (Lazy.force reads_covered) tn with
                | `Covered -> true
                | `Covered_rmw_exempt _ | `Unknown _ -> false)
            in
            (* gh-ocannl-616: the explicit request for the footprint form, ahead of the caps — an
               undecided local producer, or an inherited virtual node with a stored template. The
               request exempts the node from the caps whether or not the form can serve its reads:
               where it cannot ([footprint_cells] declines, or an inherited template reads a
               reader's target), the node falls through to ordinary inlining, as
               [Context.decide_footprint] promises. *)
            let footprint_preferred =
              env.footprint_on
              && Hash_set.mem env.optim_ctx.footprint_preferences tn
              && (Option.is_none (Tn.Placements.get plc tn)
                 || (Tn.Placements.known_virtual plc tn && Map.mem env.optim_ctx.computations tn))
            in
            if
              footprint_preferred
              && Option.is_some (footprint_cells env tn)
              && (traced.has_assignment || inherited_readers_clear env tn)
            then Hashtbl.set env.footprint_scoped ~key:tn ~data:None;
            let cap_exempt = cap_exempt env traced || footprint_preferred in
            (* gh-ocannl-1735: a constant scalar is PREFERRED virtual here, not committed. It is
               exempt from the heuristic caps below (and from the fan-in guard) exactly as a
               committed node would be, but it stays undecided through [virtual_llc], so a
               store-time or consumption-time refusal declines to materialization through the
               ordinary path instead of meeting a commitment it cannot retract ("already virtual").
               The coverage rule still applies: a preference does not bypass legality.
               [specialize_proc] commits the survivors [40:scalar-constexpr] once the walk has asked
               every site. A node already committed [Virtual] (by declared intent or an earlier
               routine) needs no commitment. *)
            if
              (virtualize_settings ()).inline_scalar_constexprs && traced.is_scalar_constexpr
              && (not (Tn.Placements.known_non_virtual plc tn))
              && not (Tn.Placements.known_virtual plc tn)
            then Hash_set.add env.tentative_constexpr tn;
            (* Recompute-cost guard: inlining a computation replays its reduction loops (loops
               enclosing a setter without appearing in its indices) at every read site, and the cost
               multiplies through chains of virtual consumers -- reads of the consumers replay the
               producer's reduction too. Cap the tolerated extent. One-hot selector producers are
               exempt like for the visit cap: they must stay virtual so [rewrite_one_hot_reductions]
               can fire (the rewrite itself removes the recompute cost). *)
            if traced.read_by_other && placement_undecided env tn && not cap_exempt then
              if exceeds_reduction_cap env traced.inline_reduction_extent then
                land_on_cap env traced Inline_reduction_cap
              else if
                reduction_capped && Lazy.force replay_cap_allowed
                && (Lazy.force affine_replay_cap) ~cap:env.reduction_cap tn
              then land_on_cap env traced Inline_reduction_cap;
            (* Visit cap (gh-554): the retired tracer's sampled per-cell counts, as an
               exact-or-upper cardinality bound; an uncovered read (the tracer's [Recurrent]) also
               trips the cap. *)
            if
              subject_to_visit_cap ~is_complex:traced.is_complex
              && placement_undecided env tn && not cap_exempt
            then
              (* An uncovered read is an input's, whose buffer carries entry values no scratch can
                 serve; only the multiplicity half of the cap has the footprint landing spot. *)
              if not (Lazy.force covered) then Tn.Placements.update plc tn Never_virtual Visit_cap
              else if exceeds_visit_cap env tn then land_on_cap env traced Visit_cap;
            let is_read_only_now = (not traced.zeroed_out) && not traced.has_assignment in
            if is_read_only_now then
              if
                (* The tensor node is read-only/recurrent for this computation, but maybe computed
                   or specified as virtual by another routine (in this compilation lineage).
                   However, if the placement is unspecified, we assume this will be the first
                   computation involving the tensor node. *)
                Tn.Placements.mode_is_unspecified plc tn
              then Tn.Placements.update plc tn On_device (Site "37:read-only-input")
              else if Tn.Placements.known_not_materialized plc tn then (
                if
                  (* A read-only node has no write to cover a read: any read the emitted code
                     evaluates is refused, and one only in a dead arm decides nothing
                     (gh-ocannl-1620). *)
                  routine_local tn
                then refuse_uncovered_local tn)
              else if Tn.Placements.known_non_virtual plc tn then
                Tn.Placements.update plc tn On_device (Site "35:read-only-shared");
            let read_only = if is_read_only_now then true else traced.read_only in
            (* We allow sharing virtual nodes across routines. A node with an uncovered read (read
               before write within this routine — the tracer's [Recurrent]) must own a device buffer
               whose prior contents are preserved: it is an input of the routine. *)
            let read_before_write =
              if routine_local tn then (
                refuse_uncovered_local tn;
                traced.read_before_write)
              else if (not (Tn.Placements.known_virtual plc tn)) && not (Lazy.force covered) then (
                Tn.Placements.update plc tn On_device Read_before_write;
                true)
              else traced.read_before_write
            in
            if
              Bool.equal read_only traced.read_only
              && Bool.equal read_before_write traced.read_before_write
            then store
            else Map.set store ~key:tn ~data:{ traced with read_only; read_before_write });
    }

(* Stage 2 of {!decide_placements}: inherited-footprint landing (gh-ocannl-616, the gh-573 corner).
   A node an earlier routine of the lineage committed [Virtual] has no setter here, so no cap can
   refuse its recompute — every read replays the stored template. Where the reads are footprintable
   and the caps' own thresholds, read off the template ([template_facts]) and this routine's reads,
   would have refused a local producer, the consumer lands the node on the footprint form itself.
   The reads stay inlined otherwise, and fall back to inlining if the virtualizer cannot serve a
   site — an inherited node has no materialization to retract to. The reduction and visit thresholds
   only: the fan-in guard below refuses local producers alone, and its accumulation for an inherited
   node is not consulted here. *)
let land_inherited_footprints (Per_node_caps_done env) : inherited_footprints_done =
  let plc = env.optim_ctx.placements in
  if env.footprint_on then
    Map.iter env.traced_store ~f:(fun traced ->
        let tn = traced.tn in
        if
          (not traced.has_assignment) && traced.read_by_other
          && (not (cap_exempt env traced))
          && Tn.Placements.known_virtual plc tn
          && (not (Hashtbl.mem env.footprint_scoped tn))
          && footprint_profitable env tn && inherited_readers_clear env tn
        then
          match Map.find env.optim_ctx.computations tn with
          | None -> ()
          | Some comps ->
              let extent, complex =
                List.fold comps ~init:(1, false) ~f:(fun (extent, complex) (at, body) ->
                    let e, c = template_facts env.traced_store ~self:tn at body in
                    (max extent e, complex || c))
              in
              let refused =
                exceeds_reduction_cap env extent
                || (subject_to_visit_cap ~is_complex:complex && exceeds_visit_cap env tn)
              in
              if refused then Hashtbl.set env.footprint_scoped ~key:tn ~data:None);
  Inherited_footprints_done env

(* Stage 3 of {!decide_placements}: transitive inline-fanin guard (gh-573) and observed-reader
   footprint guard (gh-ocannl-2325, gh-ocannl-2364).

   The per-node caps above cannot see chains. A running sum such as a transformer's residual stream
   has per-cell read multiplicity within the visit cap (its consumers' copy-position reads are
   read-modify-write-exempt) and no reduction loops, yet inlining it replays the entire prefix of
   the chain at every consumer — quadratic in depth. The per-evaluation cost that actually grows is
   the fan-in of the fully-inlined computation: the number of distinct materialized nodes it loads
   (the issue's triangular kernel signatures). Bottom-up over the setter-reads graph, a node still
   headed for inlining accumulates its virtual dependencies' fan-in sets; when the set outgrows the
   cap, the node is materialized (provenance 41 — a heuristic policy decision, [`Inline]-flippable
   like the other caps), which resets the fan-in of everything downstream: the chain materializes
   once per ~cap contributors instead of once per consumer. A read of one cell replays every setter
   whose write covers it, in program order -- an init and its read-modify-write updates -- so the
   setters are charged per write-overlap group ([setter_groups], gh-ocannl-2228): the union along a
   group, the maximum across groups, which write disjoint cells; tied maxima are unioned only for
   downstream expansion (Block/concat range-guarded setters, each component under an index-only
   guard no backend blends, one per group). Within a setter a value select is charged as the backend
   renders it (gh-ocannl-1775, {!resolve_charge} and {!resolve_alternatives} in [max_expansion]
   below): the union of its arms where it blends; where it short-circuits, the arm whose reads are
   the most AFTER transitive expansion (gh-ocannl-1874) -- an arm loading one virtual node can
   replay more than an arm loading three materialized ones; tied arms, like tied groups, are each a
   per-read charge and unioned downstream (gh-ocannl-2098). A dependency passes downstream its
   ALTERNATIVES, narrower groups and arms included, and a consumer is charged the maximum over them
   joined with its own loads (gh-ocannl-2128): a narrower arm can be the wider one once the
   consumer's loads overlap the other. The union of the tied maxima stays an alternative (a floor:
   no charge is below the one-set reading's), and the lists are bounded by
   {!max_fanin_alternatives}. A consumer reading a dependency at [k] distinct index sites in one
   evaluation runs [k] of its alternatives, and is charged the widest union of [k] of them,
   repetition allowed (gh-ocannl-2196, {!site_multiplicity}): [a[j] + a[j+dim]] over a concat costs
   both slices, while an arm re-reading a site its statement already read costs nothing more
   (gh-ocannl-2228).

   A cycle of nodes still headed for inlining (gh-ocannl-1962) has no bottom to start from: a node
   with several setters can read, in one of them, a node reading the cells another of its setters
   wrote ([a] over its first half, [b] from it, [a]'s second half from [b]), every read covered. So
   the graph is condensed first and walked dependencies first, and a strongly connected component is
   charged as one: its members share the union of what all their charges load from outside it,
   across groups and across select arms, because both "one group per read" and "one arm per
   evaluation" hold per cell, and a chain through a cycle evaluates several cells. The set is
   finished before any member lands, each member lands on its own eligibility, and nothing reads the
   traversal: a component's set is a commutative union over facts of the program and finished
   dependencies.

   The same load sets carry the observed-reader guard (gh-ocannl-2325, gh-ocannl-2364): an
   observable consumer whose charge loads a cap-backed footprint is materialized below. That guard
   is about host readback, not recompute cost, so the walk also runs with the cap disabled whenever
   a cap-backed footprint exists to be loaded and an observable consumer could be guarded, and the
   guard skips no cap exemption. *)
let guard_transitive_fanin ~blends_value_selects ~(program_position : (Tn.t, int) Hashtbl.t Lazy.t)
    (Inherited_footprints_done env) : traced_store =
  let plc = env.optim_ctx.placements in
  let fanin_cap_on = (virtualize_settings ()).max_inline_fanin >= 0 in
  let guard_eligible traced =
    traced.has_assignment && traced.read_by_other && placement_undecided env traced.tn
    && not (Hashtbl.mem env.footprint_scoped traced.tn)
  in
  if
    not
      (fanin_cap_on
      || Hashtbl.exists env.footprint_scoped ~f:Option.is_some
         && Map.exists env.traced_store ~f:(fun traced ->
             Tn.is_observable traced.tn && guard_eligible traced))
  then env.traced_store
  else
    (* The reads a stored computation replays when [inline_computation] inlines it: the one read
       collector ({!read_charge_of_proc}, gh-ocannl-1451) that [trace_node_facts] uses for this
       routine's own setters. Used for a dependency this routine only READS whose definition an
       earlier routine in the lineage committed [Virtual] — its traced entry here has no setters,
       but its computation will be replayed all the same. A node committed [Virtual] by an earlier
       routine: its stored components' reads stand in for setters this routine does not see, grouped
       by write overlap as [setter_groups] are (gh-ocannl-2228: a component's writes are its code's
       affine writes of the node; the earlier routine's static ranges are unknown here, so a static
       symbol is unbounded -- conservative), each group charged as one. Computed even when this
       routine sets the node too — a read replays the stored definition AND the local updates, and
       the local update's excluded self-read must not hide the prefix — so the inherited maximum
       unions with the local one. Only prior routines' components exist here: this routine's are
       stored later, by the virtualizer this pass feeds. In the scalar three-routine probe (store a
       virtual producer, store a select reading it, then copy the select), the consumer charges the
       select's stored replay: the storage walk has already expanded the producer inside its arm.
       The two-routine phase 1d fixture in [virtual_chain_fanin] reaches the inherited fold with the
       expanded reads. *)
    let inherited_memo = Hashtbl.create (module Tnode) in
    let inherited_groups tn =
      Hashtbl.find_or_add inherited_memo tn ~default:(fun () ->
          if not (Tn.Placements.known_virtual plc tn) then []
          else
            match Map.find env.optim_ctx.computations tn with
            | None -> []
            | Some comps ->
                let dims = Lazy.force tn.Tn.dims in
                (* Stored latest first ([instantiate_computations] replays them reversed). *)
                List.rev_map comps ~f:(fun (_, code) ->
                    let writes =
                      List.filter (affine_accesses code) ~f:(fun (a : _ Affine.access) ->
                          a.a_write && Tn.equal a.a_tn tn)
                    in
                    (writes, read_charge_of_proc ~self:tn code))
                |> write_overlap_groups ~touch:(fun w1 w2 ->
                    (* A component showing no write of the node cannot be placed: it overlaps. *)
                    List.is_empty w1 || List.is_empty w2
                    || List.exists w1 ~f:(fun a ->
                        List.exists w2 ~f:(fun b -> Affine.may_touch_same_cell ~dims a b))))
    in
    let setter_groups tn =
      match Map.find env.traced_store tn with Some traced -> traced.setter_groups | None -> []
    in
    let all_charges tn = List.concat (setter_groups tn @ inherited_groups tn) in
    (* Every node a charge can load, whichever way its selects go. *)
    let rec all_loads acc { loads; selects; sites = _ } =
      List.fold selects ~init:(Set.union acc loads) ~f:(fun acc { arms; _ } ->
          List.fold arms ~init:acc ~f:all_loads)
    in
    let charge_loads tn =
      List.fold (all_charges tn) ~init:(Set.empty (module Tnode)) ~f:all_loads
    in
    let footprint_has_cap tn =
      Option.exists (Hashtbl.find env.footprint_scoped tn) ~f:Option.is_some
    in
    (* A dependency already materialized contributes itself, and is not entered: expanding it could
       not change its decision (the cap only materializes), and the setter-reads graph of a whole
       step is cyclic through exactly such nodes — a parameter reads its gradient, which reads the
       activations that read the parameter (gh-ocannl-1777). The node's own set is still computed,
       as a root below. A cap-backed footprint (gh-ocannl-2325) is the same boundary: a reader loads
       its scratch or, if a stored template cannot refer to that scratch, the cap's whole buffer.
       Use the producer as the load identity for either. A footprint with no cap to retract to
       (inherited or explicitly preferred) can still inline, so keep expanding it. An otherwise
       undecided dependency expands as though it will be virtual, though inlining legality is only
       settled later ([check_and_store_virtual], inside the virtualizer this pass feeds) — an
       over-approximation erring toward materialization, the safe direction shared with the
       multiplicity bound; the opposite default would let a chain of undecided links through the cap
       on every first compile. A consumer spuriously materialized this way stays an [`Inline] flip
       candidate, the search's channel for undoing it. *)
    let entered p = not (Tn.Placements.known_non_virtual plc p || footprint_has_cap p) in
    (* Tarjan over the entered graph, as this pass found it: nothing lands until it is done. The
       components come out dependencies first. In program order, never the map's, whose iteration
       follows the nodes' uids: no decision reads the order, but the placements land in it. *)
    let roots =
      Map.keys env.traced_store
      |> List.sort ~compare:(compare_program_order (Lazy.force program_position))
    in
    let components =
      tarjan_scc
        (module Tnode)
        ~roots
        ~iter_neighbors:(fun tn ~f ->
          Set.iter (charge_loads tn) ~f:(fun p -> if entered p then f p))
    in
    (* Each node's alternatives (gh-ocannl-2128): the load sets one read of one of its cells can
       run, an antichain under inclusion ({!resolve_alternatives}). *)
    let memo : (Tn.t, Set.M(Tn).t list) Hashtbl.t = Hashtbl.create (module Tnode) in
    let expand ~inside acc p =
      if not (entered p) then [ Set.add acc p ]
      else if inside p then [ acc ]
      else List.map (Hashtbl.find_exn memo p) ~f:(Set.union acc)
    in
    let union_all = List.fold ~init:(Set.empty (module Tnode)) ~f:Set.union in
    (* Over the write-overlap groups (see [setter_groups]), each group's setters resolved in
       sequence ({!resolve_alternatives_from}: a read of one cell replays every setter of its group,
       gh-ocannl-2228) under the backend's reading of a select with every load expanded first, so a
       short-circuiting select is charged by its arms' expansions (gh-ocannl-1874): every group's
       alternatives, the narrower ones included, so a consumer is charged the maximum over them
       joined with its own loads (gh-ocannl-2128), and the equal widest -- across groups
       (gh-ocannl-2047) and across a short-circuiting select's tied arms (gh-ocannl-2098) -- whose
       union stays a floor of what goes downstream, so commuting independent setters or respelling a
       select cannot change it. The node's own charge stays per-read: the union of ties can be wider
       than any one of them. *)
    let max_expansion groups =
      (* An absent side contributes no loads to a local/inherited pair. *)
      List.fold groups
        ~init:(0, [ Set.empty (module Tnode) ], [ Set.empty (module Tnode) ])
        ~f:(fun (width, best, all) group ->
          let alts =
            List.fold group
              ~init:[ Set.empty (module Tnode) ]
              ~f:(fun init charge ->
                resolve_alternatives_from ~blends:blends_value_selects
                  ~expand:(expand ~inside:(fun _ -> false))
                  ~init charge)
          in
          let wide = widest_alternatives alts in
          let n = Set.length (List.hd_exn wide) in
          let width, best =
            if n > width then (n, wide)
            else if n = width then (width, wide @ best)
            else (width, best)
          in
          (width, best, alts @ all))
      |> fun (_, best, all) -> (best, all)
    in
    List.fold components ~init:env.traced_store ~f:(fun store members ->
        let s, fanin =
          match members with
          | [ tn ]
            when Option.is_none (Map.find env.traced_store tn)
                 && List.is_empty (inherited_groups tn) ->
              ([ Set.singleton (module Tnode) tn ], 1)
          | [ tn ] ->
              let local_best, local = max_expansion (setter_groups tn) in
              let inherited_best, inherited = max_expansion (inherited_groups tn) in
              (* A read replays one local group and one inherited group: the pairs' unions are the
                 alternatives, and the widest is this node's per-read charge, taken before the cap
                 merges any tail (a concat of nine single-source slices still costs 1). The union of
                 all tied contributors stays a floor downstream (gh-ocannl-2047, gh-ocannl-2098):
                 choosing one tied pair would reintroduce order dependence. *)
              let pairs =
                List.concat_map local ~f:(fun a -> List.map inherited ~f:(fun b -> Set.union a b))
              in
              let fanin = List.fold pairs ~init:0 ~f:(fun w s -> max w (Set.length s)) in
              let floor = union_all (local_best @ inherited_best) in
              let alts, capped = cap_alternatives (floor :: pairs) in
              if Utils.settings.log_level > 1 then
                log_fanin_alternatives ~entered
                  ~groups:(setter_groups tn @ inherited_groups tn)
                  tn ~alts ~fanin ~capped;
              (alts, fanin)
          | _ ->
              let members_set = Set.of_list (module Tnode) members in
              let s =
                List.fold members
                  ~init:(Set.empty (module Tnode))
                  ~f:(fun acc tn ->
                    Set.fold (charge_loads tn) ~init:acc ~f:(fun acc p ->
                        union_all (expand ~inside:(Set.mem members_set) acc p)))
              in
              ([ s ], Set.length s)
        in
        List.iter members ~f:(fun tn -> Hashtbl.set memo ~key:tn ~data:s);
        List.fold members ~init:store ~f:(fun store tn ->
            match Map.find store tn with
            | None -> store
            | Some traced ->
                let store =
                  if fanin_cap_on then
                    let inline_fanin = max 1 fanin in
                    if Int.equal inline_fanin traced.inline_fanin then store
                    else Map.set store ~key:tn ~data:{ traced with inline_fanin }
                  else store
                in
                if guard_eligible traced then
                  if
                    Tn.is_observable tn
                    && List.exists s ~f:(fun loads ->
                        Set.exists loads ~f:(fun p ->
                            footprint_has_cap p && not (Tn.is_observable p)))
                  then
                    (* A virtual reader would retract the footprint to a buffer lacking host
                       observation intent. Backend finalization may make it local or alias its
                       bytes. A materialized reader keeps its own observable buffer. This is a
                       readback verdict, not a heuristic cap: it holds with the fan-in cap disabled
                       and over an explicit [Inline] preference (gh-ocannl-2364), where the ordinary
                       path leaves the reader virtual over the cap's [Local] buffer and
                       [Context.observability] reports it [Unobservable_local]. It takes precedence
                       over the cap, whose provenance would offer an [`Inline] flip this verdict
                       then refuses. *)
                    Tn.Placements.update plc tn Never_virtual (Site "159:footprint-observed-reader")
                  else if
                    fanin_cap_on
                    && (not (cap_exempt env traced))
                    && fanin > (virtualize_settings ()).max_inline_fanin
                  then land_on_cap env traced Inline_fanin_cap;
                store))

let decide_placements ~blends_value_selects (optim_ctx : optimize_ctx) traced_store ~reads_covered
    ~read_multiplicity ~affine_replay_cap ~footprint
    ~(footprint_scoped : (Tn.t, Tn.provenance option) Hashtbl.t)
    ~(tentative_constexpr : Tn.t Hash_set.t)
    ~(live_local : Tn.t -> [ `Unread | `Covered | `Uncovered ])
    ~(program_position : (Tn.t, int) Hashtbl.t Lazy.t) : traced_store =
  let env =
    {
      optim_ctx;
      traced_store;
      read_multiplicity;
      footprint;
      footprint_scoped;
      tentative_constexpr;
      max_visits = (virtualize_settings ()).max_visits;
      reduction_cap = (virtualize_settings ()).max_inline_reduction;
      footprint_on = (virtualize_settings ()).footprint_materialization;
    }
  in
  (* Stage order is enforced by [per_node_caps_done] and [inherited_footprints_done] above. *)
  env
  |> decide_per_node_caps ~reads_covered ~affine_replay_cap ~live_local
  |> land_inherited_footprints
  |> guard_transitive_fanin ~blends_value_selects ~program_position

type recompute_pricer_fn =
  static_indices:Indexing.static_symbol list ->
  (Tnode.t -> (Tnode.Placements.t * (Indexing.Index_vec.t option * t) list, string) Result.t) ->
  Tnode.t ->
  int option

(* Purely persistent decision-independent facts of a lowered routine (ahrefs/ocannl#1000 Slice 2 /
   row Y5a): zero mutable fields and zero mutable tables; the bounded recompute-price memo lives
   beside it in {!price_memo} inside the abstract {!analysis} handle. *)
type analysis_facts = {
  an_llc : t;
  an_static_indices : Indexing.static_symbol list;
  an_traced_store : traced_store;
      (** Persistent decision-independent facts. [specialize_proc] starts directly from this map in
          O(1) and returns updated persistent maps per candidate. *)
  an_reverse_node_map : capture_candidate list Map.M(Indexing.Symbol).t;
  an_merge_node : Tnode.t option;
  an_reads_covered :
    (Tn.t -> [ `Covered | `Covered_rmw_exempt of string | `Unknown of string ]) Lazy.t;
  an_read_multiplicity : (Tn.t -> int) Lazy.t;
  an_affine_replay_cap : (cap:int -> Tn.t -> bool) Lazy.t;
  an_footprint : (Tn.t -> footprint_eligibility) Lazy.t;
      (** gh-ocannl-616: decision-independent like the other metrics — which reads the footprint
          form can serve is a property of the raw code's access relations; whether it is chosen is
          [decide_placements]'. *)
  an_live_reads : (Tn.t -> bool) Lazy.t;
  an_live_coverage :
    (Tn.t -> [ `Covered | `Covered_rmw_exempt of string | `Unknown of string ]) Lazy.t;
      (** gh-ocannl-1620: over {!live_view} — the code the emit walk evaluates — whether a node is
          read there, and whether this routine's own writes cover those reads strictly (a guarded
          write only where its guards dominate the read, as for spliced reads). Consulted only for
          routine-local scratch an earlier routine placed ([Local]), so the extra affine pass is
          paid only by routines that mention one. *)
}

type price_memo = {
  mutable pm_entries : (string * int option) list;
  mutable pm_pricer : recompute_pricer_fn option;
}

type analysis = { an_facts : analysis_facts; an_price_memo : price_memo }

(* gh-ocannl-1620: the nodes [code] reads, through the traversal [trace_node_facts] uses (dead loops
   and projections' discarded operands skipped, both [Where] arms and scope bodies visited) -- over
   {!live_view}, the reads the emit walk keeps. *)
let live_read_query (code : t) : Tn.t -> bool =
  let read = Hash_set.create (module Tnode) in
  let open Access_fold in
  let hooks =
    {
      (hooks ()) with
      scalar =
        (fun _ () sc ->
          (match sc with Get (tn, _) | Get_dynamic { tn; _ } -> Hash_set.add read tn | _ -> ());
          Continue ());
    }
  in
  fold ~policy:live ~hooks ~init:() code;
  Hash_set.mem read

(* Decision-independent analysis of a lowered routine (gh-555 step 1): the structural facts pass,
   the lazily-materialized affine metrics, and the written-bounds pinning — everything
   [specialize_proc] consumes that does not depend on the lineage's placement decisions. Computed
   once per routine; per-candidate compiles replay only [specialize_proc]. *)
let%diagn2_sexp analyze_proc (static_indices : Indexing.static_symbol list) (llc : t) : analysis =
  [%log "tracing"];
  pin_device_written_bounds llc;
  let traced_store, reverse_node_map, merge_node = trace_node_facts ~static_indices llc in
  (* The affine metrics are lazily-materialized views over the routine's access relations: only the
     facts the decisions actually consult get computed (gh-554). *)
  let rels = lazy (affine_relations llc) in
  let accs = lazy (drop_dead_loop_accesses (fst (Lazy.force rels))) in
  let live = lazy (live_view static_indices llc) in
  let live_accs = lazy (drop_dead_loop_accesses (affine_accesses (Lazy.force live))) in
  let an_facts =
    {
      an_llc = llc;
      an_static_indices = static_indices;
      an_traced_store = traced_store;
      an_reverse_node_map = reverse_node_map;
      an_merge_node = merge_node;
      an_footprint =
        lazy
          (footprint_eligibility_query static_indices (Lazy.force accs)
             (drop_dead_loop_effects (snd (Lazy.force rels))));
      an_reads_covered = lazy (reads_covered_query static_indices (Lazy.force accs));
      an_read_multiplicity = lazy (read_multiplicity_query static_indices (Lazy.force accs));
      an_affine_replay_cap =
        lazy (affine_replay_cap_query ~static_indices ~live_accesses:live_accs (Lazy.force accs));
      an_live_reads = lazy (live_read_query (Lazy.force live));
      an_live_coverage =
        lazy (reads_covered_query ~guards_dominate:true static_indices (Lazy.force live_accs));
    }
  in
  { an_facts; an_price_memo = { pm_entries = []; pm_pricer = None } }

let operand_read_precisions (opt : optimized) =
  let add ps p = if List.mem ps p ~equal:Ops.equal_prec then ps else p :: ps in
  let storage =
    Map.fold opt.traced_store ~init:[] ~f:(fun ~key ~data:_ ps ->
        add ps (Lazy.force key.Tn.storage_prec))
  in
  fold_read_roundings opt.llc ~init:storage ~f:(fun ps _ p -> add ps p)

(* gh-ocannl-1646: the replay half of the rule a stored template's scratch reads obey -- covered at
   replay or refused at replay, never silently uninitialized. A node an earlier routine of the
   lineage finalized [Local] ([known_non_virtual && known_not_materialized], the [routine_local] of
   {!decide_placements}: [Local] is only ever that finalization's decision) has no incoming
   contents, so every read of it the routine's EMITTED code evaluates must be strictly covered by
   the routine's own earlier writes -- however the read got there. [decide_placements] judges the
   raw reads ([live_local]); this judges the final code, which also holds the reads no raw position
   carried: an inherited template spliced at a read site (its operands need not be mentioned by the
   raw code at all, and [reconcile_traced_store] only books them), a footprint prologue, and the
   replays of a template this very routine stored ([carried_local_read] admits a covered read into a
   committed-virtual owner's template, whose later replays are judged here, in whichever routine
   they land).

   The judgment is [live_local]'s, over the final code: the reads {!live_view} keeps (dead loops
   dropped, a [Where] arm the emit walk decides dead elided -- a condition reading a buffer or a
   scope is never decided, so such an arm is judged live: a loud refusal at worst), and coverage
   strict as for spliced reads (a guarded write counts only where its guards dominate the read; the
   read-modify-write exemption is no initialization). Per node, like [live_local]: all the node's
   live reads are judged together. A pre-scan keeps routines that read no such node off the affine
   pass. *)
let refuse_uncovered_local_reads (plc : Tn.Placements.t)
    ~(static_indices : Indexing.static_symbol list) (llc : t) : unit =
  let local_reads code =
    let found = Hash_set.create (module Tnode) in
    let open Access_fold in
    let hooks =
      {
        (hooks ()) with
        scalar =
          (fun _ () sc ->
            (match sc with
            | (Get (tn, _) | Get_dynamic { tn; _ }) when routine_local plc tn ->
                Hash_set.add found tn
            | _ -> ());
            Continue ());
      }
    in
    fold ~policy:live ~hooks ~init:() code;
    found
  in
  if not (Hash_set.is_empty (local_reads llc)) then
    let live = live_view static_indices llc in
    let read = local_reads live in
    if not (Hash_set.is_empty read) then
      let covered =
        reads_covered_query ~guards_dominate:true static_indices
          (drop_dead_loop_accesses (affine_accesses live))
      in
      (* Report the first uncovered node the live program touches. *)
      let positions = first_access_positions live in
      Hash_set.to_list read
      |> List.sort ~compare:(compare_program_order positions)
      |> List.iter ~f:(fun tn ->
          match covered tn with
          | `Covered -> ()
          | `Covered_rmw_exempt _ | `Unknown _ ->
              raise (Utils.User_error (inherited_local_read_rejection tn)))

(* gh-610: reconcile the traced store with the FINAL optimized code. The traced store is the
   routine's node registry — the kernel parameter list ([C_syntax.compile_proc]), context allocation
   ([Backends.allocate_delta]) and the routine interface ([input_and_output_nodes]) all enumerate it
   — but [analyze_proc] builds it from the RAW code, and cross-routine inlining
   ([inline_computation] splicing a computation an earlier routine of the lineage committed
   [Virtual]) makes the final code diverge from the raw code in both directions. Three
   reconciliations, all against the final code (review round 1 of the gh-610/611 PR):

   - Nodes the raw code never mentions get fresh entries, or C-family codegen emits an identifier no
   parameter declares. A stored computation's setters target the virtual node itself, so splices
   only contribute reads and fresh entries are [read_only]; writes are handled all the same in case
   a future pass splices differently. - A spliced read of an ALREADY-TRACED node can invalidate the
   raw analysis' write-covers-reads conclusion, leaving the node output-only with its incoming value
   silently ignored. A read at a walk position before the node's first write is flipped to
   [read_before_write] directly (a raw pre-write read would already have set it via the coverage
   query); a read AFTER a write is NOT thereby covered — the write may touch only some cells or sit
   under a guard — so such reads are re-judged with the same per-cell machinery the raw pipeline
   uses, [reads_covered_query] over the final code's affine accesses (review round 2: syntactic
   priority is not coverage). The query is built lazily: routines without a
   read-after-write-of-a-traced-node pattern never pay for it. (Raw reads whose coverage is only
   read-modify-write-exempt need nothing here: [decide_placements] already made such nodes
   read-before-write and never virtual, gh-ocannl-793.) - Read-only entries whose node the final
   code never touches are dropped (an all-virtual routine's deferred-computation leaves): they would
   otherwise read back as phantom inputs, parameters, allocations and dependencies of a schedule
   that does not touch them. The prune is deliberately no wider than that genre: an entry recording
   a raw WRITE keeps its place even when no access survives — the vanished write is not splicing's
   doing (out-of-contract scope writes probed at the analysis level per gh-584, optimizer elisions),
   and the raw decision-level facts are the deliverable there. Committed-[Virtual] entries stay too
   — they are not interface material (no parameter, no allocation) but remain introspectable.

   Merge-buffer reads reconcile separately, via the return value: the result says whether the final
   code still reads the merge buffer, so the caller can drop a raw-declared [merge_node] whose read
   was deferred away (keeping it would make linking demand a transfer the schedule never consumes).
   A spliced merge read the routine does NOT declare raises instead: merge buffers hold the payload
   of the transfer preceding THIS routine's run, so deferring a merge read into a later routine
   changes which transfer it observes — that computation must not be shared across routines. *)
let reconcile_traced_store (plc : Tn.Placements.t) (traced_store : traced_store)
    ~(spliced_reads : Tnode.t Hash_set.t) ~(static_indices : Indexing.static_symbol list)
    ~(merge_node : Tnode.t option) (llc : t) : bool * Set.M(Tnode).t * traced_store =
  let accessed = Hash_set.create (module Tnode) in
  let written_seen = Hash_set.create (module Tnode) in
  let fresh_read = Hash_set.create (module Tnode) in
  let fresh_written = Hash_set.create (module Tnode) in
  let suspects = Hash_set.create (module Tnode) in
  let flipped_rbw = Hash_set.create (module Tnode) in
  let uses_merge = ref false in
  (* [live] is false under a dead loop ([to_ < from_]): a dead access still REGISTERS (renderers
     emit dead-loop bodies, so their identifiers need parameters, and its entry must survive the
     prune) but never executes, so it neither supplies coverage (a dead write does not enter
     [written_seen]) nor demands it (a dead read flips no flag), and a node mentioned only in dead
     code gets a flagless entry — registered for rendering, absent from the interface — mirroring
     the raw analysis and [drop_dead_loop_accesses] (review rounds 3-4). *)
  let read ~live tn =
    Hash_set.add accessed tn;
    match Map.find traced_store tn with
    | None -> if live then Hash_set.add fresh_read tn
    | Some traced ->
        (* Flag flips are gated PER NODE on [spliced_reads] — the nodes read inside inlined bodies
           (review rounds 6-7): splicing is what moves reads to positions the raw analysis never
           judged, so only those nodes get the strict coverage verdicts, while raw-positioned reads
           keep the raw verdicts, whose lenient contracts (rmw exemption, guards-taken) deliberately
           classify patterns whose initialization lives in an earlier routine of the program —
           routine-wide strictness broke real flows across the suite. [zeroed_out] counts as
           written: a [Zero_out]-only node (a [Fetch] of constant 0.) records no [has_assignment],
           yet a spliced read before it still needs the entry value. *)
        if
          live && Hash_set.mem spliced_reads tn
          && (traced.has_assignment || traced.zeroed_out)
          && (not traced.read_before_write)
          && not (Hash_set.mem flipped_rbw tn)
        then
          if not (Hash_set.mem written_seen tn) then Hash_set.add flipped_rbw tn
          else Hash_set.add suspects tn
  in
  let written ~live tn =
    Hash_set.add accessed tn;
    if live then (
      Hash_set.add written_seen tn;
      if not (Map.mem traced_store tn) then Hash_set.add fresh_written tn)
  in
  let open Access_fold in
  let policy =
    {
      discarded_operands = Skip;
      gated_operands = Visit;
      dead_loops = Visit;
      local_scopes = Visit;
      guards = Track;
      scan_implicit = Skip;
    }
  in
  let hooks =
    {
      (hooks ()) with
      after_statement =
        (fun ctx () stmt ->
          match stmt with
          | Zero_out tn | Set { tn; _ } | Set_dynamic { tn; _ } | Set_from_vec { tn; _ } ->
              written ~live:ctx.live tn
          | _ -> ());
      after_scalar =
        (fun ctx () sc ->
          let live = ctx.live in
          match sc with
          | Get_merge_buffer (source, _) ->
              (* Dead merge reads mirror the raw tracer's dead-body skip (review round 9): the read
                 never executes, so it neither validates against the declared merge node nor keeps
                 the declaration alive. The SOURCE deliberately does not enter [accessed] in either
                 case: the merge buffer is the parameter, and an ordinary traced entry for the
                 source would mint a duplicate buffer through
                 [C_syntax.compile_proc]/[allocate_delta] — the raw tracer records only [merge_node]
                 (review round 5). *)
              if live then (
                (match merge_node with
                | Some m when Tn.equal m source -> ()
                | _ ->
                    raise
                      (Utils.User_error
                         (Stdlib.Format.asprintf
                            "an inlined cross-routine computation reads the merge buffer of %a, \
                             which is not this routine's declared merge node: merge-buffer \
                             contents are transient to the routine receiving the transfer, so a \
                             computation reading them must not be deferred across routines. Mark \
                             the node computed from the merge buffer as materialized (e.g. via \
                             Train.set_materialized) in the routine that reads the transfer."
                            Tn.Debug_name.pp (Tn.debug_name source))));
                uses_merge := true)
          | Get (tn, _) | Get_dynamic { tn; _ } -> read ~live tn
          | _ -> ());
    }
  in
  fold ~policy ~hooks ~init:() llc;
  let final_accs = lazy (drop_dead_loop_accesses (affine_accesses llc)) in
  (* Reads that follow a write of their node in program order: whether the write actually covers
     them is a per-cell, guard-aware question, answered by the same query that judged the raw reads.
     Lazy so routines without the pattern skip the affine pass over the final code. *)
  (if not (Hash_set.is_empty suspects) then
     (* A guarded write may suppress [read_before_write] only for reads it DOMINATES: when the read
        executes, a same-guard write executed too, but a guard that can be false while the read
        still runs leaves the entry value required (review rounds 4 and 8; the query's own
        guards-taken contract stays for its placement-decision consumers). Guarded READS still
        demand coverage — conservative in the same direction. *)
     let covered =
       reads_covered_query ~guards_dominate:true static_indices (Lazy.force final_accs)
     in
     Hash_set.iter suspects ~f:(fun tn ->
         let traced = Map.find_exn traced_store tn in
         if (not traced.read_before_write) && not (Hash_set.mem flipped_rbw tn) then
           match covered tn with
           | `Covered -> ()
           | `Covered_rmw_exempt _ | `Unknown _ -> Hash_set.add flipped_rbw tn));
  let traced_store =
    Hash_set.fold flipped_rbw ~init:traced_store ~f:(fun store tn ->
        Map.change store tn
          ~f:(Option.map ~f:(fun traced -> { traced with read_before_write = true })))
  in
  let traced_store =
    Hash_set.fold fresh_written ~init:traced_store ~f:(fun store tn ->
        Map.update store tn ~f:(fun prev ->
            { (Option.value prev ~default:(default_traced_array tn)) with has_assignment = true }))
  in
  let traced_store =
    Hash_set.fold fresh_read ~init:traced_store ~f:(fun store tn ->
        Map.update store tn ~f:(fun prev ->
            let traced = Option.value prev ~default:(default_traced_array tn) in
            if traced.has_assignment || traced.zeroed_out then (
              Hash_set.add flipped_rbw tn;
              { traced with read_before_write = true })
            else { traced with read_only = true }))
  in
  (* A node mentioned ONLY in dead code still needs a registry entry (its identifier renders, so a
     parameter must declare it and the prune must not drop it) but no interface flags: it neither
     reads nor writes at runtime, and advertising either would create phantom dependencies for
     schedules that execute nothing (review round 4). *)
  let traced_store =
    Hash_set.fold accessed ~init:traced_store ~f:(fun store tn ->
        if Map.mem store tn then store
        else Map.add_exn store ~key:tn ~data:(default_traced_array tn))
  in
  let traced_store =
    Map.fold traced_store ~init:traced_store ~f:(fun ~key ~data store ->
        if
          (not (Hash_set.mem accessed key))
          && (not data.has_assignment) && (not data.zeroed_out)
          && not (Tn.Placements.known_virtual plc key)
        then Map.remove store key
        else store)
  in
  (!uses_merge, Set.of_list (module Tnode) (Hash_set.to_list flipped_rbw), traced_store)

(* gh-ocannl-633: a small constant's in-kernel initialization (the unrolled [Constant_fill] fetch)
   is the recipe virtualization inlines; once placement materializes the node, the initialization
   belongs to link time — [Host_inits] uploads the same values into each context — not to the
   kernel, where straight-line whole-node writes are rejected beside hardware-annotated loops
   ([validate_parallel]'s coverage rule) and re-execute on every run. Drop the writes and flip the
   traced facts to the read-only-input shape that above-threshold ndarray literals have, so I/O
   classification and buffer pooling treat both regimes identically.

   Conservative bail-outs keep the in-kernel init whenever: the node's placement is not a context
   buffer ([Local] scratch is fresh per launch, link uploads cannot reach it; [Virtual] definitions
   were already dissolved by cleanup), the node is padded (its init includes padding-region loops),
   or any write to the node is not a literal-constant store. Eligibility is the HOST-CONSTANT
   contract, [Tn.known_host_constant] — values declared forever equal to the registered host-init
   data — not the [Effectively_constant] intent: an explicitly materialized literal
   ([Train.set_materialized] flips the intent to [On_device]) keeps the [host_constant] marker
   (review of gh-ocannl-633, P2). The same contract is what makes any literal-constant write form
   droppable regardless of its indexing — every write such a node carries comes from its own fetch
   lowering and stores the registered values — which covers all three forms the lowering emits:
   unrolled fixed-index [Set]s ([Constant_fill]), loop-borne [Set]s (a broadcast [Constant]), and
   whole-node [Zero_out] ([Constant 0.]).

   Only constants the routine also READS convert: in-routine reads are what motivate materializing
   an operand beside its init, and every gh-633 face has them. A write-only constant — a literal
   that IS the routine's root, the [Train.forward_once]-then-print pattern — is an explicit "compute
   this constant into the context" request: converting it would optimize the routine to [Noop] and
   push observation onto the [Host_inits]/for-print-proxy fallbacks, churning behavior for no
   legality gain (no reads, so nothing races the annotated loops... the init alone can, but such a
   routine carries no hardware loops to race with).

   Walker conventions (gh-ocannl-630): the read scan descends operands exhaustively WITHOUT
   [Ops.binop_conditionality] dispatch — counting a projection's discarded read keeps a node
   un-converted, the status-quo direction, and a write-only constant read only by a discarded
   operand is not a real pattern; writes under dead loops need no special-casing — treating a dead
   write as candidate or disqualifier is sound either way (dropping dead code, or keeping live
   init). *)
let hosted_constant_inits_to_link_time (plc : Tn.Placements.t) (traced_store : traced_store)
    (llc : t) : t * traced_store =
  let candidates : (Tn.t, bool) Hashtbl.t = Hashtbl.create (module Tnode) in
  let reads = Hash_set.create (module Tnode) in
  let eligible tn =
    Tn.known_host_constant tn && Host_inits.mem tn && Option.is_none (Tn.get_padding tn)
  in
  let note_write tn ok =
    if eligible tn then
      Hashtbl.update candidates tn ~f:(function None -> ok | Some prev -> prev && ok)
  in
  let open Access_fold in
  let hooks =
    {
      (hooks ()) with
      after_scalar =
        (fun _ () sc ->
          match sc with Get (tn, _) | Get_dynamic { tn; _ } -> Hash_set.add reads tn | _ -> ());
      after_statement =
        (fun _ () stmt ->
          match stmt with
          | Zero_out tn -> note_write tn true
          | Set { tn; llsc; _ } -> note_write tn (match llsc with Constant _ -> true | _ -> false)
          | stmt -> Option.iter (direct_write stmt) ~f:(fun tn -> note_write tn false));
    }
  in
  fold ~policy:structural ~hooks ~init:() llc;
  let hosted =
    Hashtbl.fold candidates ~init:[] ~f:(fun ~key:tn ~data:ok acc ->
        if ok && Hash_set.mem reads tn && Tn.Placements.is_materialized_peek plc tn then tn :: acc
        else acc)
  in
  if List.is_empty hosted then (llc, traced_store)
  else
    let hosted = Set.of_list (module Tnode) hosted in
    let rec rewrite (c : t) : t =
      match c with
      | (Set { tn; _ } | Zero_out tn) when Set.mem hosted tn -> Noop
      | Tile_mma _ -> c
      | _ -> (
          (* Scalars only read, so they are kept as they are (a scan's inits too). *)
          match map_stmt_bodies ~stmt:rewrite c with
          | Seq (Noop, c) | Seq (c, Noop) -> c
          | For_loop { body = Noop; _ } | If { body = Noop; _ } -> Noop
          (* gh-ocannl-696: a scan's body loses the hosted writes like any loop body, but an emptied
             body still rotates, so the scan stays. *)
          | c -> c)
    in
    let llc = rewrite llc in
    let traced_store =
      Set.fold hosted ~init:traced_store ~f:(fun store tn ->
          Map.change store tn
            ~f:
              (Option.map ~f:(fun traced ->
                   {
                     traced with
                     has_assignment = false;
                     zeroed_out = false;
                     zero_initialized_by_code = false;
                     read_only = true;
                   })))
    in
    (llc, traced_store)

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
                         lane operand has fixed modulus %s > %d"
                        (where_str ~tn ~scope) (Ops.prec_string prec) lanes k_str lanes))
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
  Option.iter (lane_bounds_violation ?comp_prec llc) ~f:(fun msg -> invalid_arg (site ^ ": " ^ msg))

let guard_symbols (cond : scalar_t) =
  match cond with
  | Binop (_, (a, _), (b, _)) ->
      List.concat_map [ a; b ] ~f:(function
        | Embed_index idx -> Indexing.symbols_of_index idx
        | _ -> [])
  | _ -> []

(* Rebuilds a sunk loop nest in [order], placing each guard just inside the innermost loop it
   mentions (or above the chain if it mentions none). *)
let rebuild_sunk_nest order guards leaf =
  let position s =
    List.findi order ~f:(fun _ (s', _) -> Indexing.equal_symbol s s') |> Option.map ~f:fst
  in
  let placed = Array.create ~len:(List.length order + 1) [] in
  List.iter guards ~f:(fun ((cond, _) as g) ->
      let at =
        List.filter_map (guard_symbols cond) ~f:position
        |> List.max_elt ~compare:Int.compare
        |> Option.value_map ~default:0 ~f:(fun p -> p + 1)
      in
      placed.(at) <- g :: placed.(at));
  let wrap gs body = List.fold gs ~init:body ~f:(fun body cond -> If { cond; body }) in
  let rec build i = function
    | [] -> leaf
    | (index, to_) :: rest ->
        For_loop
          { index; from_ = 0; to_; body = wrap placed.(i + 1) (build (i + 1) rest); axis = Serial }
  in
  wrap placed.(0) (build 0 order)

module Affine_window_frame = struct
  type frame = {
    axis : int;
    offset : int;
    early : Indexing.symbol;
    late : Indexing.symbol;
    a : int;
    i : Indexing.symbol;
    imax : int;
    b : int;
    j : Indexing.symbol;
    jmax : int;
    a_step : int;
    b_step : int;
    descending : bool;
  }

  type binding = {
    frame : frame;
    qmax : int;
    lo : int;
    hi : int;
    owner : Indexing.symbol;
    step : Indexing.symbol;
    i_terms : (int * Indexing.symbol) list;
    i_offset : int;
    j_terms : (int * Indexing.symbol) list;
    j_offset : int;
  }
end

exception Affine_window_unsupported

type checked_index_arith = {
  iprec : Ops.prec;
  checked : int -> int;
  add : int -> int -> int;
  mul : int -> int -> int;
}

let make_checked_index_arith () : checked_index_arith =
  let iprec = Ops.index_prec () in
  let limit =
    if Ops.equal_prec iprec Ops.int32 then Int.of_int32_exn Int32.max_value else Int.max_value / 4
  in
  let checked n = if n < -limit || n > limit then raise Affine_window_unsupported else n in
  let add a b = checked (checked a + checked b) in
  let mul a b =
    let a = checked a and b = checked b in
    if a <> 0 && abs b > limit / abs a then raise Affine_window_unsupported;
    a * b
  in
  { iprec; checked; add; mul }

let classify_affine_window_frames ~(arith : checked_index_arith) ~dims ~all ~di ~max_residue_nests :
    Affine_window_frame.frame list =
  let sym_eq = Indexing.equal_symbol in
  let loop_position s =
    match List.findi all ~f:(fun _ (s', _) -> sym_eq s s') with
    | Some (pos, (_, n)) -> (pos, arith.checked n)
    | None -> raise Affine_window_unsupported
  in
  let pairs_rev, write_syms =
    Indexing.Index_vec.foldi di ~init:([], []) ~f:(fun axis (pairs, syms) -> function
      | Indexing.Iterator s -> (pairs, s :: syms)
      | Fixed_idx _ -> (pairs, syms)
      | Affine { symbols = [ (a, i) ]; offset } when a > 0 ->
          let _, imax = loop_position i in
          ignore (arith.add (arith.mul a imax) offset : int);
          ignore (arith.checked dims.(axis) : int);
          (pairs, i :: syms)
      | Affine { symbols = [ (a, i); (b, j) ]; offset } when a > 0 && b > 0 ->
          ((axis, (a, i), (b, j), offset) :: pairs, i :: j :: syms)
      | Affine _ | Sub_axis | Concat _ -> raise Affine_window_unsupported)
  in
  if List.contains_dup write_syms ~compare:Indexing.compare_symbol then
    raise Affine_window_unsupported;
  List.filter_map (List.rev pairs_rev) ~f:(fun (axis, (a, i), (b, j), offset) ->
      let pi, imax = loop_position i and pj, jmax = loop_position j in
      let (a, i, imax), (b, j, jmax) =
        if pi < pj then ((a, i, imax), (b, j, jmax)) else ((b, j, jmax), (a, i, imax))
      in
      let early = i and late = j in
      let g = Utils.gcd (arith.checked a) (arith.checked b) in
      ignore (arith.add (arith.mul a imax) (arith.mul b jmax) : int);
      ignore (arith.checked offset : int);
      ignore (arith.checked dims.(axis) : int);
      let na = a / g and nb = b / g in
      if imax < nb || jmax < na then None
      else
        (* Each residue tuple duplicates the body. Choose the shorter-scan frame first (ties to
           fewer residues), then refuse if its residue count exceeds the cap rather than falling
           back to a high-scan frame that turns a linear nest into a quadratic guard scan. The
           product across axes is capped separately below. *)
        let qa = jmax / na and qb = imax / nb in
        let (a, i, imax), (b, j, jmax), descending =
          if qa < qb || (qa = qb && na <= nb) then ((a, i, imax), (b, j, jmax), true)
          else ((b, j, jmax), (a, i, imax), false)
        in
        let a_step = a / g and b_step = b / g in
        if a_step > max_residue_nests then raise Affine_window_unsupported;
        Some
          {
            Affine_window_frame.axis;
            offset;
            early;
            late;
            a;
            i;
            imax;
            b;
            j;
            jmax;
            a_step;
            b_step;
            descending;
          })

let enumerate_affine_window_residues ~(arith : checked_index_arith) ~dims ~max_residue_nests
    (frames : Affine_window_frame.frame list) =
  ignore
    (List.fold frames ~init:1 ~f:(fun prod f ->
         if prod > max_residue_nests / f.Affine_window_frame.a_step then
           raise Affine_window_unsupported
         else prod * f.Affine_window_frame.a_step)
      : int);
  let axis_residues =
    List.map frames ~f:(fun f ->
        List.filter_map (List.range 0 f.Affine_window_frame.a_step) ~f:(fun r ->
            let qmax = (f.Affine_window_frame.jmax - r) / f.Affine_window_frame.a_step in
            (* The intervals [b_step*q, b_step*q+imax] overlap, so their union has no holes. Clip
               the owner loop to the physical destination before the peel moves its accumulator
               transfers outside the update guards. *)
            let phase_offset =
              arith.add (arith.mul f.Affine_window_frame.b r) f.Affine_window_frame.offset
            in
            let lo = max 0 (-fdiv_int phase_offset f.Affine_window_frame.a) in
            let hi =
              min
                (arith.add f.Affine_window_frame.imax (arith.mul f.Affine_window_frame.b_step qmax))
                (fdiv_int
                   (arith.add (dims.(f.Affine_window_frame.axis) - 1) (-phase_offset))
                   f.Affine_window_frame.a)
            in
            Option.some_if (lo <= hi) (f, r, qmax, lo, hi)))
  in
  List.fold_right axis_residues ~init:[ [] ] ~f:(fun rs acc ->
      List.concat_map rs ~f:(fun r -> List.map acc ~f:(fun rest -> r :: rest)))

let reparametrize_affine_window_phase ~(arith : checked_index_arith) ~dims ~all ~remaining
    ~single_phase ~is_write ~di ~guards ~llsc ~leaf combo : t =
  let sym_eq = Indexing.equal_symbol in
  let find loops s = List.Assoc.find loops s ~equal:sym_eq in
  let compare_index a b =
    (Binop (Ops.Cmple, (Embed_index a, arith.iprec), (Embed_index b, arith.iprec)), arith.iprec)
  in
  let bindings =
    List.map combo ~f:(fun (frame, r, qmax, lo, hi) ->
        let owner = Indexing.get_symbol () and step = Indexing.get_symbol () in
        let qdir, q0 = if frame.Affine_window_frame.descending then (-1, qmax) else (1, 0) in
        let i_terms = [ (1, owner); (-qdir * frame.Affine_window_frame.b_step, step) ] in
        let i_offset = arith.add lo (-arith.mul frame.Affine_window_frame.b_step q0) in
        let j_terms = [ (qdir * frame.Affine_window_frame.a_step, step) ] in
        let j_offset = arith.add r (arith.mul frame.Affine_window_frame.a_step q0) in
        {
          Affine_window_frame.frame;
          qmax;
          lo;
          hi;
          owner;
          step;
          i_terms;
          i_offset;
          j_terms;
          j_offset;
        })
  in
  let others =
    List.map remaining ~f:(fun (s, n) ->
        (s, ((if single_phase then s else Indexing.get_symbol ()), n)))
  in
  let writes = List.filter_map others ~f:(fun (s, l) -> Option.some_if (is_write s) l) in
  let owners =
    List.map bindings ~f:(fun b ->
        (b.Affine_window_frame.owner, b.Affine_window_frame.hi - b.Affine_window_frame.lo))
  in
  let cell_loops = writes @ owners in
  let reductions =
    List.filter_map all ~f:(fun (s, _) ->
        match List.find bindings ~f:(fun b -> sym_eq s b.Affine_window_frame.frame.early) with
        | Some b -> Some (b.Affine_window_frame.step, b.Affine_window_frame.qmax)
        | None ->
            if
              List.exists bindings ~f:(fun b -> sym_eq s b.Affine_window_frame.frame.late)
              || is_write s
            then None
            else find others s)
  in
  let order = cell_loops @ reductions in
  let range s = Option.map (find order s) ~f:(fun hi -> (0, hi)) in
  let subst s =
    match
      List.find_map bindings ~f:(fun b ->
          if sym_eq s b.Affine_window_frame.frame.i then
            Some (b.Affine_window_frame.i_terms, b.Affine_window_frame.i_offset)
          else if sym_eq s b.Affine_window_frame.frame.j then
            Some (b.Affine_window_frame.j_terms, b.Affine_window_frame.j_offset)
          else None)
    with
    | Some res -> res
    | None -> ([ (1, Option.value_map (find others s) ~default:s ~f:fst) ], 0)
  in
  let is_reparametrized s =
    List.exists bindings ~f:(fun b ->
        sym_eq s b.Affine_window_frame.owner || sym_eq s b.Affine_window_frame.step)
  in
  let normalize ~symbols ~offset =
    let index = Indexing.affine ~symbols ~offset in
    (* A translated expression must fit even on the rectangular iterations that its bounds guards
       discard. Count both signs to bound intermediate C arithmetic. *)
    (match index with
    | Indexing.Affine { symbols; offset }
      when List.exists symbols ~f:(fun (_, s) -> is_reparametrized s) ->
        ignore
          (List.fold symbols
             ~init:(abs (arith.checked offset))
             ~f:(fun sum (c, s) ->
               match find order s with
               | Some bound -> arith.add sum (abs (arith.mul c bound))
               | None -> raise Affine_window_unsupported)
            : int)
    | _ -> ());
    index
  in
  let fidx idx =
    let affine ~symbols ~offset =
      let symbols, offset =
        List.fold symbols ~init:([], offset) ~f:(fun (ts, off) (c, s) ->
            let by, delta = subst s in
            ( List.rev_append (List.map by ~f:(fun (k, t) -> (arith.mul c k, t))) ts,
              arith.add off (arith.mul c delta) ))
      in
      normalize ~symbols ~offset
    in
    match idx with
    | Indexing.Iterator s -> affine ~symbols:[ (1, s) ] ~offset:0
    | Affine { symbols; offset } -> affine ~symbols ~offset
    | Fixed_idx _ | Sub_axis -> idx
    | Concat _ -> raise Affine_window_unsupported
  in
  let rec read (r : read) : read =
    match r with
    | Read_get (tn, idx) -> Read_get (tn, Indexing.Index_vec.map idx ~f:fidx)
    | Read_constant _ | Read_constant_bits _ -> r
    | Read_round (inner, t) -> Read_round (read inner, t)
    | Read_get_dynamic _ | Read_merge_buffer _ | Read_local _ | Read_local_scope _ ->
        raise Affine_window_unsupported
  and scalar (v : scalar_t) : scalar_t =
    match v with
    | Get (tn, idx) -> Get (tn, Indexing.Index_vec.map idx ~f:fidx)
    | Embed_index idx -> Embed_index (fidx idx)
    | Round_read (r, t) -> Round_read (read r, t)
    | Unop (op, a) -> Unop (op, arg a)
    | Binop (op, a, b) -> Binop (op, arg a, arg b)
    | Ternop (op, a, b, c) -> Ternop (op, arg a, arg b, arg c)
    | Constant _ | Constant_bits _ -> v
    | Get_dynamic _ | Get_merge_buffer _ | Get_local _ | Local_scope _ ->
        raise Affine_window_unsupported
  and arg (v, p) = (scalar v, p) in
  let idcs = Indexing.Index_vec.map di ~f:fidx in
  let coords = Affine.view ~dims idcs in
  let cell_syms = List.map cell_loops ~f:fst in
  let is_cell_loop s = List.mem cell_syms s ~equal:sym_eq in
  let red_syms = List.map reductions ~f:fst in
  if
    Indexing.Index_vec.exists idcs ~f:(fun idx ->
        List.exists red_syms ~f:(fun s -> Indexing.axis_index_mentions_symbol s idx))
    || not
         (Affine.within_box ~range coords
         && Affine.separates ~range ~concurrent:is_cell_loop ~syms:cell_syms ~coords)
  then raise Affine_window_unsupported;
  let bound_guards =
    List.concat_map bindings ~f:(fun b ->
        let i_index =
          normalize ~symbols:b.Affine_window_frame.i_terms ~offset:b.Affine_window_frame.i_offset
        in
        [
          compare_index (Indexing.Fixed_idx 0) i_index;
          compare_index i_index (Indexing.Fixed_idx b.Affine_window_frame.frame.imax);
        ])
  in
  let guards = bound_guards @ List.map guards ~f:arg in
  let leaf =
    match leaf with Set r -> Set { r with idcs; llsc = scalar llsc } | _ -> assert false
  in
  rebuild_sunk_nest order guards leaf

(* Per-axis ownership and original contribution order (gh-ocannl-2423, gh-ocannl-2464). When [di]
   has plain [Iterator] axes, [Fixed_idx] axes and independent positive affine axes (all write
   symbols pairwise distinct), a single-term axis [a*i + c] fixes [i] and stays a cell loop.
   Classify each two-term axis [a_m*i_m + b_m*j_m + c_m] separately with [g_m = gcd(a_m, b_m)]: -
   Non-overlapping ([imax_m < b_m/g_m || jmax_m < a_m/g_m]): injective on [0..imax_m] x [0..jmax_m],
   so both iterators stay outer cell loops. - Overlapping ([imax_m >= b_m/g_m && jmax_m >=
   a_m/g_m]): set [j_m = r_m + (a_m/g_m)*q_m] and [p_m = i_m + (b_m/g_m)*q_m] (or the symmetric
   frame). The axis coordinate is [a_m*p_m + b_m*r_m + c_m], and since [gcd(a_m/g_m, b_m/g_m) = 1]
   and [|r - r'| < a_m/g_m], [(r_m, p_m)] determines it uniquely. A cell is a tuple of axis
   coordinates, so distinct residue tuples own pairwise disjoint cell sets, and within each tuple
   the cell loops determine every cell uniquely (certified on the rebuilt cell by
   [Affine.within_box], [Affine.separates] and absence of reduction symbols). Because [imax_m >=
   b_m/g_m], the union of [p_m] intervals over [q_m] has no holes, so clipping to [lo_m..hi_m] keeps
   the owner in bounds unconditionally for the peel.

   Contribution order: fix a cell [x] and two distinct guard-passing original tuples hitting [x].
   Their outermost differing position in the original loop list cannot be a plain or single-term
   write loop or either iterator of an injective pair (each is fixed by [x]), nor [late_m] of an
   overlapping pair ([early_m] precedes [late_m], and agreement on [early_m] fixes [late_m]). It
   must be a pure reduction or some [early_m]. Replacing each [early_m] in place by [step_m]
   oriented so [early_m] ascends with [step_m] (visiting [q_m] descending when [early_m = i_m],
   ascending when [early_m = j_m]), dropping each [late_m] and all write loops, and keeping pure
   reductions in place therefore preserves every cell's exact lexicographic contribution order for
   arbitrary interleaving. *)
let affine_window loops guards d di llsc leaf : t option =
  let arith = make_checked_index_arith () in
  let sym_eq = Indexing.equal_symbol in
  let all = List.map loops ~f:(fun (s, n, _) -> (s, n)) in
  let find loops s = List.Assoc.find loops s ~equal:sym_eq in
  try
    let dims = Lazy.force d.Tn.dims in
    if
      Array.length dims <> Indexing.Index_vec.length di
      || Array.exists dims ~f:(fun dim -> dim <= 0)
      || List.contains_dup (List.map all ~f:fst) ~compare:Indexing.compare_symbol
      || Option.is_none (accum_update_parts ~tn:d ~idcs:di llsc)
    then raise Affine_window_unsupported;
    let max_residue_nests = 64 in
    let frames = classify_affine_window_frames ~arith ~dims ~all ~di ~max_residue_nests in
    let is_write s = Indexing.Index_vec.exists di ~f:(Indexing.axis_index_mentions_symbol s) in
    match frames with
    | [] ->
        (* Every axis is injective, so interchange suffices. Reuse the generic separation proof,
           including the bounds the guarded peel will need. *)
        let writes, reductions = List.partition_tf all ~f:(fun (s, _) -> is_write s) in
        let range s = Option.map (find all s) ~f:(fun hi -> (0, hi)) in
        let coords = Affine.view ~dims di in
        if
          List.equal (fun (s, _) (s', _) -> sym_eq s s') all (writes @ reductions)
          || not
               (Affine.within_box ~range coords
               && Affine.separates ~range ~concurrent:is_write ~syms:(List.map writes ~f:fst)
                    ~coords)
        then None
        else Some (rebuild_sunk_nest (writes @ reductions) guards leaf)
    | _ :: _ ->
        let combos = enumerate_affine_window_residues ~arith ~dims ~max_residue_nests frames in
        if List.is_empty combos then None
        else
          let single_phase = List.length combos = 1 in
          let is_overlapping_sym s =
            List.exists frames ~f:(fun f ->
                sym_eq s f.Affine_window_frame.i || sym_eq s f.Affine_window_frame.j)
          in
          let remaining = List.filter all ~f:(fun (s, _) -> not (is_overlapping_sym s)) in
          Some
            (unflat_lines
               (List.map combos
                  ~f:
                    (reparametrize_affine_window_phase ~arith ~dims ~all ~remaining ~single_phase
                       ~is_write ~di ~guards ~llsc ~leaf)))
  with Affine_window_unsupported -> None

(* gh-ocannl-2362: the reduction sink for narrow-float accumulation targets. Backprop lowers a
   gradient over its FORWARD op's product space, the result's axes first, so a weight gradient
   [dw[i,j] += x[b,s,i] * dy[b,s,j]] runs [for b, s, j, i] -- its reduction loops OUTSIDE the loops
   of the cell it writes. Code generation localizes an accumulator only over reduction levels BELOW
   the cell's own loops ([peel_accum_nest]), so such a nest read-modify-writes its node at every
   step, and at narrow storage that rounds every step: against the [bf16_arithmetic] /
   [fp16_arithmetic] policies' wide residency, and against every [Privatize] tile, which the shared
   width decision ([decide_accum_width]) keeps at storage to match.

   The stage moves the written cell's loops above the reduction loops, each group in its original
   relative order (the order [Sketch_families.reduction_sink]'s swap chain reaches on the CUDA/HIP
   schedules, which leaves narrow sites alone for exactly this reason). Every cell then receives its
   contributions in the order it did, so the program's semantics are unchanged; what changes is that
   the reduction becomes a run of innermost levels code generation localizes at [accum_prec] and
   narrows once. At identity [accum_prec] (a narrow policy) a localized accumulator is exactly the
   read-modify-write (gh-ocannl-639), so values move only where the backend widens, which is the
   residency its policy promises.

   Fail-closed allowlist, per maximal perfect serial chain (each level ONE statement, every loop
   [Serial], starting at 0, not dead, distinct loop symbols), with a [Set] leaf: - the target's
   storage precision is a narrow float ([Ops.is_narrow_float]); f32, f64 and integer targets keep
   their lowered order. Kept narrow-only after paired exclusive [mac-studio] (Apple M4 Max) f32
   untuned backward A/Bs (gh-ocannl-2422; paired timings and spreads in
   [docs/agent-notes/backend-precision-and-simd.md]): ungating regressed cc on [gpt2_mini_train] and
   [cifar_resnet] (both plain-cell and overlapping-window sinking hurt CPU backward), while Metal
   gained on those two yet regressed on [lenet] under overlapping-window sinking. Because the
   optimizer is backend-independent, one ungated pass cannot replace the narrow-only gate plus the
   GPU schedule-time sink ([Autotune.reduction_sink]); - the leaf reads its target, and only at its
   own cell (no other cell, no [Get_dynamic], no [Local_scope] body mentioning it), so no step
   observes another cell's progress; - cell loops are plain iterators or belong to positive single-
   or two-iterator affine axes (gh-ocannl-2423, gh-ocannl-2464, gh-ocannl-2479) with
   pairwise-distinct write symbols across all axes. Each overlapping pair is reparametrized by
   residue and owner so the outer cell loops own all windows and the entire reduction can stay at
   [accum_prec]. The update must be an ordinary accumulation with remappable indices. Coupled affine
   pairs sharing an iterator, other affine forms, concatenation, residue products past the code-size
   cap and unproved bounds decline. Injective pairs keep both iterators as outer cell loops after
   the separation proof; - guards between levels are [pure_index_guard]s; each moves to just inside
   the innermost (new order) chain loop it mentions, or above the chain if it mentions none -- a
   pure guard filters tuples, so where it sits below its own loops changes neither which tuples run
   nor their order. [Set_dynamic] scatters, [Tile_mma], scans, sibling statements and every other
   leaf are left alone (narrow-float [Set_dynamic] add-scatters are widened by
   {!widen_narrow_scatters} in {!specialize_proc}). Runs after [rewrite_one_hot_reductions], whose
   scatter match wants the vocabulary loop innermost as lowered (gh-ocannl-466). *)
let sink_narrow_reduction_loops (llc : t) : t =
  let only_self_reads d di =
    let rec go (s : scalar_t) =
      match s with
      | Get (g, i) -> (not (Tn.equal g d)) || Indexing.Index_vec.equal i di
      | Get_dynamic { tn = g; _ } when Tn.equal g d -> false
      | Local_scope { body; _ } -> not (code_mentions_tn ~merge_buffer:false d body)
      | _ -> not (exists_scalar_children ~stmt:(Fn.const false) ~scalar:(Fn.non go) s)
    in
    go
  in
  let rec reads_self d di (s : scalar_t) =
    match s with
    | Get (g, i) -> same_cell (d, di) (g, i)
    | Local_scope _ | Get_dynamic _ -> false
    | _ -> exists_scalar_children ~stmt:(Fn.const false) ~scalar:(reads_self d di) s
  in
  (* The chain from a loop down: loops outermost first, each with the guards found directly inside
     it (outermost first), and the leaf. [None] where the chain is not of the allowlisted shape. *)
  let rec chain (c : t) =
    match c with
    | For_loop { index; from_ = 0; to_; body; axis = Serial } when to_ >= 0 -> (
        match chain_body body with
        | Some (guards, loops, leaf) -> Some ((index, to_, guards) :: loops, leaf)
        | None -> None)
    | _ -> None
  and chain_body (c : t) =
    match c with
    | If { cond = (cond, _) as cond_arg; body } when pure_index_guard cond -> (
        match chain_body body with
        | Some (guards, loops, leaf) -> Some (cond_arg :: guards, loops, leaf)
        | None -> None)
    | For_loop _ -> Option.map (chain c) ~f:(fun (loops, leaf) -> ([], loops, leaf))
    | Set _ -> Some ([], [], c)
    | _ -> None
  in
  let sink (c : t) : t option =
    match chain c with
    | Some ((_ :: _ :: _ as loops), (Set { tn = d; idcs = di; llsc; _ } as leaf))
      when Ops.is_narrow_float (Lazy.force d.Tn.storage_prec)
           && reads_self d di llsc && only_self_reads d di llsc ->
        let syms = List.map loops ~f:(fun (s, _, _) -> s) in
        let mentions = Indexing.axis_index_mentions_symbol in
        let is_write s = Indexing.Index_vec.exists di ~f:(mentions s) in
        let plain s =
          Indexing.Index_vec.count di ~f:(mentions s) = 1
          && Indexing.Index_vec.exists di ~f:(Indexing.equal_axis_index (Indexing.Iterator s))
        in
        let guards = List.concat_map loops ~f:(fun (_, _, gs) -> gs) in
        if not (List.for_all syms ~f:(fun s -> (not (is_write s)) || plain s)) then
          affine_window loops guards d di llsc leaf
        else
          let writes, reductions = List.partition_tf loops ~f:(fun (s, _, _) -> is_write s) in
          let order = writes @ reductions in
          if List.equal Indexing.equal_symbol syms (List.map order ~f:(fun (s, _, _) -> s)) then
            None
          else Some (rebuild_sunk_nest (List.map order ~f:(fun (s, n, _) -> (s, n))) guards leaf)
    | _ -> None
  in
  let rec walk (c : t) : t =
    match c with
    | For_loop ({ body; _ } as r) -> (
        match sink c with Some sunk -> sunk | None -> For_loop { r with body = walk body })
    | Seq (a, b) -> Seq (walk a, walk b)
    | If ({ body; _ } as r) -> If { r with body = walk body }
    | _ -> c
  in
  walk llc

(* gh-ocannl-2444: widened accumulator nodes for narrow-float [Set_dynamic] add-scatters live in
   their own namespace (mirroring [footprint_namespace]), memoized weakly per [(target, acc_prec)]
   so sibling specializations and a search's lowering copies name one stable node without retaining
   dropped graphs (gh-ocannl-1859). *)
let scatter_accum_namespace = "scatter_acc"

let fresh_scatter_accum_id =
  let c = Stdlib.Atomic.make (-1) in
  fun () -> Stdlib.Atomic.fetch_and_add c 1 + 1

let scatter_accum_memo : (string, Tn.t) Hashtbl.t Tn.Weak_table.t = Tn.Weak_table.create 16
let clear_scatter_accum_memo () = Tn.Weak_table.reset scatter_accum_memo
let () = Tn.register_before_accessibility_snapshot clear_scatter_accum_memo

let scatter_accum_node ~(target : Tn.t) (acc_prec : Ops.prec) : Tn.t =
  let bucket =
    Tn.memo_bucket scatter_accum_memo target ~create:(fun () -> Hashtbl.create (module String))
  in
  Hashtbl.find_or_add bucket (Ops.prec_string acc_prec) ~default:(fun () ->
      let tn =
        Tn.create ~namespace:scatter_accum_namespace (Tn.Specified acc_prec)
          ~id:(fresh_scatter_accum_id ())
          ~label:(Tn.Label.cons "scatter_acc" target.Tn.label)
          ~unpadded_dims:(lazy (Lazy.force target.Tn.dims))
          ~padding:(lazy None)
          ()
      in
      (* Declared intent on the node rather than a lineage-table entry (gh-ocannl-1481), so a
         search's lowering copies keep it. [On_device] (like [Schedule.Split_reduce]'s partials)
         keeps vocab-sized tables off C stacks and per-thread GPU local memory while remaining
         [alias_eligible] in the working arena. *)
      Tn.update_memory_mode tn On_device (Site "2444:scatter-accum");
      tn)

(* gh-ocannl-2444: accumulate each allowlisted narrow-float [Set_dynamic] add-scatter into a
   temporary [accum_prec]-precision buffer [W], bracketed by an exact widening load [W = T] and a
   single narrowing store-back [T = W]. Because a scatter's target cell is data-dependent,
   {!sink_narrow_reduction_loops} and {!peel_accum_nest} cannot localize it in a register; without
   [W], repeated token hits round to [T]'s narrow storage on every hit.

   Fail-closed allowlist per top-level statement in [flat_lines [ llc ]]: -
   [Utils.debug_log_from_routines ()] is off (matches {!accum_update_widens} / gh-ocannl-2111); -
   the statement holds exactly one [Set_dynamic] in statement position (not inside a [Local_scope]),
   with no enclosing dead loop ([to_ < from_]), no non-[Serial] loop, and no [Staged_compilation],
   [Workgroup_barrier], [Scan_loop], or [Tile_mma]; - at least one enclosing [For_loop] has extent
   [> 1] and is not pinned as a plain [Iterator] on a non-[dyn_axis] axis of [idcs] (so multiple
   iterations can hit the same dynamic cell; provably single-hit scatters decline and avoid
   table-sized scratch); - the target [tn] is non-virtual, not a slice-alias view, has positive
   dims, and its storage precision is [Half_prec] or [Bfloat16_prec] (whose widening and write-back
   round-trip every bit pattern, including infinities and NaNs, losslessly — FP8 declines because
   CUDA's saturating E5M2 cast turns an untouched ±inf into ±57344 on write-back) strictly and
   exactly widened by [accum_prec]; - if [tn] is a routine [Local] (non-virtual and
   not-materialized), the statements preceding this statement cover the full-table widening load
   under {!reads_covered_query}, matching {!refuse_uncovered_local_reads}; - [llsc] is a
   self-accumulating [Add] or [FMA] reading [Get_dynamic] of [tn]'s own dynamic cell (including
   matching [dyn_value] precision), contains no RNG conversion, and neither [dyn_value], the
   contribution, nor any other sub-part of the statement touches [tn]. *)
let widen_narrow_scatters ~(accum_prec : Ops.prec -> Ops.prec) ?(static_indices = [])
    (plc : Tn.Placements.t) (traced_store : traced_store) (llc : t) : t * traced_store =
  if Utils.debug_log_from_routines () then (llc, traced_store)
  else
    let store = ref traced_store in
    let exception Decline in
    let widen_stmt ~prefix_rev (stmt : t) : t list option =
      let found = ref None in
      let rec scan loops (c : t) =
        match c with
        | Noop | Comment _ | Declare_local _ | Zero_out _ | Set _ | Set_from_vec _ | Set_local _ ->
            ()
        | Staged_compilation _ | Workgroup_barrier | Scan_loop _ | Tile_mma _ -> raise Decline
        | Seq (a, b) ->
            scan loops a;
            scan loops b
        | For_loop { index; from_; to_; axis; body } ->
            if to_ < from_ || not (equal_axis_type axis Serial) then raise Decline;
            scan ((index, from_, to_) :: loops) body
        | If { body; _ } -> scan loops body
        | Set_dynamic { tn; idcs; dyn_axis; dyn_value; llsc; debug } as node ->
            if Option.is_some !found then raise Decline;
            found := Some (node, loops, tn, idcs, dyn_axis, dyn_value, llsc, debug)
      in
      let rec touches_other ~site tn (c : t) =
        if phys_equal c site then false
        else
          match c with
          | Zero_out tn2 -> Tn.equal tn tn2
          | (Set { tn = tn2; _ } | Set_dynamic { tn = tn2; _ } | Set_from_vec { tn = tn2; _ })
            when Tn.equal tn tn2 ->
              true
          | Tile_mma { d = d_tn, _; a = a_tn, _; b = b_tn, _; _ }
            when Tn.equal tn d_tn || Tn.equal tn a_tn || Tn.equal tn b_tn ->
              true
          | _ ->
              exists_stmt_children ~stmt:(touches_other ~site tn)
                ~scalar:(scalar_mentions_tn ~merge_buffer:false tn)
                c
      in
      let rec replace_site ~site ~replacement (c : t) =
        if phys_equal c site then replacement
        else
          match c with
          | Scan_loop _ | Tile_mma _ -> c
          | _ -> map_stmt_bodies ~stmt:(replace_site ~site ~replacement) c
      in
      try
        scan [] stmt;
        match !found with
        | None -> None
        | Some (site, enclosing_loops, tn, idcs, dyn_axis, ((iv, iprec) as dyn_value), llsc, debug)
          ->
            if Option.is_some (Tn.alias_of tn) || Tn.Placements.known_virtual plc tn then
              raise Decline;
            let store_prec = Lazy.force tn.Tn.storage_prec in
            (* Restrict to IEEE narrow floats whose widening and write-back round-trip every bit
               pattern losslessly (CUDA's saturating FP8 E5M2 cast turns untouched ±inf into
               ±57344). *)
            (match store_prec with
            | Ops.Half_prec _ | Ops.Bfloat16_prec _ -> ()
            | _ -> raise Decline);
            let acc_prec = accum_prec store_prec in
            if
              Ops.equal_prec acc_prec store_prec
              || not (Ops.widens_exactly ~from:store_prec ~to_:acc_prec)
            then raise Decline;
            let dims = Lazy.force tn.Tn.dims in
            if
              Array.is_empty dims
              || Array.exists dims ~f:(fun d -> d <= 0)
              || dyn_axis < 0
              || dyn_axis >= Array.length dims
            then raise Decline;
            let has_multi_hit_loop =
              List.exists enclosing_loops ~f:(fun (s, from_, to_) ->
                  to_ > from_
                  && not
                       (Indexing.Index_vec.existsi idcs ~f:(fun ax idx ->
                            ax <> dyn_axis
                            &&
                            match idx with
                            | Indexing.Iterator s' -> Indexing.equal_symbol s s'
                            | _ -> false)))
            in
            if not has_multi_hit_loop then raise Decline;
            if mentions_rng_conversion llsc || scalar_mentions_tn ~merge_buffer:false tn iv then
              raise Decline;
            let is_self = function
              | Get_dynamic { tn = g; idcs = gi; dyn_axis = ga; dyn_value = gv, gprec } ->
                  Tn.equal g tn && ga = dyn_axis && Indexing.Index_vec.equal gi idcs
                  && Ops.equal_prec gprec iprec && equal_scalar_t gv iv
              | _ -> false
            in
            let retarget_llsc =
              match llsc with
              | Binop (Ops.Add, (a, _), (b, _))
                when is_self a && not (scalar_mentions_tn ~merge_buffer:false tn b) ->
                  fun get_acc -> Binop (Ops.Add, get_acc, (b, acc_prec))
              | Binop (Ops.Add, (a, _), (b, _))
                when is_self b && not (scalar_mentions_tn ~merge_buffer:false tn a) ->
                  fun get_acc -> Binop (Ops.Add, (a, acc_prec), get_acc)
              | Ternop (Ops.FMA, (a, pa), (b, pb), (c, _))
                when is_self c
                     && (not (scalar_mentions_tn ~merge_buffer:false tn a))
                     && not (scalar_mentions_tn ~merge_buffer:false tn b) ->
                  fun get_acc -> Ternop (Ops.FMA, (a, pa), (b, pb), get_acc)
              | _ -> raise Decline
            in
            if touches_other ~site tn stmt then raise Decline;
            let acc = scatter_accum_node ~target:tn acc_prec in
            let load_stmt =
              loop_over_dims dims ~body:(fun c ->
                  Set { tn = acc; idcs = c; llsc = Get (tn, c); debug = "" })
            in
            if routine_local plc tn then begin
              let live =
                live_view static_indices (unflat_lines (List.rev_append prefix_rev [ load_stmt ]))
              in
              let covered =
                reads_covered_query ~guards_dominate:true static_indices
                  (drop_dead_loop_accesses (affine_accesses live))
              in
              match covered tn with
              | `Covered -> ()
              | `Covered_rmw_exempt _ | `Unknown _ -> raise Decline
            end;
            let get_acc =
              (Get_dynamic { tn = acc; idcs; dyn_axis; dyn_value = (iv, iprec) }, acc_prec)
            in
            let replacement =
              Set_dynamic
                { tn = acc; idcs; dyn_axis; dyn_value; llsc = retarget_llsc get_acc; debug }
            in
            store :=
              Map.update !store acc ~f:(fun prev ->
                  {
                    (Option.value prev ~default:(default_traced_array acc)) with
                    has_assignment = true;
                    read_by_other = true;
                    is_accessing = true;
                  });
            let scatter_stmt = describe_operand_precisions (replace_site ~site ~replacement stmt) in
            let store_stmt =
              loop_over_dims dims ~body:(fun c ->
                  Set { tn; idcs = c; llsc = Get (acc, c); debug = "" })
            in
            Some [ load_stmt; scatter_stmt; store_stmt ]
      with Decline -> None
    in
    let changed = ref false in
    let rec walk prefix_rev acc_rev = function
      | [] -> List.rev acc_rev
      | stmt :: rest -> (
          match widen_stmt ~prefix_rev stmt with
          | Some widened ->
              changed := true;
              walk (List.rev_append widened prefix_rev) (List.rev_append widened acc_rev) rest
          | None -> walk (stmt :: prefix_rev) (stmt :: acc_rev) rest)
    in
    let stmts = walk [] [] (flat_lines [ llc ]) in
    if !changed then (unflat_lines stmts, !store) else (llc, traced_store)

(* gh-ocannl-1011: the passes virtualized code receives on its way to being the routine's schedule —
   cleanup's commitments and retractions, simplification under the routine's interval environment,
   the hosted-constant link-time conversion, the one-hot reduction rewrite, the scalar and the
   cross-statement CSE, then re-describing the operand annotations those rewrites left stale
   (gh-ocannl-1739, {!describe_operand_precisions}) — as one function, so the flip-candidate
   pricer's synthetic instantiation ({!instantiate_at_synthetic_read}) receives exactly the pipeline
   the emitted code does rather than a remembered subset of it. *)
let post_virtualization_pipeline ?retractable_observable_scopes plc traced_store ~input_scopes
    ~static_indices (llc : t) : t * traced_store =
  let llc =
    simplify_llc static_indices
    @@ cleanup_virtual_llc ?retractable_observable_scopes plc ~input_scopes ~static_indices llc
  in
  let llc, traced_store = hosted_constant_inits_to_link_time plc traced_store llc in
  let llc =
    describe_operand_precisions @@ hoist_cross_statement_cse @@ eliminate_common_subexpressions
    @@ sink_narrow_reduction_loops
    @@ rewrite_one_hot_reductions ~static_indices llc
  in
  (llc, traced_store)

let writes_node (self : Tn.t) (c : t) =
  fold_statement_positions ~init:false c ~statement:(fun _ found stmt ->
      if found then Access_fold.Prune true
      else
        match direct_write stmt with
        | Some tn when Tn.equal tn self -> Prune true
        | _ -> Continue false)

(* gh-ocannl-1152: stored templates and a setter re-walk must both validate every live read before
   offering an inline flip. The instantiations only validate: [placements] is left as given. *)
let computations_at_reads ~placements ~static_indices ~raw self computations =
  try
    (* The flip replays at every read the routine has of [self] — outside its own setters, whose
       self-reads the store turned into the scope local — and the first read the inliner cannot
       serve commits the node materialized (a consumption-time rejection, 13 and the like), so each
       is instantiated here at its own indices. *)
    let reads =
      List.concat_map (flat_lines [ raw ]) ~f:(fun stmt ->
          if writes_node self stmt then []
          else
            List.filter (affine_accesses stmt) ~f:(fun (a : Tn.t Affine.access) ->
                Tn.equal a.a_tn self && (not a.a_write) && Affine.loops_live a.a_loops))
    in
    if List.exists reads ~f:(fun a -> Option.is_some a.Affine.a_dyn_axis) then
      Error (`Read "dynamic-gather-read")
    else
      List.fold_result reads ~init:() ~f:(fun () (a : Tn.t Affine.access) ->
          Result.map ~f:ignore
            (instantiate_computations ~fresh_symbol:pricing_symbol ~placements
               ~call_range:(Affine.Loop_chain.find a.a_loops)
                 (* A flip candidate is a node [decide_placements] decides: the coverage rule, not
                    the inliner, proves its guards' fallback (gh-ocannl-1897). *)
               ~coverage_exempt:false ~id:(pricing_scope self) self computations static_indices
               a.a_map))
      |> Result.map ~f:(fun () -> (placements, computations))
      |> Result.map_error ~f:(fun code -> `Read code)
  with Utils.User_error m | Invalid_argument m | Failure m -> Error (`Read m)

(* gh-ocannl-1011: the computations the virtualizer stores for [self] when it is NOT materialized —
   for a node a heuristic cap materialized before the walk, whose computation the routine's walk
   therefore never stored — obtained by running that walk ({!virtual_llc}) over the routine's raw
   statements writing [self], in a scratch world: copies of the lineage ([ctx]), of the placements
   as the routine's walk left them ([placements]) with [self] undecided, of the traced store and of
   the footprint decisions — storing only [self] ([~only_store]), so every other node keeps the
   computation the routine's walk stored instead of gaining a second copy. So the walk decides
   everything a flip to inlining changes about the node's own computation — where it is captured,
   which refusals apply, the raw storage of a packed-uniform producer, and a footprint read its
   setter no longer hosts retracting to inlining or to the producer's materialization — then checks
   that every read site the routine has for the node is one the inliner can serve, and returns the
   scratch placements with the stored computations, the world a read of the flipped node is
   instantiated in. [Error] carries the rejection code, tagged by who refused (gh-ocannl-1093):
   [`Store] for the walk's own verdict on the node's computation — where it is captured, so it
   refuses every recompute reading, footprint-scoped as well as inlined — and [`Read] for a read
   site the inliner cannot serve, which refuses the inlined reading only. The scratch lineage
   already holds this routine's own templates, which the re-walk's entry snapshot takes for
   inherited ones; that changes nothing it prices — the reads of them it replays are ones the
   routine's walk already served — beyond turning a merge-reading template into a refusal, whose
   inlined merge read would have made the count opaque anyway. *)
let walked_computations ~(ctx : optimize_ctx) ~placements ~traced_store ~reverse_node_map
    ~footprint_scoped ~static_indices ~live_local ~raw (self : Tn.t) :
    ( Tn.Placements.t * (Indexing.Index_vec.t option * t) list,
      [ `Store of string | `Read of string ] )
    Result.t =
  match List.filter (flat_lines [ raw ]) ~f:(writes_node self) with
  | [] -> Error (`Store "12:no-setter")
  | stmts -> (
      let plc = Tn.Placements.copy placements in
      Tn.Placements.unsafe_restore plc self None;
      let scratch =
        {
          (copy_optimize_ctx ctx) with
          placements = plc;
          computations = Map.remove ctx.computations self;
        }
      in
      let guarded ~tag f =
        try f () with Utils.User_error m | Invalid_argument m | Failure m -> Error (tag m)
      in
      guarded ~tag:(fun m -> `Store m) @@ fun () ->
      let _, _, _, _, scratch =
        virtual_llc ~fresh_symbol:pricing_symbol ~fresh_scope:pricing_scope ~only_store:self
          ~live_local scratch traced_store reverse_node_map static_indices
          ~footprint_scoped:(Hashtbl.copy footprint_scoped)
          ~footprint_retracted:(Hash_set.create (module Tnode))
          (unflat_lines stmts)
      in
      match Map.find scratch.computations self with
      | Some computations when not (Tn.Placements.known_non_virtual plc self) ->
          computations_at_reads ~placements:plc ~static_indices ~raw self computations
      | _ -> (
          match Tn.Placements.get plc self with
          | Some (_, Site code) -> Error (`Store code)
          | Some (_, prov) -> Error (`Store (Tn.provenance_to_string prov))
          | None -> Error (`Store "12:no-setter")))

(* gh-ocannl-1011: what ONE read of [self] executes, as code — [computations] instantiated by the
   inliner itself ({!instantiate_computations}, the core of [inline_computation]) at a synthetic
   read site, wrapped as the scope a reader's statement would carry, and put through
   {!post_virtualization_pipeline}. The read site is the most general in-bounds reader: per axis, a
   fresh symbol ranging over the axis (so the interval folds any reader spanning the axis gets are
   taken, and none a narrower reader would add), except where every value-carrying computation
   writes the same position free of non-static symbols (a fixed slice, a static index), which is the
   only position a reader can be served at. Side-effect free: everything is decided on a copy of
   [placements] in which [self] is virtual — the reading being priced — and the symbols and scope
   ids are {!pricing_symbol}'s and {!pricing_scope}'s. [Error] carries the rejection code where the
   inliner or the pipeline refuses the read. *)
let instantiate_at_synthetic_read ~(placements : Tn.Placements.t) ~static_indices (self : Tn.t)
    (computations : (Indexing.Index_vec.t option * t) list) : (t, string) Result.t =
  let statics = Indexing.statics_set static_indices in
  let nonstatic = Indexing.mentions_nonstatic ~statics in
  let ats = List.filter_map computations ~f:fst in
  let rank = List.fold ats ~init:0 ~f:(fun m at -> max m (Indexing.Index_vec.length at)) in
  let dims = Lazy.force self.Tn.dims in
  let reader = ref [] in
  let call_args =
    Indexing.Index_vec.init rank ~f:(fun a ->
        match
          List.filter_map ats ~f:(fun at ->
              if a < Indexing.Index_vec.length at then Some (Indexing.Index_vec.get at a) else None)
        with
        | p :: rest when (not (nonstatic p)) && List.for_all rest ~f:(Indexing.equal_axis_index p)
          ->
            p
        | _ ->
            let s = pricing_symbol () in
            let static_range = Option.some_if (a < Array.length dims && dims.(a) > 0) dims.(a) in
            reader := Indexing.make_static_symbol ?static_range s :: !reader;
            Indexing.Iterator s)
  in
  let plc = Tn.Placements.copy placements in
  Tn.Placements.unsafe_restore plc self (Some (Virtual, Site "1011:synthetic-read"));
  let id = pricing_scope self in
  let sink = pricing_scope self in
  try
    Result.map
      (* Its call indices are bare iterators, fixed positions or [Sub_axis] runs every component
         shares. A component whose layout differs is normalized to a common frame (gh-ocannl-1898),
         which can compose those iterators into a multi-term index; with no call-site range a
         multi-term structural match declines into unit solving, the sound direction
         (gh-ocannl-1896). A range guard from an unknown range is no false price: the pipeline below
         folds it against the reader's static ranges where the write sweeps the coordinate
         (gh-ocannl-1953). *)
      (instantiate_computations ~fresh_symbol:pricing_symbol ~placements:plc
         ~call_range:(fun _ -> None)
           (* [self] is virtual in [plc] only as the reading priced, so it is not taken for a
              coverage-exempt node: pricing prices the inlining, and legality stays with the walk
              (gh-ocannl-1897). *)
         ~coverage_exempt:false ~id self computations static_indices call_args)
      ~f:(fun { body; counter; active = _ } ->
        (* The commitment [inline_computation] makes for the body it keeps, so the pipeline below
           sees the placements the emitted code's does. *)
        Option.iter counter ~f:(pin_lane_extract_counter plc);
        fst
          (post_virtualization_pipeline plc
             (Map.empty (module Tnode))
             ~input_scopes:(Set.empty (module Scope_id))
             ~static_indices:(static_indices @ List.rev !reader)
             (Set_local
                ( sink,
                  Local_scope { id; body; orig_indices = call_args; mint = Inlined_computation } ))))
  with Utils.User_error m | Invalid_argument m | Failure m -> Error m

(* gh-ocannl-637, gh-ocannl-1011: the modeled op count of one read of a flip candidate — the cost
   model's account ([Cost_model.modeled_recompute_flops]) of the node's computations instantiated at
   a synthetic read, in the world [specialize_proc] hands it per node (the stored computations under
   the placements the walk left, or {!walked_computations} for a node the walk never stored), [None]
   where the count is not exact. [Cost_model] sits above this module, so it registers the pricer at
   initialization; until then (or in a program linking no cost model) the traced proxy prices every
   candidate. *)
let recompute_pricer : recompute_pricer_fn ref = ref (fun ~static_indices:_ _world _tn -> None)

(* gh-ocannl-1113: memoize only the scalar price, after this specialization has validated its
   private world. Never retain a world's mutable placements. Analysis ownership separates raw
   routines; snapshot the mutable static domains too. The canonical templates already contain their
   inlined producers, so only the nodes they reference can affect synthetic instantiation. Include
   those nodes' effective placements and bounds/host facts the shared pipeline consults. Opaque
   templates remain uncached, just as opaque raw analyses do. *)
let recompute_price_key ~static_indices self world =
  let buf = Buffer.create 1024 in
  let add = Buffer.add_string buf in
  add (Sexp.to_string ([%sexp_of: Indexing.static_symbol list] static_indices));
  add (Int.to_string self.Tn.uid);
  add ";";
  match world with
  | Error code ->
      add (Sexp.to_string ([%sexp_of: string] code));
      Some (Buffer.contents buf)
  | Ok (placements, computations) ->
      let cacheable = ref true in
      let emit_tn tn =
        add
          (Sexp.to_string
             ([%sexp_of:
                int
                * (Tn.memory_mode * Tn.provenance) option
                * Interval.t option
                * bool
                * bool
                * bool]
                ( tn.Tn.uid,
                  Tn.Placements.get placements tn,
                  Tn.bounds_candidate tn,
                  tn.Tn.observable,
                  tn.Tn.host_constant,
                  Host_inits.mem tn )))
      in
      emit_tn self;
      List.iter computations ~f:(fun (at, code) ->
          add (Sexp.to_string ([%sexp_of: Indexing.Index_vec.t option] at));
          Canonical_render.emit ~buf
            {
              emit_tn;
              emit_free_sym = (fun s -> add (Indexing.symbol_ident s));
              on_bind_loop = (fun _ ~id:_ ~shadowed -> if shadowed then cacheable := false);
              mark_incomplete = (fun () -> cacheable := false);
              mma = Canonical_render.Opaque_mma;
              initial_tokens = [];
            }
            code);
      Option.some_if !cacheable (Buffer.contents buf)

let memoized_recompute_price (price_memo : price_memo) ~pricer ~static_indices ~world tn =
  if not (Option.exists price_memo.pm_pricer ~f:(phys_equal pricer)) then (
    price_memo.pm_entries <- [];
    price_memo.pm_pricer <- Some pricer);
  let resolved = Result.map_error (world tn) ~f:(function `Store code | `Read code -> code) in
  let compute () = pricer ~static_indices (fun _ -> resolved) tn in
  match recompute_price_key ~static_indices tn resolved with
  | None -> compute ()
  | Some key -> (
      match List.Assoc.find price_memo.pm_entries key ~equal:String.equal with
      | Some price ->
          price_memo.pm_entries <-
            (key, price) :: List.Assoc.remove price_memo.pm_entries key ~equal:String.equal;
          price
      | None ->
          let price = compute () in
          price_memo.pm_entries <- List.take ((key, price) :: price_memo.pm_entries) 128;
          price)

(* The searchable decision dimensions (gh-555), read off the now-committed placements of
   {!specialize_proc}: cleanup has committed the surviving virtual candidates, and the
   backend-compile finalization ([default_to_most_local]) has not yet rewritten the cap
   provenances. *)
let compute_flip_candidates ~(input_ctx : optimize_ctx) ~(an_facts : analysis_facts)
    ~(price_memo : price_memo) ~traced_store ~walked_placements ~footprint_scoped
    ~footprint_retracted ~live_local ~program_position : flip_candidate list =
  let static_indices = an_facts.an_static_indices in
  let plc = input_ctx.placements in
  (* gh-ocannl-1777: equal-cost candidates are ordered by where the raw lowered code first touches
     them ([program_position]), never by node id. *)
  (* The world a read of a candidate is instantiated in, resolved once per node: both the pricer
     and the refusal below read it (gh-ocannl-1093). *)
  let worlds = Hashtbl.create (module Tnode) in
  let world tn =
    Hashtbl.find_or_add worlds tn ~default:(fun () ->
        match Map.find input_ctx.computations tn with
        | Some computations
          when observable_replay_reads_local ~static_indices
                 ~decide_where:(where_condition_decided static_indices)
                 walked_placements input_ctx.computations tn computations ->
            Error (`Store (Tn.provenance_to_string Tn.Observed_reader_reads_local))
        | Some computations ->
            computations_at_reads ~placements:walked_placements ~static_indices ~raw:an_facts.an_llc
              tn computations
        | None ->
            walked_computations ~ctx:input_ctx ~placements:walked_placements ~traced_store
              ~reverse_node_map:an_facts.an_reverse_node_map ~footprint_scoped ~static_indices
              ~live_local ~raw:an_facts.an_llc tn)
  in
  let price =
    memoized_recompute_price price_memo ~pricer:!recompute_pricer ~static_indices ~world
  in
  (* gh-ocannl-1093: the refusal the world already shows for a recompute reading — the walk's own
     verdict refuses both (the node is captured the same way whichever reading serves its reads), an
     unservable read site only the inlined one, which a footprint-scoped reading serves from scratch
     instead. A [`Materialize] flip is never refused: it recomputes nothing. *)
  let refusal tn (flip : reading) =
    match (flip, world tn) with
    | `Materialize, _ | _, Ok _ -> None
    | (`Inline | `Footprint), Error (`Store code) | `Inline, Error (`Read code) -> Some code
    | `Footprint, Error (`Read _) -> None
  in
  Map.fold traced_store ~init:[] ~f:(fun ~key:tn ~data:traced acc ->
      let one_hot = traced.prefers_virtual_one_hot && not traced.has_non_one_hot_setter in
      (* gh-ocannl-616: a node an earlier routine left virtual and this specialization
         footprint-scoped has no assignment here, yet its footprint reading is a decision the search
         may undo ([Context.decide_inline] restores ordinary inlining); its [`Materialize] direction
         is not open (no routine writes the buffer). *)
      let footprinted = Hashtbl.mem footprint_scoped tn in
      if
        ((not traced.has_assignment) && not footprinted)
        || one_hot || traced.is_scalar_constexpr || not traced.read_by_other
      then acc
      else
        (* gh-ocannl-616: the footprint form's standing for the node — chosen by this specialization
           ([footprinted]) or open to it ([cells]: every read footprintable and the scratch strictly
           smaller than the node, the payload the scratch cell count; a footprint as large as the
           node is a materialization under another name, and offering it would only crowd the
           surface's top-N budgets). A node whose footprint reading was retracted at a read site is
           not offered the flip again. The payload is the footprint reading's per-cell instantiation
           count, the basis the inlined reading's multiplicity is on. *)
        let per_cell =
          if
            (virtualize_settings ()).footprint_materialization
            && not (Hash_set.mem footprint_retracted tn)
          then
            match (Lazy.force an_facts.an_footprint) tn with
            | Footprint_cells { cells; per_cell; _ } when cells < Tn.num_elems tn -> Some per_cell
            | Footprint_cells _ | Not_footprintable _ -> None
          else None
        in
        let flips =
          (* The raw lineage entry (no intent fallback): only policy decisions are flippable. A node
             whose virtuality is declared intent (e.g. Mixed_prec.Twin_virtual) would make
             [Context.decide_materialized] a no-op and waste a search slot; reading the raw entry
             also keeps tnode-level intent provenances from coincidentally matching the cap
             provenances on the [`Inline] side. The default reading is decided HERE, where the
             placement and the footprint decision are both in hand (gh-ocannl-1017). *)
          match Tn.Placements.raw_entry plc tn with
          | Some (Virtual, _) when not (Tn.known_virtual tn || Tn.known_constant tn) ->
              (* A footprint-scoped node is virtual in the lineage; both of its neighbours in the
                 lattice are open. *)
              if footprinted then Some (`Footprint, [ `Materialize; `Inline ])
              else Some (`Inline, [ `Materialize ])
          | Some (Never_virtual, p) when is_cap_provenance p ->
              Some
                ( `Materialize,
                  if Option.is_some per_cell then [ `Inline; `Footprint ] else [ `Inline ] )
          | _ -> None
        in
        match flips with
        | None -> acc
        | Some (fc_default, flips) -> (
            (* A node no routine of this specialization writes (the inherited footprint-scoped one)
               has no [`Materialize] direction: nothing would write the buffer. Its default stays
               [`Footprint] all the same — the reading is a field, not an inference from which
               alternatives survive this filter (gh-ocannl-1017). *)
            let flips =
              if traced.has_assignment then flips else List.filter flips ~f:(equal_reading `Inline)
            in
            let mult = max 1 ((Lazy.force an_facts.an_read_multiplicity) tn) in
            (* One recompute per node, whichever alternatives it prices. *)
            let modeled = lazy (price tn) in
            let alternative fa_flip =
              (* The instantiations the flip's recompute reading performs, per read cell: the read
                 multiplicity for an inlined reading, the sites' fiber cardinalities for a
                 footprint-scoped one (gh-ocannl-616: one instantiation per scratch cell, so per
                 distinct read cell the fiber of the site's map — 1 for an injective site — and only
                 the instantiating side knows that count). *)
              let instantiations =
                match fa_flip with
                | `Footprint -> Option.value per_cell ~default:mult
                | `Materialize when footprinted -> Option.value per_cell ~default:mult
                | `Materialize | `Inline -> mult
              in
              (* gh-ocannl-637: the modeled op count of one recompute, times the instantiations; the
                 traced proxy (reduction extent × instantiations × transitive fan-in) where the
                 model's count is not exact. *)
              let modeled = Lazy.force modeled in
              let fa_recompute_cost =
                match modeled with
                | Some flops -> flops * instantiations
                | None -> traced.inline_reduction_extent * instantiations * traced.inline_fanin
              in
              {
                fa_flip;
                fa_recompute_cost;
                fa_modeled = Option.is_some modeled;
                fa_refused = refusal tn fa_flip;
              }
            in
            match
              List.map flips ~f:alternative
              |> List.stable_sort ~compare:(fun a b ->
                  Int.compare b.fa_recompute_cost a.fa_recompute_cost)
            with
            | [] -> acc
            | fc_alternatives -> { fc_tn = tn; fc_default; fc_alternatives } :: acc))
  |> List.sort ~compare:(fun a b ->
      (* Most expensive first by the node's most expensive alternative; equal costs in program
         order. *)
      let top fc = (List.hd_exn fc.fc_alternatives).fa_recompute_cost in
      match Int.compare (top b) (top a) with
      | 0 -> compare_program_order (Lazy.force program_position) a.fc_tn b.fc_tn
      | c -> c)

(* Re-box the root constructor of [an_facts.an_llc] once per specialization so that [phys_equal
   seg.source into.source] identifies segments projected from the SAME specialization (through
   [hermetic_copy], [Schedule.segment_optimized], etc.) and stays [false] across two distinct
   [specialize_proc] invocations even when both hit [analysis_cache] (where [an_facts.an_llc] is
   shared while each specialization allocates its own reconciled [traced_array] records). *)
let fresh_source_root = function
  | (Noop | Workgroup_barrier) as c -> c
  | Comment s -> Comment s
  | Staged_compilation f -> Staged_compilation f
  | Seq (a, b) -> Seq (a, b)
  | For_loop { index; from_; to_; body; axis } -> For_loop { index; from_; to_; body; axis }
  | Scan_loop { index; from_; to_; direction; carried; body } ->
      Scan_loop { index; from_; to_; direction; carried; body }
  | Zero_out tn -> Zero_out tn
  | Set { tn; idcs; llsc; debug } -> Set { tn; idcs; llsc; debug }
  | Set_dynamic { tn; idcs; dyn_axis; dyn_value; llsc; debug } ->
      Set_dynamic { tn; idcs; dyn_axis; dyn_value; llsc; debug }
  | Set_from_vec { tn; idcs; length; vec_unop; arg; debug } ->
      Set_from_vec { tn; idcs; length; vec_unop; arg; debug }
  | Set_local (id, sc) -> Set_local (id, sc)
  | Declare_local { id; needs_init } -> Declare_local { id; needs_init }
  | If { cond; body } -> If { cond; body }
  | Tile_mma { d; a; b; ta; tb; m; n; k; ldd; lda; ldb; lane; tile; fallback } ->
      Tile_mma { d; a; b; ta; tb; m; n; k; ldd; lda; ldb; lane; tile; fallback }

let%diagn2_sexp specialize_proc ?(blends_value_selects = false) ?(accum_prec = Fn.id)
    (input_ctx : optimize_ctx) ({ an_facts; an_price_memo } : analysis) : optimized =
  let static_indices = an_facts.an_static_indices in
  let llc = an_facts.an_llc in
  let traced_store = an_facts.an_traced_store in
  (* gh-ocannl-616: the footprint decisions of THIS specialization. Per routine rather than per
     lineage — a consumer routine can footprint-scope the reads of a node an earlier routine
     committed [Virtual] — so they live beside the placements table rather than in it; the payload
     is the cap a read the virtualizer cannot serve retracts to ([None]: fall back to inlining), and
     [footprint_retracted] records the nodes that happened to, so the decision surface does not
     offer the flip again. *)
  let footprint_scoped = Hashtbl.create (module Tnode) in
  let footprint_retracted = Hash_set.create (module Tnode) in
  (* gh-ocannl-1735: the scalar constexprs [decide_placements] preferred virtual, committed below
     once [virtual_llc] has asked every store and read site. *)
  let tentative_constexpr = Hash_set.create (module Tnode) in
  (* gh-ocannl-1620: the live reads of routine-local scratch, and whether this routine covers
     them. *)
  let local_read_covered tn =
    match (Lazy.force an_facts.an_live_coverage) tn with
    | `Covered -> true
    | `Covered_rmw_exempt _ | `Unknown _ -> false
  in
  let live_local tn =
    if not ((Lazy.force an_facts.an_live_reads) tn) then `Unread
    else if local_read_covered tn then `Covered
    else `Uncovered
  in
  (* gh-ocannl-1777, gh-ocannl-1877: where the raw lowered code first touches each node -- the order
     of the fan-in pass's traversal, and of equal-cost flip candidates below. *)
  let program_position = lazy (first_access_positions an_facts.an_llc) in
  let traced_store =
    decide_placements ~blends_value_selects input_ctx traced_store
      ~reads_covered:an_facts.an_reads_covered ~read_multiplicity:an_facts.an_read_multiplicity
      ~affine_replay_cap:an_facts.an_affine_replay_cap ~footprint:an_facts.an_footprint
      ~footprint_scoped ~tentative_constexpr ~live_local ~program_position
  in
  [%log "optimizing"];
  (* gh-ocannl-681: taken BEFORE virtualization, so cleanup can tell the scopes this pass was handed
     from the ones it mints and only retracts its own. *)
  let input_scopes = input_scope_ids llc in

  let virtual_llc_result, spliced_reads, retractable_observable_scopes, traced_store, optim_ctx =
    virtual_llc ~live_local input_ctx traced_store an_facts.an_reverse_node_map static_indices
      ~footprint_scoped ~footprint_retracted llc
  in
  (* gh-ocannl-1735: the deferred [40:scalar-constexpr] commitment. A preferred constant scalar that
     no site refused -- a refusal committed it [Never_virtual] in the walk, and the coverage rule
     may have placed it [On_device] -- is committed now, ahead of everything that reads the walk's
     placements: the snapshot below, the decision-coverage check and cleanup, which drops its
     setters. They see exactly what the commitment in [decide_placements] used to give them. *)
  Hash_set.iter tentative_constexpr ~f:(fun tn ->
      if Option.is_none (Tn.Placements.get optim_ctx.placements tn) then
        Tn.Placements.update optim_ctx.placements tn Virtual (Site "40:scalar-constexpr"));
  (* gh-ocannl-1011: the placements as the walk left them, before cleanup commits its own reading of
     the surviving candidates — the state a read is instantiated against, in the routine and in the
     flip-candidate pricer's synthetic read alike. *)
  let walked_placements = Tn.Placements.copy optim_ctx.placements in
  validate_virtualization_decision_coverage ~retractable_observable_scopes optim_ctx.placements
    virtual_llc_result;
  let llc, traced_store =
    post_virtualization_pipeline ~retractable_observable_scopes optim_ctx.placements traced_store
      ~input_scopes ~static_indices virtual_llc_result
  in
  let llc, traced_store =
    widen_narrow_scatters ~accum_prec ~static_indices optim_ctx.placements traced_store llc
  in
  refuse_uncovered_local_reads optim_ctx.placements ~static_indices llc;
  let uses_merge, spliced_rbw, traced_store =
    reconcile_traced_store optim_ctx.placements traced_store ~spliced_reads ~static_indices
      ~merge_node:an_facts.an_merge_node llc
  in
  (match llc with
  | Noop -> [%log "routine optimized to an empty schedule: every target virtualized (gh-611)"]
  | _ -> ());
  let flip_candidates =
    compute_flip_candidates ~input_ctx:optim_ctx ~an_facts ~price_memo:an_price_memo ~traced_store
      ~walked_placements ~footprint_scoped ~footprint_retracted ~live_local ~program_position
  in
  let optimize_ctx = optim_ctx in
  {
    traced_store;
    optimize_ctx;
    llc;
    (* A raw-declared merge node whose read was deferred away is dropped: keeping it would make
       linking demand a transfer the final schedule never consumes. *)
    merge_node = (if uses_merge then an_facts.an_merge_node else None);
    workgroup_shared = Set.empty (module Tnode);
    simdgroup_fragments = Set.empty (module Tnode);
    masked_fragments = Set.empty (module Tnode);
    swizzled = Map.empty (module Tnode);
    pipelined = Map.empty (module Tnode);
    privatized_tiles = [];
    zero_fringe = Set.empty (module Tnode);
    flip_candidates;
    spliced_rbw;
    source = fresh_source_root an_facts.an_llc;
  }

(* gh-560: the identity of a routine's analysis inputs — a canonical rendering of the raw lowered
   code plus everything else [analyze_proc] (and the lazy queries it closes over) consults,
   digested. The code walk is [Canonical_render.emit]; what follows is its identity policy plus the
   analysis-specific preamble. Opposite identity choices to [Schedule_cache.canonicalize]'s: tensor
   nodes and static symbols enter by IDENTITY ([Tn.uid]; the symbol's unique ident, with the mutable
   range facts that feed coverage universalization) because a cache hit reuses the stored analysis'
   code verbatim — a same-shape routine over different nodes or differently-bound statics must not
   share an entry — while loop binders and local-scope ids (minted fresh on every lowering) are
   alpha-renamed by first occurrence so sibling lowerings of one routine agree. Comment text is
   skipped: identical code under different names shares one analysis. Store [debug] annotations
   enter a companion section because [an.an_llc] preserves them verbatim for routine-log rendering:
   programs with identical annotations (such as blank stores or [reset_padding_regions]) still share
   an entry, while programs differing in store annotations do not alias. [None] = not cacheable: an
   opaque statement ([Staged_compilation]) or a duplicated binder would make the rendering
   unfaithful. *)
let analysis_digest (static_indices : Indexing.static_symbol list) (llc : t) : string option =
  let buf = Buffer.create 4096 in
  let add = Buffer.add_string buf in
  let cacheable = ref true in
  (* The read-modify-write exemption setting changes which reads the coverage and multiplicity
     queries count, so it is part of the analysis identity. *)
  if (virtualize_settings ()).inline_complex_computations then add "icc;";
  List.iter static_indices ~f:(fun ss ->
      add
        (Printf.sprintf "%s=[%s%s];"
           (Indexing.symbol_ident ss.Indexing.static_symbol)
           (Option.value_map ss.static_range ~default:"" ~f:Int.to_string)
           (if ss.used_as_extent then ";ext" else "")));
  Canonical_render.emit ~buf
    {
      (* Tensor nodes enter by identity: the stored analysis' code is reused verbatim. *)
      emit_tn = (fun tn -> add ("t" ^ Int.to_string tn.Tn.uid));
      (* Statics and any other free symbols render by their raw ident — see the preamble above. *)
      emit_free_sym = (fun s -> add (Indexing.symbol_ident s));
      on_bind_loop = (fun _ ~id:_ ~shadowed -> if shadowed then cacheable := false);
      mark_incomplete = (fun () -> cacheable := false);
      (* Schedule transforms construct [Tile_mma] after the optimization pipeline ran; it never
         reaches analysis. Defensive. *)
      mma = Canonical_render.Opaque_mma;
      initial_tokens = [];
    }
    llc;
  let rec emit_store_debug () (c : t) =
    (match c with
    | Set { debug; _ } | Set_dynamic { debug; _ } | Set_from_vec { debug; _ } ->
        add (Printf.sprintf "dbg%d:%s;" (String.length debug) debug)
    | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Declare_local _ | Workgroup_barrier
    | Seq _ | For_loop _ | Scan_loop _ | If _ | Set_local _ | Tile_mma _ ->
        ());
    fold_stmt_children ~stmt:emit_store_debug ~scalar:emit_scalar_debug ~init:() c
  and emit_scalar_debug () (sc : scalar_t) =
    fold_scalar_children ~stmt:emit_store_debug ~scalar:emit_scalar_debug ~init:() sc
  in
  add "|dbg:";
  emit_store_debug () llc;
  if not !cacheable then None
  else Some (Stdlib.Digest.to_hex (Stdlib.Digest.string (Buffer.contents buf)))

let alpha_digest ?(syms = []) ?(tn_token = fun tn -> "t" ^ Int.to_string tn.Tn.uid) (llc : t) :
    string =
  let buf = Buffer.create 4096 in
  let add = Buffer.add_string buf in
  let free = Hashtbl.create (module Indexing.Symbol) in
  let free_token s =
    match Hashtbl.find free s with
    | Some tok -> tok
    | None ->
        let tok = "f" ^ Int.to_string (Hashtbl.length free) in
        Hashtbl.set free ~key:s ~data:tok;
        tok
  in
  List.iter syms ~f:(fun s -> ignore (free_token s : string));
  Canonical_render.emit ~buf
    {
      emit_tn = (fun tn -> add (tn_token tn));
      emit_free_sym = (fun s -> add (free_token s));
      on_bind_loop = (fun _ ~id:_ ~shadowed -> if shadowed then add "!shadowed");
      mark_incomplete = (fun () -> add "!incomplete");
      mma = Canonical_render.Structural_mma;
      initial_tokens = [];
    }
    llc;
  Stdlib.Digest.to_hex (Stdlib.Digest.string (Buffer.contents buf))

(* gh-560: sibling candidate compiles of one routine (the placement A/B arms, flip refinements and
   schedule candidates of [Train.tune_placements] / [Autotune.tune] each re-lower the routine from
   the same assignments) share one [analyze_proc] result and replay only [specialize_proc]. Safe by
   the gh-555 hermeticity contract: the analysis facts are immutable and persistent,
   [specialize_proc] starts directly from [an_facts.an_traced_store] in O(1) without copying, and
   the bounded scalar-price memo is the only shared specialization state. Bounded, process-global,
   move-to-front on hit; entries keyed by stale [Tn.uid]s can never alias fresh nodes (uids are
   never reused), they just age out. *)
let analysis_cache_capacity = 8
let analysis_cache : (string * analysis) list ref = ref []
let analysis_cache_hits = ref 0
let analysis_cache_misses = ref 0
let analysis_cache_stats () = (!analysis_cache_hits, !analysis_cache_misses)
let clear_analysis_cache () = analysis_cache := []

(* Entries retain their routines' code, hence their tensor nodes: drop them before an accessibility
   snapshot — the diagnostic reports user-code liveness, not cache retention. *)
let () = Tn.register_before_accessibility_snapshot clear_analysis_cache

let cached_analyze_proc (static_indices : Indexing.static_symbol list) (llc : t) : analysis =
  match analysis_digest static_indices llc with
  | None -> analyze_proc static_indices llc
  | Some key -> (
      match List.Assoc.find !analysis_cache key ~equal:String.equal with
      | Some an ->
          Int.incr analysis_cache_hits;
          analysis_cache := (key, an) :: List.Assoc.remove !analysis_cache key ~equal:String.equal;
          (* Re-run the (cheap) written-bounds pinning: it is idempotent on this routine's nodes,
             but its raising guard — a writer compiled after a reader settled the written node's
             bounds — must fire regardless of the cache (see [pin_device_written_bounds]). *)
          pin_device_written_bounds an.an_facts.an_llc;
          an
      | None ->
          Int.incr analysis_cache_misses;
          let an = analyze_proc static_indices llc in
          analysis_cache := List.take ((key, an) :: !analysis_cache) analysis_cache_capacity;
          an)

(* Whether a subtree holds a [Staged_compilation]: a callback emitting code no analysis can inspect
   -- a scan containing one has no checkable contract, and a kernel holding one may read any node it
   has a pointer to. *)
let rec has_staged_compilation (llc : t) : bool =
  match llc with
  | Staged_compilation _ -> true
  | _ -> exists_stmt_children ~stmt:has_staged_compilation ~scalar:scalar_has_staged llc

and scalar_has_staged (llsc : scalar_t) : bool =
  exists_scalar_children ~stmt:has_staged_compilation ~scalar:scalar_has_staged llsc

(** gh-ocannl-696: the well-formedness contract of {!t.Scan_loop}, as a message rather than an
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
let scan_loop_violation (plc : Tn.Placements.t) (root : t) : string option =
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
            if not (Tn.Placements.known_virtual plc prev.tn) then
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

let validate_scan_loops plc (llc : t) : unit =
  Option.iter (scan_loop_violation plc llc) ~f:(fun msg ->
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
    (gh-ocannl-1384) each broke it once. Applied by {!optimize} on the way in, ahead of the analysis
    cache, so lowering's generators are held to it; hand-built IR must mint a fresh symbol per loop
    too. Entry-only by design, unlike {!validate_scope_bodies}: past [optimize], schedule rewrites
    emit sibling nests that share symbols (the staging transfer nests), and the renderer and the
    post-optimize analyses accept that shape. *)
let validate_loop_binders static_indices (llc : t) : unit =
  Option.iter (loop_binder_violation static_indices llc) ~f:(fun msg ->
      invalid_arg ("Low_level.validate_loop_binders: " ^ msg))

(* gh-ocannl-1485: a slice-alias view ([Tnode.alias_of], gh-ocannl-293 293a) owns no buffer, so
   lowering redirects every access of one to its parent through [Assignments.resolve_alias]. A path
   that forgets the redirect fails silently or far from the cause: a [Zero_out] of a view wrote
   nothing and left the parent's cells as they were (gh-ocannl-1475), and the one check that could
   notice, [C_syntax.compile_proc]'s kernel-parameter refusal, fires only where the view becomes a
   parameter -- loud on the cc path, silent on the as-written one. This walk covers every construct
   that addresses a node's buffer instead. Scope ids ([Set_local], [Get_local], [Declare_local], a
   [Local_scope]'s or a scan's carried id) are not checked: a local is a register, and addresses no
   buffer. *)
let slice_alias_violation (root : t) : string option =
  let exception Malformed of string in
  let check ~what tn =
    match Tn.alias_of tn with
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

let validate_no_slice_aliases ?(site = "Low_level.validate_no_slice_aliases") (llc : t) : unit =
  Option.iter (slice_alias_violation llc) ~f:(fun msg -> invalid_arg (site ^ ": " ^ msg))

(* gh-ocannl-2542: canonicalize float subtractive self-accumulations inside reduction loops so the
   rest of the compiler sees a standard associative-commutative [Add] reduction.

   Closed allowlist: rewrites ONLY a static [Set] of the form [Set { tn; idcs; llsc = Binop
   (Ops.Sub, (Get (tn', idcs'), p_acc), (b, p_b)); _ }] where: - [Ops.is_float (Lazy.force
   tn.Tn.storage_prec)] (IEEE-754 negation is an exact sign-bit flip, so [a + (-b)] equals [a - b]
   across all finite values, signed zeros, and infinities, and preserves NaN-ness — IEEE arithmetic
   does not prescribe NaN sign/payload bits — while excluding signed-integer [-INT_MIN] UB and
   unsigned promotions); - [Tn.equal tn tn'] and [Array.equal Indexing.equal_axis_index idcs idcs']
   (left-operand self-accumulation [acc = acc - b]; right-operand [b - acc] is an alternating
   recurrence and is left alone); - [not (scalar_mentions_tn ~merge_buffer:false tn b)] ([b] does
   not read [tn]); - at least one enclosing live [For_loop] ([to_ >= from_]) binds a symbol not
   mentioned in [idcs] (so pointwise updates such as SGD [p =- lr * delta] and 0-D scalar updates
   stay [Sub]).

   Deliberately excluded: integer precisions, non-reduction/pointwise [Sub], right-hand [b - acc],
   self-referencing [b], [Set_local] inside pre-existing [Local_scope] (preserving the non-reduction
   recurrence boundary test/operations/accum_width.ml pins), [Set_dynamic] scatters, and raw
   [analyze_proc] / [specialize_proc] probes.

   The new [Unop (Ops.Neg, (b, p_b))] carries annotation [p_tn = Lazy.force tn.Tn.storage_prec],
   matching the homogeneous [Add] slot's storage precision so [validate_operand_precisions] accepts
   it at both gates. Because [Add] and [Neg] are homogeneous operators
   (docs/agent-notes/backend-precision-and-simd.md, "Storage and compute precision"), a localized
   widened accumulator under [Bf16_wide] evaluates the full update expression — including [b] and
   [Neg] — at the accumulator's widened precision (matching the intended [Bf16_wide] contract for
   additive reductions), whereas under [Bf16_narrow] on storage-resident backends it evaluates at
   storage precision. Running ahead of [cached_analyze_proc] ensures both virtualized and
   materialized placements receive the same [Ops.Add] reduction classification (accumulator
   residency and Metal's localized [volatile_serial_accumulation] protection). *)
let canonicalize_sub_accumulations (llc : t) : t =
  let rec go ~enclosing_for (c : t) : t =
    match c with
    | For_loop { index; from_; to_; _ } ->
        let enclosing_for = if to_ >= from_ then index :: enclosing_for else enclosing_for in
        map_stmt_bodies ~stmt:(go ~enclosing_for) c
    | Set ({ tn; idcs; llsc = Binop (Ops.Sub, (Get (tn', idcs'), p_acc), (b, p_b)); _ } as r) ->
        let p_tn = tn_prec tn in
        if
          Ops.is_float p_tn
          && same_cell (tn, idcs) (tn', idcs')
          && (not (scalar_mentions_tn ~merge_buffer:false tn b))
          && List.exists enclosing_for ~f:(fun s ->
              not (Indexing.Index_vec.exists idcs ~f:(axis_index_mentions_symbol s)))
        then
          Set
            {
              r with
              llsc = Binop (Ops.Add, (Get (tn', idcs'), p_acc), (Unop (Ops.Neg, (b, p_b)), p_tn));
            }
        else c
    (* A scan's binder is not an enclosing [For_loop]; scalars (scope bodies included) are not
       entered. *)
    | _ -> map_stmt_bodies ~stmt:(go ~enclosing_for) c
  in
  go ~enclosing_for:[] llc

(* gh-ocannl-2811: a narrow node's store whose value only selects -- a [Where] tree, through
   projections, whose leaves are each a read or a literal -- and selects at least one value that
   narrows into the node (a read {!narrows_into} its precision, or an integer literal it may not
   hold) rounds whichever value it selects, in either placement. Rounding commutes with selection,
   so the store's own rounding is a rounding of each read and integer leaf, and it is written here,
   in the producer's code, before any placement or reader sees it: every placement, every reader
   (whichever arms its replay elides) and every later write of the node then observes the stored
   value. A leaf of the node's own precision is rounded too, since it may read a virtual node whose
   arithmetic computes wider (gh-ocannl-2809 inlines it under the rounding). Each leaf converts
   directly, as a narrowing read does: a materialized store of an f64 or integer leaf used to
   convert through the compute precision first, rounding twice; an integer literal ([Constant_bits])
   keeps its int64 conversion, the backend's exact codec, and a [Constant] is rounded at lowering
   (gh-ocannl-2046). The tree is read as written, no condition consulted: a [Where] with an arm
   computing anything, a [Max] or a [Relu] included, is arithmetic, gh-ocannl-1965's, untouched,
   whether or not a condition can reach that arm. *)
let round_selected_reads (llc : t) : t =
  (* Whether [prec] holds the integer [b] exactly. Its odd part must fit the significand; then
     [Int64.to_float] is exact, and [Ops.round_to_prec] decides the exponent range. *)
  let int64_held ~prec b =
    Int64.equal b 0L
    ||
    let odd = Int64.shift_right b (Int64.ctz b) in
    let width = if Int64.equal odd (-1L) then 1 else 64 - Int64.clz (Int64.abs odd) in
    width <= Ops.significand_bits prec
    &&
    let x = Int64.to_float b in
    Float.equal (Ops.round_to_prec prec x) x
  in
  let selection ~prec v =
    (* [Some narrowing] over a [Where] tree of reads and literals, [None] for anything computed. The
       tree is read as written: no condition is consulted, so an arm computing anything makes the
       store arithmetic whether or not a condition reaches it. *)
    let rec leaves v =
      match strip_projections v with
      | Ternop (Where, _, (a, _), (b, _)) -> Option.map2 (leaves a) (leaves b) ~f:( || )
      | Constant _ -> Some false
      | Constant_bits b -> Some (not (int64_held ~prec b))
      | v -> Option.map (stored_read_prec v) ~f:(fun from -> narrows_into ~from ~to_:prec)
    in
    match strip_projections v with
    | Ternop (Where, _, _, _) -> Option.value (leaves v) ~default:false
    | _ -> false
  in
  let rec round_leaves ~prec ((v, ann) as a : scalar_arg) : scalar_arg =
    match v with
    | Ternop (Where, c, x, y) -> (Ternop (Where, c, round_leaves ~prec x, round_leaves ~prec y), ann)
    | Unop (Identity, x) -> (Unop (Identity, round_leaves ~prec x), ann)
    | Binop (Arg1, x, y) -> (Binop (Arg1, round_leaves ~prec x, y), ann)
    | Binop (Arg2, x, y) -> (Binop (Arg2, x, round_leaves ~prec y), ann)
    | Round_read (_, t) when Ops.equal_prec t prec -> a
    | Constant_bits b -> (Round_read (Read_constant_bits b, prec), prec)
    | _ when Option.is_some (stored_read_prec v) -> (
        match read_of_scalar v with Some r -> (Round_read (r, prec), prec) | None -> a)
    | _ -> a
  in
  let rec stmt (c : t) : t =
    match c with
    | Set ({ tn; llsc; _ } as set) when Ops.is_narrow_float (Lazy.force tn.Tn.storage_prec) ->
        let prec = Lazy.force tn.Tn.storage_prec in
        if selection ~prec llsc then Set { set with llsc = fst (round_leaves ~prec (llsc, prec)) }
        else c
    | Seq (a, b) -> Seq (stmt a, stmt b)
    | For_loop ({ body; _ } as l) -> For_loop { l with body = stmt body }
    | If ({ body; _ } as g) -> If { g with body = stmt body }
    | Scan_loop ({ body; _ } as l) -> Scan_loop { l with body = stmt body }
    | Noop | Comment _ | Staged_compilation _ | Workgroup_barrier | Zero_out _ | Set _
    | Set_dynamic _ | Set_from_vec _ | Set_local _ | Declare_local _ | Tile_mma _ ->
        c
  in
  stmt llc

let optimize_proc ~blends_value_selects ~accum_prec (input_ctx : optimize_ctx) static_indices llc =
  (* gh-ocannl-584: the pipeline's entry gate for scope purity, ahead of the analysis cache so a
     digest hit cannot skip it. Codegen's gate alone would not do: [hoist_cross_statement_cse] lifts
     a body shared by sibling statements to a top-level [Declare_local] + body, which moves an
     impure body's write out of any [Local_scope] -- past the later check, and executing once
     instead of once per user statement. Catch it while it is still visibly a body. *)
  validate_scope_bodies llc;
  (* gh-ocannl-2258: a read that can leave its node sits under an index guard of its own, same
     two-gate discipline (codegen holds the exit gate). *)
  validate_guarded_reads ~site:"Low_level.optimize_proc" ~inline_single_assignments:true
    ~static_indices llc;
  (* gh-ocannl-696: the scan contract, same two-gate discipline (codegen holds the exit gate). *)
  validate_scan_loops input_ctx.placements llc;
  (* gh-ocannl-1402: one binder per loop symbol, no free symbol -- a lowering generator's defect,
     refused where it is still the generator's shape rather than misread downstream. *)
  validate_loop_binders static_indices llc;
  (* gh-ocannl-1485: no access of a bufferless slice-alias view, whoever built the code -- the
     assignments lowering, the rewrite tier, or a hand-built routine. *)
  validate_no_slice_aliases ~site:"Low_level.optimize_proc" llc;
  (* gh-ocannl-1709: an operand annotation a homogeneous operator would ignore is a request, not a
     description, refused while it is still the builder's shape. *)
  validate_operand_precisions ~site:"Low_level.optimize_proc" llc;
  let llc = round_selected_reads llc in
  let llc = canonicalize_sub_accumulations llc in
  specialize_proc ~blends_value_selects ~accum_prec input_ctx
    (cached_analyze_proc static_indices llc)

open Indexing.Doc_helpers

let function_header_doc ?name ?static_indices () =
  let open PPrint in
  match (name, static_indices) with
  | Some name, Some static_indices ->
      !^name ^^ space
      ^^ parens (separate comma_sep (List.map ~f:pp_static_symbol static_indices))
      ^^ colon ^^ space
  | Some name, None -> !^name ^^ colon ^^ space
  | _ -> empty

let build_ident_minter ?no_dots ?blacklist ?reserved_prefixes ?reserved llcs =
  let ident_style = Tn.get_style ~arg_name:"ll_ident_style" ?no_dots () in
  let minter =
    Tn.Ident_minter.create ?blacklist ?reserved_prefixes ?reserved ~reserve_id_namespace:true
      ident_style
  in
  let visit = Tn.Ident_minter.visit minter in
  let rec loop (c : t) =
    (match classify_statement c with
    | Scan -> (
        match c with
        | Scan_loop { carried; _ } -> List.iter carried ~f:(fun cr -> visit cr.prev.tn)
        | _ -> ())
    | Zero_write tn | Indexed_write (tn, _) | Dynamic_write tn -> visit tn
    | Local_write -> ( match c with Set_local ({ tn; _ }, _) -> visit tn | _ -> ())
    | Local_decl -> ( match c with Declare_local { id = { tn; _ }; _ } -> visit tn | _ -> ())
    | Cooperative_write { d = d_tn; a = a_tn; b = b_tn } ->
        visit d_tn;
        visit a_tn;
        visit b_tn
    | Benign | Structural | Guard | Sync_effect | Opaque_effect -> ());
    fold_stmt_children ~stmt:(fun () s -> loop s) ~scalar:(fun () s -> loop_scalar s) ~init:() c
  and loop_scalar fc =
    (match fc with
    | Local_scope { id = { tn; _ }; _ }
    | Get_merge_buffer (tn, _)
    | Get (tn, _)
    | Get_dynamic { tn; _ }
    | Get_local { tn; _ } ->
        visit tn
    | _ -> ());
    fold_scalar_children ~stmt:(fun () s -> loop s) ~scalar:(fun () s -> loop_scalar s) ~init:() fc
  in
  Array.iter ~f:loop llcs;
  minter

(* {!get_ident_within_code} without the code-name registration: the identifiers alone, for a reader
   that must spell nodes as a dump does without recording names a dump was never asked for. *)
let mint_idents ?no_dots ?blacklist ?reserved_prefixes ?reserved llcs =
  Tn.Ident_minter.finish ~register:false
    (build_ident_minter ?no_dots ?blacklist ?reserved_prefixes ?reserved llcs)

let get_ident_within_code ?no_dots ?blacklist ?reserved_prefixes ?reserved llcs =
  Tn.Ident_minter.finish ~register:true
    (build_ident_minter ?no_dots ?blacklist ?reserved_prefixes ?reserved llcs)

(* A node's storage precision as a printer may read it: forced already, or specified (which forcing
   cannot change); [None] otherwise. Forcing [storage_prec] settles the precision, after which
   [Tn.update_prec] refuses a change (the forced-read refusal,
   docs/agent-notes/graph-and-autodiff.md), so the public printers never force it. *)
let settled_prec (tn : Tn.t) =
  if Lazy.is_val tn.storage_prec then Some (Lazy.force tn.storage_prec)
  else Tn.get_specified_prec tn

(* The [<prec>] text [output_prec_in_ll_files] appends to a node's name in the public printers. *)
let unforced_prec_text tn =
  match settled_prec tn with Some prec -> Ops.prec_string prec | None -> "unsettled"

(* The precision [to_doc_cstyle] spells a statement's C syntax at, and the note it appends: a node
   whose precision is unsettled is shown at single precision, and the statement says so. *)
let cstyle_prec tn =
  match settled_prec tn with
  | Some prec -> (prec, PPrint.empty)
  | None -> (Ops.single, PPrint.string " /* precision unsettled */")

(* How the public printers show a [Staged_compilation]: its text is its callback's output, and a
   printer that called the callback would run code the renderer calls for the emitted text. *)
let opaque_staged _callback = PPrint.string "/* staged compilation */"

(* Operator spelling and per-statement precision policy for {!doc_of_code_with}: one value for
   C-style dumps ({!cstyle_syntax}) and one for [%cd] dumps ({!cd_syntax}). *)
type ll_syntax = {
  stmt_prec : Tn.t -> Ops.prec * PPrint.document;
  vec_unop :
    Ops.prec -> Ops.vec_unop -> length_doc:PPrint.document -> PPrint.document -> PPrint.document;
  ternop :
    Ops.prec ->
    Ops.ternop ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document;
  binop : Ops.prec -> Ops.binop -> PPrint.document -> PPrint.document -> PPrint.document;
  unop : Ops.prec -> Ops.unop -> PPrint.document -> PPrint.document;
}

let cstyle_syntax : ll_syntax =
  let open PPrint in
  {
    stmt_prec = cstyle_prec;
    vec_unop =
      (fun prec op ~length_doc:_ arg_doc ->
        let prefix, postfix = Ops.vec_unop_c_syntax prec op in
        string prefix ^^ arg_doc ^^ string postfix);
    ternop =
      (fun prec op v1 v2 v3 ->
        let prefix, comma1, comma2, postfix = Ops.ternop_c_syntax prec op in
        group
          (string prefix ^^ v1 ^^ string comma1 ^^ space ^^ v2 ^^ string comma2 ^^ space ^^ v3
         ^^ string postfix));
    binop =
      (fun prec op v1 v2 ->
        let prefix, infix, postfix = Ops.binop_c_syntax prec op in
        group (string prefix ^^ v1 ^^ string infix ^^ space ^^ v2 ^^ string postfix));
    unop =
      (fun prec op v ->
        let prefix, postfix = Ops.unop_c_syntax prec op in
        string prefix ^^ v ^^ string postfix);
  }

let cd_syntax : ll_syntax =
  let open PPrint in
  {
    stmt_prec = (fun _ -> (Ops.Void_prec, empty));
    vec_unop =
      (fun _prec op ~length_doc arg_doc ->
        string (Ops.vec_unop_cd_syntax op)
        ^^ string "(" ^^ arg_doc ^^ string ", " ^^ length_doc ^^ string ")");
    ternop =
      (fun _prec op v1 v2 v3 ->
        let prefix = Ops.ternop_cd_syntax op in
        group
          (string prefix ^^ parens (v1 ^^ string "," ^^ space ^^ v2 ^^ string "," ^^ space ^^ v3)));
    binop =
      (fun _prec op v1 v2 ->
        if Ops.is_binop_nice_infix op then
          let infix = Ops.binop_cd_syntax op in
          group (parens (v1 ^^ space ^^ string infix ^^ space ^^ v2))
        else
          let prefix = Ops.binop_cd_fallback_syntax op in
          group (string prefix ^^ parens (v1 ^^ string "," ^^ space ^^ v2)));
    unop =
      (fun _prec op v ->
        let prefix = Ops.unop_cd_syntax op in
        string prefix ^^ parens v);
  }

(* The shared printer behind {!to_doc_cstyle}, {!to_doc}, {!ll_dump_doc}, and
   {!store_source_printer}, spelling nodes through [ident_label] and operators through [syntax].
   [staged] prints a [Staged_compilation] from its callback. *)
let doc_of_code_with ~syntax ~(ident_label : Tn.t -> string) ~staged =
  let open PPrint in
  let doc_ident la =
    let base = string (ident_label la) in
    if Utils.get_global_flag ~default:false ~arg_name:"output_prec_in_ll_files" then
      base ^^ string ("<" ^ unforced_prec_text la ^ ">")
    else base
  in
  let doc_local { tn; scope_id } = string (scope_local_prefix scope_id) ^^ doc_ident tn in

  let rec doc_of_code c =
    match c with
    | Noop -> empty
    | Seq (c1, c2) ->
        let docs =
          List.filter_map [ c1; c2 ] ~f:(function Noop -> None | c -> Some (doc_of_code c))
        in
        separate hardline docs
    | For_loop { index = i; from_; to_; body; axis } ->
        let header =
          string (axis_type_label axis ^ " ")
          ^^ pp_symbol i ^^ string " = " ^^ int from_ ^^ string " to " ^^ int to_ ^^ string " {"
        in
        let body_doc = nest 2 (break 1 ^^ doc_of_code body) in
        group (header ^^ body_doc ^^ break 1 ^^ string "}")
    | Scan_loop { index = i; from_; to_; direction; carried; body } ->
        let dir = match direction with Forward -> "" | Backward -> " backward" in
        let carry { prev; next; init } =
          let prec, note = syntax.stmt_prec prev.tn in
          doc_local prev ^^ string " <- " ^^ doc_local next ^^ string " := "
          ^^ doc_of_float prec init ^^ note
        in
        let header =
          string ("scan" ^ dir ^ " ")
          ^^ pp_symbol i ^^ string " = " ^^ int from_ ^^ string " to " ^^ int to_
          ^^ string " carrying ["
          ^^ separate (string "; ") (List.map carried ~f:carry)
          ^^ string "] {"
        in
        let body_doc = nest 2 (break 1 ^^ doc_of_code body) in
        group (header ^^ body_doc ^^ break 1 ^^ string "}")
    | Workgroup_barrier -> string "workgroup_barrier;"
    | Tile_mma
        { d = d_tn, d_idcs; a = a_tn, a_idcs; b = b_tn, b_idcs; ta; tb; m; n; k; lane; fallback; _ }
      ->
        let transposed t = if t then string "^T" else empty in
        let header =
          string (Printf.sprintf "tile_mma<%dx%dx%d>@" m n k)
          ^^ pp_symbol lane ^^ string " " ^^ doc_ident d_tn
          ^^ brackets (pp_indices d_idcs)
          ^^ string " += " ^^ doc_ident a_tn
          ^^ brackets (pp_indices a_idcs)
          ^^ transposed ta ^^ string " * " ^^ doc_ident b_tn
          ^^ brackets (pp_indices b_idcs)
          ^^ transposed tb ^^ string " fallback {"
        in
        group (header ^^ nest 2 (break 1 ^^ doc_of_code fallback) ^^ break 1 ^^ string "}")
    | If { cond = c, cprec; body } ->
        let header = string "if " ^^ doc_of_float cprec c ^^ string " != 0 {" in
        group (header ^^ nest 2 (break 1 ^^ doc_of_code body) ^^ break 1 ^^ string "}")
    | Zero_out tn -> string "zero_out " ^^ doc_ident tn ^^ string ";"
    | Set p ->
        let prec, note = syntax.stmt_prec p.tn in
        group
          (doc_ident p.tn
          ^^ brackets (pp_indices p.idcs)
          ^^ string " := " ^^ doc_of_float prec p.llsc ^^ string ";" ^^ note)
    | Set_dynamic p ->
        let prec, note = syntax.stmt_prec p.tn in
        let v, vprec = p.dyn_value in
        group
          (doc_ident p.tn
          ^^ brackets (pp_indices p.idcs)
          ^^ string (Printf.sprintf "@dyn[%d]=" p.dyn_axis)
          ^^ parens (doc_of_float vprec v)
          ^^ string " := " ^^ doc_of_float prec p.llsc ^^ string ";" ^^ note)
    | Set_from_vec p ->
        let prec, note = syntax.stmt_prec p.tn in
        (* TODO: this assumes argument is generated from the high-level code, which means it is
           either Get or Local_scope -- they don't need precision. *)
        let arg_scalar, _arg_prec = p.arg in
        let length_doc = string ("<" ^ Int.to_string p.length ^ ">") in
        let vec_result =
          syntax.vec_unop prec p.vec_unop ~length_doc (doc_of_float Ops.Void_prec arg_scalar)
        in
        group
          (doc_ident p.tn
          ^^ brackets (pp_indices p.idcs)
          ^^ length_doc ^^ string " := " ^^ vec_result ^^ string ";" ^^ note)
    | Comment message -> string ("/* " ^ message ^ " */")
    | Staged_compilation callback -> staged callback
    | Set_local (id, llsc) ->
        let prec, note = syntax.stmt_prec id.tn in
        group (doc_local id ^^ string " := " ^^ doc_of_float prec llsc ^^ string ";" ^^ note)
    | Declare_local { id; _ } -> group (string "declare " ^^ doc_local id ^^ string ";")
  and doc_of_float prec value =
    match value with
    | Local_scope { id; body; _ } ->
        group
          (doc_local id ^^ string " {"
          ^^ nest 2 (break 1 ^^ doc_of_code body)
          ^^ break 1 ^^ string "}")
    | Get_local id -> doc_local id
    | Get_merge_buffer (source, idcs) ->
        group (doc_ident source ^^ string ".merge" ^^ brackets (pp_indices idcs))
    | Get (tn, idcs) -> group (doc_ident tn ^^ brackets (pp_indices idcs))
    | Get_dynamic { tn; idcs; dyn_axis; dyn_value = v, vprec } ->
        group
          (doc_ident tn
          ^^ brackets (pp_indices idcs)
          ^^ string (Printf.sprintf "@dyn[%d]=" dyn_axis)
          ^^ parens (doc_of_float vprec v))
    | Constant c -> string (Utils.decimal_float_literal c)
    | Constant_bits i -> string (Printf.sprintf "0x%LX" i)
    | Embed_index idx ->
        let idx_doc = pp_axis_index idx in
        if PPrint.is_empty idx_doc then string "0" else idx_doc
    | Ternop (op, (v1, _), (v2, _), (v3, _)) ->
        syntax.ternop prec op (doc_of_float prec v1) (doc_of_float prec v2) (doc_of_float prec v3)
    | Binop (Arg1, (v1, _), _v2) -> doc_of_float prec v1
    | Binop (Arg2, _v1, (v2, _)) -> doc_of_float prec v2
    | Binop (op, (v1, _), (v2, _)) ->
        syntax.binop prec op (doc_of_float prec v1) (doc_of_float prec v2)
    | Unop (Identity, (v, _)) -> doc_of_float prec v
    | Round_read (r, t) ->
        string ("round_" ^ Ops.prec_string t) ^^ parens (doc_of_float t (scalar_of_read r))
    | Unop (op, (v, _)) -> syntax.unop prec op (doc_of_float prec v)
  in
  doc_of_code

let to_doc_with ~syntax ~staged ?name ?static_indices () llc =
  let doc_of_code = doc_of_code_with ~syntax ~ident_label:(mint_idents [| llc |]) ~staged in
  PPrint.(hardline ^^ nest 2 (function_header_doc ?name ?static_indices () ^^ doc_of_code llc))

let to_doc_cstyle ?name ?static_indices () llc =
  to_doc_with ~syntax:cstyle_syntax ~staged:opaque_staged ?name ?static_indices () llc

let to_doc ?name ?static_indices () llc =
  to_doc_with ~syntax:cd_syntax ~staged:opaque_staged ?name ?static_indices () llc

(* The [.ll] dumps [optimize] writes: {!to_doc}'s text, except that a [Staged_compilation] prints
   its callback's output. Uses {!mint_idents} and {!unforced_prec_text} (via {!settled_prec}) so
   dumping registers no code names and forces no unsettled storage precision. *)
let ll_dump_doc ~name ~static_indices llc =
  to_doc_with ~syntax:cd_syntax ~staged:(fun callback -> callback ()) ~name ~static_indices () llc

let store_source_text doc =
  let b = Buffer.create 100 in
  PPrint.ToBuffer.pretty 0.7 100 b doc;
  Buffer.contents b

let store_source_printer ?reserved llcs =
  let doc_of_code =
    doc_of_code_with ~syntax:cd_syntax ~ident_label:(mint_idents ?reserved llcs)
      ~staged:opaque_staged
  in
  fun stmt -> store_source_text (doc_of_code stmt)

let%diagn2_sexp optimize ?(blends_value_selects = false) ?(accum_prec = Fn.id)
    (input_ctx : optimize_ctx) ~unoptim_ll_source ~ll_source ~(name : string)
    (static_indices : Indexing.static_symbol list) (llc : t) : optimized =
  Option.iter unoptim_ll_source ~f:(fun callback ->
      callback (ll_dump_doc ~name ~static_indices llc));
  let result = optimize_proc ~blends_value_selects ~accum_prec input_ctx static_indices llc in
  Option.iter ll_source ~f:(fun callback -> callback (ll_dump_doc ~name ~static_indices result.llc));
  result

(* The accumulator transfers [Schedule.contract_tensorized_accumulator] synthesizes around a
   persistent fragment's reduction: lane { if lane==0 { fragment <- target } } (the init) and lane {
   if lane==0 { target <- fragment } } (the store). Shared by the renderer's fragment-scope
   recognition ([C_syntax]) and the cost model's operand-load count, so both read the region the
   same way. *)
let is_lane0_guard lane = function
  | Binop (Ops.Cmpeq, (Embed_index (Indexing.Iterator guard_lane), _), (Constant zero, _))
  | Binop (Ops.Cmpeq, (Constant zero, _), (Embed_index (Indexing.Iterator guard_lane), _)) ->
      Indexing.equal_symbol lane guard_lane && Float.equal zero 0.
  | _ -> false

let fragment_transfer ~into_fragment = function
  | For_loop
      { index = lane; from_ = 0; to_; axis = Workgroup; body = If { cond = cond, _; body }; _ }
    when is_lane0_guard lane cond ->
      let rec descend syms = function
        | For_loop { index; axis = Serial; body; _ } -> descend (index :: syms) body
        | Set { tn = fragment; llsc = Get (target, target_idcs); _ } when into_fragment ->
            Some (lane, to_ + 1, fragment, target, target_idcs, syms)
        | Set { tn = target; llsc = Get (fragment, _); idcs = target_idcs; _ }
          when not into_fragment ->
            Some (lane, to_ + 1, fragment, target, target_idcs, syms)
        | _ -> None
      in
      descend [] body
  | _ -> None

let lane_selected_writes (llc : t) : Tn.t list =
  let acc = ref [] in
  let add tn = if not (List.mem !acc tn ~equal:Tn.equal) then acc := tn :: !acc in
  let rec walk ~lanes ~selected (c : t) =
    match c with
    | For_loop { index; axis = Workgroup; body; _ } -> walk ~lanes:(index :: lanes) ~selected body
    | If { cond = cond, _; body } ->
        walk ~lanes
          ~selected:(selected || List.exists lanes ~f:(fun l -> is_lane0_guard l cond))
          body
    | Tile_mma { d = tn, _; _ } -> if selected then add tn
    | _ ->
        if selected then Option.iter (direct_write c) ~f:add;
        fold_stmt_children
          ~stmt:(fun () s -> walk ~lanes ~selected s)
          ~scalar:(fun () _ -> ())
          ~init:() c
  in
  walk ~lanes:[] ~selected:false llc;
  List.rev !acc

(* The target's leading-dimension stride: the stride of the axis carrying the transfer nest's
   outermost (row) copy symbol — the minor dim in the plain case, larger when interior batch axes
   sit between the tile roles (gh-ocannl-528). *)
let fragment_target_ld ~(row_sym : Indexing.symbol option) ((tn : Tnode.t), idcs) =
  let dims = Lazy.force tn.Tnode.dims in
  let rank = Array.length dims in
  let default = if rank >= 1 then dims.(rank - 1) else 1 in
  match row_sym with
  | None -> default
  | Some s -> (
      match
        Indexing.Index_vec.findi idcs ~f:(fun _ idx -> Indexing.axis_index_mentions_symbol s idx)
      with
      | Some (p, _) ->
          let ld = ref 1 in
          for x = p + 1 to rank - 1 do
            ld := !ld * dims.(x)
          done;
          !ld
      | None -> default)

type fragment_region = {
  fr_init : t;
  fr_reduction : t;
  fr_store : t;
  fr_rest : t list;
  fr_fragment : Tnode.t;
  fr_target : Tnode.t;
  fr_target_base : Indexing.Index_vec.t;
  fr_target_ld : int;
  fr_tile : t;
}

(* The whole region: init transfer, reduction, store transfer (any following statements are
   [fr_rest]), the two transfers agreeing on fragment, target, lane, width and indices, and exactly
   one [Tile_mma] accumulating into the fragment inside the reduction. *)
let fragment_region (c : t) =
  let nonempty = nonempty_stmts c in
  let rec collect_fragment_tiles fragment acc = function
    | Tile_mma { d = d, _; _ } as tm when Tnode.equal d fragment -> tm :: acc
    | Seq (a, b) -> collect_fragment_tiles fragment (collect_fragment_tiles fragment acc a) b
    | For_loop { body; _ } | If { body; _ } -> collect_fragment_tiles fragment acc body
    | _ -> acc
  in
  let zero_symbols syms idx =
    let bound s = List.mem syms s ~equal:Indexing.equal_symbol in
    match idx with
    | Indexing.Iterator s when bound s -> Indexing.Fixed_idx 0
    | Indexing.Affine { symbols; offset } ->
        Indexing.affine ~symbols:(List.filter symbols ~f:(fun (_, s) -> not (bound s))) ~offset
    | other -> other
  in
  match nonempty with
  | init :: reduction :: store :: rest -> (
      match
        (fragment_transfer ~into_fragment:true init, fragment_transfer ~into_fragment:false store)
      with
      | ( Some (lane1, width1, fragment, target, init_idcs, init_syms),
          Some (lane2, width2, fragment2, target2, store_idcs, _) )
        when Tnode.equal fragment fragment2
             && same_cell (target, init_idcs) (target2, store_idcs)
             && width1 = width2 && Indexing.equal_symbol lane1 lane2 -> (
          match collect_fragment_tiles fragment [] reduction with
          | [ tile ] ->
              Some
                {
                  fr_init = init;
                  fr_reduction = reduction;
                  fr_store = store;
                  fr_rest = rest;
                  fr_fragment = fragment;
                  fr_target = target;
                  fr_target_base = Indexing.Index_vec.map init_idcs ~f:(zero_symbols init_syms);
                  (* [init_syms] is innermost-first, so its last element is the outermost (row) copy
                     symbol; [init_idcs] still carries it. *)
                  fr_target_ld =
                    fragment_target_ld ~row_sym:(List.last init_syms) (target, init_idcs);
                  fr_tile = tile;
                }
          | _ -> None)
      | _ -> None)
  | _ -> None

let mma_operand_layout (swizzle : swizzle_kind option) ~ld ~idcs ~dims =
  match swizzle with
  | None -> `Plain
  | Some Swizzle_elem -> `Decline "element-granularity swizzle (no intrinsic load form matches it)"
  | Some Swizzle_b128 ->
      if Array.length dims <> 2 then `Decline "b128-swizzled operand of rank <> 2"
      else if ld <> dims.(1) then
        `Decline "b128-swizzled operand whose leading dimension is not its minor dim"
      else if
        not
          (Indexing.Index_vec.for_all idcs ~f:(function Indexing.Fixed_idx 0 -> true | _ -> false))
      then `Decline "b128-swizzled operand not accessed from the tile origin"
      else `Swizzled_b128

(* gh-ocannl-998, gh-ocannl-1457: the accumulation into [d[di]] in the fused form a tile
   multiply-accumulate computes. An [FMA] accumulating into [d[di]] is returned as is and a floating
   plain add of a product as the [FMA]; [None] for an integer accumulation (gh-ocannl-824) or no
   product accumulated into [d[di]]. *)
let fused_accumulation ~(d : Tn.t) ~(di : Indexing.Index_vec.t) (llsc : scalar_t) : scalar_t option
    =
  let is_d_read = is_get_cell ~tn:d ~idcs:di in
  match llsc with
  | Ternop (Ops.FMA, _, _, (acc, _)) when is_d_read acc -> Some llsc
  | _ when not (Ops.is_float (Lazy.force d.Tn.storage_prec)) -> None
  | Binop (Ops.Add, ((acc, _) as acc_arg), (Binop (Ops.Mul, x, y), _)) when is_d_read acc ->
      Some (Ternop (Ops.FMA, x, y, acc_arg))
  | Binop (Ops.Add, (Binop (Ops.Mul, x, y), _), ((acc, _) as acc_arg)) when is_d_read acc ->
      Some (Ternop (Ops.FMA, x, y, acc_arg))
  | _ -> None

let fuse_tile_fallback ~(d : Tn.t) (fallback : t) : t =
  let rec go (c : t) : t =
    match c with
    | Set ({ tn; idcs; llsc; _ } as set) when Tn.equal tn d ->
        Set { set with llsc = Option.value (fused_accumulation ~d ~di:idcs llsc) ~default:llsc }
    | Scan_loop _ | Tile_mma _ -> c
    | _ -> map_stmt_bodies ~stmt:go c
  in
  go fallback

type serialized_workgroup = {
  sw_proc : optimized;
  sw_grid_loops : (Indexing.symbol * int) list;
  sw_minted_tns : Tn.t list;
}

let serial_wg_namespace = "serial_wg"

let fresh_serial_wg_id =
  let c = Stdlib.Atomic.make (-1) in
  fun () -> Stdlib.Atomic.fetch_and_add c 1 + 1

type barrier_split =
  | No_barrier of t list
  | Has_barrier of { head : t list; middle : t list; tail : t list }

let serialize_workgroup_barriers ~scope_prec ~set_local_value_prec ~reassociable (proc : optimized)
    : serialized_workgroup =
  let iprec = Ops.index_prec () in
  let is_empty_stmts stmts =
    List.for_all stmts ~f:(function Noop | Comment _ -> true | _ -> false)
  in
  let minted_tns = ref [] in
  let record_minted tn = minted_tns := tn :: !minted_tns in
  (* Step 1: materialize implicit bracketing barriers of persistent [simdgroup_fragments] regions
     (matching [C_syntax.render_mma_fragment_scope]'s fallback contract). A [Tile_mma] targeting a
     fragment inside such a region guarantees only a trailing barrier per iteration, while a
     per-statement [Tile_mma] outside one is bracketed on both sides (matching [lane0_guarded] and
     [Schedule.ends_with_barrier]). *)
  let fragment_scope_tiles = ref (Set.empty (module Tn)) in
  let llc =
    if Set.is_empty proc.simdgroup_fragments then proc.llc
    else
      let rec materialize (c : t) : t =
        match c with
        | Seq _ -> (
            match fragment_region c with
            | Some
                {
                  fr_init;
                  fr_reduction;
                  fr_store;
                  fr_rest;
                  fr_fragment;
                  fr_target = _;
                  fr_target_base = _;
                  fr_target_ld = _;
                  fr_tile = _;
                }
              when Set.mem proc.simdgroup_fragments fr_fragment ->
                fragment_scope_tiles := Set.add !fragment_scope_tiles fr_fragment;
                unflat_lines
                  ([
                     Workgroup_barrier;
                     fr_init;
                     materialize fr_reduction;
                     fr_store;
                     Workgroup_barrier;
                   ]
                  @ [ materialize (unflat_lines fr_rest) ])
            | _ -> map_stmt_bodies ~stmt:materialize c)
        | Tile_mma _ -> c
        | _ -> map_stmt_bodies ~stmt:materialize c
      in
      materialize proc.llc
  in
  (* Classify a [Workgroup_reduce] loop using the exact provenance and accumulation checks shared
     with [workgroup_reduce_sites] / [C_syntax.try_lane_all_reduce] / [C_syntax.try_warp_reduce]: -
     [`Lane_all_reduce]: reassociable scope-local accumulation; every lane wants the whole total so
     the loop stays serial in every lane. - [`Cell_collective]: warp/workgroup shuffle reduction
     into a shared/materialized/lane-0 cell; must complete across all lanes before the following
     statement (e.g. a lane-0 store). - [`Ordinary]: keeps hardware binding to the workgroup
     coordinate. *)
  let classify_workgroup_reduce ~index ~extent body =
    let stmts = strip_launch_guard ~index ~extent body in
    match lane_all_reduce_local_stmts ~reassociable stmts with
    | Some _ -> `Lane_all_reduce
    | None ->
        if Option.is_some (warp_reduce_cell_statement ~index stmts) then `Cell_collective
        else `Ordinary
  in
  (* Step 2: allocate canonical slot symbols for every active [Grid] and [Workgroup] slot. *)
  let axes = hardware_axes llc in
  let max_slot kind =
    List.fold axes ~init:(-1) ~f:(fun m a ->
        if Poly.equal a.ha_kind kind then max m a.ha_slot else m)
  in
  let make_slots kind =
    let hi = max_slot kind in
    if hi < 0 then []
    else
      List.init (hi + 1) ~f:(fun k ->
          let slot = hi - k in
          (slot, Indexing.get_symbol (), slot_max_extent axes kind slot))
  in
  let grid_slots = make_slots `Grid in
  let wg_slots = make_slots `Workgroup in
  let sw_grid_loops = List.map grid_slots ~f:(fun (_, sym, ext) -> (sym, ext)) in
  let wg_dims = Array.of_list (List.map wg_slots ~f:(fun (_, _, ext) -> ext)) in
  let wg_syms = Array.of_list (List.map wg_slots ~f:(fun (_, sym, _) -> sym)) in
  let wg_idcs = Indexing.Index_vec.of_array_map wg_syms ~f:(fun s -> Indexing.Iterator s) in
  let num_wg_threads = Array.fold wg_dims ~init:1 ~f:( * ) in
  let slot_info kind slot =
    let slots = match kind with `Grid -> grid_slots | `Workgroup -> wg_slots in
    List.find_map_exn slots ~f:(fun (s, sym, ext) -> Option.some_if (s = slot) (sym, ext))
  in
  (* Track cell-target collective [Workgroup_reduce] loops lowered to serial loops under [If
     (coord_sym == 0)] so Step 4 indexes per-lane reads by [reduce_index] while keeping the target
     accumulator cell at lane 0 ([coord_sym]). *)
  let cell_reduce_loops : Indexing.symbol Hashtbl.M(Indexing.Symbol).t =
    Hashtbl.create (module Indexing.Symbol)
  in
  let subst_indices_bound ~sym ?on_embed ~idx (c : t) : t =
    let rec go_stmt = function
      | For_loop fc when Indexing.equal_symbol fc.index sym -> For_loop fc
      | Scan_loop sc when Indexing.equal_symbol sc.index sym ->
          Scan_loop
            { sc with carried = List.map sc.carried ~f:(fun c -> { c with init = go_sc c.init }) }
      | other -> map_stmt_children ~stmt:go_stmt ~scalar:go_sc ~idx other
    and go_sc = function
      | Embed_index i -> ( match on_embed with Some f -> f i | None -> Embed_index (idx i))
      | other ->
          map_scalar_children ~stmt:go_stmt ~scalar:go_sc
            ~read:(descend_read ~stmt:go_stmt ~scalar:go_sc ~idx)
            ~idx other
    in
    go_stmt c
  in
  (* Step 3: eliminate all [Grid], [Workgroup], and ordinary [Workgroup_reduce] loops by
     substituting their index symbols with the canonical slot coordinates (plus extent guards where
     an axis is narrower than its slot maximum). *)
  let rename_sym sym_map s = Option.value (Map.find sym_map s) ~default:s in
  let rename_idx sym_map = Indexing.rename_symbols ~f:(rename_sym sym_map) in
  let rec elim_hw sym_map (c : t) : t =
    match c with
    | Tile_mma tm ->
        map_stmt_children ~stmt:(elim_hw sym_map) ~scalar:(elim_hw_scalar sym_map)
          ~idx:(rename_idx sym_map)
          (Tile_mma { tm with lane = rename_sym sym_map tm.lane })
    | Scan_loop { index; _ } ->
        (* The scan's binder shadows a hardware symbol in its body, not in its carried inits. *)
        map_stmt_children
          ~stmt:(elim_hw (Map.remove sym_map index))
          ~scalar:(elim_hw_scalar sym_map) ~idx:(rename_idx sym_map) c
    | For_loop { index; from_; to_; body; axis } -> (
        if to_ < from_ then Noop
        else
          match axis with
          | Workgroup_reduce -> (
              match classify_workgroup_reduce ~index ~extent:(to_ - from_ + 1) body with
              | `Lane_all_reduce ->
                  For_loop
                    {
                      index;
                      from_;
                      to_;
                      axis = Serial;
                      body = elim_hw (Map.remove sym_map index) body;
                    }
              | `Cell_collective ->
                  let slot = hardware_depth `Workgroup body in
                  let coord_sym, _ = slot_info `Workgroup slot in
                  Hashtbl.set cell_reduce_loops ~key:index ~data:coord_sym;
                  let body' = elim_hw (Map.remove sym_map index) body in
                  let cond =
                    Binop
                      ( Ops.Cmpeq,
                        (Embed_index (Indexing.Iterator coord_sym), iprec),
                        (Constant 0.0, iprec) )
                  in
                  unflat_lines
                    [
                      Workgroup_barrier;
                      If
                        {
                          cond = (cond, iprec);
                          body = For_loop { index; from_; to_; axis = Serial; body = body' };
                        };
                      Workgroup_barrier;
                    ]
              | `Ordinary ->
                  let slot = hardware_depth `Workgroup body in
                  let coord_sym, slot_max = slot_info `Workgroup slot in
                  let body' = elim_hw (Map.set sym_map ~key:index ~data:coord_sym) body in
                  if to_ + 1 < slot_max then
                    let cond =
                      Binop
                        ( Ops.Cmplt,
                          (Embed_index (Indexing.Iterator coord_sym), iprec),
                          (Constant (Float.of_int (to_ + 1)), iprec) )
                    in
                    If { cond = (cond, iprec); body = body' }
                  else body')
          | _ -> (
              match hardware_kind_of_axis axis with
              | Some kind ->
                  let slot = hardware_depth kind body in
                  let coord_sym, slot_max = slot_info kind slot in
                  let body' = elim_hw (Map.set sym_map ~key:index ~data:coord_sym) body in
                  if to_ + 1 < slot_max then
                    let cond =
                      Binop
                        ( Ops.Cmplt,
                          (Embed_index (Indexing.Iterator coord_sym), iprec),
                          (Constant (Float.of_int (to_ + 1)), iprec) )
                    in
                    If { cond = (cond, iprec); body = body' }
                  else body'
              | None ->
                  For_loop
                    { index; from_; to_; axis; body = elim_hw (Map.remove sym_map index) body }))
    | other ->
        map_stmt_children ~stmt:(elim_hw sym_map) ~scalar:(elim_hw_scalar sym_map)
          ~idx:(rename_idx sym_map) other
  and elim_hw_scalar sym_map (s : scalar_t) : scalar_t =
    map_scalar_children ~stmt:(elim_hw sym_map) ~scalar:(elim_hw_scalar sym_map)
      ~read:
        (descend_read ~stmt:(elim_hw sym_map) ~scalar:(elim_hw_scalar sym_map)
           ~idx:(rename_idx sym_map))
      ~idx:(rename_idx sym_map) s
  in
  let wg_body = elim_hw (Map.empty (module Indexing.Symbol)) llc in
  let rec has_sync = function
    | Workgroup_barrier | Tile_mma _ -> true
    | c -> exists_stmt_children ~stmt:has_sync ~scalar:(Fn.const false) c
  in
  let traced_store = ref proc.traced_store in
  let placements = Tn.Placements.copy proc.optimize_ctx.placements in
  let simdgroup_fragments = ref proc.simdgroup_fragments in
  let masked_fragments = ref proc.masked_fragments in
  let privatized_tiles = ref proc.privatized_tiles in
  (* Step 4: when the workgroup has multiple threads and contains synchronization points, replicate
     thread-private [Local] arrays and barrier-crossing statement-level locals per workgroup thread,
     and lower sync-bearing [Scan_loop]s into explicit carried-state arrays + serial loops. *)
  let wg_body =
    if num_wg_threads <= 1 || not (has_sync wg_body) then wg_body
    else
      let is_private_local tn =
        (not (Set.mem proc.workgroup_shared tn))
        && (not (Tn.Placements.is_virtual_force placements tn (Site "678:serial-wg-lowering")))
        && not (Tn.Placements.is_materialized_force placements tn (Site "678:serial-wg-lowering"))
      in
      let touched_private = ref [] in
      let seen_private = Hash_set.create (module Int) in
      let note_tn tn =
        if is_private_local tn && not (Hash_set.mem seen_private tn.Tn.uid) then (
          Hash_set.add seen_private tn.Tn.uid;
          touched_private := tn :: !touched_private)
      in
      iter_buffer_accesses ~touch:note_tn ~on_opaque:(fun () -> ()) wg_body;
      let tn_replicas : Tn.t Hashtbl.M(Int).t = Hashtbl.create (module Int) in
      List.iter (List.rev !touched_private) ~f:(fun tn ->
          if Map.mem proc.swizzled tn || Map.mem proc.pipelined tn then
            invalid_arg
              (Stdlib.Format.asprintf
                 "Low_level.serialize_workgroup_barriers: non-shared swizzled or pipelined local \
                  %a is not supported"
                 Tn.Debug_name.pp (Tn.debug_name tn));
          let prec = Lazy.force tn.Tn.storage_prec in
          let orig_dims = Lazy.force tn.Tn.dims in
          let rep_id = fresh_serial_wg_id () in
          let rep =
            Tn.create ~namespace:serial_wg_namespace (Tn.Specified prec) ~id:rep_id
              ~label:(Tn.Label.of_string (Printf.sprintf "wg_priv_%d__" rep_id))
              ~unpadded_dims:(lazy (Array.append wg_dims orig_dims))
              ~padding:(lazy None)
              ()
          in
          record_minted rep;
          Tn.Placements.update placements rep Tn.Local (Site "678:serial-wg-lowering");
          let orig_traced = Map.find !traced_store tn in
          let rep_traced =
            match orig_traced with
            | None -> default_traced_array rep
            | Some node ->
                {
                  (default_traced_array rep) with
                  zero_initialized_by_code = node.zero_initialized_by_code;
                }
          in
          traced_store := Map.add_exn (Map.remove !traced_store tn) ~key:rep ~data:rep_traced;
          if Set.mem !fragment_scope_tiles tn then
            fragment_scope_tiles := Set.add (Set.remove !fragment_scope_tiles tn) rep;
          simdgroup_fragments := Set.remove !simdgroup_fragments tn;
          masked_fragments := Set.remove !masked_fragments tn;
          privatized_tiles :=
            List.map !privatized_tiles ~f:(fun (target, tile) ->
                (target, if Tn.equal tile tn then rep else tile));
          Hashtbl.set tn_replicas ~key:tn.Tn.uid ~data:rep);
      let promoted_locals : Tn.t Hashtbl.M(Scope_id).t = Hashtbl.create (module Scope_id) in
      let promote_scope_id id =
        if not (Hashtbl.mem promoted_locals id) then (
          let prec = scope_prec id in
          let loc_id = fresh_serial_wg_id () in
          let tn =
            Tn.create ~namespace:serial_wg_namespace (Tn.Specified prec) ~id:loc_id
              ~label:(Tn.Label.of_string (Printf.sprintf "wg_loc_%d__" loc_id))
              ~unpadded_dims:(lazy wg_dims)
              ~padding:(lazy None)
              ()
          in
          record_minted tn;
          Tn.Placements.update placements tn Tn.Local (Site "678:serial-wg-lowering");
          traced_store := Map.add_exn !traced_store ~key:tn ~data:(default_traced_array tn);
          Hashtbl.set promoted_locals ~key:id ~data:tn)
      in
      let rec collect_crossing_locals c =
        if has_sync c then
          match c with
          | Seq (a, b) ->
              List.iter
                (flat_lines [ a; b ])
                ~f:(function
                  | Declare_local { id; _ } -> promote_scope_id id | s -> collect_crossing_locals s)
          | For_loop { body; _ } | If { body; _ } ->
              List.iter (flat_lines [ body ]) ~f:(function
                | Declare_local { id; _ } -> promote_scope_id id
                | s -> collect_crossing_locals s)
          | Scan_loop { carried; body; _ } ->
              List.iter carried ~f:(fun c ->
                  promote_scope_id c.prev;
                  promote_scope_id c.next);
              List.iter (flat_lines [ body ]) ~f:(function
                | Declare_local { id; _ } -> promote_scope_id id
                | s -> collect_crossing_locals s)
          | _ -> ()
      in
      collect_crossing_locals wg_body;
      (* Emit a promoted [Set_local] assignment preserving [set_local_value_prec]: when the original
         [Set_local] evaluates at a narrower precision than the local's residency (e.g. a narrowing
         init into a wide-residency bf16 accumulator), stage through a 1-element [Local] temporary
         at [val_prec] so the exact single-step narrowing conversion is preserved before widening
         into [tn[cur_wg_idcs]]. *)
      let rounding_temps : (Ops.prec * Tn.t) list ref = ref [] in
      let rounding_temp_for prec =
        match List.Assoc.find !rounding_temps ~equal:Ops.equal_prec prec with
        | Some tn -> tn
        | None ->
            let rnd_id = fresh_serial_wg_id () in
            let tn =
              Tn.create ~namespace:serial_wg_namespace (Tn.Specified prec) ~id:rnd_id
                ~label:(Tn.Label.of_string (Printf.sprintf "wg_rnd_%d__" rnd_id))
                ~unpadded_dims:(lazy [| 1 |])
                ~padding:(lazy None)
                ()
            in
            record_minted tn;
            Tn.Placements.update placements tn Tn.Local (Site "678:serial-wg-lowering");
            traced_store := Map.add_exn !traced_store ~key:tn ~data:(default_traced_array tn);
            rounding_temps := (prec, tn) :: !rounding_temps;
            tn
      in
      let emit_promoted_assign ~cur_wg_idcs ~id ~tn ~orig_llsc ~rewritten_llsc =
        let store_prec = scope_prec id in
        let val_prec = set_local_value_prec id orig_llsc in
        if Ops.equal_prec val_prec store_prec then
          Set { tn; idcs = cur_wg_idcs; llsc = rewritten_llsc; debug = "" }
        else
          let rnd_tn = rounding_temp_for val_prec in
          let z = Indexing.Index_vec.singleton (Indexing.Fixed_idx 0) in
          Seq
            ( Set { tn = rnd_tn; idcs = z; llsc = rewritten_llsc; debug = "" },
              Set { tn; idcs = cur_wg_idcs; llsc = Get (rnd_tn, z); debug = "" } )
      in
      let remap_tn_idcs ~cur_wg_idcs tn idcs =
        match Hashtbl.find tn_replicas tn.Tn.uid with
        | None -> (tn, idcs)
        | Some rep -> (rep, Indexing.Index_vec.append cur_wg_idcs idcs)
      in
      let subst_backward_index ~sym ~k ~to_ (c : t) : t =
        let by = Indexing.affine ~symbols:[ (-1, k) ] ~offset:to_ in
        let subst_idx = function
          | Indexing.Concat syms when List.mem syms sym ~equal:Indexing.equal_symbol ->
              invalid_arg
                "Low_level.serialize_workgroup_barriers: backward Scan_loop index in Concat"
          | idx -> Indexing.subst_symbol sym ~by idx
        in
        subst_indices_bound ~sym ~idx:subst_idx c
      in
      let rec rewrite_stmt ~cur_wg_idcs ?cell_target (stmt : t) : t =
        let descend () =
          map_stmt_children
            ~stmt:(rewrite_stmt ~cur_wg_idcs ?cell_target)
            ~scalar:(rewrite_scalar ~cur_wg_idcs ~target_read:None)
            stmt
        in
        match classify_statement stmt with
        | Benign | Sync_effect | Opaque_effect | Guard -> descend ()
        | Structural -> (
            match stmt with
            | For_loop fc -> (
                match Hashtbl.find cell_reduce_loops fc.index with
                | Some coord_sym ->
                    let lane_wg_idcs =
                      Indexing.Index_vec.map cur_wg_idcs ~f:(function
                        | Indexing.Iterator s when Indexing.equal_symbol s coord_sym ->
                            Indexing.Iterator fc.index
                        | idx -> idx)
                    in
                    (* Inside a cell-target collective reduction loop, the accumulator target (and
                       its self-read) stays at lane 0 ([cur_wg_idcs]), while any other per-lane
                       private array or promoted local reads lane [fc.index] ([lane_wg_idcs]). *)
                    For_loop
                      {
                        fc with
                        body =
                          rewrite_stmt ~cur_wg_idcs:lane_wg_idcs ~cell_target:cur_wg_idcs fc.body;
                      }
                | None -> descend ())
            | _ -> descend ())
        | Zero_write tn -> (
            match Hashtbl.find tn_replicas tn.Tn.uid with
            | None -> stmt
            | Some rep ->
                loop_over_dims (Lazy.force tn.Tn.dims) ~body:(fun idcs ->
                    Set
                      {
                        tn = rep;
                        idcs = Indexing.Index_vec.append cur_wg_idcs idcs;
                        llsc = Constant 0.0;
                        debug = "";
                      }))
        | Indexed_write _ -> (
            match stmt with
            | Set { tn; idcs; llsc; debug } ->
                let target_wg = Option.value cell_target ~default:cur_wg_idcs in
                let tn', idcs' = remap_tn_idcs ~cur_wg_idcs:target_wg tn idcs in
                let target_read = Option.map cell_target ~f:(fun t_wg -> (tn, idcs, t_wg)) in
                Set
                  {
                    tn = tn';
                    idcs = idcs';
                    llsc = rewrite_scalar ~cur_wg_idcs ~target_read llsc;
                    debug;
                  }
            | Set_from_vec { tn; idcs; length; vec_unop; arg = v, vp; debug } ->
                let tn, idcs = remap_tn_idcs ~cur_wg_idcs tn idcs in
                Set_from_vec
                  {
                    tn;
                    idcs;
                    length;
                    vec_unop;
                    arg = (rewrite_scalar ~cur_wg_idcs ~target_read:None v, vp);
                    debug;
                  }
            | _ ->
                invalid_arg
                  "Low_level.serialize_workgroup_barriers: unhandled indexed write in rewrite_stmt")
        | Dynamic_write _ -> (
            match stmt with
            | Set_dynamic { tn; idcs; dyn_axis; dyn_value = v, vp; llsc; debug } ->
                let tn, idcs, dyn_axis =
                  match Hashtbl.find tn_replicas tn.Tn.uid with
                  | None -> (tn, idcs, dyn_axis)
                  | Some rep ->
                      ( rep,
                        Indexing.Index_vec.append cur_wg_idcs idcs,
                        dyn_axis + Indexing.Index_vec.length cur_wg_idcs )
                in
                Set_dynamic
                  {
                    tn;
                    idcs;
                    dyn_axis;
                    dyn_value = (rewrite_scalar ~cur_wg_idcs ~target_read:None v, vp);
                    llsc = rewrite_scalar ~cur_wg_idcs ~target_read:None llsc;
                    debug;
                  }
            | _ ->
                invalid_arg
                  "Low_level.serialize_workgroup_barriers: unhandled dynamic write in rewrite_stmt")
        | Local_decl -> (
            match stmt with
            | Declare_local { id; needs_init } -> (
                match Hashtbl.find promoted_locals id with
                | None -> stmt
                | Some tn ->
                    if needs_init then
                      Set { tn; idcs = cur_wg_idcs; llsc = Constant 0.0; debug = "" }
                    else Noop)
            | _ ->
                invalid_arg
                  "Low_level.serialize_workgroup_barriers: unhandled local decl in rewrite_stmt")
        | Local_write -> (
            match stmt with
            | Set_local (id, orig_llsc) -> (
                let rewritten_llsc = rewrite_scalar ~cur_wg_idcs ~target_read:None orig_llsc in
                match Hashtbl.find promoted_locals id with
                | None -> Set_local (id, rewritten_llsc)
                | Some tn -> emit_promoted_assign ~cur_wg_idcs ~id ~tn ~orig_llsc ~rewritten_llsc)
            | _ ->
                invalid_arg
                  "Low_level.serialize_workgroup_barriers: unhandled local write in rewrite_stmt")
        | Cooperative_write _ -> (
            match stmt with
            | Tile_mma ({ d = dt, di; a = at, ai; b = bt, bi; fallback; _ } as tm) ->
                Tile_mma
                  {
                    tm with
                    d = remap_tn_idcs ~cur_wg_idcs dt di;
                    a = remap_tn_idcs ~cur_wg_idcs at ai;
                    b = remap_tn_idcs ~cur_wg_idcs bt bi;
                    fallback = rewrite_stmt ~cur_wg_idcs fallback;
                  }
            | _ ->
                invalid_arg
                  "Low_level.serialize_workgroup_barriers: unhandled cooperative write in \
                   rewrite_stmt")
        | Scan -> (
            match stmt with
            | Scan_loop { index; from_; to_; direction; carried; body } ->
                if not (has_sync body) then
                  map_stmt_children ~stmt:(rewrite_stmt ~cur_wg_idcs)
                    ~scalar:(rewrite_scalar ~cur_wg_idcs ~target_read:None)
                    stmt
                else
                  let inits =
                    List.map carried ~f:(fun c ->
                        let tn = Hashtbl.find_exn promoted_locals c.prev in
                        let rewritten_llsc = rewrite_scalar ~cur_wg_idcs ~target_read:None c.init in
                        emit_promoted_assign ~cur_wg_idcs ~id:c.prev ~tn ~orig_llsc:c.init
                          ~rewritten_llsc)
                  in
                  let rotations =
                    List.map carried ~f:(fun c ->
                        let prev_tn = Hashtbl.find_exn promoted_locals c.prev in
                        let next_tn = Hashtbl.find_exn promoted_locals c.next in
                        Set
                          {
                            tn = prev_tn;
                            idcs = cur_wg_idcs;
                            llsc = Get (next_tn, cur_wg_idcs);
                            debug = "";
                          })
                  in
                  let loop =
                    match direction with
                    | Forward ->
                        For_loop
                          {
                            index;
                            from_;
                            to_;
                            axis = Serial;
                            body = unflat_lines (rewrite_stmt ~cur_wg_idcs body :: rotations);
                          }
                    | Backward ->
                        let k = Indexing.get_symbol () in
                        let body_rev =
                          subst_backward_index ~sym:index ~k ~to_ (rewrite_stmt ~cur_wg_idcs body)
                        in
                        For_loop
                          {
                            index = k;
                            from_ = 0;
                            to_ = to_ - from_;
                            axis = Serial;
                            body = unflat_lines (body_rev :: rotations);
                          }
                  in
                  unflat_lines (inits @ [ loop ])
            | _ ->
                invalid_arg "Low_level.serialize_workgroup_barriers: unhandled scan in rewrite_stmt"
            )
      and rewrite_read ~cur_wg_idcs ~target_read = function
        | Read_get (tn, idcs) ->
            let wg =
              match target_read with
              | Some (t_tn, t_idcs, t_wg) when same_cell (tn, idcs) (t_tn, t_idcs) -> t_wg
              | _ -> cur_wg_idcs
            in
            let tn, idcs = remap_tn_idcs ~cur_wg_idcs:wg tn idcs in
            Read_get (tn, idcs)
        | Read_get_dynamic { tn; idcs; dyn_axis; dyn_value = v, vp } ->
            let tn, idcs, dyn_axis =
              match Hashtbl.find tn_replicas tn.Tn.uid with
              | None -> (tn, idcs, dyn_axis)
              | Some rep ->
                  ( rep,
                    Indexing.Index_vec.append cur_wg_idcs idcs,
                    dyn_axis + Indexing.Index_vec.length cur_wg_idcs )
            in
            Read_get_dynamic
              {
                tn;
                idcs;
                dyn_axis;
                dyn_value = (rewrite_scalar ~cur_wg_idcs ~target_read:None v, vp);
              }
        | Read_local id -> (
            match Hashtbl.find promoted_locals id with
            | None -> Read_local id
            | Some tn -> Read_get (tn, cur_wg_idcs))
        | other ->
            map_read_children ~stmt:(rewrite_stmt ~cur_wg_idcs)
              ~scalar:(rewrite_scalar ~cur_wg_idcs ~target_read)
              ~read:(rewrite_read ~cur_wg_idcs ~target_read)
              other
      and rewrite_scalar ~cur_wg_idcs ~target_read = function
        | Get (tn, idcs) ->
            scalar_of_read (rewrite_read ~cur_wg_idcs ~target_read (Read_get (tn, idcs)))
        | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
            scalar_of_read
              (rewrite_read ~cur_wg_idcs ~target_read
                 (Read_get_dynamic { tn; idcs; dyn_axis; dyn_value }))
        | Get_local id -> scalar_of_read (rewrite_read ~cur_wg_idcs ~target_read (Read_local id))
        | other ->
            if Option.is_some (direct_read other) then
              invalid_arg
                "Low_level.serialize_workgroup_barriers: unhandled buffer read in rewrite_scalar";
            map_scalar_children ~stmt:(rewrite_stmt ~cur_wg_idcs)
              ~scalar:(rewrite_scalar ~cur_wg_idcs ~target_read)
              ~read:(rewrite_read ~cur_wg_idcs ~target_read)
              other
      in
      rewrite_stmt ~cur_wg_idcs:wg_idcs wg_body
  in
  (* Step 5: fission the workgroup coordinate loops at each reached synchronization point. *)
  let wrap_wg stmts =
    if is_empty_stmts stmts then []
    else
      let body = unflat_lines stmts in
      [
        List.fold_right wg_slots ~init:body ~f:(fun (_, sym, ext) inner ->
            For_loop { index = sym; from_ = 0; to_ = ext - 1; body = inner; axis = Serial });
      ]
  in
  let bind_single ~index k stmts =
    if is_empty_stmts stmts then []
    else [ For_loop { index; from_ = k; to_ = k; body = unflat_lines stmts; axis = Serial } ]
  in
  let concat s1 s2 =
    match (s1, s2) with
    | No_barrier a, No_barrier b -> No_barrier (a @ b)
    | No_barrier a, Has_barrier { head; middle; tail } ->
        Has_barrier { head = a @ head; middle; tail }
    | Has_barrier { head; middle; tail }, No_barrier b ->
        Has_barrier { head; middle; tail = tail @ b }
    | ( Has_barrier { head = h1; middle = m1; tail = t1 },
        Has_barrier { head = h2; middle = m2; tail = t2 } ) ->
        Has_barrier { head = h1; middle = m1 @ wrap_wg (t1 @ h2) @ m2; tail = t2 }
  in
  let rec scalar_is_wg_uniform = function
    | Get _ | Get_dynamic _ | Get_local _ | Get_merge_buffer _ | Local_scope _ -> false
    | sc ->
        not
          (exists_scalar_children ~stmt:(Fn.const false) ~scalar:(Fn.non scalar_is_wg_uniform)
             ~idx:(fun idx -> Array.exists wg_syms ~f:(fun s -> axis_index_mentions_symbol s idx))
             sc)
  in
  let rec scalar_mentions_symbol sym = function
    | Get_merge_buffer _ -> false
    | sc ->
        exists_scalar_children ~stmt:(Fn.const false) ~scalar:(scalar_mentions_symbol sym)
          ~idx:(axis_index_mentions_symbol sym) sc
  in
  let negate_cond (cond_s, cond_p) =
    match cond_s with
    | Binop (Ops.Cmplt, a, b) -> (Binop (Ops.Cmple, b, a), cond_p)
    | Binop (Ops.Cmple, a, b) -> (Binop (Ops.Cmplt, b, a), cond_p)
    | Binop (Ops.Cmpeq, a, b) -> (Binop (Ops.Cmpne, a, b), cond_p)
    | Binop (Ops.Cmpne, a, b) -> (Binop (Ops.Cmpeq, a, b), cond_p)
    | other -> (Binop (Ops.Cmpeq, (other, cond_p), (Constant 0.0, cond_p)), cond_p)
  in
  let guard cond stmts =
    if is_empty_stmts stmts then [] else [ If { cond; body = unflat_lines stmts } ]
  in
  let is_rotor sym =
    Map.exists proc.pipelined ~f:(fun { pt_rotor; _ } -> Indexing.equal_symbol pt_rotor sym)
  in
  let try_shift_symbol_by_one ~sym (stmts : t list) : t list option =
    let exception Unshiftable_concat in
    let by = Indexing.affine ~symbols:[ (1, sym) ] ~offset:1 in
    let shift_idx = function
      | Indexing.Concat syms when List.mem syms sym ~equal:Indexing.equal_symbol ->
          raise Unshiftable_concat
      | idx -> Indexing.subst_symbol sym ~by idx
    in
    try Some (List.map stmts ~f:(subst_indices_bound ~sym ~idx:shift_idx))
    with Unshiftable_concat -> None
  in
  let rec strip_barriers = function
    | Workgroup_barrier -> Noop
    | other -> map_stmt_children ~stmt:strip_barriers ~scalar:Fn.id other
  in
  let rec has_conditional_sync = function
    | If { body; _ } -> has_sync body
    | Tile_mma _ -> false
    | c -> exists_stmt_children ~stmt:has_conditional_sync ~scalar:(Fn.const false) c
  in
  let rec has_unconditional_sync = function
    | Workgroup_barrier | Tile_mma _ -> true
    | Seq (a, b) -> has_unconditional_sync a || has_unconditional_sync b
    | For_loop { from_; to_; body; _ } -> from_ <= to_ && has_unconditional_sync body
    | If _ | Scan_loop _ | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Set _
    | Set_dynamic _ | Set_from_vec _ | Set_local _ | Declare_local _ ->
        false
  in
  let subst_symbol_const ~sym ~value (c : t) : t =
    let subst_idx = function
      | Indexing.Concat syms when List.mem syms sym ~equal:Indexing.equal_symbol ->
          invalid_arg
            "Low_level.serialize_workgroup_barriers: loop-variant conditional sync over Concat \
             index"
      | idx -> Indexing.subst_symbol sym ~by:(Indexing.Fixed_idx value) idx
    in
    let on_embed idx =
      match subst_idx idx with
      | Indexing.Fixed_idx v -> Constant (Float.of_int v)
      | other -> Embed_index other
    in
    subst_indices_bound ~sym ~on_embed ~idx:subst_idx c
  in
  (* Rewrite a statement tree so no [For_loop] encloses a conditional sync: hoist loop-invariant
     sync-bearing [If]s outside the loop (splitting into true/false loops) and unroll loop-variant
     ones into explicit per-iteration copies. *)
  let rec expand_loop_cond_sync (c : t) : t =
    match c with
    | For_loop ({ index; from_; to_; body; _ } as fc) -> (
        let body = expand_loop_cond_sync body in
        if not (has_conditional_sync body) then For_loop { fc with body }
        else if to_ < from_ then Noop
        else
          let rec find_invariant_if = function
            | If { cond = cond_s, cond_p; body = ib }
              when has_sync ib && not (scalar_mentions_symbol index cond_s) ->
                Some (cond_s, cond_p)
            | Seq (a, b) -> (
                match find_invariant_if a with Some _ as r -> r | None -> find_invariant_if b)
            | If { body = ib; _ } -> find_invariant_if ib
            | _ -> None
          in
          let rec specialize_if ~target ~take = function
            | If { cond = cond_s, cond_p; body = ib } ->
                if phys_equal cond_s (fst target) && Ops.equal_prec cond_p (snd target) then
                  if take then ib else Noop
                else If { cond = (cond_s, cond_p); body = specialize_if ~target ~take ib }
            | Seq (a, b) -> Seq (specialize_if ~target ~take a, specialize_if ~target ~take b)
            | other -> other
          in
          match find_invariant_if body with
          | Some cond ->
              let b_true =
                expand_loop_cond_sync
                  (For_loop { fc with body = specialize_if ~target:cond ~take:true body })
              in
              let b_false =
                expand_loop_cond_sync
                  (For_loop { fc with body = specialize_if ~target:cond ~take:false body })
              in
              Seq (If { cond; body = b_true }, If { cond = negate_cond cond; body = b_false })
          | None ->
              (* Loop-variant conditional sync: unroll per iteration substituting [index]. *)
              unflat_lines
                (List.init
                   (to_ - from_ + 1)
                   ~f:(fun step -> subst_symbol_const ~sym:index ~value:(from_ + step) body)))
    | Scan_loop _ | Tile_mma _ -> c
    (* Scalars are kept physically: [specialize_if] finds a guard by its condition's identity. *)
    | _ -> map_stmt_bodies ~stmt:expand_loop_cond_sync c
  in
  (* Exact monoid split for statements with NO conditional sync. *)
  let rec split_plain (c : t) : barrier_split =
    match c with
    | Noop -> No_barrier []
    | Comment _ -> No_barrier [ c ]
    | Workgroup_barrier -> Has_barrier { head = []; middle = []; tail = [] }
    | Tile_mma { d = d_tn, _; _ } ->
        if Set.mem !fragment_scope_tiles d_tn then
          (* Inside a persistent fragment scope: only a trailing barrier per iteration. *)
          Has_barrier { head = [ c ]; middle = []; tail = [] }
        else
          (* Outside a fragment scope: bracketed on both sides. *)
          Has_barrier { head = []; middle = wrap_wg [ c ]; tail = [] }
    | Seq (a, b) -> concat (split_plain a) (split_plain b)
    | If { body; _ } ->
        if has_sync body then
          invalid_arg
            "Low_level.serialize_workgroup_barriers: unexpected conditional sync in split_plain"
        else No_barrier [ c ]
    | For_loop { index; from_; to_; body; axis = _ } -> (
        if not (has_sync body) then No_barrier [ c ]
        else if to_ < from_ then No_barrier []
        else
          match split_plain body with
          | No_barrier stmts ->
              No_barrier
                [ For_loop { index; from_; to_; body = unflat_lines stmts; axis = Serial } ]
          | Has_barrier { head; middle; tail } when from_ = to_ ->
              Has_barrier
                {
                  head = bind_single ~index from_ head;
                  middle = bind_single ~index from_ middle;
                  tail = bind_single ~index from_ tail;
                }
          | Has_barrier { head; middle; tail } -> (
              if is_empty_stmts tail then
                let head' = bind_single ~index from_ head in
                let iter_body =
                  (if is_empty_stmts head then []
                   else
                     [
                       If
                         {
                           cond =
                             ( Binop
                                 ( Ops.Cmplt,
                                   (Constant (Float.of_int from_), iprec),
                                   (Embed_index (Indexing.Iterator index), iprec) ),
                               iprec );
                           body = unflat_lines (wrap_wg head);
                         };
                     ])
                  @ middle
                in
                let middle' =
                  if is_empty_stmts iter_body then []
                  else
                    [ For_loop { index; from_; to_; body = unflat_lines iter_body; axis = Serial } ]
                in
                Has_barrier { head = head'; middle = middle'; tail = [] }
              else if is_empty_stmts head then
                let iter_body =
                  middle
                  @ [
                      If
                        {
                          cond =
                            ( Binop
                                ( Ops.Cmplt,
                                  (Embed_index (Indexing.Iterator index), iprec),
                                  (Constant (Float.of_int to_), iprec) ),
                              iprec );
                          body = unflat_lines (wrap_wg tail);
                        };
                    ]
                in
                let middle' =
                  [ For_loop { index; from_; to_; body = unflat_lines iter_body; axis = Serial } ]
                in
                Has_barrier { head = []; middle = middle'; tail = bind_single ~index to_ tail }
              else
                match if is_rotor index then None else try_shift_symbol_by_one ~sym:index head with
                | None ->
                    (* Unroll when [index] cannot be shifted by +1 (pipelined rotor or Concat). *)
                    List.init
                      (to_ - from_ + 1)
                      ~f:(fun step ->
                        let k = from_ + step in
                        Has_barrier
                          {
                            head = bind_single ~index k head;
                            middle = bind_single ~index k middle;
                            tail = bind_single ~index k tail;
                          })
                    |> List.fold ~init:(No_barrier []) ~f:concat
                | Some shifted_head ->
                    let head' = bind_single ~index from_ head in
                    let back_edge = wrap_wg (tail @ shifted_head) in
                    let iter_body =
                      middle
                      @ [
                          If
                            {
                              cond =
                                ( Binop
                                    ( Ops.Cmplt,
                                      (Embed_index (Indexing.Iterator index), iprec),
                                      (Constant (Float.of_int to_), iprec) ),
                                  iprec );
                              body = unflat_lines back_edge;
                            };
                        ]
                    in
                    let middle' =
                      [
                        For_loop { index; from_; to_; body = unflat_lines iter_body; axis = Serial };
                      ]
                    in
                    Has_barrier
                      { head = head'; middle = middle'; tail = bind_single ~index to_ tail }))
    | Scan_loop { body; _ } ->
        if not (has_sync body) then No_barrier [ c ]
        else invalid_arg "Low_level.serialize_workgroup_barriers: unlowered sync-bearing Scan_loop"
    | Staged_compilation _ | Zero_out _ | Set _ | Set_dynamic _ | Set_from_vec _ | Set_local _
    | Declare_local _ ->
        No_barrier [ c ]
  in
  (* Finish a flat list of statements into barrier-fissioned workgroup phases. When a workgroup-
     uniform [If] encloses a synchronization point (e.g. a narrower [Grid] nest), split the
     surrounding phase conditionally so workgroups taking the false branch do NOT get a phantom
     barrier between statements before and after the skipped [If]. *)
  let rec finish_stmts (stmts : t list) : t list =
    let flat = flat_lines stmts in
    let rec find_cond_if acc = function
      | [] -> None
      | If { cond = cond_s, cond_p; body } :: rest when has_sync body ->
          if not (scalar_is_wg_uniform cond_s) then
            invalid_arg
              "Low_level.serialize_workgroup_barriers: synchronization under non-uniform If guard";
          Some (List.rev acc, (cond_s, cond_p), body, rest)
      | stmt :: rest -> find_cond_if (stmt :: acc) rest
    in
    match find_cond_if [] flat with
    | None -> (
        match List.fold flat ~init:(No_barrier []) ~f:(fun acc s -> concat acc (split_plain s)) with
        | No_barrier stmts -> wrap_wg stmts
        | Has_barrier { head; middle; tail } -> wrap_wg head @ middle @ wrap_wg tail)
    | Some (before, cond, if_body, after) -> (
        let prefix_done, p_tail =
          match
            List.fold before ~init:(No_barrier []) ~f:(fun acc s -> concat acc (split_plain s))
          with
          | No_barrier stmts -> ([], stmts)
          | Has_barrier { head; middle; tail } -> (wrap_wg head @ middle, tail)
        in
        let rec split_until_uncond acc = function
          | [] -> (List.rev acc, None)
          | s :: rest when has_unconditional_sync s -> (List.rev acc, Some (s, rest))
          | s :: rest -> split_until_uncond (s :: acc) rest
        in
        let r_same, r_uncond = split_until_uncond [] after in
        match r_uncond with
        | None ->
            let true_branch = guard cond (finish_stmts (p_tail @ [ if_body ] @ r_same)) in
            let false_branch = guard (negate_cond cond) (finish_stmts (p_tail @ r_same)) in
            prefix_done @ true_branch @ false_branch
        | Some (u, r_after_u) ->
            let u_head, u_mid, u_tail =
              match split_plain u with
              | Has_barrier { head; middle; tail } -> (head, middle, tail)
              | No_barrier _ -> assert false
            in
            let true_branch = guard cond (finish_stmts (p_tail @ [ if_body ] @ r_same @ u_head)) in
            let false_branch = guard (negate_cond cond) (finish_stmts (p_tail @ r_same @ u_head)) in
            prefix_done @ true_branch @ false_branch @ u_mid @ finish_stmts (u_tail @ r_after_u))
  in
  let final_llc =
    if num_wg_threads <= 1 then unflat_lines (wrap_wg [ strip_barriers wg_body ])
    else if not (has_sync wg_body) then unflat_lines (wrap_wg [ wg_body ])
    else unflat_lines (finish_stmts [ expand_loop_cond_sync wg_body ])
  in
  let sw_proc =
    {
      proc with
      traced_store = !traced_store;
      llc = final_llc;
      optimize_ctx = { proc.optimize_ctx with placements };
      simdgroup_fragments = !simdgroup_fragments;
      masked_fragments = !masked_fragments;
      privatized_tiles = !privatized_tiles;
    }
  in
  { sw_proc; sw_grid_loops; sw_minted_tns = List.rev !minted_tns }
