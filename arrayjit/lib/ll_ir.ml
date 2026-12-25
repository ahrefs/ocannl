open Base
module Lazy = Utils.Lazy
module Tn = Tnode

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

let loop_over_extents extents ~body =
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
  for_loop [] extents

let loop_over_dims dims ~body = loop_over_extents (Array.to_list dims) ~body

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

module For_low_level = struct
  let live = Access_fold.live
  let in_order = Access_fold.in_order
  let fold_statement_positions = fold_statement_positions
  let tn_prec = tn_prec
  let loop_over_extents = loop_over_extents
  let is_get_cell = is_get_cell
end
