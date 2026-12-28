(** The row type, shape inference related types and constraint solving. *)

open Base

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_ROW=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_ROW"]

type axis_padding = Ir.Ops.axis_padding [@@deriving equal, sexp]

module Dim_var = struct
  type t = { id : int; name : string option [@compare.ignore] [@equal.ignore] [@hash.ignore] }
  [@@deriving equal, hash, compare, sexp]

  let to_string { id; name } =
    match name with None -> "$" ^ Int.to_string id | Some n -> [%string "$%{id#Int}:%{n}"]

  include Comparator.Make (struct
    type nonrec t = t

    let compare = compare
    let sexp_of_t = sexp_of_t
  end)
end

type dim_var = Dim_var.t [@@deriving equal, hash, compare, sexp]
type dim_cmp = Dim_var.comparator_witness
type dim_var_set = Set.M(Dim_var).t [@@deriving equal, hash, compare, sexp]
type 'a dim_map = 'a Map.M(Dim_var).t [@@deriving equal, sexp]

let dim_var_id (v : dim_var) = v.id
let dim_var_name (v : dim_var) = Option.value v.name ~default:(Dim_var.to_string v)

(* A projection id is minted only by [fresh], or by [For_testing.literal] for tests that hand-build
   projection equations: the type is private, so no solver site can write a literal one
   (gh-ocannl-2630). *)
module Proj_id : sig
  type t = private Proj_id of int [@@deriving equal, hash, compare, sexp]

  val to_string : t -> string
  val fresh : unit -> t

  include Comparator.S with type t := t

  module For_testing : sig
    val literal : int -> t
  end
end = struct
  type t = Proj_id of int [@@deriving equal, hash, compare, sexp]

  let to_string (Proj_id i) = Int.to_string i

  (* Not session state -- a fresh-id counter: ids are never reused, so a rewind need not restore
     it. *)
  let fresh =
    let uid = ref 0 in
    fun () ->
      Int.incr uid;
      Proj_id !uid

  include Comparator.Make (struct
    type nonrec t = t

    let compare = compare
    let sexp_of_t = sexp_of_t
  end)

  module For_testing = struct
    let literal i = Proj_id i
  end
end

type proj_id = Proj_id.t [@@deriving equal, hash, compare, sexp]

let dim_var_set_empty = Set.empty (module Dim_var)
let dim_map_empty = Map.empty (module Dim_var)

(* The reserved basis tag of the claim-free broadcast top: an axis with this tag broadcasts to any
   size while it remains size 1, and is an ordinary fixed axis otherwise. The top of the broadcast
   order is precisely [1_(bcast_if_1)]. Scalars and rank-broadening fill carry it. *)
let bcast_if_1 = "bcast_if_1"

(* The default basis tag the frontend supplies for any axis the user writes without naming a basis.
   It is an ordinary atom, incompatible with other named bases (including [bcast_if_1]). *)
let default_basis = "default"

(* Which minting site of the solver produced a dimension: provenance for reading solver traces,
   printed as [s<n>] by [Projection_and_size]. A type of its own, never a projection id, so no site
   can reach projection inference: [populate_dim_proj_in_solved] gives a site-tagged dimension a
   fresh [proj_id] like any other (gh-ocannl-2630). *)
type site_tag = Site of int [@@deriving equal, hash, compare, sexp]

type solved_dim = {
  d : int;
  basis : string;
  proj_id : proj_id option;
  site : site_tag option; [@sexp.option]
}
[@@deriving equal, hash, compare, sexp]

type convolution = { dilation : int; kernel : dim; use_padding : bool }
[@@deriving equal, hash, compare, sexp]

and dim =
  | Var of dim_var
  | Dim of solved_dim
  | Sym of sym_dim
  | Affine of { stride : int; over : dim; conv : convolution option; stride_offset : int }
  | Concat of dim list
  | Window_pair_offset of { stride : int; over : dim; span : int }

and sym_dim = { sym : Ir.Indexing.static_symbol; sym_basis : string; sym_proj_id : proj_id option }
[@@deriving equal, hash, compare, sexp]

(* Two solved or symbolic dimensions are equal whatever projection ids and site tags they carry, at
   the top constructor only: under an [Affine] or a [Concat] the derived equality compares them, and
   [compare_dim] and [hash_dim] always see them. *)
let equal_dim d1 d2 =
  match (d1, d2) with
  | ( Dim { d = d1; basis = b1; proj_id = _; site = _ },
      Dim { d = d2; basis = b2; proj_id = _; site = _ } ) ->
      d1 = d2 && String.equal b1 b2
  | ( Sym { sym = s1; sym_basis = b1; sym_proj_id = _ },
      Sym { sym = s2; sym_basis = b2; sym_proj_id = _ } ) ->
      Ir.Indexing.equal_static_symbol s1 s2 && String.equal b1 b2
  | _ -> equal_dim d1 d2

(* Not session state -- a fresh-id counter: ids are never reused, so a rewind need not restore
   it. *)
let uid = ref 0

(* Variables minted inside an id-neutral window (gh-ocannl-1751: a shape-scheme trace, a check) come
   from a reserved range with a counter of their own, never reused: the window's variables are all
   discarded, and the ids the session mints -- printed in shapes and errors -- are then the same
   whether or not the window ran. *)
let reserved_uid_base = 1 lsl 40

(* Not session state -- a fresh-id counter of the id-neutral windows: never reused, so never
   restored. *)
let reserved_uid = ref reserved_uid_base

let with_reserved_vars f =
  if !uid >= reserved_uid_base then f ()
  else
    let saved = !uid in
    uid := !reserved_uid;
    Exn.protect ~f ~finally:(fun () ->
        reserved_uid := max !reserved_uid !uid;
        uid := saved)

(* gh-ocannl-1859: a successful closure retires every variable minted so far
   ([retire_closed_variables]): its shapes are ground and the environment empty, so nothing should
   ask the solver's per-variable tables about one of them again. The two floors, the newest retired
   id of each range, let [debug_check_retired_solver_vars] refuse a read that does, since the
   emptied table would quietly answer "no". Not session state -- the newest retired variable id:
   closures only raise it, and a rewind reaches no older variable. *)
let retired_floor = ref 0

(* Not session state -- the newest retired variable id: closures only raise it, and a rewind reaches
   no older variable. *)
let retired_reserved_floor = ref reserved_uid_base

let check_retired_reads =
  lazy (Utils.get_global_flag ~default:false ~arg_name:"debug_check_retired_solver_vars")

let refuse_retired_read ~table id =
  if
    Lazy.force check_retired_reads
    && id <= if id >= reserved_uid_base then !retired_reserved_floor else !retired_floor
  then
    failwith
      [%string
        "debug_check_retired_solver_vars: %{table} was asked about variable %{id#Int}, minted \
         before the last closure, which retired it"]

let get_var ?name () : dim_var =
  Int.incr uid;
  { id = !uid; name }

(* [basis] is required (Option A totality): every minted dimension carries a tag so the compiler
   surfaces every construction site and forces a provenance decision. Use [get_bcast_dim] for the
   broadcast top (scalars, rank-broadening) and [get_default_dim] for unannotated user/derived
   atoms. *)
let get_dim ~d ~basis ?site () =
  let site = Option.map ~f:(fun n -> Site n) site in
  Dim { d; basis; proj_id = None; site }

(* Mint the claim-free broadcast top (or, at sizes > 1, an inert [bcast_if_1] atom). *)
let get_bcast_dim ~d ?site () = get_dim ~d ~basis:bcast_if_1 ?site ()

(* Mint an unannotated user/derived atom. *)
let get_default_dim ~d ?site () = get_dim ~d ~basis:default_basis ?site ()

(* The maximum extent of a symbolic dimension: the declared range of its static symbol. Symbolic
   dimensions are materialized at this extent (Tnode dims, projections product space) until
   launch-time extent binding lands (gh-490 backend tasks). *)
let sym_dim_extent_exn { sym; _ } =
  match sym.Ir.Indexing.static_range with
  | Some range -> range
  | None ->
      raise
      @@ Utils.User_error
           (Printf.sprintf
              "Row: static index %s used as a symbolic dimension has no declared range; symbolic \
               dimensions require ~static_range (it is the maximum extent, used for allocation \
               sizing)"
              (Ir.Indexing.symbol_ident sym.Ir.Indexing.static_symbol))

(* Materialize a symbolic dimension as a solved dimension at its maximum extent. Used at the
   projection / Tnode boundary: until launch-time extent binding lands, symbolic axes iterate and
   allocate at their declared range. *)
let solved_dim_of_sym ({ sym = _; sym_basis; sym_proj_id } as sdim) =
  { d = sym_dim_extent_exn sdim; basis = sym_basis; proj_id = sym_proj_id; site = None }

(* The reserved tags ([default], [bcast_if_1]) carry no naming claim. *)
let is_reserved_basis b = String.equal b default_basis || String.equal b bcast_if_1

type print_style = Only_bases | Axis_size | Axis_number_and_size | Projection_and_size
[@@deriving equal, compare, sexp]

(* Basis is total now: [Only_bases] prints the actual tag (including [default] and [bcast_if_1]) so
   the provenance split is inspectable. In size-oriented styles the reserved (claim-free) tags
   ([default] and [bcast_if_1]) — the display analog of the old blank [None] — print bare to keep
   the common shape display readable; only user-meaningful named tags print their [tag=] prefix. *)
let basis_size_prefix basis = if is_reserved_basis basis then "" else basis ^ "="

let solved_dim_to_string style { d; basis; proj_id; site } =
  match style with
  | Only_bases -> basis
  | Axis_size | Axis_number_and_size -> basis_size_prefix basis ^ Int.to_string d
  | Projection_and_size ->
      let size_part = Int.to_string d in
      let proj_part = match proj_id with None -> "" | Some pid -> "p" ^ Proj_id.to_string pid in
      let site_part = match site with None -> "" | Some (Site n) -> "s" ^ Int.to_string n in
      basis_size_prefix basis ^ size_part ^ proj_part ^ site_part

let sym_dim_to_string style { sym; sym_basis; sym_proj_id } =
  let ident = Ir.Indexing.symbol_ident sym.Ir.Indexing.static_symbol in
  let range = match sym.Ir.Indexing.static_range with Some r -> Int.to_string r | None -> "?" in
  match style with
  | Only_bases -> sym_basis
  | Axis_size | Axis_number_and_size -> [%string "%{basis_size_prefix sym_basis}%{ident}<=%{range}"]
  | Projection_and_size ->
      let proj_part =
        match sym_proj_id with None -> "" | Some pid -> "p" ^ Proj_id.to_string pid
      in
      [%string "%{basis_size_prefix sym_basis}%{ident}<=%{range}%{proj_part}"]

let rec dim_to_string ?var_to_string style = function
  | Dim solved_dim -> solved_dim_to_string style solved_dim
  | Sym sym_dim -> sym_dim_to_string style sym_dim
  | Var v when Option.is_some var_to_string -> (Option.value_exn var_to_string) v
  | Var { id; name = Some n } -> [%string "$%{id#Int}:%{n}"]
  | Var { id; name = None } -> "$" ^ Int.to_string id
  | Affine { stride; over; conv; stride_offset } -> (
      let over_str = dim_to_string ?var_to_string style over in
      let stride_str = if stride = 1 then over_str else Int.to_string stride ^ "*" ^ over_str in
      let offset_str =
        if stride_offset = 0 then stride_str else [%string "%{stride_str}+%{stride_offset#Int}"]
      in
      match conv with
      | None -> offset_str
      | Some { dilation; kernel; use_padding = _ } ->
          let kernel_str = dim_to_string ?var_to_string style kernel in
          let kernel_str =
            if dilation = 1 then kernel_str else Int.to_string dilation ^ "*" ^ kernel_str
          in
          [%string "conv(%{offset_str}+%{kernel_str})"])
  | Concat dims ->
      let dims_str =
        List.map dims ~f:(dim_to_string ?var_to_string style) |> String.concat ~sep:"^"
      in
      [%string "(%{dims_str})"]
  | Window_pair_offset { stride; over; span } ->
      let over_str = dim_to_string ?var_to_string style over in
      let stride_str = if stride = 1 then over_str else Int.to_string stride ^ "*" ^ over_str in
      [%string "pair(%{stride_str}+%{span#Int})"]

module Row_var = struct
  type t = Row_var of int [@@deriving equal, hash, compare, sexp]

  let to_string (Row_var id) = [%string "Row_var %{id#Int}"]

  include Comparator.Make (struct
    type nonrec t = t

    let compare = compare
    let sexp_of_t = sexp_of_t
  end)

  let get () =
    Int.incr uid;
    Row_var !uid
end

type row_var = Row_var.t [@@deriving equal, hash, compare, sexp]

let get_row_var = Row_var.get
let row_var_id (Row_var.Row_var id) = id
let row_var_to_string = Row_var.to_string

(** A bcast specifies how axes of a single kind in a shape (i.e. the row) can adapt to other shapes.
    [Row_var v] absorbs only the middle gap between [t.beg_dims] and [t.dims]; [Broadcastable] means
    no rank-broadening slack. *)
type bcast = Row_var of row_var | Broadcastable [@@deriving equal, hash, compare, sexp, variants]

type kind = [ `Batch | `Input | `Output ] [@@deriving equal, compare, sexp, hash, variants]
type provenance_origin = { sh_id : int; kind : kind } [@@deriving sexp, compare, equal, hash]

(* List of origins, maintained as deduplicated and sorted *)
type provenance = provenance_origin list [@@deriving sexp, compare, equal, hash]

let empty_provenance = []
let provenance ~sh_id ~kind = [ { sh_id; kind } ]

(* Merge two provenances by combining and deduplicating their origins *)
let merge_provenance p1 p2 = List.dedup_and_sort ~compare:compare_provenance_origin (p1 @ p2)

let provenance_shapes prov =
  List.map prov ~f:(fun origin -> origin.sh_id) |> List.dedup_and_sort ~compare:Int.compare

type t = { beg_dims : dim list; dims : dim list; bcast : bcast; prov : provenance }
[@@deriving equal, hash, compare, sexp]
(** The row of axes of a single kind. [beg_dims] is the outer-left anchored flank (the first axes),
    [dims] is the outer-right anchored flank (the last axes). Both flanks may be non-empty for
    closed ([Broadcastable]) and open ([Row_var]) rows alike. *)

type row = t [@@deriving equal, sexp]

let get_row_for_var prov v = { beg_dims = []; dims = []; bcast = Row_var v; prov }
let row_shapes row = provenance_shapes row.prov

type fixed_index_site = { spec : string; kind : kind } [@@deriving sexp, compare]
(** A fixed-index axis of an einsum spec, the only source of an [At_least_dim] bound
    ([Shape.einsum_slot_spec_to_dims_bio]). *)

type dim_constraint =
  | Unconstrained_dim
  | At_least_dim of {
      d_min : int;
      sites : fixed_index_site list;
          [@equal.ignore]
          [@compare.ignore]
          [@hash.ignore]
          [@sexp_drop_if fun _ -> true]
          [@default []]
          (** The fixed-index axes the bound came from, sorted and deduplicated. Carried on the
              bound itself, uncapped, so a diagnostic naming them does not depend on the capped
              origins (gh-ocannl-2044). They explain the bound and are no part of what it says, so
              equality, comparison, hashing and the sexp ignore them: the sexp too, since a
              [Dim_ineq]'s [from_] sexp takes part in the solver's fixpoint comparison. *)
    }
[@@deriving equal, hash, compare, sexp, variants]

type total_elems =
  | Num_elems of int
  | Range_elems of { lo : int; hi : int }
      (** The total is any value in the inclusive range [lo..hi]. Arises only from substituting the
          solved variable of a round-up [Strided_var]: the leftover slack window. When the total is
          otherwise unconstrained, late stages prefer [hi] (all blocks fully consumed). *)
  | Strided_var of { coeff : int Utils.safe_lazy; var : dim_var; denom : int; round_up : bool }
      (** The total is [(coeff * var) / denom]. With [round_up], solving for [var] from a known
          total rounds up instead of failing on non-divisibility:
          [coeff * (var - 1) < total * denom <= coeff * var]. Minted only by the [Uint4x32_to_prec]
          constraint (packed [uniform]), whose last 128-bit block may be consumed partially. *)
[@@deriving equal, hash, compare, sexp_of]

type row_constraint =
  | Unconstrained
  | Total_elems of { numerator : total_elems; divided_by : dim_var list; keep_axis : bool }
      (** The row's total number of elements is [numerator] divided by the product of the
          [divided_by] variables. [keep_axis] means the constraint comes from a data terminal whose
          preference, when the constrained rows receive no other shape information, is to keep a
          single dim-1 axis rather than close the leftover row variable to the empty row ("identity
          reshape", see gh-460); it is reset once the constraint is reduced by consuming axes or
          variables. *)
  | Exact of dim list
[@@deriving equal, hash, compare, sexp_of, variants]

type constraint_origin = {
  lhs_name : string;
  lhs_kind : kind;
  rhs_name : string;
  rhs_kind : kind;
  operation : string option;
}
[@@deriving sexp_of, compare, equal]

let packed_draw_total_operation = "Uint4x32_to_prec RESULT total elements"

type counter_source = {
  rows : row_var list option;
  closed_draw_eqs : (dim * constraint_origin list) list;
}
[@@deriving sexp_of]

type row_var_set = Set.M(Row_var).t [@@deriving sexp_of]

let row_var_set_empty : row_var_set = Set.empty (module Row_var)

let rec collect_dim_vars ~extent_only = function
  | Dim _ | Sym _ -> Set.empty (module Dim_var)
  | Var v -> Set.singleton (module Dim_var) v
  | Affine { over; conv; _ } -> (
      let over_vars = collect_dim_vars ~extent_only over in
      match conv with
      | Some { kernel; use_padding; _ } when (not extent_only) || not use_padding ->
          Set.union over_vars (collect_dim_vars ~extent_only kernel)
      | _ -> over_vars)
  | Concat dims ->
      Set.union_list (module Dim_var) (List.map dims ~f:(collect_dim_vars ~extent_only))
  | Window_pair_offset { over; _ } -> collect_dim_vars ~extent_only over

let vars_of_dim = collect_dim_vars ~extent_only:false

let vars_of_dims ?(extent_only = false) dims =
  Set.union_list (module Dim_var) (List.map dims ~f:(collect_dim_vars ~extent_only))

let dim_vars_of_row ?(extent_only = false) (r : t) =
  Set.union (vars_of_dims ~extent_only r.beg_dims) (vars_of_dims ~extent_only r.dims)

let row_constraint_dim_vars : row_constraint -> dim_var_set = function
  | Unconstrained -> Set.empty (module Dim_var)
  | Total_elems { numerator; divided_by; keep_axis = _ } -> (
      let vars = Set.of_list (module Dim_var) divided_by in
      match numerator with Strided_var { var; _ } -> Set.add vars var | _ -> vars)
  | Exact dims -> vars_of_dims dims

type param_site = { param_name : string; param_kind : kind } [@@deriving equal, compare, sexp_of]

type param_provenance = { direct : param_site list; inherited : param_site list }
[@@deriving sexp_of]

let empty_param_provenance = { direct = []; inherited = [] }

let add_mentions index ~vars ~key ~empty =
  Set.fold vars ~init:index ~f:(fun index w ->
      Map.update index w ~f:(fun s -> Set.add (Option.value s ~default:empty) key))

let mentioning index v ~empty = Option.value (Map.find index v) ~default:empty

(* The entries solutions visited since the last reset, reported by [Shape.registration_counts]. Not
   session state -- a work counter of solution substitution. *)
let subst_visit_count = ref 0
let subst_visits () = !subst_visit_count
let reset_subst_visits () = subst_visit_count := 0

(* Sealed entry store (gh-ocannl-2679, gh-ocannl-2634): [dim_entry] and [row_entry] are [private],
   so no site outside this module can construct a [Bounds_dim]/[Bounds_row] directly, raise
   [is_in_param] without propagating down [res], add a [res] link under a flagged entry without
   flagging the result and its results, or silently drop [has_uniq_constr_unless] on a rebuild. All
   four propagating writers live here and share one generic walk. Fresh bounds entries are written
   only through [set_fresh_dim]/[set_fresh_row], which assert that the key is absent so an existing
   entry cannot be overwritten with a blank one. Every other single-entry writer this module exports
   is keyed (gh-ocannl-2738): [solve_*], [update_*_bounds] and [add_dim_uniq_constr_unless] take
   [~key] and read the entry they rewrite from under that key, so none of them writes one variable's
   entry under another key, dropping its [is_in_param], [has_uniq_constr_unless] or bound links. The
   entry-level [update_row_entry] serves views of an entry that are not written back. [environment]
   is [private] and its maps abstract (gh-ocannl-2814), so no site outside this module rebuilds a
   map or installs one by a record update. A solution's visits rebuild each visited entry from the
   entry they read, under its own key -- the caller supplies only the substitution of the values an
   entry holds and what the rewrite emits, so it cannot hand one variable's flags or links to
   another -- and reindex what they changed; the two whole-map rewrites
   ([map_env_draw_coefficients], [populate_dim_proj_in_solved]) change nothing the index records. *)
module Bounds_env : sig
  (** An entry implements inequalities [res ⊑ v ⊑ opnd] and/or an equality [v = solved]. [res] and
      [opnd] must be sorted using the [@@deriving compare] comparison. *)
  type dim_entry = private
    | Solved_dim of dim
    | Bounds_dim of {
        is_in_param : bool;
        has_uniq_constr_unless : dim_var_set option;
        res : dim_var list;
        opnd : dim_var list;
        glb : dim option;
        constr : dim_constraint;
        origin : constraint_origin list;
      }
  [@@deriving sexp_of, equal]

  type row_entry = private
    | Solved_row of t
    | Bounds_row of {
        is_in_param : bool;
        res : row_var list;
        opnd : row_var list;
        glb : t option;
        closing_flanks : (int * int) option; [@sexp.option]
        may_inherit : bool; [@sexp_drop_if fun _ -> true]
        constr : row_constraint;
        origin : constraint_origin list;
      }
  [@@deriving sexp_of, equal]

  type dim_env
  type row_env

  val find_dim : dim_env -> dim_var -> dim_entry option
  val find_row : row_env -> row_var -> row_entry option

  val dim_bindings : dim_env -> (dim_var * dim_entry) list
  (** The entries in key order. *)

  val row_bindings : row_env -> (row_var * row_entry) list
  (** The entries in key order. *)

  val row_entry_dim_mentions : row_entry -> dim_var_set
  val drop_origin : dim_entry -> dim_entry

  type environment = private {
    dim_env : dim_env;
    row_env : row_env;
    discardable_vars : dim_var_set;
    emptiable_vars : dim_var_set; [@sexp_drop_if Set.is_empty]
    non_zero_vars : dim_var_set; [@sexp_drop_if Set.is_empty]
    dims_mentioning : dim_var_set Map.M(Dim_var).t; [@sexp_drop_if fun _ -> true]
    rows_mentioning_dim : row_var_set Map.M(Dim_var).t; [@sexp_drop_if fun _ -> true]
    rows_mentioning_row : row_var_set Map.M(Row_var).t; [@sexp_drop_if fun _ -> true]
    pending_dims : dim_var_set; [@sexp_drop_if fun _ -> true]
    pending_rows : row_var_set; [@sexp_drop_if fun _ -> true]
    param_dims : param_provenance Map.M(Dim_var).t; [@sexp_drop_if fun _ -> true]
    param_rows : param_provenance Map.M(Row_var).t; [@sexp_drop_if fun _ -> true]
    counter_sources : counter_source Map.M(Dim_var).t; [@sexp_drop_if fun _ -> true]
    draw_counters : (dim_var * int Utils.safe_lazy) Map.M(Row_var).t; [@sexp_drop_if fun _ -> true]
    packed_draw_rows : row_var_set; [@sexp_drop_if Set.is_empty]
    packed_draw_results : row_var_set; [@sexp_drop_if Set.is_empty]
  }
  [@@deriving sexp_of]

  val empty_env : environment

  val index_misses : environment -> Sexp.t list
  (** Violations of the visit-index and resolvedness invariants: per entry,
      - [missing]: unsolved variables mentioned by the entry under which the corresponding index
        ([dims_mentioning], [rows_mentioning_dim], [rows_mentioning_row]) does not list it; and
      - [stale_solved]: solved variables mentioned by the entry outside the two [Total_elems] tie
        positions ([Strided_var.var] and [divided_by]) that {!subst_row_constraint_impl}
        deliberately keeps, checked regardless of index-bucket membership so a post-solution write
        cannot hide behind a recreated bucket.

      Empty while every writer and visit maintains both invariants. *)

  val bindings_unchanged : environment -> environment -> bool
  (** The fixpoint test of [solve_inequalities]: whether the two environments hold equal bindings,
      up to their entries' origins -- a pass can rebuild equal bindings, and an origin alone is no
      progress. Exact for an [after] derived from [before] by this module's writers. *)

  val set_param_dims : environment -> param_provenance Map.M(Dim_var).t -> environment
  val set_param_rows : environment -> param_provenance Map.M(Row_var).t -> environment
  val add_counter_source : environment -> dim_var -> row_var list -> environment
  val add_closed_draw_eq : environment -> dim_var -> dim -> constraint_origin list -> environment
  val add_draw_counter : environment -> row_var -> dim_var -> int Utils.safe_lazy -> environment
  val add_packed_draw_rows : environment -> row_var_set -> environment
  val add_packed_draw_results : environment -> row_var list -> environment

  val add_zero_permission_sets :
    environment ->
    discardable_vars:dim_var_set ->
    emptiable_vars:dim_var_set ->
    non_zero_vars:dim_var_set ->
    environment
  (** Adds to the zero permissions, every [discardable_vars] member also to [emptiable_vars]. *)

  val solve_dim : environment -> key:dim_var -> dim -> environment
  (** Records the solution [key = value], replacing whatever entry [key] had, after its visits
      ({!visit_dims_for_dim}, {!visit_rows_for_dim}) substituted [key] in every entry mentioning it:
      the index buckets of [key] itself are dropped. *)

  val solve_row : environment -> key:row_var -> t -> environment
  (** Records the solution [key = value], replacing whatever entry [key] had, after its visit
      ({!visit_rows_for_row}) substituted [key] in every entry mentioning it: the index bucket of
      [key] itself is dropped. *)

  type 'v link_removal = { had_res : bool; res : 'v list; had_opnd : bool; opnd : 'v list }
  (** What a solution's visit took out of a bounds entry's links: whether [res] / [opnd] held the
      solved variable, and the links left. *)

  val visit_dims_for_dim :
    whole:bool ->
    environment ->
    dim_var ->
    subst:(dim -> dim) ->
    emit:(dim_entry -> dim_var link_removal -> 'c list) ->
    environment * 'c list
  (** The dimension solution [v := ...]'s visit of the dim entries mentioning [v] and the pending
      ones (every entry under [~whole]). Each is rebuilt from itself, under its own key: [subst]
      maps a solved value or a bounds entry's [glb], and [v] leaves a bounds entry's links; [emit]
      reads the bounds entry before the rewrite and the links it lost, and returns the constraints
      the rewrite emits. Returns the environment with the visited entries reindexed, and the emitted
      constraints, the later entry's first. *)

  val visit_rows_for_dim :
    whole:bool ->
    environment ->
    dim_var ->
    subst:(t -> t) ->
    subst_constr:
      (key:row_var -> origin:constraint_origin list -> row_constraint -> row_constraint * 'c list) ->
    environment * 'c list
  (** {!visit_dims_for_dim}'s counterpart over the row entries: [subst] maps a solved row or a
      bounds entry's [glb], and [subst_constr] a bounds entry's constraint, returning what it emits.
      A dimension solution leaves the row links as they are. *)

  val visit_rows_for_row :
    whole:bool ->
    environment ->
    row_var ->
    subst:(t -> t) ->
    emit:(row_entry -> row_var link_removal -> 'c list) ->
    environment * 'c list
  (** The row solution [v := ...]'s visit of the row entries mentioning [v] (every entry under
      [~whole]), as {!visit_dims_for_dim}. *)

  val map_draw_row_constraint :
    f:(int Utils.safe_lazy -> int Utils.safe_lazy) -> row_constraint -> row_constraint

  val map_env_draw_coefficients :
    f:(int Utils.safe_lazy -> int Utils.safe_lazy) -> environment -> environment

  val populate_dim_proj_in_solved : environment -> environment

  val set_fresh_dim :
    environment ->
    key:dim_var ->
    ?has_uniq_constr_unless:dim_var_set option ->
    ?glb:dim option ->
    ?constr:dim_constraint ->
    origin:constraint_origin list ->
    unit ->
    environment

  val set_fresh_row :
    environment ->
    key:row_var ->
    ?glb:t option ->
    ?constr:row_constraint ->
    origin:constraint_origin list ->
    unit ->
    environment

  val update_dim_bounds :
    environment ->
    key:dim_var ->
    ?glb:dim option ->
    ?constr:dim_constraint ->
    ?origin:constraint_origin list ->
    unit ->
    environment
  (** Replaces the given fields of [key]'s bounds entry, keeping its flags and links. Raises
      [Invalid_argument] when [key] has no bounds entry. *)

  val add_dim_uniq_constr_unless : environment -> key:dim_var -> dim_var_set -> environment
  (** Adds [unless_set] to [key]'s [has_uniq_constr_unless], recording a fresh bounds entry for an
      absent [key]; a solved [key] is left as it is. *)

  val update_row_entry :
    row_entry ->
    ?glb:t option ->
    ?closing_flanks:(int * int) option ->
    ?constr:row_constraint ->
    ?origin:constraint_origin list ->
    unit ->
    row_entry
  (** The entry-level form of {!update_row_bounds}, for views of an entry that are not written back.
  *)

  val update_row_bounds :
    environment ->
    key:row_var ->
    ?glb:t option ->
    ?closing_flanks:(int * int) option ->
    ?constr:row_constraint ->
    ?origin:constraint_origin list ->
    unit ->
    environment
  (** Replaces the given fields of [key]'s bounds entry, keeping its flag and links. Raises
      [Invalid_argument] when [key] has no bounds entry. *)

  val mark_inheriting : environment -> row_var list -> environment
  val mark_dim_in_param : environment -> dim_var -> environment
  val mark_row_in_param : environment -> row_var -> environment

  val add_dim_bound_edge :
    environment ->
    res_v:dim_var ->
    opnd_v:dim_var ->
    res_constr:dim_constraint ->
    opnd_constr:dim_constraint ->
    origin:constraint_origin list ->
    environment

  val add_row_bound_edge :
    environment -> res_v:row_var -> opnd_v:row_var -> origin:constraint_origin list -> environment
end = struct
  type dim_entry =
    | Solved_dim of dim
    | Bounds_dim of {
        is_in_param : bool;
        has_uniq_constr_unless : dim_var_set option;
        res : dim_var list;
        opnd : dim_var list;
        glb : dim option;
        constr : dim_constraint;
        origin : constraint_origin list;
      }
  [@@deriving sexp_of, equal]

  type row_entry =
    | Solved_row of t
    | Bounds_row of {
        is_in_param : bool;
        res : row_var list;
        opnd : row_var list;
        glb : t option;
        closing_flanks : (int * int) option; [@sexp.option]
        may_inherit : bool; [@sexp_drop_if fun _ -> true]
        constr : row_constraint;
        origin : constraint_origin list;
      }
  [@@deriving sexp_of, equal]

  type dim_env = (dim_var, dim_entry) Utils.Tree_map.t

  let sexp_of_dim_env env = Utils.Tree_map.sexp_of_t sexp_of_dim_var sexp_of_dim_entry env
  let find_dim env var = Utils.Tree_map.find ~compare:compare_dim_var ~key:var env
  let add_dim_map env ~key ~data = Utils.Tree_map.add ~compare:compare_dim_var ~key ~data env
  let dim_bindings = Utils.Tree_map.to_alist

  let drop_origin (entry : dim_entry) : dim_entry =
    match entry with Solved_dim _ -> entry | Bounds_dim b -> Bounds_dim { b with origin = [] }

  type row_env = (row_var, row_entry) Utils.Tree_map.t

  let sexp_of_row_env env = Utils.Tree_map.sexp_of_t sexp_of_row_var sexp_of_row_entry env
  let find_row env var = Utils.Tree_map.find ~compare:compare_row_var ~key:var env
  let add_row_map env ~key ~data = Utils.Tree_map.add ~compare:compare_row_var ~key ~data env
  let row_bindings = Utils.Tree_map.to_alist

  (* What a solution's visit of an entry reads (gh-ocannl-1904): the dimension variables a dimension
     solution's visits ({!visit_dims_for_dim}, {!visit_rows_for_dim}) substitute or react to, and
     the row variables {!visit_rows_for_row} does. *)
  let dim_entry_mentions : dim_entry -> dim_var_set = function
    | Solved_dim d -> vars_of_dim d
    | Bounds_dim { res; opnd; glb; _ } ->
        Set.union_list
          (module Dim_var)
          [
            Set.of_list (module Dim_var) res;
            Set.of_list (module Dim_var) opnd;
            Option.value_map glb ~default:(Set.empty (module Dim_var)) ~f:vars_of_dim;
          ]

  let row_entry_dim_mentions_with ~constr_vars : row_entry -> dim_var_set = function
    | Solved_row r -> dim_vars_of_row r
    | Bounds_row { glb; constr; _ } ->
        Set.union (constr_vars constr)
          (Option.value_map glb
             ~default:(Set.empty (module Dim_var))
             ~f:(dim_vars_of_row ~extent_only:false))

  let row_entry_dim_mentions = row_entry_dim_mentions_with ~constr_vars:row_constraint_dim_vars

  let row_entry_row_mentions : row_entry -> row_var_set = function
    | Solved_row { bcast = Row_var v; _ } -> Set.singleton (module Row_var) v
    | Solved_row { bcast = Broadcastable; _ } -> row_var_set_empty
    | Bounds_row { res; opnd; glb; _ } -> (
        let vars =
          Set.union (Set.of_list (module Row_var) res) (Set.of_list (module Row_var) opnd)
        in
        match glb with Some { bcast = Row_var v; _ } -> Set.add vars v | _ -> vars)

  type environment = {
    dim_env : dim_env;
    row_env : row_env;
    discardable_vars : dim_var_set;
    emptiable_vars : dim_var_set; [@sexp_drop_if Set.is_empty]
    non_zero_vars : dim_var_set; [@sexp_drop_if Set.is_empty]
    dims_mentioning : dim_var_set Map.M(Dim_var).t; [@sexp_drop_if fun _ -> true]
    rows_mentioning_dim : row_var_set Map.M(Dim_var).t; [@sexp_drop_if fun _ -> true]
    rows_mentioning_row : row_var_set Map.M(Row_var).t; [@sexp_drop_if fun _ -> true]
    pending_dims : dim_var_set; [@sexp_drop_if fun _ -> true]
    pending_rows : row_var_set; [@sexp_drop_if fun _ -> true]
    param_dims : param_provenance Map.M(Dim_var).t; [@sexp_drop_if fun _ -> true]
    param_rows : param_provenance Map.M(Row_var).t; [@sexp_drop_if fun _ -> true]
    counter_sources : counter_source Map.M(Dim_var).t; [@sexp_drop_if fun _ -> true]
    draw_counters : (dim_var * int Utils.safe_lazy) Map.M(Row_var).t; [@sexp_drop_if fun _ -> true]
    packed_draw_rows : row_var_set; [@sexp_drop_if Set.is_empty]
    packed_draw_results : row_var_set; [@sexp_drop_if Set.is_empty]
  }
  [@@deriving sexp_of]

  (** Every write of an entry goes through [set_dim] / [set_row], which keep the visit index. *)
  let set_dim env ~key ~data =
    {
      env with
      dim_env = add_dim_map env.dim_env ~key ~data;
      dims_mentioning =
        add_mentions env.dims_mentioning ~vars:(dim_entry_mentions data) ~key
          ~empty:(Set.empty (module Dim_var));
      pending_dims = Set.add env.pending_dims key;
    }

  let set_row env ~key ~data =
    {
      env with
      row_env = add_row_map env.row_env ~key ~data;
      rows_mentioning_dim =
        add_mentions env.rows_mentioning_dim ~vars:(row_entry_dim_mentions data) ~key
          ~empty:row_var_set_empty;
      rows_mentioning_row =
        add_mentions env.rows_mentioning_row ~vars:(row_entry_row_mentions data) ~key
          ~empty:row_var_set_empty;
      pending_rows = Set.add env.pending_rows key;
    }

  let solved_dim d = Solved_dim d
  let solved_row r = Solved_row r

  let solve_dim env ~key value =
    let env =
      {
        env with
        dims_mentioning = Map.remove env.dims_mentioning key;
        rows_mentioning_dim = Map.remove env.rows_mentioning_dim key;
      }
    in
    set_dim env ~key ~data:(Solved_dim value)

  let solve_row env ~key value =
    let packed_draw_rows =
      if Set.mem env.packed_draw_rows key then
        let rest = Set.remove env.packed_draw_rows key in
        match value.bcast with Row_var v2 -> Set.add rest v2 | Broadcastable -> rest
      else env.packed_draw_rows
    in
    let packed_draw_results =
      if Set.mem env.packed_draw_results key then
        let rest = Set.remove env.packed_draw_results key in
        match value with
        | { beg_dims = []; dims = []; bcast = Row_var v2; _ } -> Set.add rest v2
        | _ -> rest
      else env.packed_draw_results
    in
    let env =
      {
        env with
        rows_mentioning_row = Map.remove env.rows_mentioning_row key;
        packed_draw_rows;
        packed_draw_results;
      }
    in
    set_row env ~key ~data:(Solved_row value)

  let empty_env =
    {
      dim_env = Utils.Tree_map.empty;
      row_env = Utils.Tree_map.empty;
      discardable_vars = dim_var_set_empty;
      emptiable_vars = dim_var_set_empty;
      non_zero_vars = dim_var_set_empty;
      dims_mentioning = Map.empty (module Dim_var);
      rows_mentioning_dim = Map.empty (module Dim_var);
      rows_mentioning_row = Map.empty (module Row_var);
      pending_dims = dim_var_set_empty;
      pending_rows = row_var_set_empty;
      param_dims = Map.empty (module Dim_var);
      param_rows = Map.empty (module Row_var);
      counter_sources = Map.empty (module Dim_var);
      draw_counters = Map.empty (module Row_var);
      packed_draw_rows = row_var_set_empty;
      packed_draw_results = row_var_set_empty;
    }

  let index_misses env =
    let dim_solved v =
      match find_dim env.dim_env v with Some (Solved_dim _) -> true | _ -> false
    in
    let row_solved v =
      match find_row env.row_env v with Some (Solved_row _) -> true | _ -> false
    in
    let in_index index key v = Option.exists (Map.find index v) ~f:(fun keys -> Set.mem keys key) in
    let check_entries ~index_name ~sexp_of_key ~sexp_of_var ~solved ~index ~unsolved_mentions
        ~no_solved_mentions bindings =
      List.concat_map bindings ~f:(fun (key, entry) ->
          let missing =
            Set.to_list
              (Set.filter (unsolved_mentions entry) ~f:(fun v ->
                   (not (solved v)) && not (in_index index key v)))
          in
          let stale = Set.to_list (Set.filter (no_solved_mentions entry) ~f:solved) in
          let report tag vars =
            match vars with
            | [] -> None
            | _ ->
                Some
                  (Sexp.List
                     [
                       Sexp.Atom tag;
                       Sexp.Atom index_name;
                       sexp_of_key key;
                       List.sexp_of_t sexp_of_var vars;
                     ])
          in
          List.filter_opt [ report "missing" missing; report "stale_solved" stale ])
    in
    (* Only [Total_elems] ties deliberately keep a solved dimension variable (a [Strided_var]
       numerator at stage 1 or solved to [Affine]/[Concat], or [divided_by] when [collect_factors]
       returns [None]); unsolved tie variables still require indexing via [row_entry_dim_mentions].
       Filtering [Total_elems] before unioning with [glb] ensures a legitimate tie never masks a
       stale solved variable in the same row's GLB. *)
    let non_tie_row_constraint_dim_vars = function
      | Unconstrained | Total_elems _ -> dim_var_set_empty
      | Exact dims -> vars_of_dims dims
    in
    let row_entry_non_tie_dim_mentions =
      row_entry_dim_mentions_with ~constr_vars:non_tie_row_constraint_dim_vars
    in
    let rows = row_bindings env.row_env in
    check_entries ~index_name:"dims_mentioning" ~sexp_of_key:sexp_of_dim_var
      ~sexp_of_var:sexp_of_dim_var ~solved:dim_solved ~index:env.dims_mentioning
      ~unsolved_mentions:dim_entry_mentions ~no_solved_mentions:dim_entry_mentions
      (dim_bindings env.dim_env)
    @ check_entries ~index_name:"rows_mentioning_dim" ~sexp_of_key:sexp_of_row_var
        ~sexp_of_var:sexp_of_dim_var ~solved:dim_solved ~index:env.rows_mentioning_dim
        ~unsolved_mentions:row_entry_dim_mentions ~no_solved_mentions:row_entry_non_tie_dim_mentions
        rows
    @ check_entries ~index_name:"rows_mentioning_row" ~sexp_of_key:sexp_of_row_var
        ~sexp_of_var:sexp_of_row_var ~solved:row_solved ~index:env.rows_mentioning_row
        ~unsolved_mentions:row_entry_row_mentions ~no_solved_mentions:row_entry_row_mentions rows

  let set_param_dims env param_dims = { env with param_dims }
  let set_param_rows env param_rows = { env with param_rows }

  let update_counter_source env key ~f =
    {
      env with
      counter_sources =
        Map.update env.counter_sources key ~f:(fun source ->
            f (Option.value source ~default:{ rows = None; closed_draw_eqs = [] }));
    }

  let add_counter_source env key rows =
    update_counter_source env key ~f:(fun source -> { source with rows = Some rows })

  let add_closed_draw_eq env key blocks origin =
    update_counter_source env key ~f:(fun source ->
        { source with closed_draw_eqs = (blocks, origin) :: source.closed_draw_eqs })

  let add_draw_counter env key counter coeff =
    { env with draw_counters = Map.set env.draw_counters ~key ~data:(counter, coeff) }

  let add_packed_draw_rows env vars =
    if Set.is_empty vars then env
    else { env with packed_draw_rows = Set.union env.packed_draw_rows vars }

  let add_packed_draw_results env vars =
    if List.is_empty vars then env
    else { env with packed_draw_results = List.fold vars ~init:env.packed_draw_results ~f:Set.add }

  let add_zero_permission_sets env ~discardable_vars ~emptiable_vars ~non_zero_vars =
    {
      env with
      discardable_vars = Set.union discardable_vars env.discardable_vars;
      emptiable_vars = Set.union emptiable_vars (Set.union discardable_vars env.emptiable_vars);
      non_zero_vars = Set.union non_zero_vars env.non_zero_vars;
    }

  let fresh_bounds_dim ?(has_uniq_constr_unless = None) ?(glb = None) ?(constr = Unconstrained_dim)
      ~origin () =
    Bounds_dim
      { is_in_param = false; has_uniq_constr_unless; res = []; opnd = []; glb; constr; origin }

  let fresh_bounds_row ?(glb = None) ?(constr = Unconstrained) ~origin () =
    Bounds_row
      {
        is_in_param = false;
        res = [];
        opnd = [];
        glb;
        closing_flanks = None;
        may_inherit = false;
        constr;
        origin;
      }

  let set_fresh_dim env ~key ?has_uniq_constr_unless ?glb ?constr ~origin () =
    if Option.is_some (find_dim env.dim_env key) then
      invalid_arg "Bounds_env.set_fresh_dim: key already present";
    set_dim env ~key ~data:(fresh_bounds_dim ?has_uniq_constr_unless ?glb ?constr ~origin ())

  let set_fresh_row env ~key ?glb ?constr ~origin () =
    if Option.is_some (find_row env.row_env key) then
      invalid_arg "Bounds_env.set_fresh_row: key already present";
    set_row env ~key ~data:(fresh_bounds_row ?glb ?constr ~origin ())

  let update_dim_bounds env ~key ?glb ?constr ?origin () =
    match find_dim env.dim_env key with
    | None | Some (Solved_dim _) -> invalid_arg "Bounds_env.update_dim_bounds: no bounds entry"
    | Some (Bounds_dim b) ->
        set_dim env ~key
          ~data:
            (Bounds_dim
               {
                 b with
                 glb = Option.value glb ~default:b.glb;
                 constr = Option.value constr ~default:b.constr;
                 origin = Option.value origin ~default:b.origin;
               })

  let add_dim_uniq_constr_unless env ~key unless_set =
    match find_dim env.dim_env key with
    | None -> set_fresh_dim env ~key ~has_uniq_constr_unless:(Some unless_set) ~origin:[] ()
    | Some (Solved_dim _) -> env
    | Some (Bounds_dim b) ->
        let has_uniq_constr_unless =
          match b.has_uniq_constr_unless with
          | None -> Some unless_set
          | Some existing -> Some (Set.union existing unless_set)
        in
        set_dim env ~key ~data:(Bounds_dim { b with has_uniq_constr_unless })

  let subst_dim_bounds_links entry ~remove ~glb =
    match entry with
    | Solved_dim _ -> assert false
    | Bounds_dim b ->
        let res_removed, res = List.partition_tf b.res ~f:(equal_dim_var remove) in
        let opnd_removed, opnd = List.partition_tf b.opnd ~f:(equal_dim_var remove) in
        ( not (List.is_empty res_removed),
          res,
          not (List.is_empty opnd_removed),
          opnd,
          Bounds_dim { b with res; opnd; glb } )

  let update_row_entry entry ?glb ?closing_flanks ?constr ?origin () =
    match entry with
    | Solved_row _ -> assert false
    | Bounds_row b ->
        Bounds_row
          {
            b with
            glb = Option.value glb ~default:b.glb;
            closing_flanks = Option.value closing_flanks ~default:b.closing_flanks;
            constr = Option.value constr ~default:b.constr;
            origin = Option.value origin ~default:b.origin;
          }

  let update_row_bounds env ~key ?glb ?closing_flanks ?constr ?origin () =
    match find_row env.row_env key with
    | None | Some (Solved_row _) -> invalid_arg "Bounds_env.update_row_bounds: no bounds entry"
    | Some entry ->
        set_row env ~key ~data:(update_row_entry entry ?glb ?closing_flanks ?constr ?origin ())

  let subst_row_bounds_links entry ~remove ~glb =
    match entry with
    | Solved_row _ -> assert false
    | Bounds_row b ->
        let res_removed, res = List.partition_tf b.res ~f:(equal_row_var remove) in
        let opnd_removed, opnd = List.partition_tf b.opnd ~f:(equal_row_var remove) in
        ( not (List.is_empty res_removed),
          res,
          not (List.is_empty opnd_removed),
          opnd,
          Bounds_row { b with res; opnd; glb } )

  (* gh-ocannl-2634: the parameter flag passes down recorded bounds. Each of [vs], and every
     variable a recorded bound places below one ([res] links, transitively), is flagged, so the flag
     does not depend on whether a bound was recorded before or after its operand was flagged. A
     flagged entry's results are flagged already -- every edge and every rise of the flag keeps that
     -- so the walk stops there. *)
  let rec propagate_flag ~find_unflagged ~flag_one env = function
    | [] -> env
    | v :: rest -> (
        match find_unflagged env v with
        | Some res ->
            let env = flag_one env v in
            propagate_flag ~find_unflagged ~flag_one env (res @ rest)
        | None -> propagate_flag ~find_unflagged ~flag_one env rest)

  let flag_dims_in_param env vs =
    propagate_flag env vs
      ~find_unflagged:(fun env v ->
        match find_dim env.dim_env v with
        | Some (Bounds_dim { is_in_param = false; res; _ }) -> Some res
        | _ -> None)
      ~flag_one:(fun env v ->
        match find_dim env.dim_env v with
        | Some (Bounds_dim b) -> set_dim env ~key:v ~data:(Bounds_dim { b with is_in_param = true })
        | _ -> assert false)

  let flag_rows_in_param env vs =
    propagate_flag env vs
      ~find_unflagged:(fun env v ->
        match find_row env.row_env v with
        | Some (Bounds_row { is_in_param = false; res; _ }) -> Some res
        | _ -> None)
      ~flag_one:(fun env v ->
        match find_row env.row_env v with
        | Some (Bounds_row b) -> set_row env ~key:v ~data:(Bounds_row { b with is_in_param = true })
        | _ -> assert false)

  (* Unlike parameter roles, a potential sizing hint follows [opnd] links. The first direct cap
     flags the existing operands. A new edge from a capped or flagged row flags its new operand.
     Removing an edge can leave the flag set, so only a negative answer skips the graph walk. *)
  let mark_inheriting env vs =
    propagate_flag env vs
      ~find_unflagged:(fun env v ->
        match find_row env.row_env v with
        | Some (Bounds_row { may_inherit = false; opnd; _ }) -> Some opnd
        | _ -> None)
      ~flag_one:(fun env v ->
        match find_row env.row_env v with
        | Some (Bounds_row b) -> set_row env ~key:v ~data:(Bounds_row { b with may_inherit = true })
        | _ -> assert false)

  let mark_dim_in_param env v =
    match find_dim env.dim_env v with
    | None ->
        set_dim env ~key:v
          ~data:
            (Bounds_dim
               {
                 is_in_param = true;
                 has_uniq_constr_unless = None;
                 res = [];
                 opnd = [];
                 glb = None;
                 constr = Unconstrained_dim;
                 origin = [];
               })
    | Some (Bounds_dim _) -> flag_dims_in_param env [ v ]
    | Some (Solved_dim _) -> env

  let mark_row_in_param env v =
    match find_row env.row_env v with
    | None ->
        set_row env ~key:v
          ~data:
            (Bounds_row
               {
                 is_in_param = true;
                 res = [];
                 opnd = [];
                 glb = None;
                 closing_flanks = None;
                 may_inherit = false;
                 constr = Unconstrained;
                 origin = [];
               })
    | Some (Bounds_row _) -> flag_rows_in_param env [ v ]
    | Some (Solved_row _) -> env

  let nonredundant ~compare ?(more = []) v vs =
    Utils.sorted_diff ~compare (List.dedup_and_sort ~compare (v :: vs)) more

  let add_dim_bound_edge env ~res_v ~opnd_v ~res_constr ~opnd_constr ~origin =
    let fresh = fresh_bounds_dim ~origin:[] () in
    match
      ( Option.value (find_dim env.dim_env res_v) ~default:fresh,
        Option.value (find_dim env.dim_env opnd_v) ~default:fresh )
    with
    | Solved_dim _, _ | _, Solved_dim _ -> assert false
    | Bounds_dim b1, Bounds_dim b2 ->
        let env =
          env
          |> set_dim ~key:res_v
               ~data:
                 (Bounds_dim
                    {
                      b1 with
                      is_in_param = b1.is_in_param || b2.is_in_param;
                      opnd = nonredundant ~compare:compare_dim_var ~more:b2.opnd opnd_v b1.opnd;
                      constr = res_constr;
                      origin;
                    })
          |> set_dim ~key:opnd_v
               ~data:
                 (Bounds_dim
                    {
                      b2 with
                      res = nonredundant ~compare:compare_dim_var ~more:b1.res res_v b2.res;
                      constr = opnd_constr;
                      origin;
                    })
        in
        if b2.is_in_param && not b1.is_in_param then flag_dims_in_param env b1.res else env

  let add_row_bound_edge env ~res_v ~opnd_v ~origin =
    let fresh = fresh_bounds_row ~origin:[] () in
    match
      ( Option.value (find_row env.row_env res_v) ~default:fresh,
        Option.value (find_row env.row_env opnd_v) ~default:fresh )
    with
    | Solved_row _, _ | _, Solved_row _ -> assert false
    | Bounds_row b1, Bounds_row b2 ->
        let env =
          env
          |> set_row ~key:res_v
               ~data:
                 (Bounds_row
                    {
                      b1 with
                      is_in_param = b1.is_in_param || b2.is_in_param;
                      opnd = nonredundant ~compare:compare_row_var opnd_v b1.opnd;
                      origin;
                    })
          |> set_row ~key:opnd_v
               ~data:
                 (Bounds_row
                    { b2 with res = nonredundant ~compare:compare_row_var res_v b2.res; origin })
        in
        let env =
          if b1.may_inherit || Option.is_some b1.glb then mark_inheriting env [ opnd_v ] else env
        in
        if b2.is_in_param && not b1.is_in_param then flag_rows_in_param env b1.res else env

  let bindings_unchanged =
    let equal_dim_data a b = equal_dim_entry (drop_origin a) (drop_origin b) in
    let row_without_origin = function
      | Bounds_row _ as entry -> update_row_entry entry ~origin:[] ()
      | Solved_row _ as entry -> entry
    in
    let equal_row_data a b = equal_row_entry (row_without_origin a) (row_without_origin b) in
    (* Every writer here derives a map by [Tree_map]'s adds and key-preserving maps, so
       [equal_sharing] is exact. *)
    fun before after ->
      Utils.Tree_map.equal_sharing ~equal_key:equal_dim_var ~equal_data:equal_dim_data
        before.dim_env after.dim_env
      && Utils.Tree_map.equal_sharing ~equal_key:equal_row_var ~equal_data:equal_row_data
           before.row_env after.row_env

  (* A solution's visit (gh-ocannl-1904): maps [rewrite] over [targets] of [map] (every entry under
     [~whole]), each entry from itself under its own key, counting it in [subst_visit_count].
     Returns the new map, the emitted constraints -- the later visit's first, as the whole map's
     fold accumulated them -- and, per visited entry, its new value, whether it changed, and whether
     it stays pending for a dimension solution: unless the visit left an entry that does not mention
     the solved variable unchanged and silent, the next unrelated visit can still change it. *)
  let visit_entries ~whole ~compare ~equal ~mentions ~targets map ~rewrite =
    let emitted = ref [] and visited = ref [] in
    let g ~key ~data =
      Int.incr subst_visit_count;
      let data', more = rewrite ~key data in
      emitted := more @ !emitted;
      let changed = not (equal data data') in
      visited :=
        (key, data', changed, changed || (not (List.is_empty more)) || mentions data) :: !visited;
      data'
    in
    let map =
      if whole then Utils.Tree_map.mapi map ~f:g
      else Utils.Tree_map.sparse_mapi ~compare ~targets:(Lazy.force targets) map ~f:g
    in
    (map, !emitted, !visited)

  (* Records the visited entries' new mentions; [~dim_solution] says the visit applied a dimension
     solution, whose verdict on pending applies: a row solution never normalizes, so it can only add
     to the pending entries (by changing one). *)
  let reindex_dims env visited =
    List.fold visited ~init:env ~f:(fun env (key, data, changed, pending) ->
        let dims_mentioning =
          if changed then
            add_mentions env.dims_mentioning ~vars:(dim_entry_mentions data) ~key
              ~empty:(Set.empty (module Dim_var))
          else env.dims_mentioning
        in
        let pending_dims =
          if pending then Set.add env.pending_dims key else Set.remove env.pending_dims key
        in
        { env with dims_mentioning; pending_dims })

  let reindex_rows ~dim_solution env visited =
    List.fold visited ~init:env ~f:(fun env (key, data, changed, pending) ->
        let env =
          if changed then
            {
              env with
              rows_mentioning_dim =
                add_mentions env.rows_mentioning_dim ~vars:(row_entry_dim_mentions data) ~key
                  ~empty:row_var_set_empty;
              rows_mentioning_row =
                add_mentions env.rows_mentioning_row ~vars:(row_entry_row_mentions data) ~key
                  ~empty:row_var_set_empty;
            }
          else env
        in
        let pending_rows =
          if dim_solution then
            if pending then Set.add env.pending_rows key else Set.remove env.pending_rows key
          else if changed then Set.add env.pending_rows key
          else env.pending_rows
        in
        { env with pending_rows })

  type 'v link_removal = { had_res : bool; res : 'v list; had_opnd : bool; opnd : 'v list }

  let visit_dims_for_dim ~whole env v ~subst ~emit =
    let rewrite ~key:_ entry =
      match entry with
      | Solved_dim d -> (Solved_dim (subst d), [])
      | Bounds_dim b ->
          let glb = Option.map b.glb ~f:subst in
          let had_res, res, had_opnd, opnd, updated = subst_dim_bounds_links entry ~remove:v ~glb in
          (updated, emit entry { had_res; res; had_opnd; opnd })
    in
    let dim_env, emitted, visited =
      visit_entries ~whole ~compare:compare_dim_var ~equal:equal_dim_entry
        ~mentions:(fun e -> Set.mem (dim_entry_mentions e) v)
        ~targets:
          (lazy
            (Set.to_list
               (Set.union
                  (mentioning env.dims_mentioning v ~empty:(Set.empty (module Dim_var)))
                  env.pending_dims)))
        env.dim_env ~rewrite
    in
    (reindex_dims { env with dim_env } visited, emitted)

  let visit_rows_for_dim ~whole env v ~subst ~subst_constr =
    let rewrite ~key entry =
      match entry with
      | Solved_row r -> (Solved_row (subst r), [])
      | Bounds_row b ->
          let constr, more = subst_constr ~key ~origin:b.origin b.constr in
          let glb = Option.map b.glb ~f:subst in
          (Bounds_row { b with glb; constr }, more)
    in
    let row_env, emitted, visited =
      visit_entries ~whole ~compare:compare_row_var ~equal:equal_row_entry
        ~mentions:(fun e -> Set.mem (row_entry_dim_mentions e) v)
        ~targets:
          (lazy
            (Set.to_list
               (Set.union
                  (mentioning env.rows_mentioning_dim v ~empty:row_var_set_empty)
                  env.pending_rows)))
        env.row_env ~rewrite
    in
    (reindex_rows ~dim_solution:true { env with row_env } visited, emitted)

  let visit_rows_for_row ~whole env v ~subst ~emit =
    let rewrite ~key:_ entry =
      match entry with
      | Solved_row r -> (Solved_row (subst r), [])
      | Bounds_row b ->
          let glb = Option.map b.glb ~f:subst in
          let had_res, res, had_opnd, opnd, updated = subst_row_bounds_links entry ~remove:v ~glb in
          (updated, emit entry { had_res; res; had_opnd; opnd })
    in
    let row_env, emitted, visited =
      visit_entries ~whole ~compare:compare_row_var ~equal:equal_row_entry
        ~mentions:(fun e -> Set.mem (row_entry_row_mentions e) v)
        ~targets:
          (lazy (Set.to_list (mentioning env.rows_mentioning_row v ~empty:row_var_set_empty)))
        env.row_env ~rewrite
    in
    (reindex_rows ~dim_solution:false { env with row_env } visited, emitted)

  (* A packed conversion's draw: only [Uint4x32_to_prec] mints a round-up [Strided_var], whose
     coefficient is a lazy over its result node's precision. *)
  let map_draw_row_constraint ~f = function
    | Total_elems ({ numerator = Strided_var ({ round_up = true; coeff; _ } as s); _ } as t) ->
        Total_elems { t with numerator = Strided_var { s with coeff = f coeff } }
    | (Total_elems _ | Unconstrained | Exact _) as c -> c

  (* The coefficient is no variable, and a constraint's coefficient decides nothing a visit reads:
     the index carries over. *)
  let map_env_draw_coefficients ~f env =
    {
      env with
      row_env =
        Utils.Tree_map.map env.row_env ~f:(function
          | Bounds_row b as entry ->
              update_row_entry entry ~constr:(map_draw_row_constraint ~f b.constr) ()
          | Solved_row _ as e -> e);
    }

  let populate_dim_proj_in_solved env =
    let rec fresh_dim = function
      | Dim ({ proj_id = None; _ } as sd) -> Dim { sd with proj_id = Some (Proj_id.fresh ()) }
      | Sym ({ sym_proj_id = None; _ } as s) -> Sym { s with sym_proj_id = Some (Proj_id.fresh ()) }
      | (Dim _ | Sym _ | Var _) as d -> d
      | Affine { stride; over; conv; stride_offset } ->
          let conv =
            Option.map conv ~f:(fun { dilation; kernel; use_padding } ->
                { dilation; kernel = fresh_dim kernel; use_padding })
          in
          Affine { stride; over = fresh_dim over; conv; stride_offset }
      | Concat dims -> Concat (List.map dims ~f:fresh_dim)
      | Window_pair_offset { stride; over; span } ->
          Window_pair_offset { stride; over = fresh_dim over; span }
    in
    let fresh_row ({ beg_dims; dims; bcast; prov } : row) : row =
      let beg_dims = List.map beg_dims ~f:fresh_dim in
      let dims = List.map dims ~f:fresh_dim in
      { beg_dims; dims; bcast; prov }
    in
    let f_dim = function Solved_dim dim -> solved_dim (fresh_dim dim) | entry -> entry in
    let f_row = function Solved_row row -> solved_row (fresh_row row) | entry -> entry in
    (* Proj ids change no entry's mentions, nor whether an unrelated visit changes it: the index
       carries over. *)
    {
      env with
      dim_env = Utils.Tree_map.map env.dim_env ~f:f_dim;
      row_env = Utils.Tree_map.map env.row_env ~f:f_row;
    }
end

include Bounds_env
(** The environment is only in resolved wrt. variables that are solved: [v -> Solved ...] do not
    appear elsewhere in the environment. In particular, per-dim and per-row constraints might not
    have been applied.

    [discardable_vars] (closure may guess 0), [emptiable_vars] (stated or forced 0 may bind, with
    [discardable_vars ⊆ emptiable_vars] held by construction), and [non_zero_vars] (required
    standalone/affine axes that override zero permissions across aliases) are here for convenience
    -- see {!get_inequalities}.

    The remaining fields index the entries a solution must visit (gh-ocannl-1904), so that a
    solution need not map over the whole environment: [dims_mentioning] / [rows_mentioning_dim] take
    a dimension variable to the dim / row entries mentioning it ([dim_entry_mentions],
    {!row_entry_dim_mentions}), and [rows_mentioning_row] a row variable to the row entries
    mentioning it. They over-approximate: written on every write of an entry, by [Bounds_env]'s
    writers and its visits, and never pruned but for a solved variable's own index (by {!solve_dim}
    / {!solve_row}), since visiting an entry that does not mention the solved variable leaves it
    unchanged -- unless it is pending. [pending_dims] / [pending_rows] are the entries a visit by an
    unrelated dimension solution can still change or make emit: every written entry, until a visit
    leaves it unchanged without emitting. That covers the normalizations [s_dim_one] applies
    whatever the variable ([Concat] sums, collapsing windows). *)

(* gh-ocannl-2680: uncapped parameter provenance, carried beside [is_in_param] along terminals,
   substitutions and [res] links so a Stage7 parameter refusal names the parameter(s) regardless of
   arrival order or [max_shape_error_origins]. *)
let param_origin_rhs = "(parameter)"
let is_param_origin (o : constraint_origin) = String.equal o.rhs_name param_origin_rhs

let param_sites_of_origin ?(all = false) (origin : constraint_origin list) : param_site list =
  List.filter_map origin ~f:(fun o ->
      if (all || is_param_origin o) && not (String.is_empty o.lhs_name) then
        Some { param_name = o.lhs_name; param_kind = o.lhs_kind }
      else None)
  |> List.dedup_and_sort ~compare:compare_param_site

let merge_param_sites s1 s2 = List.dedup_and_sort ~compare:compare_param_site (s1 @ s2)

let param_sites_subset ~sub ~sup =
  List.for_all sub ~f:(fun x -> List.mem sup x ~equal:equal_param_site)

type ('v, 'cmp) param_provenance_ops = {
  get_map : environment -> ('v, param_provenance, 'cmp) Map.t;
  set_map : environment -> ('v, param_provenance, 'cmp) Map.t -> environment;
  find_links : environment -> 'v -> 'v list * 'v list;
  empty_set : ('v, 'cmp) Set.t;
  row_vars_of_output : row -> ('v, 'cmp) Set.t;
}

let dim_param_ops : (dim_var, Dim_var.comparator_witness) param_provenance_ops =
  {
    get_map = (fun env -> env.param_dims);
    set_map = set_param_dims;
    find_links =
      (fun env v ->
        match find_dim env.dim_env v with
        | Some (Bounds_dim { res; opnd; _ }) -> (res, opnd)
        | _ -> ([], []));
    empty_set = dim_var_set_empty;
    row_vars_of_output = (fun r -> dim_vars_of_row r);
  }

let row_param_ops : (row_var, Row_var.comparator_witness) param_provenance_ops =
  {
    get_map = (fun env -> env.param_rows);
    set_map = set_param_rows;
    find_links =
      (fun env v ->
        match find_row env.row_env v with
        | Some (Bounds_row { res; opnd; _ }) -> (res, opnd)
        | _ -> ([], []));
    empty_set = row_var_set_empty;
    row_vars_of_output =
      (fun r ->
        match r.bcast with
        | Row_var pv -> Set.singleton (module Row_var) pv
        | Broadcastable -> row_var_set_empty);
  }

let add_param_sites (ops : ('v, 'cmp) param_provenance_ops) env ~direct sites vs =
  if List.is_empty sites then env
  else
    let rec go env = function
      | [] -> env
      | (v, is_direct) :: rest ->
          let map = ops.get_map env in
          let existing = Map.find map v |> Option.value ~default:empty_param_provenance in
          let already_present =
            if is_direct then param_sites_subset ~sub:sites ~sup:existing.direct
            else param_sites_subset ~sub:sites ~sup:(existing.direct @ existing.inherited)
          in
          if already_present then go env rest
          else
            let updated =
              if is_direct then { existing with direct = merge_param_sites sites existing.direct }
              else { existing with inherited = merge_param_sites sites existing.inherited }
            in
            let env = ops.set_map env (Map.set map ~key:v ~data:updated) in
            let res, _ = ops.find_links env v in
            let next = List.map res ~f:(fun r -> (r, false)) @ rest in
            go env next
    in
    go env (List.map vs ~f:(fun v -> (v, direct)))

let add_param_dim_sites = add_param_sites dim_param_ops
let add_param_row_sites = add_param_sites row_param_ops

let get_dim_val env var =
  match find_dim env.dim_env var with Some (Solved_dim (Dim { d; _ })) -> Some d | _ -> None

let get_dim_from_env env var =
  match find_dim env.dim_env var with Some (Solved_dim d) -> Some d | _ -> None

let get_row_from_env env var =
  match find_row env.row_env var with Some (Solved_row row) -> Some row | _ -> None

let find_dim_entry env var = find_dim env.dim_env var
let find_row_entry env var = find_row env.row_env var

type row_group = One_row of t | Two_rows of t * t | Three_rows of t * t * t
[@@deriving compare, equal, sexp_of]

let row_group_to_list = function
  | One_row r -> [ r ]
  | Two_rows (r1, r2) -> [ r1; r2 ]
  | Three_rows (r1, r2, r3) -> [ r1; r2; r3 ]

let row_group_map ~f = function
  | One_row r -> One_row (f r)
  | Two_rows (r1, r2) ->
      let r1 = f r1 in
      let r2 = f r2 in
      Two_rows (r1, r2)
  | Three_rows (r1, r2, r3) ->
      let r1 = f r1 in
      let r2 = f r2 in
      let r3 = f r3 in
      Three_rows (r1, r2, r3)

(* The basis a size claim on a dimension still open at resolution takes. A setter's number takes a
   use-site GLB's basis of its size, else [default]. A total's unit quotient is a size fact only: an
   ordinary equation solving the axis first supplies its basis, and otherwise it keeps the
   claim-free broadcast top it has always produced, which every size-1 bound admits
   (gh-ocannl-2677). *)

(** What the deduction bound before gh-ocannl-2677: the top always ([Eager_top]), or, for a closed
    row's total, [default] when one factor is left open and the top otherwise ([Eager_closed_row]),
    as its singleton and product arms did. *)
type eager_choice = Eager_top | Eager_closed_row [@@deriving compare, equal, sexp_of]

type size_fallback =
  | Fallback_default
  | Fallback_broadcast_top of { site : site_tag; deduction : int; eager : eager_choice }
      (** [deduction] identifies the deduction: the claims one total's quotient emitted share it,
          and two emissions stay apart, even over the same factors. It is compared, never ordered
          (gh-ocannl-2787). [eager] is how the deduction bound its factors before gh-ocannl-2677,
          the answer the solver's search tries first for it. *)
[@@deriving compare, equal, sexp_of]

type constraint_ =
  | Dim_eq of { d1 : dim; d2 : dim; origin : constraint_origin list }
  | Dim_size of { dim : dim; size : int; fallback : size_fallback; origin : constraint_origin list }
  | Row_eq of { r1 : t; r2 : t; origin : constraint_origin list }
  | Dim_ineq of { res : dim; opnd : dim; from_ : Sexp.t; origin : constraint_origin list }
  | Row_ineq of { res : t; opnd : t; origin : constraint_origin list }
  | Dim_constr of { d : dim; constr : dim_constraint; origin : constraint_origin list }
  | Rows_constr of { r : row_group; constr : row_constraint; origin : constraint_origin list }
  | Terminal_dim of bool * dim * constraint_origin list
  | Terminal_row of bool * t * constraint_origin list
  | Shape_row of t * constraint_origin list
[@@deriving compare, equal, sexp_of, variants]

(* The constraints [Shape] mints for a step, as projection derivation reads them. A strided total
   has no denominator and no divisors here: the solver grows both in the totals it derives, and an
   index built from a derived total would be wrong, not refused. Nor is there a constructor for what
   only the solver makes or reads ([Range_elems], [Dim_size]: a size equates no index). Nothing
   converts a [constraint_] back. *)
module Minted = struct
  type t =
    | Dim_eq of { d1 : dim; d2 : dim; origin : constraint_origin list }
    | Row_eq of { r1 : row; r2 : row; origin : constraint_origin list }
    | Row_ineq of { res : row; opnd : row; origin : constraint_origin list }
    | Dim_constr of { d : dim; constr : dim_constraint; origin : constraint_origin list }
    | Exact of { r : row_group; dims : dim list; origin : constraint_origin list }
    | Num_elems of { r : row_group; n : int; keep_axis : bool; origin : constraint_origin list }
    | Strided_total of {
        r : row_group;
        coeff : int Utils.safe_lazy;
        var : dim_var;
        round_up : bool;
        origin : constraint_origin list;
      }
    | Terminal_dim of bool * dim * constraint_origin list
    | Terminal_row of bool * row * constraint_origin list
  [@@deriving sexp_of]

  (* What a strided total's rows hold, in the solver's terms: the one place that states the unit
     denominator, for the constraint and for a refusal's message alike. *)
  let strided_numerator ~coeff ~var ~round_up = Strided_var { coeff; var; denom = 1; round_up }

  let to_constraint : t -> constraint_ = function
    | Dim_eq { d1; d2; origin } -> Dim_eq { d1; d2; origin }
    | Row_eq { r1; r2; origin } -> Row_eq { r1; r2; origin }
    | Row_ineq { res; opnd; origin } -> Row_ineq { res; opnd; origin }
    | Dim_constr { d; constr; origin } -> Dim_constr { d; constr; origin }
    | Exact { r; dims; origin } -> Rows_constr { r; constr = Exact dims; origin }
    | Num_elems { r; n; keep_axis; origin } ->
        Rows_constr
          {
            r;
            constr = Total_elems { numerator = Num_elems n; divided_by = []; keep_axis };
            origin;
          }
    | Strided_total { r; coeff; var; round_up; origin } ->
        Rows_constr
          {
            r;
            constr =
              Total_elems
                {
                  numerator = strided_numerator ~coeff ~var ~round_up;
                  divided_by = [];
                  keep_axis = false;
                };
            origin;
          }
    | Terminal_dim (is_param, d, origin) -> Terminal_dim (is_param, d, origin)
    | Terminal_row (is_param, r, origin) -> Terminal_row (is_param, r, origin)
end

(* Sealed result of the row-constraint application and elimination family (gh-ocannl-2679,
   gh-ocannl-2629): prevents accidentally dropping the updated environment via [fst], field
   projection, wildcard record patterns, or a helper returning bare [constraint_ list]. Callers
   inside the family thread [env] through the combinators below; [to_pair] is used only at the
   [unify_row] and [process_constraint] boundaries. *)
module Env_result : sig
  type t [@@deriving sexp_of]

  val make : constraint_ list -> environment -> t
  val prepend : constraint_ list -> t -> t
  val append : t -> constraint_ list -> t
  val bind : t -> f:(constraint_ list -> environment -> t) -> t
  val fold_concat_map : environment -> 'a list -> f:(environment -> 'a -> t) -> t
  val to_pair : t -> constraint_ list * environment
end = struct
  type t = { ineqs : constraint_ list; env : environment } [@@deriving sexp_of]

  let make ineqs env = { ineqs; env }
  let prepend prefix { ineqs; env } = { ineqs = prefix @ ineqs; env }
  let append { ineqs; env } suffix = { ineqs = ineqs @ suffix; env }
  let bind { ineqs; env } ~f = f ineqs env

  let fold_concat_map env xs ~f =
    let env, chunks =
      List.fold_map xs ~init:env ~f:(fun env x ->
          let { ineqs; env } = f env x in
          (env, ineqs))
    in
    { ineqs = List.concat chunks; env }

  let to_pair { ineqs; env } = (ineqs, env)
end

(** Drops the [origin] field from a [constraint_] to avoid redundant information when storing as
    sexp. *)
let drop_constraint_origin (c : constraint_) : constraint_ =
  match c with
  | Dim_eq { d1; d2; origin = _ } -> Dim_eq { d1; d2; origin = [] }
  | Dim_size { dim; size; fallback; origin = _ } -> Dim_size { dim; size; fallback; origin = [] }
  | Row_eq { r1; r2; origin = _ } -> Row_eq { r1; r2; origin = [] }
  | Dim_ineq { res; opnd; from_; origin = _ } -> Dim_ineq { res; opnd; from_; origin = [] }
  | Row_ineq { res; opnd; origin = _ } -> Row_ineq { res; opnd; origin = [] }
  | Dim_constr { d; constr; origin = _ } -> Dim_constr { d; constr; origin = [] }
  | Rows_constr { r; constr; origin = _ } -> Rows_constr { r; constr; origin = [] }
  | Terminal_dim (b, d, _) -> Terminal_dim (b, d, [])
  | Terminal_row (b, r, _) -> Terminal_row (b, r, [])
  | Shape_row (r, _) -> Shape_row (r, [])

(* Origins explain a constraint, they are no part of what it says: the solver's fixpoint compares by
   this, so that [merge_origins] and its [max_shape_error_origins] cap cannot decide how many passes
   a stage takes (gh-ocannl-2000). *)
let equal_constraint_up_to_origin (c1 : constraint_) (c2 : constraint_) =
  match (c1, c2) with
  | Dim_eq { d1; d2; origin = _ }, Dim_eq { d1 = d1'; d2 = d2'; origin = _ } ->
      equal_dim d1 d1' && equal_dim d2 d2'
  | ( Dim_size { dim; size; fallback; origin = _ },
      Dim_size { dim = dim'; size = size'; fallback = fallback'; origin = _ } ) ->
      (* The fallback's site is trace provenance, ignored as [equal_dim] ignores a dim's; its
         deduction only pairs siblings. *)
      let same_fallback =
        match (fallback, fallback') with
        | Fallback_default, Fallback_default | Fallback_broadcast_top _, Fallback_broadcast_top _ ->
            true
        | Fallback_default, Fallback_broadcast_top _ | Fallback_broadcast_top _, Fallback_default ->
            false
      in
      equal_dim dim dim' && Int.equal size size' && same_fallback
  | Row_eq { r1; r2; origin = _ }, Row_eq { r1 = r1'; r2 = r2'; origin = _ } ->
      equal_row r1 r1' && equal_row r2 r2'
  | ( Dim_ineq { res; opnd; from_; origin = _ },
      Dim_ineq { res = res'; opnd = opnd'; from_ = from_'; origin = _ } ) ->
      equal_dim res res' && equal_dim opnd opnd' && Sexp.equal from_ from_'
  | Row_ineq { res; opnd; origin = _ }, Row_ineq { res = res'; opnd = opnd'; origin = _ } ->
      equal_row res res' && equal_row opnd opnd'
  | Dim_constr { d; constr; origin = _ }, Dim_constr { d = d'; constr = constr'; origin = _ } ->
      equal_dim d d' && equal_dim_constraint constr constr'
  | Rows_constr { r; constr; origin = _ }, Rows_constr { r = r'; constr = constr'; origin = _ } ->
      equal_row_group r r' && equal_row_constraint constr constr'
  | Terminal_dim (b, d, _), Terminal_dim (b', d', _) -> Bool.equal b b' && equal_dim d d'
  | Terminal_row (b, r, _), Terminal_row (b', r', _) -> Bool.equal b b' && equal_row r r'
  | Shape_row (r, _), Shape_row (r', _) -> equal_row r r'
  | ( ( Dim_eq _ | Dim_size _ | Row_eq _ | Dim_ineq _ | Row_ineq _ | Dim_constr _ | Rows_constr _
      | Terminal_dim _ | Terminal_row _ | Shape_row _ ),
      _ ) ->
      false

(* A total's quotient that leaves a factor 1 proves its size only. A data extent can state the same
   axis as a strict [1_default] (an atom, [flank_equations]); committed as [1_(bcast_if_1)], the
   quotient refused that in one order and accepted it in the other (gh-ocannl-2677). As a held claim
   it resolves after ordinary equations, and alone keeps the broadcast top. Not session state -- an
   identity stamp: only the equality of live claims' stamps is read. *)
let deduction_stamps = ref 0

let next_deduction () =
  Int.incr deduction_stamps;
  !deduction_stamps

let unit_quotient ?(eager = Eager_top) ~site ~deduction ~origin v =
  Dim_size
    {
      dim = Var v;
      size = 1;
      fallback = Fallback_broadcast_top { site = Site site; deduction; eager };
      origin;
    }

(* The unit claims of one deduction, siblings sharing its stamp. *)
let unit_quotients ?eager ~site ~origin = function
  | [] -> []
  | _ :: _ as vars ->
      let deduction = next_deduction () in
      List.map vars ~f:(unit_quotient ?eager ~site ~deduction ~origin)

(* A total's quotient [n] for its one remaining factor: a size fact at 1 ([unit_quotient]), also
   when substitution left the factor alone; the [default] atom above 1. Above 1 the [default] is
   committed at once, so a strict [n_rgb] arriving later for the same axis is refused while one
   arriving first is accepted: an intended refusal (gh-ocannl-2787). Held as a claim like the unit
   quotient, every total-derived size would wait past Stage1, moving the allocation bands and the
   Stage1 checks that read those sizes. *)
let single_factor_quotient ~site ~origin v n =
  if n = 1 then unit_quotient ~eager:Eager_closed_row ~site ~deduction:(next_deduction ()) ~origin v
  else Dim_eq { d1 = Var v; d2 = get_default_dim ~d:n (); origin }

(* Stage 6 is two stages (gh-ocannl-2126). In [Stage6a], rows that resolve at their use sites take
   their bounds and the constraints settle, and no operation result closes. In [Stage6b] the results
   close, to what their arguments, closed by then, require. *)
type stage = Stage1 | Stage2 | Stage3 | Stage4 | Stage5 | Stage6a | Stage6b | Stage7
[@@deriving sexp, equal, compare]

let is_stage2_up = function Stage1 -> false | _ -> true
let is_stage3_up = function Stage1 | Stage2 -> false | _ -> true
let is_stage4_up = function Stage1 | Stage2 | Stage3 -> false | _ -> true
let is_stage5_up = function Stage5 | Stage6a | Stage6b | Stage7 -> true | _ -> false
let is_stage6_up = function Stage6a | Stage6b | Stage7 -> true | _ -> false
let is_stage6b_up = function Stage6b | Stage7 -> true | _ -> false
let is_stage7 = function Stage7 -> true | _ -> false

module Idx = Ir.Indexing

type error_trace = ..

type error_trace +=
  | Row_mismatch of t list
  | Dim_mismatch of dim list
  | Index_mismatch of Idx.axis_index list
  | Rows_constr_failed of { constr : row_constraint }
  | Constraint_failed of constraint_
  | Projection_mismatch of Sexp.t list

let sexp_of_error_trace = function
  | Row_mismatch rs -> Sexp.List (Sexp.Atom "Row_mismatch" :: List.map rs ~f:sexp_of_t)
  | Dim_mismatch ds -> Sexp.List (Sexp.Atom "Dim_mismatch" :: List.map ds ~f:sexp_of_dim)
  | Index_mismatch idcs ->
      Sexp.List (Sexp.Atom "Index_mismatch" :: List.map idcs ~f:Idx.sexp_of_axis_index)
  | Rows_constr_failed { constr } ->
      Sexp.List (Sexp.Atom "Rows_constr_failed" :: [ sexp_of_row_constraint constr ])
  | Constraint_failed constr ->
      Sexp.List (Sexp.Atom "Constraint_failed" :: [ sexp_of_constraint_ constr ])
  | Projection_mismatch projs -> Sexp.List (Sexp.Atom "Projection_mismatch" :: projs)
  | _ -> Sexp.Atom "<outdated version of sexp_of_error_trace>"

exception Shape_error of string * error_trace list [@@deriving sexp_of]

type source = Direct | Equation | Res | Opnd [@@deriving equal, sexp]

(* Which origins explain an error best (gh-ocannl-1903): those of the shape scheme being traced or
   applied, innermost scheme first -- [Shape] pushes one predicate per scheme in progress. Not
   session state -- the shape schemes in progress, restored by with_origin_focus's own finally. *)
let origin_focus : (constraint_origin -> bool) list ref = ref []

let with_origin_focus focus f =
  let outer = !origin_focus in
  origin_focus := focus :: outer;
  Exn.protect ~f ~finally:(fun () -> origin_focus := outer)

(* Stable: the origins of the innermost scheme in progress, then the next one's, ..., then the rest,
   each group in its given order. *)
let rank_origins origins =
  match !origin_focus with
  | [] -> origins
  | focus ->
      let unfocused = List.length focus in
      let rank o =
        Option.value_map ~default:unfocused ~f:fst (List.findi focus ~f:(fun _ p -> p o))
      in
      List.map origins ~f:(fun o -> (rank o, o))
      |> List.stable_sort ~compare:(fun (r1, _) (r2, _) -> Int.compare r1 r2)
      |> List.map ~f:snd

let rec interleave l1 l2 =
  match (l1, l2) with [], l | l, [] -> l | h1 :: t1, h2 :: t2 -> h1 :: h2 :: interleave t1 t2

(* Read once per process: [merge_origins] runs at every merge of two constraints' origins, and a
   lookup there shows in a deep graph's profile (gh-ocannl-1891). *)
let max_origins = lazy (Utils.registered_int ~arg_name:"max_shape_error_origins")

(* [o1] is the incoming constraint's origins, [o2] those an entry of the environment accumulated.
   Both are in arrival order, each one's most direct first: interleaved, so that neither crowds the
   other out, without duplicates, ranked by relevance, and capped -- the cap keeps the most relevant
   (gh-ocannl-1903; before, each was sorted by its names, so the cap kept the alphabetically
   first). *)
let merge_origins o1 o2 =
  let seen = ref [] in
  let deduplicated =
    List.filter (interleave o1 o2) ~f:(fun item ->
        if List.mem !seen item ~equal:equal_constraint_origin then false
        else (
          seen := item :: !seen;
          true))
  in
  List.take (rank_origins deduplicated) (Lazy.force max_origins)

(* {2 Basis, window and concatenation arithmetic} *)

(* The basis a valid window derives for its input from its extent's and its kernel's
   (gh-ocannl-1968). [default] and the top [1_(bcast_if_1)] make no claim, and every other tag is an
   atom, which includes [bcast_if_1] at any size but 1 (the inert atom of docs/shape_inference.md).
   Two atoms must agree, an atom wins over a claim-free tag, and two claim-free tags stay [default]
   unless both are the top. [None] is a conflict. *)
let is_claim_free (s : solved_dim) =
  String.equal s.basis default_basis || (String.equal s.basis bcast_if_1 && s.d = 1)

(* A nonidentity stride derives no claim from a claim-free extent (gh-ocannl-2245). Unlike the
   identity it changes the size, so copying the broadcast top's tag would turn that filler into an
   atom. Atoms, including [bcast_if_1] above size 1, keep their claim. *)
let stride_input_basis ~stride (extent : solved_dim) =
  if stride = 1 || not (is_claim_free extent) then extent.basis else default_basis

(* The claim a solved component makes in concatenation arithmetic (gh-ocannl-2191): none for
   [default] and the broadcast top, as for windows, and none for an empty [0_(bcast_if_1)], the
   segment a discarded component closes to; every other tag claims, [bcast_if_1] above size 1
   included. The claims of a concatenated axis's components must agree, and the axis takes the one
   claim, else [default]. *)
let concat_claim (s : solved_dim) =
  if is_claim_free s || (String.equal s.basis bcast_if_1 && s.d = 0) then None else Some s.basis

let concat_claims (solved : solved_dim list) =
  List.filter_map solved ~f:concat_claim |> List.dedup_and_sort ~compare:String.compare

let window_input_basis ~(extent : solved_dim) ~(kernel : solved_dim) =
  if String.equal extent.basis kernel.basis then Some extent.basis
  else
    match (is_claim_free extent, is_claim_free kernel) with
    | true, true -> Some default_basis
    | true, false -> Some kernel.basis
    | false, true -> Some extent.basis
    | false, false -> None

(* The rule is not injective, so the tags of an unsolved output or kernel are what the rule says
   they are: its candidates, filtered by the rule itself. Inverting it by hand is how the reverse
   arm came to commit tags the forward arm refused. Besides the two tags in play only the claim-free
   ones can map onto the input. Several survive only when a claim-free tag does, so [default] is
   always among them: [input = F(default, kernel)] then, whichever window asks, so settling an open
   window with it cannot contradict another one over the same output. *)
let window_bases ~size ~tags ~derives =
  List.dedup_and_sort ~compare:String.compare (default_basis :: bcast_if_1 :: tags)
  |> List.filter ~f:(fun basis -> derives { d = size; basis; proj_id = None; site = None })

let window_output_bases ~size ~(input : solved_dim) ~(kernel : solved_dim) =
  window_bases ~size ~tags:[ input.basis; kernel.basis ] ~derives:(fun extent ->
      Option.equal String.equal (window_input_basis ~extent ~kernel) (Some input.basis))

let effective_kernel_span ~dilation ~kernel_size =
  (* The effective kernel span with dilation is: 1 + (kernel_size - 1) * dilation This is the actual
     range of input indices covered by the kernel. *)
  1 + ((kernel_size - 1) * dilation)

let incompatible_stride_message ~conv ~stride ~input_size =
  match conv with
  | Some { use_padding = true; _ } ->
      [%string
        "solved dimensions for axis: incompatible stride for a padded window: input size \
         %{input_size#Int} must be a multiple of stride %{stride#Int}"]
  | None | Some { use_padding = false; _ } -> "solved dimensions for axis: incompatible stride"

(* A stride-1 valid window of effective span 1 -- [input = 1 * (output - 1) + 1] -- is the identity
   on its output extent, as a stride-1 padded window or a plain stride-1 affine is (a valid 1x1
   conv, say). On a shape-scheme trace's unsolved extents it must collapse: kept, a residual add
   equating its [over] with it reads as an occurs-check cycle (gh-ocannl-1820, where [unify_dim]'s
   mixed padded/valid arm built one as a helper; [window_pair_equation] now equates the outputs
   directly instead, gh-ocannl-1823). Collapsed, nothing is left to constrain the extent's basis
   later, so the identity passes the basis through as it passes the size, over a solved extent too
   (gh-ocannl-1824): deriving [window_input_basis] there turned the other reserved tag into the
   kernel's, and acceptance depended on which side was solved first. A kernel carrying a named basis
   still converts the extent, so its window is no identity and is left to the solved arms. *)
let is_identity_window ~stride ~conv =
  stride = 1
  &&
  match conv with
  | None | Some { use_padding = true; _ } -> true
  | Some { dilation = _; kernel = Dim k; use_padding = false } ->
      (* For positive dilation, [1 + (k - 1) * dilation = 1] over Z iff [k = 1]. Checking [k.d = 1]
         directly avoids 63-bit signed overflow when [(k - 1) * dilation] wraps to 0 (e.g. [k = -3],
         [dilation = 1 lsl 61], gh-ocannl-2950). *)
      k.d = 1 && is_reserved_basis k.basis
  | Some
      {
        kernel = Var _ | Sym _ | Affine _ | Concat _ | Window_pair_offset _;
        use_padding = false;
        _;
      } ->
      false

(* A kernel inferred from its window: a reserved tag can make the window the identity, whose input
   is its extent's whatever the rule says. *)
let window_kernel_bases ~stride ~dilation ~size ~(input : solved_dim) ~(extent : solved_dim) =
  window_bases ~size ~tags:[ input.basis; extent.basis ] ~derives:(fun kernel ->
      let conv = Some { dilation; kernel = Dim kernel; use_padding = false } in
      if is_identity_window ~stride ~conv then String.equal extent.basis input.basis
      else Option.equal String.equal (window_input_basis ~extent ~kernel) (Some input.basis))

let valid_window_extent ~stride ~dilation ~out_d ~kernel_size =
  (stride * (out_d - 1)) + effective_kernel_span ~dilation ~kernel_size

(* gh-ocannl-2914, gh-ocannl-2950: a valid ([use_padding = false]) convolution window has no tap
   when [kernel_size < 1]: at size 0 [get_dim_index] falls through to [Fixed_idx 0] and reads one
   tap as if the kernel had size 1, and below 0 projection lookup fails late as an unknown
   projection. One rule enforces [kernel_size >= 1] across forward evaluation ([s_dim_one],
   [unify_dim]'s solved/pair/open-window arms, [solve_row_ineq]'s [join_dim]), inverse solving
   ([kernel_size_of_span] in [unify_dim]), and projection derivation ([to_proj] and [dim_to_proj] as
   backstops for direct projection API calls), naming the window, the kernel axis, the kernel size,
   and solved extents when known (omitting extents rather than reconstructing them from a projection
   when [over] is a variable known only to [proj_env]). *)
let check_valid_window_kernel_size ?spec ?trace ?input_extent ~window ~stride ~dilation ~use_padding
    ~kernel ~kernel_size ~output_extent () =
  if (not use_padding) && kernel_size < 1 then
    let var_to_string (v : Dim_var.t) = Option.value v.name ~default:(Dim_var.to_string v) in
    let window_str = dim_to_string ~var_to_string Axis_size window in
    let axis_str = dim_to_string ~var_to_string Axis_size kernel in
    let in_spec =
      Option.value_map spec ~default:"" ~f:(fun spec -> [%string " in einsum spec \"%{spec}\""])
    in
    let stride_part = if stride = 1 then "" else [%string ", stride %{stride#Int}"] in
    let dilation_part = if dilation = 1 then "" else [%string ", dilation %{dilation#Int}"] in
    let extents =
      match (output_extent (), input_extent) with
      | Some out_d, _ ->
          let in_d = valid_window_extent ~stride ~dilation ~out_d ~kernel_size in
          [%string
            " (output extent %{out_d#Int}, input extent %{in_d#Int}%{stride_part}%{dilation_part})"]
      | None, Some in_d -> [%string " (input extent %{in_d#Int}%{stride_part}%{dilation_part})"]
      | None, None -> ""
    in
    let trace = Option.value trace ~default:[ Dim_mismatch [ window ] ] in
    raise
    @@ Shape_error
         ( [%string
             "valid window %{window_str} requires kernel size at least 1, got %{kernel_size#Int} \
              for kernel axis %{axis_str}%{extents}%{in_spec}"],
           trace )

let valid_window_span ?trace ?input_extent ~window ~stride ~dilation ~kernel ~kernel_size
    ~output_extent () =
  check_valid_window_kernel_size ?trace ?input_extent ~window ~stride ~dilation ~use_padding:false
    ~kernel ~kernel_size ~output_extent ();
  effective_kernel_span ~dilation ~kernel_size

let kernel_size_of_span ?trace ~window ~stride ~dilation ~kernel ~output_extent ~span () =
  (* Inverse of effective_kernel_span. Given span, find kernel_size >= 1 such that
     effective_kernel_span ~dilation ~kernel_size = span. Since effective_kernel_span = 1 +
     (kernel_size - 1) * dilation, we have: span - 1 = (kernel_size - 1) * dilation, kernel_size =
     (span - 1) / dilation + 1. Divisibility is checked first so an indivisible span returns [None],
     while an integral non-positive quotient hits the shared valid-window kernel rule. *)
  if (span - 1) % dilation <> 0 then None
  else
    let kernel_size = ((span - 1) / dilation) + 1 in
    check_valid_window_kernel_size ?trace ~window ~stride ~dilation ~use_padding:false ~kernel
      ~kernel_size ~output_extent ();
    Some kernel_size

let concat_excess_msg = "concat: components exceed the concatenated size"

let rec dim_to_int_exn = function
  | Dim { d; _ } -> d
  | Sym s -> sym_dim_extent_exn s
  | Var _ -> invalid_arg "dim_to_int: dim still unknown"
  | Affine _ -> invalid_arg "dim_to_int: affine dimension cannot be converted to single int"
  | Window_pair_offset _ ->
      invalid_arg "dim_to_int: window-pair offset cannot be converted to single int"
  | Concat dims -> List.sum (module Int) dims ~f:dim_to_int_exn

(* The axis a concatenation of solved components is: their sum. *)
let sum_solved_components (solved_dims : solved_dim list) =
  let total_d = List.sum (module Int) solved_dims ~f:(fun s -> s.d) in
  (* The components' claims ([concat_claim]) must agree, and the concatenated axis takes the one
     claim (else [default], which a named size then refuses: the short-term rule of gh-ocannl-2093,
     explained at [unify_dim]'s fully solved [Concat]/[Dim] arm). *)
  let basis =
    match concat_claims solved_dims with
    | [] -> default_basis
    | [ b ] -> b
    | _ ->
        raise
        @@ Shape_error
             ( "concat: conflicting dimension bases",
               [ Dim_mismatch (List.map solved_dims ~f:(fun s -> Dim s)) ] )
  in
  { d = total_d; basis; proj_id = None; site = None }

let derived_window_basis (s : solved_dim) (k : solved_dim) =
  match window_input_basis ~extent:s ~kernel:k with
  | Some basis -> basis
  | None ->
      raise
      @@ Shape_error
           ( "convolution: conflicting dimension bases between stride and kernel",
             [ Dim_mismatch [ Dim s; Dim k ] ] )

(** The extent of an axis made of concrete sizes alone: a [Dim], or a [Concat] of them at any depth.
    Shared by [s_dim_one] and [subst_dim] so substitution folds a [Concat] once all components are
    concrete, via [sum_solved_components]. *)
let rec concrete_extent = function
  | Dim s -> Some s
  | Concat dims ->
      Option.map (Option.all (List.map dims ~f:concrete_extent)) ~f:sum_solved_components
  | Var _ | Sym _ | Affine _ | Window_pair_offset _ -> None

let close_concat_if_concrete ~keep_affine = function
  | Concat _ as dim when not keep_affine ->
      Option.value_map (concrete_extent dim) ~default:dim ~f:(fun s -> Dim s)
  | dim -> dim

(* Flatten nested [Concat] components: a concatenated axis is the SUM of its components, and
   concatenation is associative, so [Concat [Concat [a; b]; c]] denotes the same axis as [Concat [a;
   b; c]]. Flattening before cancellation / solved-partition / variable-pairing keeps those steps
   operating on a flat component multiset, so a nested concat cannot mis-align the oldest-variable
   pairing or hide a structurally-equal component from cancellation. ([Affine] components are left
   intact — they are opaque atoms here and are handled by the solved-size arithmetic /
   single-component peeling below.) *)
let rec flatten_concat (dims : dim list) : dim list =
  List.concat_map dims ~f:(function Concat inner -> flatten_concat inner | d -> [ d ])

(* A [Concat] whose only non-zero component after flattening is a single dim has the same extent as
   that component regardless of basis (used by extent-only policy readers: [collect_dim_factors],
   [subst_row_constraint_impl], [marked], [is_resolve_at_use_dim_in], and [At_least_dim]). *)
let zero_padded_single_of_concat dims =
  match List.filter (flatten_concat dims) ~f:(function Dim { d = 0; _ } -> false | _ -> true) with
  | [ single ] -> Some single
  | _ -> None

let zero_padded_var_of_concat dims =
  match zero_padded_single_of_concat dims with Some (Var v) -> Some v | _ -> None

(* --- Arithmetic normalization for [Concat] strict equality (consumed by [unify_dim] below). A
   concatenated axis denotes the SUM of its components, so two concats are equated arithmetically
   (cancel common components, reduce solved [Dim]s, bind/defer the residual) rather than by
   equal-arity structural matching. --- *)

(* Whether [Concat dims] has a single [Var w] as its sole component outside neutral (claim-free)
   zero-extent padding (gh-ocannl-2916, gh-ocannl-2948). [v] and [[v; 0_default]] share an extent
   but can differ in basis (e.g. [0_(bcast_if_1)] or [1_(bcast_if_1)] folds to [default_basis]),
   whereas [[x]] and [[y; 0_default]] share sum semantics via [x = y]. *)
let neutral_zero_padded_var_of_concat dims =
  match
    List.filter (flatten_concat dims) ~f:(function
      | Dim s when s.d = 0 && Option.is_none (concat_claim s) -> false
      | _ -> true)
  with
  | [ Var w ] -> Some w
  | _ -> None

let is_zero_padded_var v dims =
  Option.exists (neutral_zero_padded_var_of_concat dims) ~f:(equal_dim_var v)

(* A self-bound ([v <= v] or a neutral zero-padded [[v; 0] <= v]) carries no independent sizing
   target: closing [v] to it would emit a held self-equation without sizing [v] and leave [v]
   unsolved. *)
let non_self_glb v = function
  | Some (Var w) when equal_dim_var v w -> None
  | Some (Concat dims) when is_zero_padded_var v dims -> None
  | glb -> glb

(* Multiset cancellation of structurally-equal components from both sides. A solved component that
   claims a tag stays: its claim belongs to both sides' bases, and cancelled away it would leave
   [[u; 2_a] = [k; 2_a]] as [u = k], which says nothing of [a] (gh-ocannl-2191). Also reports
   whether any non-[Dim] (open) component was cancelled, so callers retain basis checks that depend
   on that component's eventual tag (gh-ocannl-2948). *)
let cancel_common_dims (xs : dim list) (ys : dim list) : dim list * dim list * bool =
  let kept_rev, ys, cancelled_open =
    List.fold xs ~init:([], ys, false) ~f:(fun (kept, ys, cancelled_open) x ->
        match x with
        | Dim s when Option.is_some (concat_claim s) -> (x :: kept, ys, cancelled_open)
        | _ -> (
            match List.findi ys ~f:(fun _ y -> equal_dim x y) with
            | Some (i, _) ->
                let cancelled_open = cancelled_open || match x with Dim _ -> false | _ -> true in
                (kept, List.filteri ys ~f:(fun j _ -> j <> i), cancelled_open)
            | None -> (x :: kept, ys, cancelled_open)))
  in
  (List.rev kept_rev, ys, cancelled_open)

(* Split components into solved [Dim]s and the rest (vars / affine / nested concat). *)
let partition_solved_dims (dims : dim list) : solved_dim list * dim list =
  List.partition_map dims ~f:(function Dim s -> Either.First s | d -> Either.Second d)

(* The basis of solved components, by [sum_solved_components]'s rule: their one claim
   ([concat_claim]), else [default]. [None] flags two distinct claims. *)
let reduce_solved_basis (solved : solved_dim list) : string option =
  match concat_claims solved with [] -> Some default_basis | [ b ] -> Some b | _ -> None

(* Recognizes a raw [Concat = Concat] pair whose literal solved components are claim-free and sum
   equally on both sides with at least one positive literal size cancelled, leaving a sole variable
   on each side and no cancelled open component (gh-ocannl-3070). *)
let positive_padded_concat_pair (xs : dim list) (ys : dim list) : (dim_var * dim_var) option =
  let xs_flat = flatten_concat xs and ys_flat = flatten_concat ys in
  let has_positive dims = List.exists dims ~f:(function Dim { d; _ } -> d > 0 | _ -> false) in
  if not (has_positive xs_flat && has_positive ys_flat) then None
  else
    let xs', ys', cancelled_open = cancel_common_dims xs_flat ys_flat in
    if cancelled_open then None
    else
      let solved_x, rest_x = partition_solved_dims xs' in
      let solved_y, rest_y = partition_solved_dims ys' in
      match (rest_x, rest_y) with
      | [ Var x ], [ Var y ] -> (
          let sum_x = List.sum (module Int) solved_x ~f:(fun s -> s.d) in
          let sum_y = List.sum (module Int) solved_y ~f:(fun s -> s.d) in
          if sum_x <> sum_y then None
          else
            match (reduce_solved_basis solved_x, reduce_solved_basis solved_y) with
            | Some bx, Some by when String.equal bx default_basis && String.equal by default_basis
              ->
                Some (x, y)
            | _ -> None)
      | _ -> None

let rec solved_extent_of_dim ?(check_valid_window = false) = function
  | Dim { d; _ } -> Some d
  | Sym s -> Some (sym_dim_extent_exn s)
  | Var _ -> None
  | Concat dims ->
      Option.map
        (Option.all (List.map dims ~f:(solved_extent_of_dim ~check_valid_window)))
        ~f:(List.sum (module Int) ~f:Fn.id)
  | Affine { stride; over; conv = None | Some { use_padding = true; _ }; _ } ->
      Option.map (solved_extent_of_dim ~check_valid_window over) ~f:(fun d -> stride * d)
  | Affine { stride; over; conv = Some { dilation; kernel; use_padding = false }; _ } as window ->
      Option.map2 (solved_extent_of_dim ~check_valid_window over)
        (solved_extent_of_dim ~check_valid_window kernel) ~f:(fun out_d kernel_size ->
          if check_valid_window then
            let span =
              valid_window_span ~window ~stride ~dilation ~kernel ~kernel_size
                ~output_extent:(fun () -> Some out_d)
                ()
            in
            (stride * (out_d - 1)) + span
          else valid_window_extent ~stride ~dilation ~out_d ~kernel_size)
  | Window_pair_offset { stride; over; span } ->
      Option.map (solved_extent_of_dim ~check_valid_window over) ~f:(fun out_d ->
          (stride * (out_d - 1)) + span)

let rec validate_valid_windows ?trace ?input_extent dim =
  match dim with
  | Dim _ | Sym _ | Var _ -> ()
  | Concat dims -> List.iter dims ~f:(validate_valid_windows ?trace)
  | Window_pair_offset { over; _ } -> validate_valid_windows ?trace over
  | Affine { stride = _; over; conv = None; stride_offset = _ } ->
      validate_valid_windows ?trace over
  | Affine { stride; over; conv = Some { dilation; kernel; use_padding }; stride_offset = _ } as
    window -> (
      validate_valid_windows ?trace over;
      validate_valid_windows ?trace kernel;
      if not use_padding then
        match solved_extent_of_dim ~check_valid_window:true kernel with
        | Some kernel_size ->
            ignore
              (valid_window_span ?trace ?input_extent ~window ~stride ~dilation ~kernel ~kernel_size
                 ~output_extent:(fun () -> solved_extent_of_dim ~check_valid_window:true over)
                 ()
                : int)
        | None -> ())

let validate_valid_windows_in_row ?trace (r : row) =
  List.iter r.beg_dims ~f:(validate_valid_windows ?trace);
  List.iter r.dims ~f:(validate_valid_windows ?trace)

(* Two strided windows over one input extent, both in the valid form [input = stride * (output - 1)
   + span]. A valid window's span is its effective kernel span; a padded window or a plain affine of
   stride [s] reads [input = s * output], so its span is [s], not 1 (gh-ocannl-1823). With [s1 = k *
   s2], [s1 * (o1 - 1) + span1 = s2 * (o2 - 1) + span2] holds exactly when [o2 = k * (o1 - 1) +
   (span1 - span2) / s2 + 1]: a valid helper window of stride [k] and span [(span1 - span2) / s2 +
   1] over [o1], the identity when [k] and that span are both 1. Unless [s2] divides [span1 -
   span2], no outputs satisfy it. When the reduced span is below 1 (a valid window wider than the
   other side's span, e.g. [o2 = o1 - 2] or [o2 = 2 * (o1 - 1)]), the algebraic offset is encoded as
   the solver-internal {!Window_pair_offset} rather than a valid [Affine] window so real valid
   windows keep [kernel_size >= 1] unconditionally (gh-ocannl-2950).

   Strides that do not divide each other (2 and 3) make neither output a function of the other: [2 *
   o1 = 3 * o2] holds for every [o1 = 3 * k]. Such a pair waits for one side to be solved, and the
   solved arms then decide it (gh-ocannl-1972). Solutions exist exactly when [gcd s1 s2] divides
   [span1 - span2], the divisibility above when one stride divides the other, so a pair without any
   is refused at once. Two symbolic outputs are rigid, so waiting would decide nothing: refused, as
   a concat against a symbolic extent is. *)
let window_pair_equation ~s1 ~span1 ~o1 ~s2 ~span2 ~o2 =
  let reduce ~s1 ~span1 ~o1 ~s2 ~span2 ~o2 =
    let stride = s1 / s2 and span = ((span1 - span2) / s2) + 1 in
    if stride = 1 && span = 1 then `Equate (o1, o2)
    else if span < 1 then `Equate (o2, Window_pair_offset { stride; over = o1; span })
    else
      `Equate
        ( o2,
          Affine
            {
              stride;
              over = o1;
              conv = Some { dilation = 1; kernel = get_default_dim ~d:span (); use_padding = false };
              stride_offset = 0;
            } )
  in
  if (span1 - span2) % Utils.gcd s1 s2 <> 0 then
    `Refuse
      "solved dimensions for axis: window spans differ by a non-multiple of the strides' common \
       divisor"
  else if s1 % s2 = 0 then reduce ~s1 ~span1 ~o1 ~s2 ~span2 ~o2
  else if s2 % s1 = 0 then reduce ~s1:s2 ~span1:span2 ~o1:o2 ~s2:s1 ~span2:span1 ~o2:o1
  else
    match (o1, o2) with
    | Sym _, Sym _ -> `Refuse "solved dimensions for axis: unresolvable strides"
    | _ -> `Defer

(* A window of [unify_dim]'s pair arms, as [(stride, span, output)]: a padded window or a plain
   affine spans its stride, a valid window its effective kernel span, and a solver-internal
   {!Window_pair_offset} its signed offset span. *)
let pair_window = function
  | Affine { stride; over; conv = None | Some { use_padding = true; _ }; _ } ->
      Some (stride, stride, over)
  | Affine { stride; over; conv = Some { dilation; kernel = Dim k; use_padding = false }; _ } ->
      Some (stride, effective_kernel_span ~dilation ~kernel_size:k.d, over)
  | Window_pair_offset { stride; over; span } -> Some (stride, span, over)
  | _ -> None

(* Invert [stride * (output - 1) + span >= d_min] through every known span and subtract solved [Dim]
   components of a single-open-component [Concat] before deciding whether zero fits (gh-ocannl-3003,
   gh-ocannl-3053, gh-ocannl-3087). A signed span or solved subtraction can make the difference
   exceed an int, and the sign is kept until reaching a variable. Division truncates towards zero,
   already the ceiling for a negative difference. Never distribute a minimum over multiple open
   [Concat] components, and never put intermediate windows on the worklist. *)
let rec window_minimum dim ~d_min =
  match dim with
  | Var v -> Some (v, d_min)
  | Concat dims -> (
      match partition_solved_dims (flatten_concat dims) with
      | solved, [ single ] ->
          let open Int64 in
          let residual =
            List.fold_until solved ~init:(of_int d_min)
              ~f:(fun acc s ->
                let d = of_int s.d in
                let next = acc - d in
                if (d > 0L && next > acc) || (d < 0L && next < acc) then Stop None
                else Continue next)
              ~finish:to_int
          in
          Option.bind residual ~f:(fun d_min -> window_minimum single ~d_min)
      | _ -> None)
  | _ -> (
      match pair_window dim with
      | Some (stride, span, over) when stride > 0 ->
          let minimum =
            let open Int64 in
            let delta = of_int d_min - of_int span and stride = of_int stride in
            let steps = if delta > 0L then ((delta - 1L) / stride) + 1L else delta / stride in
            to_int (steps + 1L)
          in
          Option.bind minimum ~f:(fun d_min -> window_minimum over ~d_min)
      | _ -> None)

(* {2 Session bookkeeping (gh-ocannl-1301)}

   The solver's part of the inference session ({!Session}): the cells below whose writes a failed
   construction can leave behind -- the role claims, the per-variable marks, the parameter-output
   checks, the rank graph and the template cache -- each counted, so every write through
   [Session.set] advances the session's serial. A closure, a rewind and a session reset write them
   through [Session]'s boundary writers. Substituting the current environment into a shape is
   neutral and writes nothing. *)
let session = Session.layer "Row"

(* Static-symbol roles claimed since the last closure (gh-ocannl-1301). A role ([used_as_extent] /
   [used_as_slice]) is a flag on a caller-retained symbol, so a construction that is later discarded
   by [Tensor.rewind_to_last_closure] must not leave it set: claims are recorded here and committed
   to the symbol by a successful [Shape.finish_inference] (nothing reads the flags before lowering,
   which closes first), and dropped by a rewind. The conflict checks consult both. The flags are
   private to [Ir.Indexing] (gh-ocannl-1624): the commit writes them through
   [Ir.Indexing.commit_role], whose writer [Shape] holds and passes in. *)
let pending_roles : (Ir.Indexing.static_symbol * [ `Extent | `Slice ]) list Session.cell =
  Session.counted session "pending_roles" []

let pending_role sym role =
  List.exists (Session.get pending_roles) ~f:(fun (s, r) ->
      phys_equal s sym && Poly.equal (r : [ `Extent | `Slice ]) role)

let is_used_as_extent sym = sym.Ir.Indexing.used_as_extent || pending_role sym `Extent
let is_used_as_slice sym = sym.Ir.Indexing.used_as_slice || pending_role sym `Slice

let claim_symbol_role sym role =
  let committed =
    match role with
    | `Extent -> sym.Ir.Indexing.used_as_extent
    | `Slice -> sym.Ir.Indexing.used_as_slice
  in
  if not (committed || pending_role sym role) then
    Session.set pending_roles ((sym, role) :: Session.get pending_roles)

(* [commit_symbol_roles] and [drop_symbol_roles] live in [Boundary] below, beside the other raw
   session boundaries of this file. *)

(* Mint a symbolic dimension from a static-indexing symbol: a rigid constant equal only to itself
   during shape inference. Requires a declared [static_range >= 1] (checked eagerly). *)
let get_sym_dim ?(basis = default_basis) sym =
  let sdim = { sym; sym_basis = basis; sym_proj_id = None } in
  let extent = sym_dim_extent_exn sdim in
  if extent < 1 then
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Row: static index %s used as a symbolic dimension has declared range %d; symbolic \
             dimensions require a positive maximum extent"
            (Ir.Indexing.symbol_ident sym.Ir.Indexing.static_symbol)
            extent);
  (* The bound value of an extent symbol is a size in [0, range] (inclusive), not an index in [0,
     range): switch the symbol's bind-time validation accordingly. A slice index validates strictly,
     so a binding cannot be used as both. *)
  if is_used_as_slice sym then
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Row: static index %s already slices a batch axis and cannot also be used as a \
             symbolic dimension extent"
            (Ir.Indexing.symbol_ident sym.Ir.Indexing.static_symbol));
  claim_symbol_role sym `Extent;
  Sym sdim

(* gh-ocannl-544, dim-level counterpart of [resolve_at_use] (defined below): marked dimension
   variables may close to the GLB of their use sites at stage 6+; unmarked, unconstrained ones are
   guessed minimal instead (e.g. a learning-rate expression's axis meeting a single parameter shape
   closes to 1 rather than widening to it). [At_least_dim] variables keep GLB closing regardless:
   direct indexing is a dim-carrying use. *)
let resolve_at_use_dim = Session.counted session "resolve_at_use_dim" (Set.empty (module Dim_var))

(* Writes to the module-level inference sets count as session mutations (gh-ocannl-1301): they steer
   later guessing and resolution of open variables, so a construction that failed after one must
   taint. *)
let add_resolve_at_use_dim v =
  if not (Set.mem (Session.get resolve_at_use_dim) v) then
    Session.set resolve_at_use_dim (Set.add (Session.get resolve_at_use_dim) v)

let is_resolve_at_use_dim v =
  refuse_retired_read ~table:"resolve_at_use_dim" v.Dim_var.id;
  Set.mem (Session.get resolve_at_use_dim) v

(* gh-ocannl-1656: dimension variables naming a component of a concatenated einsum axis. Closure
   never guesses one to dimension 1: an unsized component is a real segment, not a broadcast, and a
   guess silently picks which elements an extraction ([p^o => o]) or replacement ([a => a^b])
   touches. A discardable component (a block spec's, guessed to 0) is exempt. *)
let concat_component_vars =
  Session.counted session "concat_component_vars" (Set.empty (module Dim_var))

let add_concat_component v =
  if not (Set.mem (Session.get concat_component_vars) v) then
    Session.set concat_component_vars (Set.add (Session.get concat_component_vars) v)

let safe_to_guess = Session.counted session "safe_to_guess" (Set.empty (module Row_var))

let add_safe_to_guess v =
  if not (Set.mem (Session.get safe_to_guess) v) then
    Session.set safe_to_guess (Set.add (Session.get safe_to_guess) v)

(* Parameter output rows have no omitted-row exception: unlike batch and input,
   [Shape.axes_spec_to_dims_bio] always treats an output row as explicit. An initializer may
   nevertheless unify it with its own omitted input row; that permission cannot size a parameter. *)
let parameter_outputs = Session.counted session "parameter_outputs" []

let register_parameter_output r origin =
  match r.bcast with
  | Broadcastable -> () (* Explicitly stated rank, including a scalar parameter. *)
  | Row_var _ -> Session.set parameter_outputs ((r, origin) :: Session.get parameter_outputs)

let used_in_spec_or_compose =
  Session.counted session "used_in_spec_or_compose" (Set.empty (module Row_var))

let used_in_pointwise = Session.counted session "used_in_pointwise" (Set.empty (module Row_var))

let add_used_in_spec_or_compose v =
  if not (Set.mem (Session.get used_in_spec_or_compose) v) then
    Session.set used_in_spec_or_compose (Set.add (Session.get used_in_spec_or_compose) v)

let add_used_in_pointwise v =
  if not (Set.mem (Session.get used_in_pointwise) v) then
    Session.set used_in_pointwise (Set.add (Session.get used_in_pointwise) v)

(* gh-ocannl-544: row variables marked here are resolved by their use sites — at the final stages
   they may close to the GLB of their use sites' rows, acquiring axes their own arguments do not
   have. Unmarked (operation-result) variables close to an empty remainder instead: a use site must
   not silently widen an operation's result row beyond its arguments'. Registered for terminal rows
   (leaf tensors and parameters, from the [Terminal_row] dispatch), for parameter-initialization
   cones ([Tensor.param] via [Shape.set_resolve_at_use]: the init expression's job is to fill the
   parameter's shape, so its intermediates widen to it), and for explicit [stretch] wrappers.
   Unification shares the mark between two row variables, and [unify_row] passes it from a solved
   variable to the dimension variables of its value (gh-ocannl-2247). *)
let resolve_at_use = Session.counted session "resolve_at_use" (Set.empty (module Row_var))

let add_resolve_at_use v =
  if not (Set.mem (Session.get resolve_at_use) v) then
    Session.set resolve_at_use (Set.add (Session.get resolve_at_use) v)

let is_resolve_at_use v =
  refuse_retired_read ~table:"resolve_at_use" (row_var_id v);
  Set.mem (Session.get resolve_at_use) v

(* A pending crossing proves a rank equality but leaves the flank overlap to closing. Counting it as
   an aligned bound during a closing guess would let the refuted-GLB fallback assign the entire
   spatial flank to a statistic before that overlap settles (gh-ocannl-2985). *)
type rank_source = Aligned | Pending_crossing [@@deriving equal]
type rank_use = Check_cycle | Guess_closing

let use_rank_edge use source =
  match (use, source) with
  | Guess_closing, Pending_crossing -> false
  | Check_cycle, _ | Guess_closing, Aligned -> true

(* Persistent rank-relation graph, global like [global_template_cache] (row variable ids are never
   reused, so entries from unrelated inference problems are unreachable). An edge [v -> (w, k)] with
   [k >= 0] records the entailed fact [rank v >= rank w + k]: from solving [v := <w> ++ k known
   dims], from balanced shifted equalities (k = 0 in both directions), from equal-flank row
   inequalities [<v>+flanks ⊑ <w>+flanks] (k = 0), and from the deficit (template) rule (k = the
   rank deficit > 0). Such facts are never retracted, unlike the [Bounds_row] res/opnd adjacency
   lists which drop entries when a variable is substituted away — mutually-growing row variables
   ping-pong between the store and the in-flight constraint list, so divergence detection needs this
   side table. *)
let global_rank_edges : (row_var * int * rank_source) list Map.M(Row_var).t Session.cell =
  Session.counted session "global_rank_edges" (Map.empty (module Row_var))

(* gh-ocannl-1891: a potential per variable of the rank graph, kept so that every edge [v -> w] of
   weight [k] has [p v >= p w + k]. Summed around a cycle, that bounds the cycle's total weight by
   0, so holding it is a proof that no cycle is positive: an edge that already satisfies it needs no
   search, however the variables tie, and one that does not moves only the variables that must move.
   A forward build places each new variable next to its operand, so that is the rare case. *)
let global_rank_potentials : int Map.M(Row_var).t Session.cell =
  Session.counted session "global_rank_potentials" (Map.empty (module Row_var))

(* The rank-cycle check's work counter (gh-ocannl-1802): the variables whose potentials it moved,
   and the states a reference walk visited, since the last reset, reported by
   [Shape.registration_counts]. Not session state -- a work counter of the rank-cycle check. *)
let rank_search_visit_count = ref 0
let rank_search_visits () = !rank_search_visit_count
let reset_rank_search_visits () = rank_search_visit_count := 0

(* The dimension-cycle search's work counter (gh-ocannl-1891): the variables it visited since the
   last reset, reported by [Shape.registration_counts]. Not session state -- a work counter of the
   dimension-cycle search. *)
let dim_cycle_visit_count = ref 0
let dim_cycle_visits () = !dim_cycle_visit_count
let reset_dim_cycle_visits () = dim_cycle_visit_count := 0

(* Not session state -- a test switch, set only around a test's own run. *)
let unmemoized_cycle_search = ref false

let with_unmemoized_cycle_search f =
  unmemoized_cycle_search := true;
  Exn.protect ~f ~finally:(fun () -> unmemoized_cycle_search := false)

(* Not session state -- a test switch, set only around a test's own run. *)
let unbounded_rank_search = ref false

let with_unbounded_rank_search f =
  unbounded_rank_search := true;
  Exn.protect ~f ~finally:(fun () -> unbounded_rank_search := false)

(* The potentials of a new edge's endpoints, placing a variable new to the graph so that the edge
   holds. *)
let rank_potentials v w k =
  let potentials = Session.get global_rank_potentials in
  let place v p =
    Session.set global_rank_potentials (Map.set (Session.get global_rank_potentials) ~key:v ~data:p)
  in
  match (Map.find potentials v, Map.find potentials w) with
  | Some pv, Some pw -> (pv, pw)
  | Some pv, None ->
      place w (pv - k);
      (pv, pv - k)
  | None, Some pw ->
      place v (pw + k);
      (pw + k, pw)
  | None, None ->
      place v k;
      place w 0;
      (k, 0)

(* Restores [p v >= p w + k] for a new edge that breaks it by [delta], lowering [w] and what must
   follow it, and returns [false], committing nothing, when the edge closes a positive cycle. A path
   [w ~> v] of weight [s] holds [p w >= p v + s], so [delta = p w + k - p v] reaching [v] means [s +
   k > 0], and a cycle of positive weight means it reaches [v]. How much of [delta] crosses an edge
   [u -> x] is what its slack [p u - p x - k'] leaves: nonnegative, so taking the largest pending
   amount first settles each variable once, as in Dijkstra's algorithm. *)
let lower_rank_potentials use ~src:v ~dst:w ~delta () =
  let potentials = ref (Session.get global_rank_potentials) in
  let pending = Hashtbl.create (module Row_var) in
  let settled = Hash_set.create (module Row_var) in
  Hashtbl.set pending ~key:w ~data:delta;
  let rec settle queue =
    match Set.min_elt queue with
    | None -> true
    | Some ((neg_amount, u) as first) ->
        let queue = Set.remove queue first in
        let amount = -neg_amount in
        if Hash_set.mem settled u || Hashtbl.find_exn pending u <> amount then settle queue
        else if equal_row_var u v then false
        else (
          Hash_set.add settled u;
          Int.incr rank_search_visit_count;
          let pu = Map.find_exn !potentials u in
          potentials := Map.set !potentials ~key:u ~data:(pu - amount);
          settle
            (List.fold
               (Map.find_multi (Session.get global_rank_edges) u)
               ~init:queue
               ~f:(fun queue (x, k', source) ->
                 if not (use_rank_edge use source) then queue
                 else
                   let crossing = amount - (pu - Map.find_exn !potentials x - k') in
                   if
                     crossing > 0
                     && (not (Hash_set.mem settled x))
                     && crossing > Option.value (Hashtbl.find pending x) ~default:0
                   then (
                     Hashtbl.set pending ~key:x ~data:crossing;
                     Set.add queue (-crossing, x))
                   else queue)))
  in
  let holds = settle (Set.Poly.singleton (-delta, w)) in
  (match use with
  | Check_cycle -> if holds then Session.set global_rank_potentials !potentials
  | Guess_closing -> ());
  holds

(* The reference walk, for tests: would adding [rank v >= rank w + k] close a cycle of positive
   total weight? A path [w ~> v] of total weight [s] entails [rank v >= rank v + s + k]:
   contradiction iff [s + k > 0]. Stored weights are nonnegative, so for [k > 0] reachability
   suffices, and for [k = 0] the path must contain a positive edge; DFS over (node,
   still-needs-positive) states. *)
let rank_cycle_walk use ~src:v ~dst:w k =
  let visited_need = Hash_set.create (module Row_var) in
  let visited_done = Hash_set.create (module Row_var) in
  let rec dfs u need_positive =
    (equal_row_var u v && not need_positive)
    ||
    let visited = if need_positive then visited_need else visited_done in
    (not (Hash_set.mem visited u))
    &&
    (Hash_set.add visited u;
     Int.incr rank_search_visit_count;
     List.exists
       (Map.find_multi (Session.get global_rank_edges) u)
       ~f:(fun (u', k', source) -> use_rank_edge use source && dfs u' (need_positive && k' = 0)))
  in
  dfs w (k = 0)

(* Record the entailed fact [rank v >= rank w + k]; raise if it makes the ranks unsatisfiable, which
   would otherwise diverge by minting ever-fresh template variables (rank-cycle check, transitive
   generalization of the one-step self-reference check). *)
let add_rank_edge ?(source = Aligned) ~rows v w k =
  refuse_retired_read ~table:"global_rank_edges" (row_var_id v);
  refuse_retired_read ~table:"global_rank_edges" (row_var_id w);
  if equal_row_var v w then (
    if k > 0 then
      raise @@ Shape_error ("Infinite number of axes by self-reference", [ Row_mismatch rows ]))
  else
    let edges = Map.find_multi (Session.get global_rank_edges) v in
    (* Keep both justifications when they arise in either order. A later aligned edge counts for
       closing even when a crossing already established the same rank fact. *)
    if not (List.mem edges (w, k, source) ~equal:[%equal: row_var * int * rank_source]) then (
      Session.note_mutation ();
      let pv, pw = rank_potentials v w k in
      let holds =
        pv >= pw + k || lower_rank_potentials Check_cycle ~src:v ~dst:w ~delta:(pw + k - pv) ()
      in
      if !unbounded_rank_search && Bool.(rank_cycle_walk Check_cycle ~src:v ~dst:w k = holds) then
        failwith "add_rank_edge: the potentials and the reference walk disagree on a rank cycle";
      if not holds then
        raise
        @@ Shape_error
             ("Infinite number of axes by rank cycle among row variables", [ Row_mismatch rows ]);
      Session.set global_rank_edges
        (Map.add_multi (Session.get global_rank_edges) ~key:v ~data:(w, k, source)))

(* Is [rank v >= rank w + k] refuted by the aligned facts alone? Closing is a guess. A potential for
   the full graph is also feasible on the subgraph. A read-only trial follows just those edges,
   leaving pending overlaps to the balanced trial. A committed binding will still have to pass
   Check_cycle over all facts. *)
let rank_edge_refuted v w k =
  refuse_retired_read ~table:"global_rank_potentials" (row_var_id v);
  refuse_retired_read ~table:"global_rank_potentials" (row_var_id w);
  let refuted =
    if equal_row_var v w then k > 0
    else
      match
        ( Map.find (Session.get global_rank_potentials) v,
          Map.find (Session.get global_rank_potentials) w )
      with
      | Some pv, Some pw ->
          pv < pw + k
          && not (lower_rank_potentials Guess_closing ~src:v ~dst:w ~delta:(pw + k - pv) ())
      | _ -> false
  in
  if
    !unbounded_rank_search
    && (not (equal_row_var v w))
    && Bool.(rank_cycle_walk Guess_closing ~src:v ~dst:w k <> refuted)
  then failwith "rank_edge_refuted: the potentials and the reference walk disagree";
  refuted

(* Closing [v] to a GLB is a choice, the widest reading of its use sites, so it yields to what is
   known: a GLB over [..w..] with axes around it is out of reach of a [v] already bounded by [w],
   however true the bound (a statistic [..c..] used by a tensor over [h, w, ..c..], gh-ocannl-1955).
   Such a GLB says nothing about [v]'s rank, so closing [v] to it is no reading of it. Its trailing
   flank still bounds [v]'s last axes, which a closing that must give [v] axes reads
   ([eliminate_row_constraint], gh-ocannl-2035). *)
let rank_refutes_glb v ({ beg_dims; dims; bcast; prov = _ } : t) =
  match bcast with
  | Row_var w -> rank_edge_refuted v w (List.length beg_dims + List.length dims)
  | Broadcastable -> false

let global_template_cache : (row_var * int * int, row_var) Map.Poly.t Session.cell =
  Session.counted session "global_template_cache" Map.Poly.empty

(* {2 The balanced-flank trial as a choice point (gh-ocannl-2154)}

   The stage-6 trial of a balanced mixed-flank equation ([commit_least_overlap]) commits the least
   overlap whose own consequences raise nothing, but a constraint later in the same closing can
   still refute that overlap where a larger one holds. [solve_closing_stages] vets the choices by
   replay: each trial a run reaches takes the next index, and starts its first fit at the floor the
   run gives that index (0 when none); the overlap it commits is logged under the index. The index
   and the log are part of [capture_globals], so every trial site that rolls its module-level
   effects back (a refused overlap, a [fits] probe, a refused settle candidate, a demoted
   [merge_by_equality]) takes the indices and log entries of the trials inside it back too: indices
   name the trials of the path the run kept, and a discarded probe's trial is never a choice
   (gh-ocannl-2154 review). Outside a [solve_closing_stages] there are no floors and the log is not
   read. Not session state -- a solver pass's transient choice floors, set by
   solve_closing_stages. *)
let trial_floors : int Map.M(Int).t ref = ref (Map.empty (module Int))

(* Not session state -- a solver pass's transient trial index, reset by solve_closing_stages. *)
let trial_count = ref 0

(* Not session state -- a solver pass's transient choice log, read by solve_closing_stages. *)
let trial_log : (int * int) Map.M(Int).t ref = ref (Map.empty (module Int))

(* Not session state -- a work counter of closing replays. *)
let trial_replay_count = ref 0
let trial_replays () = !trial_replay_count
let reset_trial_replays () = trial_replay_count := 0

(* {2 Checkpoint capture (gh-ocannl-903)}

   A checkpoint captures the layer's cells ({!Session.capture}: every cell, by construction) and the
   closing search's trial index and log, which every trial site that rolls the cells back takes back
   too. Each is a persistent value, so a capture is a pointer copy. *)
type globals = {
  g_session : Session.snapshot;
  g_trial_count : int;
  g_trial_log : (int * int) Map.M(Int).t;
}

let capture_globals () =
  { g_session = Session.capture session; g_trial_count = !trial_count; g_trial_log = !trial_log }

(* Raw session boundaries of [Row] (gh-ocannl-2876): every uncounted write to [Row]'s cells lives
   here, sealed behind [session_boundary] before the first in-file caller and re-exported with the
   same alerts via [include Boundary]. No unalerted binding exists before this module, so deleting a
   signature item or the [include] fails compilation rather than reopening an uncounted write. *)
module Boundary : sig
  val commit_symbol_roles :
    commit:(Ir.Indexing.static_symbol -> [ `Extent | `Slice ] -> unit) -> unit
  [@@alert
    session_boundary
      "an uncounted write to the inference session: only a commit, a reset, a rewind or a scoped \
       restore makes one, waiving this alert where it is defined"]

  val drop_symbol_roles : unit -> unit
  [@@alert
    session_boundary
      "an uncounted write to the inference session: only a commit, a reset, a rewind or a scoped \
       restore makes one, waiving this alert where it is defined"]

  val restore_globals : globals -> unit
  [@@alert
    session_boundary
      "an uncounted write to the inference session: only a commit, a reset, a rewind or a scoped \
       restore makes one, waiving this alert where it is defined"]

  val retire_closed_variables : unit -> unit
  [@@alert
    session_boundary
      "an uncounted write to the inference session: only a commit, a reset, a rewind or a scoped \
       restore makes one, waiving this alert where it is defined"]

  module Restore : sig
    val globals : globals -> unit
    [@@alert
      session_boundary
        "an uncounted write to the inference session: only a commit, a reset, a rewind or a scoped \
         restore makes one, waiving this alert where it is defined"]
  end
end = struct
  [@@@alert "-session_boundary"]

  (* Part of the commit: only a successful finish_inference calls it. *)
  let commit_symbol_roles ~commit =
    List.iter (Session.get pending_roles) ~f:(fun (sym, role) -> commit sym role);
    Session.set_at_boundary pending_roles []

  (* Part of a rewind or session reset, which clears the taint. *)
  let drop_symbol_roles () = Session.set_at_boundary pending_roles []

  (* Part of a rewind, or a trial's scoped restore: puts back the solver's inference sets as a
     capture took them. *)
  let restore_globals { g_session; g_trial_count; g_trial_log } =
    Session.restore g_session;
    trial_count := g_trial_count;
    trial_log := g_trial_log

  (* Part of the commit: only a successful closure or a session reset calls it, past every
     reader. *)
  let retire_closed_variables () =
    if !uid >= reserved_uid_base then retired_reserved_floor := !uid
    else (
      retired_floor := !uid;
      retired_reserved_floor := !reserved_uid);
    Session.set_at_boundary resolve_at_use_dim dim_var_set_empty;
    Session.set_at_boundary safe_to_guess row_var_set_empty;
    Session.set_at_boundary parameter_outputs [];
    Session.set_at_boundary used_in_spec_or_compose row_var_set_empty;
    Session.set_at_boundary used_in_pointwise row_var_set_empty;
    Session.set_at_boundary concat_component_vars dim_var_set_empty;
    Session.set_at_boundary resolve_at_use row_var_set_empty;
    Session.set_at_boundary global_rank_edges (Map.empty (module Row_var));
    Session.set_at_boundary global_rank_potentials (Map.empty (module Row_var));
    Session.set_at_boundary global_template_cache Map.Poly.empty

  module Restore = struct
    let globals = restore_globals
  end
end

include Boundary

let solver_census () =
  [
    ("pending_roles", List.length (Session.get pending_roles));
    ("resolve_at_use_dim", Set.length (Session.get resolve_at_use_dim));
    ("safe_to_guess", Set.length (Session.get safe_to_guess));
    ("parameter_outputs", List.length (Session.get parameter_outputs));
    ("used_in_spec_or_compose", Set.length (Session.get used_in_spec_or_compose));
    ("used_in_pointwise", Set.length (Session.get used_in_pointwise));
    ("concat_component_vars", Set.length (Session.get concat_component_vars));
    ("resolve_at_use", Set.length (Session.get resolve_at_use));
    ("global_rank_edges", Map.sum (module Int) (Session.get global_rank_edges) ~f:List.length);
    ("global_rank_potentials", Map.length (Session.get global_rank_potentials));
    ("global_template_cache", Map.length (Session.get global_template_cache));
  ]

(* The cells whose value differs (physically) from the capture's. The trial index and log are a
   closing search's transient state, not inference state: they are not compared. *)
let globals_differences { g_session; g_trial_count = _; g_trial_log = _ } =
  Session.differences g_session

(* {2 Shape-scheme support (gh-ocannl-404)}

   A shape scheme is a trace's constraints read off the session before its rewind, renamed per
   application. Variables of both kinds share one counter ([uid]), so "minted since the trace began"
   is an id comparison. *)

let var_mark () = !uid
let discardable_vars env = env.discardable_vars
let emptiable_vars env = env.emptiable_vars
let non_zero_vars env = env.non_zero_vars

type renaming = {
  rn_dim : dim_var -> dim_var;
  rn_row : row_var -> row_var;
  rn_deduction : int -> int;
}

let make_renaming ~rn_dim ~rn_row =
  (* Lazily allocated: schemes with no [Fallback_broadcast_top] claims allocate no table. *)
  let deductions = ref None in
  let rn_deduction d =
    let tbl =
      match !deductions with
      | Some tbl -> tbl
      | None ->
          let tbl = Hashtbl.create (module Int) in
          deductions := Some tbl;
          tbl
    in
    Hashtbl.find_or_add tbl d ~default:next_deduction
  in
  { rn_dim; rn_row; rn_deduction }

let rename_dim_var rn v = rn.rn_dim v
let rename_row_var rn v = rn.rn_row v

let rec rename_dim rn = function
  | Var v -> Var (rn.rn_dim v)
  | (Dim _ | Sym _) as d -> d
  | Affine { stride; over; conv; stride_offset } ->
      let conv = Option.map conv ~f:(fun c -> { c with kernel = rename_dim rn c.kernel }) in
      Affine { stride; over = rename_dim rn over; conv; stride_offset }
  | Concat dims -> Concat (List.map dims ~f:(rename_dim rn))
  | Window_pair_offset { stride; over; span } ->
      Window_pair_offset { stride; over = rename_dim rn over; span }

let rename_row rn { beg_dims; dims; bcast; prov } =
  {
    beg_dims = List.map beg_dims ~f:(rename_dim rn);
    dims = List.map dims ~f:(rename_dim rn);
    bcast = (match bcast with Row_var v -> Row_var (rn.rn_row v) | Broadcastable -> Broadcastable);
    prov;
  }

let rename_total_elems rn = function
  | (Num_elems _ | Range_elems _) as n -> n
  | Strided_var s -> Strided_var { s with var = rn.rn_dim s.var }

let rename_row_constraint rn = function
  | Unconstrained -> Unconstrained
  | Total_elems { numerator; divided_by; keep_axis } ->
      Total_elems
        {
          numerator = rename_total_elems rn numerator;
          divided_by = List.map divided_by ~f:rn.rn_dim;
          keep_axis;
        }
  | Exact dims -> Exact (List.map dims ~f:(rename_dim rn))

let rename_size_fallback rn = function
  | Fallback_default -> Fallback_default
  | Fallback_broadcast_top { site; deduction; eager } ->
      Fallback_broadcast_top { site; deduction = rn.rn_deduction deduction; eager }

let rename_constraint rn = function
  | Dim_size { dim; size; fallback; origin } ->
      Dim_size
        { dim = rename_dim rn dim; size; fallback = rename_size_fallback rn fallback; origin }
  | Dim_eq { d1; d2; origin } -> Dim_eq { d1 = rename_dim rn d1; d2 = rename_dim rn d2; origin }
  | Row_eq { r1; r2; origin } -> Row_eq { r1 = rename_row rn r1; r2 = rename_row rn r2; origin }
  | Dim_ineq { res; opnd; from_; origin } ->
      Dim_ineq { res = rename_dim rn res; opnd = rename_dim rn opnd; from_; origin }
  | Row_ineq { res; opnd; origin } ->
      Row_ineq { res = rename_row rn res; opnd = rename_row rn opnd; origin }
  | Dim_constr { d; constr; origin } -> Dim_constr { d = rename_dim rn d; constr; origin }
  | Rows_constr { r; constr; origin } ->
      Rows_constr
        { r = row_group_map r ~f:(rename_row rn); constr = rename_row_constraint rn constr; origin }
  | Terminal_dim (b, d, origin) -> Terminal_dim (b, rename_dim rn d, origin)
  | Terminal_row (b, r, origin) -> Terminal_row (b, rename_row rn r, origin)
  | Shape_row (r, origin) -> Shape_row (rename_row rn r, origin)

(* The variables of a value, collected through the renaming traversal: one owner for the
   positions. *)
let collect_vars ~f =
  let dims = ref [] and rows = ref [] in
  let rn =
    {
      rn_dim =
        (fun v ->
          dims := v :: !dims;
          v);
      rn_row =
        (fun v ->
          rows := v :: !rows;
          v);
      (* Identity on deduction stamps: collecting variables must not mint stamps. *)
      rn_deduction = Fn.id;
    }
  in
  f rn;
  ( List.dedup_and_sort ~compare:compare_dim_var !dims,
    List.dedup_and_sort ~compare:compare_row_var !rows )

let constraint_vars c = collect_vars ~f:(fun rn -> ignore (rename_constraint rn c : constraint_))
let row_vars r = collect_vars ~f:(fun rn -> ignore (rename_row rn r : t))

let add_constraint_origin o = function
  | Dim_size r -> Dim_size { r with origin = o :: r.origin }
  | Dim_eq r -> Dim_eq { r with origin = o :: r.origin }
  | Row_eq r -> Row_eq { r with origin = o :: r.origin }
  | Dim_ineq r -> Dim_ineq { r with origin = o :: r.origin }
  | Row_ineq r -> Row_ineq { r with origin = o :: r.origin }
  | Dim_constr r -> Dim_constr { r with origin = o :: r.origin }
  | Rows_constr r -> Rows_constr { r with origin = o :: r.origin }
  | Terminal_dim (b, d, origin) -> Terminal_dim (b, d, o :: origin)
  | Terminal_row (b, r, origin) -> Terminal_row (b, r, o :: origin)
  | Shape_row (r, origin) -> Shape_row (r, o :: origin)

let map_draw_coefficients ~f = function
  | Rows_constr r -> Rows_constr { r with constr = map_draw_row_constraint ~f r.constr }
  | c -> c

(* Any other lazy coefficient is of unknown provenance: a scheme cannot tell what it reads. The
   product ties of capture references are constants (a [Utils.safe_value]). *)
let has_lazy_coefficient c =
  let lazy_constr = function
    | Total_elems { numerator = Strided_var { round_up = false; coeff; _ }; _ } ->
        not (Utils.is_safe_val coeff)
    | Total_elems _ | Unconstrained | Exact _ -> false
  in
  match c with Rows_constr { constr; _ } -> lazy_constr constr | _ -> false

(* The policy marks added since a capture: the solver's per-variable sets steer closure's guesses,
   and a rewind takes the trace's additions back, so a scheme carries them. *)
type marks = {
  m_pending_roles : (Ir.Indexing.static_symbol * [ `Extent | `Slice ]) list;
  m_resolve_at_use_dim : dim_var list;
  m_safe_to_guess : row_var list;
  m_parameter_outputs : (row * constraint_origin list) list;
  m_used_in_spec_or_compose : row_var list;
  m_used_in_pointwise : row_var list;
  m_concat_component_vars : dim_var list;
  m_resolve_at_use : row_var list;
}

let marks_since ?(parameter_is_used = fun _ -> true) (g : globals) =
  let before cell = Session.find g.g_session cell in
  let diff cell = Set.to_list (Set.diff (Session.get cell) (before cell)) in
  let rec roles_since acc = function
    | l when phys_equal l (before pending_roles) -> List.rev acc
    | [] -> List.rev acc
    | r :: rest -> roles_since (r :: acc) rest
  in
  {
    m_pending_roles = roles_since [] (Session.get pending_roles);
    m_resolve_at_use_dim = diff resolve_at_use_dim;
    m_safe_to_guess = diff safe_to_guess;
    m_parameter_outputs =
      List.take (Session.get parameter_outputs)
        (List.length (Session.get parameter_outputs) - List.length (before parameter_outputs))
      |> List.filter ~f:(fun (r, _) -> parameter_is_used r);
    m_used_in_spec_or_compose = diff used_in_spec_or_compose;
    m_used_in_pointwise = diff used_in_pointwise;
    m_concat_component_vars = diff concat_component_vars;
    m_resolve_at_use = diff resolve_at_use;
  }

let add_marks rn m =
  List.iter m.m_parameter_outputs ~f:(fun (r, origin) ->
      register_parameter_output (rename_row rn r) origin);
  List.iter m.m_pending_roles ~f:(fun (sym, role) -> claim_symbol_role sym role);
  List.iter m.m_resolve_at_use_dim ~f:(fun v -> add_resolve_at_use_dim (rn.rn_dim v));
  List.iter m.m_safe_to_guess ~f:(fun v -> add_safe_to_guess (rn.rn_row v));
  List.iter m.m_used_in_spec_or_compose ~f:(fun v -> add_used_in_spec_or_compose (rn.rn_row v));
  List.iter m.m_used_in_pointwise ~f:(fun v -> add_used_in_pointwise (rn.rn_row v));
  List.iter m.m_concat_component_vars ~f:(fun v -> add_concat_component (rn.rn_dim v));
  List.iter m.m_resolve_at_use ~f:(fun v -> add_resolve_at_use (rn.rn_row v))

(* {2 Substitution and simplification} *)

(* Pure structural substitution with no folding: [subst_dim] runs this over every solved variable in
   [env] before [simplify_dim] validates and folds, eliminating variable-ID order dependence when
   multiple variables in a nested window are solved together (gh-ocannl-2950). *)
let rec s_dim_one_raw v ~value ~in_ =
  match in_ with
  | Var v2 when equal_dim_var v v2 -> value
  | Affine { stride; over; conv; stride_offset } ->
      let over = s_dim_one_raw v ~value ~in_:over in
      let conv =
        Option.map conv ~f:(fun { dilation; kernel; use_padding } ->
            { dilation; kernel = s_dim_one_raw v ~value ~in_:kernel; use_padding })
      in
      Affine { stride; over; conv; stride_offset }
  | Concat dims -> Concat (List.map dims ~f:(fun d -> s_dim_one_raw v ~value ~in_:d))
  | Window_pair_offset { stride; over; span } ->
      Window_pair_offset { stride; over = s_dim_one_raw v ~value ~in_:over; span }
  | Dim _ | Sym _ | Var _ -> in_

let rec simplify_dim = function
  | (Dim _ | Sym _ | Var _) as d -> d
  | Affine { stride; over; conv; stride_offset } -> (
      let over = simplify_dim over in
      let conv =
        Option.map conv ~f:(fun { dilation; kernel; use_padding } ->
            { dilation; kernel = simplify_dim kernel; use_padding })
      in
      let result = Affine { stride; over; conv; stride_offset } in
      match result with
      (* Before the solved arms: an identity window keeps its extent's basis (gh-ocannl-1824).
         Validate any concrete nested valid window inside a discarded padded kernel subtree before
         the fold drops [conv] (gh-ocannl-2950); unresolved raw-AST nested windows are outside the
         padded-fold boundary. *)
      | Affine { stride; over; conv; stride_offset = _ } when is_identity_window ~stride ~conv ->
          Option.iter conv ~f:(fun { kernel; _ } -> validate_valid_windows kernel);
          over
      | Affine
          {
            stride;
            over = Dim s;
            conv = Some { dilation; kernel = Dim k as k_dim; use_padding = false };
            stride_offset = _;
          } ->
          (* input_size = stride * (output_size - 1) + effective_kernel_span *)
          let span =
            valid_window_span ~window:result ~stride ~dilation ~kernel:k_dim ~kernel_size:k.d
              ~output_extent:(fun () -> Some s.d)
              ()
          in
          let basis = derived_window_basis s k in
          let d = (stride * (s.d - 1)) + span in
          Dim { d; basis; proj_id = None; site = None }
      (* A padded extent is the stride's alone, whatever the kernel, as [unify_dim]'s padded arms
         and a stride-1 padded window have it (gh-ocannl-1968). Validate any concrete nested valid
         window inside the discarded padded kernel subtree before folding away [conv]
         (gh-ocannl-2950); unresolved raw-AST nested windows are outside the padded-fold
         boundary. *)
      | Affine
          {
            stride;
            over = Dim s;
            conv = (None | Some { use_padding = true; _ }) as conv;
            stride_offset = _;
          } ->
          Option.iter conv ~f:(fun { kernel; _ } -> validate_valid_windows kernel);
          Dim
            { d = s.d * stride; basis = stride_input_basis ~stride s; proj_id = None; site = None }
      | res -> res)
  | Concat dims ->
      let dims = List.map dims ~f:simplify_dim in
      close_concat_if_concrete ~keep_affine:false (Concat dims)
  | Window_pair_offset { stride; over; span } -> (
      let over = simplify_dim over in
      let result = Window_pair_offset { stride; over; span } in
      match over with
      | Dim s ->
          let basis =
            derived_window_basis s { d = span; basis = default_basis; proj_id = None; site = None }
          in
          let d = (stride * (s.d - 1)) + span in
          (* [Window_pair_offset] computes a real window's output: below 1, that window is wider
             than the extent the two share, which the solved arms refuse when they meet it
             (gh-ocannl-1972). *)
          if d < 1 then
            raise
            @@ Shape_error
                 ("solved dimensions for axis: incompatible stride", [ Dim_mismatch [ result ] ]);
          Dim { d; basis; proj_id = None; site = None }
      | _ -> result)

let s_dim_one ?(keep_affine = false) v ~value ~in_ =
  let substituted = s_dim_one_raw v ~value ~in_ in
  if keep_affine then substituted else simplify_dim substituted

(* Helper functions for total_elems operations *)
let total_elems_to_string = function
  | Num_elems n -> Int.to_string n
  | Range_elems { lo; hi } -> [%string "%{lo#Int}..%{hi#Int}"]
  | Strided_var { coeff; var; denom; round_up } ->
      let coeff_string =
        if Utils.is_safe_val coeff then Int.to_string (Utils.safe_force coeff) else coeff.unique_id
      in
      let var_str = match var.name with Some n -> n | None -> "$" ^ Int.to_string var.id in
      let s =
        if denom = 1 then [%string "%{coeff_string}*%{var_str}"]
        else [%string "(%{coeff_string}*%{var_str})/%{denom#Int}"]
      in
      if round_up then s ^ " (round-up)" else s

let packed_range ~coeff ~blocks ~denom =
  Range_elems { lo = (coeff * (blocks - 1) / denom) + 1; hi = coeff * blocks / denom }

let format_block_count n = Int.to_string n ^ if n = 1 then " block" else " blocks"

let match_draw_block_counts =
  "Use separate bits or match the block counts (for example, use the same size and precision)."

(* Only a full window identifies the draw's cell demand: division may already have consumed axes.
   Never force a coefficient for a diagnostic. *)
let explain_draw_range ~partial draw numerator cells message =
  match (draw, numerator) with
  | Some (blocks, coeff), Range_elems _
    when Utils.is_safe_val coeff
         && Utils.safe_force coeff > 0
         && equal_total_elems numerator
              (packed_range ~coeff:(Utils.safe_force coeff) ~blocks ~denom:1) ->
      let settled = format_block_count blocks in
      let needed = format_block_count (1 + ((cells - 1) / Utils.safe_force coeff)) in
      let cell = if cells = 1 then "cell" else "cells" in
      let minimum = if partial then "at least " else "" in
      [%string
        "Two draws take their bits from the same blocks. The shared counter is fixed at \
         %{settled}. This draw needs %{minimum}%{cells#Int} %{cell} (%{needed}). \
         %{match_draw_block_counts} (%{message})"]
  | _ -> message

let draw_peer env vars =
  match List.find_map vars ~f:(Map.find env.draw_counters) with
  | None -> None
  | Some (counter, coeff) -> (
      match Map.find env.counter_sources counter with
      | Some { rows = Some rows; _ }
        when not (List.exists vars ~f:(List.mem rows ~equal:equal_row_var)) ->
          Option.map (get_dim_val env counter) ~f:(fun blocks -> (blocks, coeff))
      | _ -> None)

let total_elems_divide ?draw ?(partial = false) t d =
  if d <= 0 then raise @@ Shape_error ([%string "Division by non-positive number: %{d#Int}"], [])
  else
    match t with
    | Num_elems n ->
        if n % d = 0 then Num_elems (n / d)
        else
          raise
          @@ Shape_error ([%string "Total_elems constraint: %{n#Int} not divisible by %{d#Int}"], [])
    | Range_elems { lo; hi } ->
        let lo' = (lo + d - 1) / d and hi' = hi / d in
        if lo' > hi' then
          raise
          @@ Shape_error
               ( explain_draw_range ~partial draw t d
                   [%string
                     "Total_elems range constraint: no total in %{lo#Int}..%{hi#Int} is a multiple \
                      of %{d#Int}"],
                 [] )
        else Range_elems { lo = lo'; hi = hi' }
    | Strided_var sv -> Strided_var { sv with denom = sv.denom * d }

(* Solve [coeff * var / denom = n] for [var]: exact division normally, ceiling division under
   [round_up]. Returns [None] when the exact division does not divide evenly (the caller reports the
   mismatch), or when the round-up solution would be non-positive. *)
let solve_strided_var ~coeff_val ~denom ~round_up n =
  let num = n * denom in
  if round_up then if num <= 0 then None else Some ((num + coeff_val - 1) / coeff_val)
  else if num % coeff_val = 0 then Some (num / coeff_val)
  else None

let total_elems_known_zero = function
  | Num_elems n -> n <= 0
  | Range_elems { hi; _ } -> hi <= 0
  | Strided_var { coeff; denom; _ } -> (
      denom <= 0 || match coeff.value with `Callback _ -> false | `Value v -> v <= 0)

(* Helper to remove a dimension variable from a list *)
let remove_var v vars = Utils.remove_elem ~equal:equal_dim_var v vars

(* The numerator of an exact [Strided_var] over a product that holds its own variable: [(coeff * v /
   denom) / (v * rest) = (coeff / denom) / rest]. The variable cancels, so it stays free, and what
   the constraint still states is that [rest]'s product is [coeff / denom] (a row tied by product to
   a dimension and holding that dimension: gh-ocannl-1960). [can_force] says whether the coefficient
   may be read yet. A round-up total does not cancel: it fixes [v] only up to the slack window. *)
let cancel_strided_var ~can_force ~error_trace numerator vars =
  match numerator with
  | Strided_var { coeff; var; denom; round_up = false }
    when can_force coeff && List.mem vars var ~equal:equal_dim_var ->
      let coeff = Utils.safe_force coeff in
      if coeff % denom = 0 then (Num_elems (coeff / denom), remove_var var vars)
      else
        raise
        @@ Shape_error
             ( [%string
                 "Total_elems constraint failed: the dimension cancels, leaving a fractional \
                  %{coeff#Int}/%{denom#Int} elements"],
               error_trace )
  | _ -> (numerator, vars)

let dim_conjunction constr1 constr2 =
  match (constr1, constr2) with
  | Unconstrained_dim, _ -> constr2
  | _, Unconstrained_dim -> constr1
  | At_least_dim { d_min = d1; sites = s1 }, At_least_dim { d_min = d2; sites = s2 } ->
      (* Every site bounds the axis from below, so all of them stay named. *)
      At_least_dim
        {
          d_min = Int.max d1 d2;
          sites = List.dedup_and_sort ~compare:compare_fixed_index_site (s1 @ s2);
        }

let rec collect_dim_factors (known, vars) = function
  | Dim { d; _ } -> Some (d * known, vars)
  | Var v -> Some (known, v :: vars)
  | Affine { stride; over; conv = Some { use_padding = true; _ } | None; stride_offset = _ } ->
      Option.map
        (collect_dim_factors (known, vars) over)
        ~f:(fun (known, vars) -> (known * stride, vars))
  | Concat dims -> (
      match
        List.filter (flatten_concat dims) ~f:(function Dim { d = 0; _ } -> false | _ -> true)
      with
      | [] -> Some (0, vars)
      | [ single ] -> collect_dim_factors (known, vars) single
      | _ -> None)
  | _ -> None

let collect_factors dims =
  let f acc d = Result.of_option ~error:() @@ collect_dim_factors acc d in
  Result.ok @@ List.fold_result dims ~init:(1, []) ~f

let known_dims_product dims = match collect_factors dims with Some (_, []) -> true | _ -> false

let elems_mismatch n1 n2 =
  raise
  @@ Shape_error
       ( [%string
           "Total_elems constraint conflict: %{total_elems_to_string n1} vs. \
            %{total_elems_to_string n2}"],
         [] )

let conjoin_same_divisor ~origin ~late ~n1 ~ka1 ~n2 ~divided_by ~ka2 =
  (* Only keep the identity-reshape preference if both sources agree on it, and preserve the stored
     side's divisor-list ordering. *)
  let kept numerator = Total_elems { numerator; divided_by; keep_axis = ka1 && ka2 } in
  match (n1, n2) with
  | n1, n2 when [%equal: total_elems] n1 n2 -> Some ([], kept n2)
  | Num_elems _, Num_elems _ ->
      (* Both are solved and different - this is a mismatch *)
      elems_mismatch n1 n2
  | Num_elems n, Range_elems { lo; hi } | Range_elems { lo; hi }, Num_elems n ->
      (* The exact total must fall within the slack window; keep the exact side. *)
      if lo <= n && n <= hi then Some ([], kept (Num_elems n)) else elems_mismatch n1 n2
  | Range_elems { lo = lo1; hi = hi1 }, Range_elems { lo = lo2; hi = hi2 } ->
      let lo = Int.max lo1 lo2 and hi = Int.min hi1 hi2 in
      if lo <= hi then Some ([], kept (Range_elems { lo; hi })) else elems_mismatch n1 n2
  | Range_elems _, Strided_var _ | Strided_var _, Range_elems _ ->
      (* Cannot arise from user specs; wait for one side to close. *)
      None
  | Num_elems n, Strided_var { coeff; var; denom; round_up }
  | Strided_var { coeff; var; denom; round_up }, Num_elems n
    when late -> (
      (* One is solved, one is not - we can derive an equation *)
      let coeff_val = Utils.safe_force coeff in
      (* The actual value represented is coeff * var / denom = n *)
      (* So var = n * denom / coeff (rounded up for a round-up constraint) *)
      match solve_strided_var ~coeff_val ~denom ~round_up n with
      | Some d ->
          (* Under round-up the solved [var] no longer determines the total exactly, so keep
             [Num_elems n]. In the exact case keep [n1] with combined [keep_axis] and [divided_by]
             so indexed substitution preserves the existing next-pass [Reapply] timing when [var]
             solves (gh-ocannl-2947). *)
          let retained = if round_up then kept (Num_elems n) else kept n1 in
          Some ([ Dim_eq { d1 = Var var; d2 = get_default_dim ~d (); origin } ], retained)
      | None ->
          (* n * denom is not divisible by coeff - this is a mismatch *)
          elems_mismatch n1 n2)
  | Strided_var { round_up = true; _ }, Strided_var _
  | Strided_var _, Strided_var { round_up = true; _ } ->
      (* Round-up constraints only relate the variable to the total by an inequality window;
         deriving exact equations between two strided variables is unsound here. Cannot arise from
         user specs; stay conservative and wait for the totals to close. *)
      None
  | ( Strided_var { coeff = c1; var = v1; denom = d1; round_up = false },
      Strided_var { coeff = c2; var = v2; denom = d2; round_up = false } )
    when late ->
      if equal_dim_var v1 v2 then
        (* Same variable but different coefficients/denominators - check if they're equal *)
        let val1 = Utils.safe_force c1 * d2 and val2 = Utils.safe_force c2 * d1 in
        if val1 <> val2 then elems_mismatch n1 n2 else Some ([], kept n2)
      else
        (* Different variables: c1 * v1 / d1 = c2 * v2 / d2, i.e. lhs * v1 = rhs * v2. *)
        let c1_val = Utils.safe_force c1 in
        let c2_val = Utils.safe_force c2 in
        let lhs = c1_val * d2 in
        let rhs = c2_val * d1 in
        let scale_eq ~scaled ~stride ~base =
          Dim_eq
            {
              d1 = Var scaled;
              d2 = Affine { stride; over = Var base; conv = None; stride_offset = 0 };
              origin;
            }
        in
        if lhs = rhs then Some ([ Dim_eq { d1 = Var v1; d2 = Var v2; origin } ], kept n2)
        else if lhs % rhs = 0 then
          (* lhs = k * rhs gives k * v1 = v2; keep [n1] so the stored total tracks the free [v1]
             rather than [v2] once [v2] solves to [Affine]. *)
          Some ([ scale_eq ~scaled:v2 ~stride:(lhs / rhs) ~base:v1 ], kept n1)
        else if rhs % lhs = 0 then
          (* rhs = k * lhs gives v1 = k * v2; keep [n2] so the stored total tracks the free [v2]
             rather than [v1] once [v1] solves to [Affine]. *)
          Some ([ scale_eq ~scaled:v1 ~stride:(rhs / lhs) ~base:v2 ], kept n2)
        else
          (* Neither divides the other - we can't make progress *)
          (* Keep both constraints - this will be resolved later *)
          None
  | _ ->
      (* We don't want to force delayed values - keep both constraints *)
      None

let conjoin_differing_divisor ~prov ~origin ~late ~n1 ~vars1 ~ka1 ~n2 ~vars2 ~ka2 =
  let constr1 = Total_elems { numerator = n1; divided_by = vars1; keep_axis = ka1 } in
  let constr2 = Total_elems { numerator = n2; divided_by = vars2; keep_axis = ka2 } in
  (* Helper function to compute multiset difference *)
  let list_diff l1 l2 = List.fold l2 ~init:l1 ~f:(fun acc x -> remove_var x acc) in
  let vars1_only = list_diff vars1 vars2 in
  let vars2_only = list_diff vars2 vars1 in
  let extras ~keep_constr1 ?v1 ?v2 ~n1_val ~n2_val () =
    (* If we keep constr1, then it has fewer divided_by, i.e. vars1 ⊂ vars2. n1 / (product of vars1)
       = n2 / (product of vars2) Since vars1 ⊂ vars2, we have vars2 = vars1 ∪ vars2_only So: n1 /
       (product of vars1) = n2 / (product of vars1 × product of vars2_only) Thus: n1 = n2 / (product
       of vars2_only) Which means: product of vars2_only = n2 / n1 *)
    let extra_var = Option.to_list @@ if keep_constr1 then v1 else v2 in
    let num_var = if keep_constr1 then v2 else v1 in
    let diff_vars = extra_var @ if keep_constr1 then vars2_only else vars1_only in
    let n_big = if keep_constr1 then n2_val else n1_val in
    let n_small = if keep_constr1 then n1_val else n2_val in
    if n_small = 0 then raise @@ Shape_error ([%string "Division by zero in constraint solving"], [])
    else if n_big % n_small <> 0 then
      raise
      @@ Shape_error
           ([%string "Total_elems constraint: %{n_big#Int} not divisible by %{n_small#Int}"], [])
    else
      let quotient = n_big / n_small in
      if List.is_empty diff_vars then (
        (* No difference in variables but different numerators - this is a mismatch *)
        match num_var with
        | None -> elems_mismatch n1 n2
        | Some v ->
            if quotient <= 0 then elems_mismatch n1 n2;
            [ Dim_eq { d1 = Var v; d2 = get_default_dim ~d:quotient (); origin } ])
      else if quotient <= 0 && Option.is_none num_var then elems_mismatch n1 n2
      else if quotient = 1 && Option.is_none num_var then
        (* The difference variables must all be 1 *)
        unit_quotients ~site:42 ~origin diff_vars
      else
        (* The product of difference variables equals the quotient *)
        let r =
          {
            beg_dims = [];
            dims = List.map diff_vars ~f:(fun v -> Var v);
            bcast = Broadcastable;
            prov;
          }
        in
        let numerator =
          match num_var with
          | None -> Num_elems quotient
          | Some var ->
              let coeff = Utils.{ value = `Value n_big; unique_id = Int.to_string n_big } in
              Strided_var { coeff; var; denom = n_small; round_up = false }
        in
        [
          Rows_constr
            {
              r = One_row r;
              constr = Total_elems { numerator; divided_by = []; keep_axis = false };
              origin;
            };
        ]
  in
  let lazy_extras ~keep_constr1 ~num_var ?(extra_var = []) ~coeff ~denom ~round_up () =
    (* If we keep constr1, then it has fewer divided_by, i.e. vars1 ⊂ vars2. n1 / (product of vars1)
       = n2 / (product of vars2) Since vars1 ⊂ vars2, we have vars2 = vars1 ∪ vars2_only So: n1 /
       (product of vars1) = n2 / (product of vars1 × product of vars2_only) Thus: n1 = n2 / (product
       of vars2_only) Which means: product of vars2_only = n2 / n1 *)
    let diff_vars = extra_var @ if keep_constr1 then vars2_only else vars1_only in
    (* The product of difference variables equals the quotient *)
    let r =
      { beg_dims = []; dims = List.map diff_vars ~f:(fun v -> Var v); bcast = Broadcastable; prov }
    in
    let constr =
      Total_elems
        {
          (* Propagating [round_up] is sound: the derived relation [product(diff_vars) = coeff *
             num_var / denom] inherits the same inequality window. *)
          numerator = Strided_var { coeff; var = num_var; denom; round_up };
          divided_by = [];
          keep_axis = false;
        }
    in
    [ Rows_constr { r = One_row r; constr; origin } ]
  in
  let extras ~keep_constr1 : _ option =
    match (n1, n2) with
    | Num_elems n1_val, Num_elems n2_val -> Some (extras ~keep_constr1 ~n1_val ~n2_val ())
    | ( Strided_var { coeff = c1; var = v1; denom = d1; round_up = false },
        Strided_var { coeff = c2; var = v2; denom = d2; round_up = false } )
      when equal_dim_var v1 v2 ->
        (* c1*v1/d1 = c2*v2/d2, and v1 = v2, so c1/d1 = c2/d2 *)
        if late then
          Some
            (extras ~keep_constr1
               ~n1_val:(Utils.safe_force c1 * d2)
               ~n2_val:(Utils.safe_force c2 * d1)
               ())
        else None
    | Strided_var { coeff = c1; var = v1; denom = d1; round_up }, Num_elems n2_val ->
        (* v1 from the numerator joins vars from the denominator. *)
        (* c1*v1/d1 = n2_val, so c1 = n2_val*d1/v1 *)
        if late && not round_up then
          Some (extras ~keep_constr1 ~v1 ~n1_val:(Utils.safe_force c1) ~n2_val:(n2_val * d1) ())
        else if not keep_constr1 then
          Some (lazy_extras ~keep_constr1 ~num_var:v1 ~coeff:c1 ~denom:(n2_val * d1) ~round_up ())
        else None
    | Num_elems n1_val, Strided_var { coeff = c2; var = v2; denom = d2; round_up } ->
        if late && not round_up then
          Some (extras ~keep_constr1 ~v2 ~n1_val:(n1_val * d2) ~n2_val:(Utils.safe_force c2) ())
        else if keep_constr1 then
          Some (lazy_extras ~keep_constr1 ~num_var:v2 ~coeff:c2 ~denom:(n1_val * d2) ~round_up ())
        else None
    | ( Strided_var { coeff = c1; var = v1; denom = d1; round_up = false },
        Strided_var { coeff = c2; var = v2; denom = d2; round_up = false } ) ->
        if late then
          Some
            (extras ~keep_constr1 ~v1 ~v2
               ~n1_val:(Utils.safe_force c1 * d2)
               ~n2_val:(Utils.safe_force c2 * d1)
               ())
        else None
    | Strided_var { round_up = true; _ }, Strided_var _
    | Strided_var _, Strided_var { round_up = true; _ } ->
        (* Exact cross-variable derivations are unsound under a round-up window; cannot arise from
           user specs. Wait for the totals to close. *)
        None
    | Range_elems _, _ | _, Range_elems _ ->
        (* Slack windows with differing [divided_by]: conservative, wait. *)
        None
  in
  if List.is_empty vars2_only then
    Option.map ~f:(fun x -> (x, constr2)) (extras ~keep_constr1:false)
  else if List.is_empty vars1_only then
    Option.map ~f:(fun x -> (x, constr1)) (extras ~keep_constr1:true)
  else None

let conjoin_total_exact ~origin ~late ~numerator ~divided_by dims =
  match collect_factors dims with
  | None -> None (* Give up on complex cases *)
  | Some (known_product, vars) -> (
      match numerator with
      | Num_elems n ->
          if n <= 0 then
            raise @@ Shape_error ([%string "Invalid Total_elems numerator: %{n#Int}"], [])
          else if known_product = 0 then
            raise @@ Shape_error ("Exact constraint has zero dimension", [])
          else if n % known_product <> 0 then
            raise
            @@ Shape_error
                 ( [%string
                     "Total_elems numerator %{n#Int} not divisible by Exact dimensions product \
                      %{known_product#Int}"],
                   [] )
          else
            let reminder = n / known_product in
            if reminder = 1 then
              (* reminder is 1: equate all variables on both sides to 1 *)
              let claims =
                let deduction = next_deduction () in
                List.map divided_by ~f:(unit_quotient ~site:43 ~deduction ~origin)
                @ List.map vars ~f:(unit_quotient ~site:44 ~deduction ~origin)
              in
              Some (claims, Exact dims)
            else if List.is_empty divided_by && List.length vars = 1 && reminder > 0 then
              (* divided_by is empty and there is only one dim variable in Exact dims *)
              let v = List.hd_exn vars in
              Some
                ([ Dim_eq { d1 = Var v; d2 = get_default_dim ~d:reminder (); origin } ], Exact dims)
            else if List.is_empty vars && List.length divided_by = 1 && reminder > 0 then
              (* Exact dims contain only known dimensions and divided_by has exactly one variable *)
              let v = List.hd_exn divided_by in
              Some
                ([ Dim_eq { d1 = Var v; d2 = get_default_dim ~d:reminder (); origin } ], Exact dims)
            else None
      | Range_elems { lo; hi } ->
          if known_product = 0 then raise @@ Shape_error ("Exact constraint has zero dimension", [])
          else if List.is_empty vars && List.is_empty divided_by then
            if lo <= known_product && known_product <= hi then Some ([], Exact dims)
            else elems_mismatch numerator (Num_elems known_product)
          else None
      | Strided_var { coeff; var; denom; round_up } ->
          if known_product = 0 then raise @@ Shape_error ("Exact constraint has zero dimension", [])
          else if late && List.is_empty vars && List.is_empty divided_by then
            (* Exact dims contain only known dimensions and divided_by is empty *)
            (* coeff * var / denom = known_product, so var = known_product * denom / coeff (rounded
               up for a round-up constraint) *)
            let coeff_val = Utils.safe_force coeff in
            match solve_strided_var ~coeff_val ~denom ~round_up known_product with
            | Some d ->
                Some ([ Dim_eq { d1 = Var var; d2 = get_default_dim ~d (); origin } ], Exact dims)
            | None -> elems_mismatch numerator (Num_elems known_product)
          else if round_up then
            (* Remaining derivations assume the exact relation; conservative under round-up. *)
            None
          else if
            late
            && List.mem vars var ~equal:equal_dim_var
            && List.is_empty divided_by
            && List.length vars = 1
          then
            (* Simple case: (coeff * var / denom) = known_product * var, trivially satisfied if
               coeff = denom *)
            if Utils.safe_force coeff = denom * known_product then Some ([], Exact dims)
            else
              raise
              @@ Shape_error
                   ( [%string
                       "Total_elems vs. exact dims mismatch: %{Utils.safe_force coeff#Int} * \
                        %{var#Dim_var} / %{denom#Int} = %{known_product#Int} * %{var#Dim_var}"],
                     [ Dim_mismatch dims ] )
          else if late && List.is_empty divided_by && List.length vars = 1 then
            (* Handle case: length vars = 1 and it's not equal var from Strided_var (while
               divided_by is empty), derive the coefficient between the two *)
            let single_var = List.hd_exn vars in
            let coeff_val = Utils.safe_force coeff in
            (* coeff * var / denom = known_product * single_var *)
            (* So: var = (known_product * denom / coeff) * single_var *)
            if known_product * denom % coeff_val = 0 then
              let coefficient = known_product * denom / coeff_val in
              if coefficient = 1 then
                (* Simple equality *)
                Some ([ Dim_eq { d1 = Var var; d2 = Var single_var; origin } ], Exact dims)
              else if coefficient > 1 then
                (* Use Affine with stride and no convolution *)
                Some
                  ( [
                      Dim_eq
                        {
                          d1 = Var var;
                          d2 =
                            Affine
                              {
                                stride = coefficient;
                                over = Var single_var;
                                conv = None;
                                stride_offset = 0;
                              };
                          origin;
                        };
                    ],
                    Exact dims )
              else
                (* coefficient <= 0, which is invalid *)
                elems_mismatch numerator (Num_elems known_product)
            else
              (* Not divisible, mismatch *)
              elems_mismatch numerator (Num_elems known_product)
          else None)

let rec row_conjunction ~prov ~origin stage constr1 constr2 =
  let late = is_stage2_up stage in
  let cancel_and_conjoin n1 vars1 other =
    (* Variable appears in both numerator and denominator, they cancel out. *)
    let numerator, divided_by =
      cancel_strided_var ~can_force:(fun _ -> true) ~error_trace:[] n1 vars1
    in
    row_conjunction ~prov ~origin stage
      (Total_elems { numerator; divided_by; keep_axis = false })
      other
  in
  match (constr1, constr2) with
  | _ when [%equal: row_constraint] constr1 constr2 -> Some ([], constr2)
  | Unconstrained, _ -> Some ([], constr2)
  | _, Unconstrained -> Some ([], constr1)
  | ( Total_elems { numerator = n1; divided_by = vars1; keep_axis = ka1 },
      Total_elems { numerator = n2; divided_by = vars2; keep_axis = ka2 } )
    when [%equal: dim_var list]
           (List.sort ~compare:compare_dim_var vars1)
           (List.sort ~compare:compare_dim_var vars2) ->
      conjoin_same_divisor ~origin ~late ~n1 ~ka1 ~n2 ~divided_by:vars2 ~ka2
  | ( Total_elems
        { numerator = Strided_var { var = v1; round_up = false; _ } as n1; divided_by = vars1; _ },
      other )
    when List.mem vars1 v1 ~equal:equal_dim_var && late ->
      cancel_and_conjoin n1 vars1 other
  | ( other,
      Total_elems
        { numerator = Strided_var { var = v1; round_up = false; _ } as n1; divided_by = vars1; _ } )
    when List.mem vars1 v1 ~equal:equal_dim_var && late ->
      cancel_and_conjoin n1 vars1 other
  | ( Total_elems { numerator = n1; divided_by = vars1; keep_axis = ka1 },
      Total_elems { numerator = n2; divided_by = vars2; keep_axis = ka2 } ) ->
      conjoin_differing_divisor ~prov ~origin ~late ~n1 ~vars1 ~ka1 ~n2 ~vars2 ~ka2
  | Exact dims1, Exact dims2 ->
      if List.length dims1 <> List.length dims2 then
        raise
        @@ Shape_error
             ( "Exact row constraint length mismatch",
               [
                 Row_mismatch
                   [
                     { beg_dims = []; dims = dims1; bcast = Broadcastable; prov };
                     { beg_dims = []; dims = dims2; bcast = Broadcastable; prov };
                   ];
               ] )
      else
        let eqs = List.map2_exn dims1 dims2 ~f:(fun d1 d2 -> Dim_eq { d1; d2; origin }) in
        Some (eqs, constr1)
  | Total_elems { numerator; divided_by; _ }, Exact dims
  | Exact dims, Total_elems { numerator; divided_by; _ } ->
      conjoin_total_exact ~origin ~late ~numerator ~divided_by dims

let%track5_sexp apply_dim_constraint ~(source : source) ~(stage : stage) (dim : dim)
    (constr : dim_constraint) env : constraint_ list * dim_constraint =
  let (_ : stage) = stage in
  let extras, constr =
    match (dim, constr) with
    | Dim { d; _ }, At_least_dim { d_min; _ } ->
        if d < d_min then
          raise
          @@ Shape_error
               ( "At_least_dim constraint failed, expected " ^ Int.to_string d_min,
                 [ Dim_mismatch [ dim ] ] )
        else ([], constr)
    | Var v, _ -> (
        match find_dim env.dim_env v with
        | None -> ([], constr)
        | Some (Solved_dim _) -> assert false
        | Some (Bounds_dim bounds) -> (
            match (source, constr) with
            (* If source is [Res], then [constr] (target) is [Opnd]. *)
            | Res, (Unconstrained_dim | At_least_dim { d_min = 1; _ }) -> ([], constr)
            | _ -> ([], dim_conjunction constr bounds.constr)))
    | Sym s, At_least_dim { d_min; _ } ->
        (* The materialized extent of a symbolic dimension is its declared range. *)
        if sym_dim_extent_exn s < d_min then
          raise
          @@ Shape_error
               ( "At_least_dim constraint failed, expected " ^ Int.to_string d_min,
                 [ Dim_mismatch [ dim ] ] )
        else ([], constr)
    | (Concat _ | Affine _ | Window_pair_offset _), At_least_dim { d_min; _ } -> (
        if
          (* For composite axes ([Concat] and [Affine]), the minimum applies to the whole extent:
             check immediately once [solved_extent_of_dim] knows the extent (including rigid
             symbolic components), and otherwise retain [constr] unchanged so [unify_dim] and
             [Dim_constr] in [solve_inequalities] keep the original whole-extent minimum pending
             until all components and window kernels solve (gh-ocannl-2916). *)
          d_min <= 0
        then ([], Unconstrained_dim)
        else
          match solved_extent_of_dim ~check_valid_window:true dim with
          | Some d ->
              if d < d_min then
                raise
                @@ Shape_error
                     ( "At_least_dim constraint failed, expected " ^ Int.to_string d_min,
                       [ Dim_mismatch [ dim ] ] )
              else ([], constr)
          | None -> ([], constr))
    | _, Unconstrained_dim -> ([], constr)
  in
  (extras, constr)

exception Given_up

(* Mark variables in Total_elems constraints to prevent premature guessing. When a Total_elems has
   Strided_var { var; _ } in numerator and divided_by list, we mark var with has_uniq_constr_unless
   = Some divided_by. This prevents var from being guessed to 1 unless at least one divided_by
   variable is also prevented. *)
let mark_total_elems_vars (constr : row_constraint) env : environment =
  match constr with
  | Total_elems { numerator = Strided_var { var; _ }; divided_by; _ } ->
      add_dim_uniq_constr_unless env ~key:var (Set.of_list (module Dim_var) divided_by)
  | _ -> env

let rec dim_contains_sym = function
  | Sym _ -> true
  | Dim _ | Var _ -> false
  | Affine { over; conv = None; _ } -> dim_contains_sym over
  | Affine { over; conv = Some { kernel; _ }; _ } ->
      dim_contains_sym over || dim_contains_sym kernel
  | Window_pair_offset { over; _ } -> dim_contains_sym over
  | Concat dims -> List.exists dims ~f:dim_contains_sym

(* gh-490 v1: symbolic dimensions do not participate in total-elements arithmetic; fail fast instead
   of silently dropping (or forever deferring) the constraint. *)
let fail_if_total_elems_over_sym (dims : dim list) =
  match List.find dims ~f:dim_contains_sym with
  | Some d ->
      raise
      @@ Shape_error
           ( "Total_elems constraints are not supported with symbolic dimensions",
             [ Dim_mismatch [ d ] ] )
  | None -> ()

(** The constraint [constr] on a row [{ beg_dims; ..v..; dims }] reduced to one on [v] alone, with
    the pairs the reduction consumes. A [Total_elems] divides out the flanks' product and loses
    nothing. An [Exact] drops the dims its flanks take, so it returns them paired: each flank axis
    (second) equals the exact dim at its position (first) (gh-ocannl-2633). A caller that stores or
    closes [v] with the reduced constraint equates the pairs ({!flank_equations}), or a flank that
    disagrees with the dim it consumes is never compared with it. *)
let reduce_row_constraint ?draw (constr : row_constraint) ~(beg_dims : dim list) ~(dims : dim list)
    : row_constraint * (dim * dim) list =
  match constr with
  | Unconstrained -> (Unconstrained, [])
  | Total_elems { numerator; divided_by; keep_axis } ->
      fail_if_total_elems_over_sym (beg_dims @ dims);
      let d, vars =
        match collect_factors (beg_dims @ dims) with
        | Some (d, vars) -> (d, vars)
        | None -> raise Given_up
      in
      (* Consuming any axes, even dim-1 ones, means the constrained rows received other shape
         information: reset the identity-reshape preference. *)
      let keep_axis = keep_axis && List.is_empty beg_dims && List.is_empty dims in
      (* The consumed variables join [divided_by] even when they are already there: it is a
         multiset, so for [n / w] over [w, ..r..] the rest holds [n / (w * w)] (gh-ocannl-2034). *)
      let draw = if List.is_empty vars && List.is_empty divided_by then draw else None in
      let numerator = total_elems_divide ?draw ~partial:true numerator d in
      if total_elems_known_zero numerator then
        raise
        @@ Shape_error
             ( "reduce_row_constraint: Total_elems constraint failed, shape is too big",
               [ Dim_mismatch (beg_dims @ dims) ] )
      else (Total_elems { numerator; divided_by = divided_by @ vars; keep_axis }, [])
  | Exact exact_dims ->
      let beg_len = List.length beg_dims in
      let dims_len = List.length dims in
      let row_len = beg_len + dims_len in
      let exact_len = List.length exact_dims in
      if row_len > exact_len then
        raise
        @@ Shape_error
             ( [%string
                 "reduce_row_constraint: Exact constraint failed, the open row has at least \
                  %{row_len#Int} axes but the constraint has %{exact_len#Int} axes"],
               [ Dim_mismatch (beg_dims @ dims) ] )
      else
        let mid_len = exact_len - beg_len - dims_len in
        let flank_pairs =
          List.zip_exn (List.take exact_dims beg_len) beg_dims
          @ List.zip_exn (List.drop exact_dims (beg_len + mid_len)) dims
        in
        (Exact (List.take (List.drop exact_dims beg_len) mid_len), flank_pairs)

(* The equations of each flank axis with the exact dim it consumes. They are strict, as the
   closed-row and equal-rank arms pair an [Exact]'s dims: a data extent is a solved dimension whose
   [default] tag is an atom (docs/shape_inference.md, "Three kinds of labels"). A total's unit
   quotient over the same axis is a held size claim ([unit_quotient]), so it takes this basis
   whichever comes first (gh-ocannl-2677). *)
let flank_equations ~origin flank_pairs =
  List.map flank_pairs ~f:(fun (exact, flank) -> Dim_eq { d1 = exact; d2 = flank; origin })

let prov_has_kind kind prov =
  List.exists prov ~f:(fun (origin : provenance_origin) -> equal_kind origin.kind kind)

let row_of_var v prov = { beg_dims = []; dims = []; bcast = Row_var v; prov }

(* The equation closing the row variable [v] to no axes. *)
let close_row_var_empty ~origin v prov =
  Row_eq
    {
      r1 = row_of_var v prov;
      r2 = { beg_dims = []; dims = []; bcast = Broadcastable; prov };
      origin;
    }

let unsolved_constraints env =
  let dims = dim_bindings env.dim_env in
  let rows = row_bindings env.row_env in
  let dims =
    List.filter_map dims ~f:(fun (var, entry) ->
        match entry with
        | Solved_dim _ -> None
        | Bounds_dim { constr = Unconstrained_dim; _ } -> None
        | Bounds_dim { constr; origin; _ } -> Some (Dim_constr { d = Var var; constr; origin }))
  in
  let rows =
    List.filter_map rows ~f:(fun (var, entry) ->
        match entry with
        | Solved_row _ -> None
        | Bounds_row { constr = Unconstrained; _ } -> None
        | Bounds_row { constr; origin; _ } ->
            Some (Rows_constr { r = One_row (row_of_var var []); constr; origin }))
  in
  dims @ rows

let check_empty_row ~origin r =
  if not (List.is_empty r.dims) then
    raise @@ Shape_error ("check_empty_row: row is not empty", [ Row_mismatch [ r ] ]);
  match r.bcast with
  | Broadcastable ->
      if List.is_empty r.beg_dims then []
      else
        raise @@ Shape_error ("check_empty_row: row is not empty (beg_dims)", [ Row_mismatch [ r ] ])
  | Row_var v ->
      if List.is_empty r.beg_dims then [ close_row_var_empty ~origin v r.prov ]
      else raise @@ Shape_error ("check_empty_row: row is not empty", [ Row_mismatch [ r ] ])

(* What the dimension solution [v := value] emits for a bounds entry it visits, read from the entry
   before the visit and the links the visit took out ({!visit_dims_for_dim}). *)
let s_dim_one_entry_emissions v ~value (in_ : dim_entry) { had_res; res; had_opnd; opnd } =
  (* Every entry of the environment passes here at each dimension solution: build the provenance
     only for an entry that yields an inequality (gh-ocannl-1802). *)
  let from_ = lazy ([%sexp_of: dim_var * dim_entry] (v, drop_origin in_)) in
  match in_ with
  | Solved_dim _ -> []
  | Bounds_dim { glb; origin; _ } ->
      let ineqs0 =
        match (had_opnd, glb) with
        | true, Some glb ->
            [ Dim_ineq { res = glb; opnd = value; from_ = Lazy.force from_; origin } ]
        | _ -> []
      in
      let ineqs1 =
        if not had_opnd then []
        else
          List.map res ~f:(fun res ->
              Dim_ineq { res = Var res; opnd = value; from_ = Lazy.force from_; origin })
      in
      let ineqs2 =
        if not had_res then []
        else
          List.map opnd ~f:(fun opnd ->
              Dim_ineq { res = value; opnd = Var opnd; from_ = Lazy.force from_; origin })
      in
      ineqs0 @ ineqs1 @ ineqs2

let s_dim_one_in_row v ~value in_ =
  {
    in_ with
    beg_dims = List.map in_.beg_dims ~f:(fun in_ -> s_dim_one v ~value ~in_);
    dims = List.map in_.dims ~f:(fun in_ -> s_dim_one v ~value ~in_);
  }

type row_constr_subst_action =
  | Keep
  | Reapply
  | Evict_to_flank of { numerator : total_elems; dims : dim list }

(* The substituted constraint, and how a dimension solution should follow up on a stored bounds
   entry ({!s_dim_one_in_bounds_constr}): [Keep] leaves it as-is, [Reapply] re-emits it on the bare
   row variable (when a divisor factored or a [Strided_var] counter changed), and [Evict_to_flank]
   hands an unfactorable substituted divisor list back to a whole-row [Rows_constr] so the existing
   [Given_up] retention path (gh-ocannl-2127) keeps it alive until the composite parts resolve. *)
let subst_row_constraint_impl ~subst_in_dim ~get_dim_val stage constr :
    row_constraint * row_constr_subst_action =
  let subst_total_elems_divided_by numerator divided_by ~keep_axis =
    let substituted_divided_by = List.map divided_by ~f:(fun v -> subst_in_dim (Var v)) in
    fail_if_total_elems_over_sym substituted_divided_by;
    let untouched =
      List.for_all2_exn divided_by substituted_divided_by ~f:(fun v d -> equal_dim (Var v) d)
    in
    match collect_factors substituted_divided_by with
    (* A solution that reaches no divisor says nothing new: reapplying here made every such row
       re-emit at every dimension solution (gh-ocannl-1977). *)
    | _ when untouched -> (Total_elems { numerator; divided_by; keep_axis }, Keep)
    | Some (known_product, residual_vars) ->
        ( Total_elems
            {
              numerator = total_elems_divide numerator known_product;
              divided_by = List.rev residual_vars;
              keep_axis;
            },
          Reapply )
    | None ->
        (* A divisor substituted to a non-factorable composite (e.g. an open [Concat] or unpadded
           [Affine]) cannot stay in [divided_by] without losing its revisit when the composite's
           parts solve: preserve the constraint for [subst_row_constraint] callers, and tell
           [s_dim_one_in_bounds_constr] to evict it onto a whole-row [Rows_constr] flank
           (gh-ocannl-2930). *)
        ( Total_elems { numerator; divided_by; keep_axis },
          Evict_to_flank { numerator; dims = substituted_divided_by } )
  in
  let reapply_unless_evict (constr, action) =
    match action with Evict_to_flank _ -> (constr, action) | Keep | Reapply -> (constr, Reapply)
  in
  match constr with
  | Total_elems { numerator = Strided_var { coeff; var; denom; round_up }; divided_by; keep_axis }
    when is_stage2_up stage && Option.is_some (get_dim_val var) ->
      let dim = Option.value_exn (get_dim_val var) in
      let coeff_val = Utils.safe_force coeff in
      let tot = coeff_val * dim in
      let res =
        if round_up then
          (* The solved variable determines the total only up to the slack window [coeff*(var-1) <
             total*denom <= coeff*var]; an otherwise-unconstrained total defaults to [hi] (all
             blocks fully consumed) at late stages. *)
          subst_total_elems_divided_by
            (packed_range ~coeff:coeff_val ~blocks:dim ~denom)
            divided_by ~keep_axis
        else if tot % denom = 0 then
          subst_total_elems_divided_by (Num_elems (tot / denom)) divided_by ~keep_axis
        else
          raise
          @@ Shape_error
               ( [%string
                   "Total_elems constraint: shape cannot be strided, %{tot#Int} not divisible by \
                    %{denom#Int}"],
                 [ Rows_constr_failed { constr } ] )
      in
      reapply_unless_evict res
  | Total_elems { numerator = Strided_var { var; _ } as numerator; divided_by; keep_axis }
    when match subst_in_dim (Var var) with
         | Affine _ | Window_pair_offset _ -> true
         | Concat dims -> Option.is_none (zero_padded_var_of_concat dims)
         | _ -> false ->
      (* The tie's variable is solved to a window or a concatenation whose extent the substitution
         left open (a part unsolved, or [keep_affine] keeping the parts): one variable times a
         coefficient cannot carry it. The numerator keeps the solved variable, as the stage-1 [Dim]
         arm below does, and only the divisors are substituted: every later application substitutes
         through the environment, which sums a concrete extent into a [Dim]; and a closed row's
         total reaches the variable as an equation, which its solution carries to the parts
         (gh-ocannl-2086). A zero-padded single-variable [Concat [Var v'; 0]] has extent [v'], so
         the numerical [Strided_var] rewrites to [v'] below and keeps [rows_mentioning_dim] indexed
         on [v'] (gh-ocannl-2948). *)
      subst_total_elems_divided_by numerator divided_by ~keep_axis
  | Total_elems { numerator = Strided_var { coeff; var; denom; round_up }; divided_by; keep_axis }
    when not (equal_dim (Var var) (subst_in_dim (Var var))) -> (
      match subst_in_dim (Var var) with
      | Dim { d; _ } as value when is_stage2_up stage ->
          (* Stage 2+: Replace (coeff * v / denom) with (coeff * d / denom) and substitute
             [divided_by] too, matching the [get_dim_val] arm above. *)
          let coeff_val = Utils.safe_force coeff in
          let new_num = coeff_val * d in
          let res =
            if round_up then
              subst_total_elems_divided_by
                (packed_range ~coeff:coeff_val ~blocks:d ~denom)
                divided_by ~keep_axis
            else if new_num % denom = 0 then
              subst_total_elems_divided_by (Num_elems (new_num / denom)) divided_by ~keep_axis
            else
              raise
              @@ Shape_error
                   ( "s_dim_one_in_row_constr: Total_elems constraint failed: dimension is not \
                      divisible",
                     [ Dim_mismatch [ value ] ] )
          in
          reapply_unless_evict res
      | Dim _ ->
          (* Stage 1: Don't force coeff yet, keep the numerator as-is, but still check [divided_by]
             for an unfactorable composite divisor. *)
          reapply_unless_evict
          @@ subst_total_elems_divided_by
               (Strided_var { coeff; var; denom; round_up })
               divided_by ~keep_axis
      | Var v' ->
          (* Substitute [divided_by] as well: a self-tied row holds [var] in both the numerator and
             [divided_by], so leaving [divided_by] untouched retains the solved [var]. *)
          reapply_unless_evict
          @@ subst_total_elems_divided_by
               (Strided_var { coeff; var = v'; denom; round_up })
               divided_by ~keep_axis
      | Concat dims -> (
          match zero_padded_var_of_concat dims with
          | Some v' ->
              reapply_unless_evict
              @@ subst_total_elems_divided_by
                   (Strided_var { coeff; var = v'; denom; round_up })
                   divided_by ~keep_axis
          | None -> (* The deferring arm above takes non-zero-padded [Concat]. *) assert false)
      | Sym _ as value ->
          (* gh-490 v1: symbolic dimensions do not participate in total-elements arithmetic. *)
          raise
          @@ Shape_error
               ( "Total_elems constraints are not supported with symbolic dimensions",
                 [ Dim_mismatch [ value ] ] )
      | Affine _ | Window_pair_offset _ ->
          (* The deferring arm above takes [Affine] / [Window_pair_offset]. *) assert false)
  | Total_elems { numerator; divided_by; keep_axis } ->
      subst_total_elems_divided_by numerator divided_by ~keep_axis
  | Exact dims ->
      (* The constraint update does not affect its applicability, so we don't need to reapply it. *)
      (Exact (List.map dims ~f:subst_in_dim), Keep)
  | Unconstrained -> (constr, Keep)

let s_dim_one_in_row_constr stage v ~value constr =
  let get_dim_val v' =
    if equal_dim_var v v' then match value with Dim { d; _ } -> Some d | _ -> None else None
  in
  subst_row_constraint_impl
    ~subst_in_dim:(fun in_ -> s_dim_one ~keep_affine:true v ~value ~in_)
    ~get_dim_val stage constr

(* The dimension solution [v := value] in the constraint of [key]'s bounds entry, and what it
   re-emits ({!visit_rows_for_dim}). Re-emitting on a changed divisor or [Strided_var] counter is
   required (gh-ocannl-2858): at Stage 7 [process_shape_row] drops [Shape_row] ([keep = []]) on a
   row whose stored total cannot eliminate yet, so without re-emission a late divisor or counter
   solution leaves the open row permanently unresolved ([row_reapply_emission_order]). When a
   divisor solves to a non-factorable composite, evicting the total onto a whole-row [Rows_constr]
   flank reuses gh-ocannl-2127's [Given_up] retention across incremental solves (gh-ocannl-2930). *)
let s_dim_one_in_bounds_constr stage v ~value ~key ~origin constr :
    row_constraint * constraint_ list =
  match s_dim_one_in_row_constr stage v ~value constr with
  | constr, Keep -> (constr, [])
  | constr, Reapply -> (constr, [ Rows_constr { r = One_row (row_of_var key []); constr; origin } ])
  | _, Evict_to_flank { numerator; dims } ->
      ( Unconstrained,
        [
          Rows_constr
            {
              r = One_row { beg_dims = []; dims; bcast = Row_var key; prov = [] };
              constr = Total_elems { numerator; divided_by = []; keep_axis = false };
              origin;
            };
        ] )

let rec close_concrete_concats ~keep_affine dim =
  if keep_affine then dim
  else
    match dim with
    | Dim _ | Sym _ | Var _ -> dim
    | Concat dims ->
        let dims = List.map dims ~f:(close_concrete_concats ~keep_affine) in
        close_concat_if_concrete ~keep_affine (Concat dims)
    | Affine { stride; over; conv; stride_offset } ->
        let over = close_concrete_concats ~keep_affine over in
        let conv =
          Option.map conv ~f:(fun { dilation; kernel; use_padding } ->
              { dilation; kernel = close_concrete_concats ~keep_affine kernel; use_padding })
        in
        Affine { stride; over; conv; stride_offset }
    | Window_pair_offset { stride; over; span } ->
        Window_pair_offset { stride; over = close_concrete_concats ~keep_affine over; span }

(* A concatenated axis of concrete components is a plain axis of their sum whatever brought it
   there: substituting a variable, or a spec with none to substitute ([2^3 =>], gh-ocannl-2019),
   including nested inside an [Affine]'s extent or kernel. Substitute every solved variable purely
   first ([s_dim_one_raw]) and only then validate and fold ([simplify_dim]) so folding never depends
   on variable ID order (gh-ocannl-2950). Under [keep_affine] the parts stay, for the projections to
   index. *)
let subst_dim ?(keep_affine = false) env dim =
  let vars = vars_of_dim dim in
  let dim, changed =
    List.fold (Set.elements vars) ~init:(dim, false) ~f:(fun (acc, changed) v ->
        match find_dim env.dim_env v with
        | Some (Solved_dim d) -> (s_dim_one_raw v ~value:d ~in_:acc, true)
        | _ -> (acc, changed))
  in
  if keep_affine then dim
  else if changed then simplify_dim dim
  else close_concrete_concats ~keep_affine:false dim

(** Substitute [value] for row variable [v] inside [in_], uniformly composing both flanks.

    If [in_]'s middle row variable matches [v], the result is

    [{ beg_dims = in_.beg_dims @ value.beg_dims; dims = value.dims @ in_.dims; bcast = value.bcast
     }]

    which preserves [in_]'s pinned leading flank whether [value] is closed or open. *)
let s_row_one v ~value:{ beg_dims = value_beg; dims = more_dims; bcast; prov = _ } ~in_ =
  match in_ with
  | { beg_dims; dims; bcast = Row_var v2; prov } when equal_row_var v v2 ->
      { beg_dims = beg_dims @ value_beg; dims = more_dims @ dims; bcast; prov }
  | _ -> in_

(* Not session state -- a test's reference switch, set around one call. *)
let transitive_row_emissions = ref false

let with_transitive_row_emissions f =
  let saved = !transitive_row_emissions in
  transitive_row_emissions := true;
  Exn.protect ~f ~finally:(fun () -> transitive_row_emissions := saved)

(* gh-ocannl-2982. Marked row comparisons do not compose: a middle operand can retain a prefix and
   become a result checked against a suffix. At rank zero or one the middle cannot select a
   different axis. *)
let forwardable (r : row) =
  match (r.bcast, r.beg_dims, r.dims) with
  | Broadcastable, ([] | [ _ ]), [] | Broadcastable, [], [ _ ] -> true
  | _ -> false

(* What the row solution [v := value] emits for a bounds entry it visits, read from the entry before
   the visit and the links the visit took out ({!visit_rows_for_row}). *)
let s_row_one_entry_emissions ~(value : row) (in_ : row_entry) { had_res; res; had_opnd; opnd } :
    constraint_ list =
  match in_ with
  | Solved_row _ -> []
  | Bounds_row { glb; origin; _ } ->
      let reference_ineqs =
        if not !transitive_row_emissions then []
        else
          let ineqs0 =
            match (had_opnd, glb) with
            | true, Some glb -> [ Row_ineq { res = glb; opnd = value; origin } ]
            | _ -> []
          in
          let ineqs1 =
            if not had_opnd then []
            else
              List.map res ~f:(fun res ->
                  Row_ineq { res = row_of_var res value.prov; opnd = value; origin })
          in
          ineqs0 @ ineqs1
      in
      let past_the_entry = !transitive_row_emissions || forwardable value in
      let ineqs2 =
        if (not had_res) || not past_the_entry then []
        else
          List.map opnd ~f:(fun opnd ->
              Row_ineq { opnd = row_of_var opnd value.prov; res = value; origin })
      in
      reference_ineqs @ ineqs2

(* The occurs check's refusal (gh-ocannl-2036): [what] names the relation that no finite value of
   the row variable both rows share satisfies, [surplus] by how many axes one side exceeds the
   other. Only an equation gets the einsum hint: an inequality whose result has the surplus is
   satisfiable, and [solve_row_ineq] defers it instead. *)
let self_reference_error ?(equation = true) ~rows ~surplus ~what () =
  let by =
    if surplus > 0 then Printf.sprintf " (%d more, around the same row variable)" surplus else ""
  in
  let hint =
    if equation then
      ". Einsum equates each operand with its slot and does not broadcast it, so one tensor \
       filling two slots that put different numbers of axes around the same ..r.. is refused; to \
       contract a tensor with its own broadcast, pass one side through a pointwise operation (e.g. \
       t *. x)"
    else ""
  in
  Shape_error
    ( "Infinite number of axes by self-reference: " ^ what ^ by
      ^ ", which no finite shape satisfies" ^ hint,
      [ Row_mismatch rows ] )

module Substituted_row : sig
  type t = private row [@@deriving sexp_of]
  (** A row whose [bcast] has been resolved through {!subst_row} (or is [Broadcastable]).

      Boundary: this type witnesses that the row went through {!subst_row} (or carries no [Row_var]
      at all), NOT in which environment. Any caller that writes a [Solved_row] or [Solved_dim] into
      [env] after obtaining a [t] must re-substitute before passing it to {!apply_row_constraint}
      with that newer [env]; {!with_flanks} preserves only the already-substituted [bcast], not dim
      substitution in a later [env]. *)

  type group = Subst_one of t | Subst_two of t * t | Subst_three of t * t * t [@@deriving sexp_of]

  val subst : environment -> row -> t
  (** Runs row substitution in [env] and seals the result. *)

  val subst_group : environment -> row_group -> group
  val map_group : group -> f:(t -> t) -> group
  val group_to_row_group : group -> row_group
  val group_to_list : group -> row list

  val of_closed : beg_dims:dim list -> dims:dim list -> prov:provenance -> t
  (** A closed ([Broadcastable]) row carries no [Row_var] to resolve in [row_env]. *)

  val with_flanks : t -> beg_dims:dim list -> dims:dim list -> prov:provenance -> t
  (** Replaces flanks and provenance while keeping the already-substituted [bcast]. *)

  val group_to_row_or_vars : group -> (t, dim list * (row_var * provenance) list) Either.t
  (** Converts 1-3 substituted rows to either a single substituted row (if there are zero or one row
      variables) or [(all_dims, row_vars)] (if there are multiple row variables). *)
end = struct
  type t = row [@@deriving sexp_of]
  type group = Subst_one of t | Subst_two of t * t | Subst_three of t * t * t [@@deriving sexp_of]

  let subst env ({ beg_dims; dims; bcast; prov } : row) : t =
    let s_dims = List.map ~f:(subst_dim env) in
    let beg_dims = s_dims beg_dims in
    let dims = s_dims dims in
    let default = { beg_dims; dims; bcast; prov } in
    match bcast with
    | Broadcastable -> default
    | Row_var v -> (
        match find_row env.row_env v with
        | None | Some (Bounds_row _) -> default
        | Some (Solved_row { beg_dims = []; dims = []; bcast = Row_var v2; _ })
          when equal_row_var v v2 ->
            default
        | Some (Solved_row ({ bcast = Row_var v2; _ } as r2)) when equal_row_var v v2 ->
            raise
            @@ self_reference_error ~rows:[ default; r2 ]
                 ~surplus:(List.length r2.beg_dims + List.length r2.dims)
                 ~what:"a row would have to equal itself with more axes" ()
        | Some (Solved_row { beg_dims = more_beg; dims = more_dims; bcast; prov = _ }) ->
            (* Note: we assume env is idempotent (solved wrt. equalities). *)
            let more_beg = s_dims more_beg in
            let more_dims = s_dims more_dims in
            { beg_dims = beg_dims @ more_beg; dims = more_dims @ dims; bcast; prov })

  let subst_group env = function
    | One_row r -> Subst_one (subst env r)
    | Two_rows (r1, r2) ->
        let r1 = subst env r1 in
        let r2 = subst env r2 in
        Subst_two (r1, r2)
    | Three_rows (r1, r2, r3) ->
        let r1 = subst env r1 in
        let r2 = subst env r2 in
        let r3 = subst env r3 in
        Subst_three (r1, r2, r3)

  let map_group group ~f =
    match group with
    | Subst_one r -> Subst_one (f r)
    | Subst_two (r1, r2) ->
        let r1 = f r1 in
        let r2 = f r2 in
        Subst_two (r1, r2)
    | Subst_three (r1, r2, r3) ->
        let r1 = f r1 in
        let r2 = f r2 in
        let r3 = f r3 in
        Subst_three (r1, r2, r3)

  let group_to_row_group = function
    | Subst_one r -> One_row r
    | Subst_two (r1, r2) -> Two_rows (r1, r2)
    | Subst_three (r1, r2, r3) -> Three_rows (r1, r2, r3)

  let group_to_list = function
    | Subst_one r -> [ r ]
    | Subst_two (r1, r2) -> [ r1; r2 ]
    | Subst_three (r1, r2, r3) -> [ r1; r2; r3 ]

  let of_closed ~beg_dims ~dims ~prov : t = { beg_dims; dims; bcast = Broadcastable; prov }
  let with_flanks (r : t) ~beg_dims ~dims ~prov : t = { r with beg_dims; dims; prov }

  let group_to_row_or_vars (rows : group) : (t, dim list * (row_var * provenance) list) Either.t =
    let flat (r : row) = r.beg_dims @ r.dims in
    let closed_row all_dims provs =
      let first_prov = List.find provs ~f:(prov_has_kind `Output) |> Option.value ~default:[] in
      Either.First { beg_dims = []; dims = all_dims; bcast = Broadcastable; prov = first_prov }
    in
    match rows with
    | Subst_one ({ bcast = Row_var _; _ } as r) -> Either.First r
    | Subst_one ({ bcast = Broadcastable; prov; _ } as r) -> closed_row (flat r) [ prov ]
    | Subst_two (r1, r2) -> (
        match (r1.bcast, r2.bcast) with
        | Broadcastable, Broadcastable -> closed_row (flat r1 @ flat r2) [ r1.prov; r2.prov ]
        | Row_var v, Broadcastable ->
            Either.First { r1 with dims = r1.dims @ flat r2; bcast = Row_var v }
        | Broadcastable, Row_var v ->
            Either.First { r2 with beg_dims = flat r1 @ r2.beg_dims; bcast = Row_var v }
        | Row_var v1, Row_var v2 ->
            Either.Second (flat r1 @ flat r2, [ (v1, r1.prov); (v2, r2.prov) ]))
    | Subst_three (r1, r2, r3) -> (
        match (r1.bcast, r2.bcast, r3.bcast) with
        | Broadcastable, Broadcastable, Broadcastable ->
            closed_row (flat r1 @ flat r2 @ flat r3) [ r1.prov; r2.prov; r3.prov ]
        | Row_var v, Broadcastable, Broadcastable ->
            Either.First { r1 with dims = r1.dims @ flat r2 @ flat r3; bcast = Row_var v }
        | Broadcastable, Row_var v, Broadcastable ->
            Either.First
              {
                r2 with
                beg_dims = flat r1 @ r2.beg_dims;
                dims = r2.dims @ flat r3;
                bcast = Row_var v;
              }
        | Broadcastable, Broadcastable, Row_var v ->
            Either.First { r3 with beg_dims = flat r1 @ flat r2 @ r3.beg_dims; bcast = Row_var v }
        | Row_var v1, Row_var v2, Broadcastable ->
            Either.Second (flat r1 @ flat r2 @ flat r3, [ (v1, r1.prov); (v2, r2.prov) ])
        | Row_var v1, Broadcastable, Row_var v3 ->
            Either.Second (flat r1 @ flat r2 @ flat r3, [ (v1, r1.prov); (v3, r3.prov) ])
        | Broadcastable, Row_var v2, Row_var v3 ->
            Either.Second (flat r1 @ flat r2 @ flat r3, [ (v2, r2.prov); (v3, r3.prov) ])
        | Row_var v1, Row_var v2, Row_var v3 ->
            Either.Second
              (flat r1 @ flat r2 @ flat r3, [ (v1, r1.prov); (v2, r2.prov); (v3, r3.prov) ]))
end

let subst_row env (r : t) : t = (Substituted_row.subst env r :> t)

(* Every caller applies the substituted constraint on the spot, so the reapply signal has no one to
   tell. *)
let subst_row_constraint_status stage env constr =
  subst_row_constraint_impl ~subst_in_dim:(subst_dim env) ~get_dim_val:(get_dim_val env) stage
    constr

let subst_row_constraint stage env constr = fst (subst_row_constraint_status stage env constr)

let append_flank_dims (r_subst : Substituted_row.t) extra_dims =
  let r = (r_subst :> row) in
  Substituted_row.with_flanks r_subst ~beg_dims:r.beg_dims ~dims:(r.dims @ extra_dims) ~prov:r.prov

let normalize_evicted_row_constraint stage env (r_subst : Substituted_row.t) constr =
  match subst_row_constraint_status stage env constr with
  | _, Evict_to_flank { numerator; dims = extra_dims } ->
      ( append_flank_dims r_subst extra_dims,
        Total_elems { numerator; divided_by = []; keep_axis = false } )
  | constr, (Keep | Reapply) -> (r_subst, constr)

let normalize_evicted_rows_constraint stage env (rows : Substituted_row.group) constr =
  match subst_row_constraint_status stage env constr with
  | _, Evict_to_flank { numerator; dims = extra_dims } ->
      let rows =
        match rows with
        | Substituted_row.Subst_one r -> Substituted_row.Subst_one (append_flank_dims r extra_dims)
        | Subst_two (r1, r2) -> Subst_two (r1, append_flank_dims r2 extra_dims)
        | Subst_three (r1, r2, r3) -> Subst_three (r1, r2, append_flank_dims r3 extra_dims)
      in
      (rows, Total_elems { numerator; divided_by = []; keep_axis = false })
  | constr, (Keep | Reapply) -> (rows, constr)

(* How [apply_row_constraint]'s store phase retained a constraint on an open row (gh-ocannl-2815).

   [Unretained]: neither held on the row variable nor queued in [extras] (only when
   [row_conjunction] returns [None]); a waiting arm must requeue the whole constraint.

   [On_var { updated }]: reduced by the row's flanks and held on the row variable's [Bounds_row]
   entry, with flank equations and conjunction residuals in [extras]. [updated = false] suppresses
   eager discharge (the store was initial, left the stored constraint unchanged, only updated
   [keep_axis], switched between equivalent same-divisor [Strided_var] representatives, or retained
   an incoming exact [Strided_var] over an already-stored same-divisor [Num_elems]); [updated =
   true] lets eager discharge run on the combined constraint.

   [In_extras]: [reduce_row_constraint] raised [Given_up], so nothing was stored on the row
   variable; instead, the whole-row [Rows_constr] sits in [extras] ahead of any closing shortcut
   (gh-ocannl-2127). *)
type row_constraint_retention = Unretained | On_var of { updated : bool } | In_extras

(* What the store phase hands to [apply_row_constraint]'s discharge phase. Closed rows never enter
   the store phase, so [Closed_row] carries no retention state -- excluding the old [assert (not
   stored)] in the closed-row [Exact] arm by type. *)
type row_store_state =
  | Closed_row of { beg_dims : dim list; dims : dim list }
  | Open_row of {
      beg_dims : dim list;
      dims : dim list;
      v : row_var;
      extras : constraint_ list;
      retention : row_constraint_retention;
    }

(* How an arm of [apply_row_constraint] concludes (gh-ocannl-2772). [Settled] discharges the
   constraint into what the arm derived. [Pending] waits for more shape inference: the constraint is
   requeued whole unless the store phase already retained it -- on [r]'s row variable ([On_var _]),
   or as the whole-row [Rows_constr] in [extras] when reduction gives up ([In_extras],
   gh-ocannl-2127) -- so an arm that waits cannot drop an unretained constraint (gh-ocannl-2736). *)
type row_constraint_outcome = Settled of Env_result.t | Pending of constraint_ list * environment

(* Both functions are non-recursive and terminate with no depth bound (gh-ocannl-2635,
   gh-ocannl-2679): [apply_row_constraint] normalizes solved [Strided_var] totals up front via
   {!subst_row_constraint} (for both the incoming and stored sides), and [apply_rows_constraint]
   bounds the single-axis [Exact] peel structurally via [Substituted_row.group] ([Subst_three] ->
   [Subst_two] -> [Subst_one]). *)
let%track5_sexp apply_row_constraint ?draw ?(candidate = fun env v -> find_row env.row_env v) stage
    origin (r_subst : Substituted_row.t) (constr : row_constraint) env : Env_result.t =
  if is_unconstrained constr then Env_result.make [] env
  else
    (* Mark variables in Total_elems to prevent premature guessing *)
    let env = mark_total_elems_vars constr env in
    let r_subst, constr = normalize_evicted_row_constraint stage env r_subst constr in
    let r : row = (r_subst :> row) in
    let reduce constr ~beg_dims ~dims =
      try reduce_row_constraint ?draw constr ~beg_dims ~dims
      with Shape_error (s, trace) -> raise @@ Shape_error (s, Row_mismatch [ r ] :: trace)
    in
    let constr, env, row_state =
      match r with
      | { beg_dims; dims; bcast = Broadcastable; _ } -> (constr, env, Closed_row { beg_dims; dims })
      | { beg_dims; dims; bcast = Row_var v; _ } -> (
          let open_row extras retention = Open_row { beg_dims; dims; v; extras; retention } in
          let with_reduced store =
            match reduce constr ~beg_dims ~dims with
            | exception Given_up ->
                (* Retain the whole row and its total in [extras] before any closing shortcut;
                   nothing is held on [v] (gh-ocannl-2127). *)
                (constr, env, open_row [ Rows_constr { r = One_row r; constr; origin } ] In_extras)
            | reduced, flank_pairs -> (
                (* Once [v] holds the reduction ([On_var _]), the flank equations are the only trace
                   of the dims it dropped. An [Unretained] constraint is re-applied whole later. *)
                match store reduced with
                | None -> (constr, env, open_row [] Unretained)
                | Some (extras, constr, env, updated) ->
                    ( constr,
                      env,
                      open_row (flank_equations ~origin flank_pairs @ extras) (On_var { updated })
                    ))
          in
          match find_row env.row_env v with
          | Some (Solved_row _) ->
              (* Unreachable: [r_subst] came from [Substituted_row], and no caller writes a
                 [Solved_row] between substituting and calling [apply_row_constraint]:
                 [apply_rows_constraint] and [eliminate_rows_constraint] take [subst_group] from
                 [solve_inequalities], [eliminate_row_constraint]'s [keep_constr] passes its
                 substituted row or a closed row, and [unify_row] calls [apply_row_constraint]
                 before its sole [solve_row] write (gh-ocannl-2740, gh-ocannl-2815). *)
              assert false
          | None ->
              with_reduced (fun reduced ->
                  Some ([], constr, set_fresh_row env ~key:v ~constr:reduced ~origin (), false))
          | Some (Bounds_row { constr = Unconstrained; _ }) ->
              with_reduced (fun reduced ->
                  Some ([], constr, update_row_bounds env ~key:v ~constr:reduced (), false))
          | Some (Bounds_row bounds) ->
              with_reduced (fun reduced ->
                  let origin = merge_origins origin bounds.origin in
                  (* Stage1 leaves a solved round-up numerator symbolic until its coefficient can be
                     forced. Normalize the stored side too: Range_elems against that stale
                     Strided_var otherwise defers forever, with Shape_row adding a copy each pass
                     (gh-ocannl-2032). *)
                  let stored_constr = subst_row_constraint stage env bounds.constr in
                  match row_conjunction ~prov:r.prov ~origin stage reduced stored_constr with
                  | None -> None
                  | Some (extras, constr) ->
                      if equal_row_constraint constr bounds.constr then
                        Some (extras, constr, env, false)
                      else
                        (* Updating only [keep_axis], switching between equivalent same-divisor
                           [Strided_var] representatives, or retaining an incoming exact
                           [Strided_var] over an already-stored same-divisor [Num_elems] must not
                           trigger eager [Strided_var] GLB closure in one arrival order only. *)
                        let updated =
                          match (constr, bounds.constr) with
                          | ( Total_elems { numerator = n1; divided_by = d1; keep_axis = _ },
                              Total_elems { numerator = n2; divided_by = d2; keep_axis = _ } )
                            when [%equal: dim_var list] d1 d2 -> (
                              match (n1, n2) with
                              | Strided_var _, (Strided_var _ | Num_elems _) -> false
                              | _ -> not ([%equal: total_elems] n1 n2))
                          | _ -> true
                        in
                        Some (extras, constr, update_row_bounds env ~key:v ~constr (), updated)))
    in
    (* The requeue goes first: [solve_inequalities] reverses the emitted list, so the retry sees
       what the arm derived (the GLB arm's closed middle). *)
    let conclude = function
      | Settled result -> result
      | Pending (derived, env) -> (
          match row_state with
          | Open_row { retention = On_var _ | In_extras; _ } -> Env_result.make derived env
          | Closed_row _ | Open_row { retention = Unretained; _ } ->
              Env_result.make (Rows_constr { r = One_row r; constr; origin } :: derived) env)
    in
    conclude
    @@
    match (row_state, constr) with
    | Open_row { extras; retention = On_var { updated = false } | In_extras; _ }, _ ->
        Pending (extras, env)
    | _, Unconstrained -> assert false
    | ( Closed_row { beg_dims; dims },
        Total_elems { numerator = Strided_var { coeff; var; denom; round_up }; divided_by = []; _ }
      )
      when is_stage2_up stage && known_dims_product (beg_dims @ dims) -> (
        (* [beg_dims] participate in the total: block/stack rows carry leading dims there. *)
        let (d : int), _ = Option.value_exn (collect_factors (beg_dims @ dims)) in
        let coeff : int = Utils.safe_force coeff in
        match solve_strided_var ~coeff_val:coeff ~denom ~round_up d with
        | Some v ->
            let d2 = get_default_dim ~d:v () in
            (* [remember_counter_source] also sees equations from row-constraint conjunctions and
               elimination. This witness belongs specifically to a full closed total. *)
            let env = if round_up && denom = 1 then add_closed_draw_eq env var d2 origin else env in
            Settled (Env_result.make [ Dim_eq { d1 = Var var; d2; origin } ] env)
        | None ->
            raise
            @@ Shape_error
                 ( [%string
                     "apply_row_constraint: Total_elems constraint failed: %{denom*d#Int} not \
                      divisible by %{coeff#Int}"],
                   [ Row_mismatch [ r ] ] ))
    | Closed_row { beg_dims; dims }, Total_elems { numerator; divided_by; _ } -> (
        try
          (* [beg_dims] participate in the total: block/stack rows carry leading dims there (gh-509:
             a slack-window re-check against a block row must divide by the full product). *)
          let all_dims = beg_dims @ dims in
          fail_if_total_elems_over_sym all_dims;
          let d, vars =
            match collect_factors all_dims with
            | Some (d, vars) -> (d, vars)
            | None -> raise Given_up
          in
          let range = numerator in
          let draw = if List.is_empty vars && List.is_empty divided_by then draw else None in
          let numerator = total_elems_divide ?draw numerator d in
          if total_elems_known_zero numerator then
            raise
            @@ Shape_error
                 ( "apply_row_constraint: Total_elems constraint failed, shape is too big",
                   [ Dim_mismatch dims ] );
          (* The row's closed part divided the numerator, so the row's own variables and
             [divided_by] sit on the same side of the equation. *)
          let can_force coeff = Utils.is_safe_val coeff || is_stage2_up stage in
          let cancel = cancel_strided_var ~can_force ~error_trace:[ Row_mismatch [ r ] ] in
          let strided = numerator in
          let numerator, vars = cancel numerator vars in
          let numerator, divided_by = cancel numerator divided_by in
          let env =
            match (strided, numerator) with
            | Strided_var { var; _ }, Num_elems _ ->
                (* Its own factor cancelled, so this constraint no longer holds [var] back from a
                   guess. *)
                mark_total_elems_vars
                  (Total_elems { numerator = strided; divided_by = [ var ]; keep_axis = false })
                  env
            | _ -> env
          in
          match (numerator, vars, divided_by) with
          | Num_elems 1, [], [] -> Settled (Env_result.make [] env)
          | Num_elems _, [], [] ->
              raise
              @@ Shape_error
                   ( "apply_row_constraint: Total_elems constraint failed, shape is too small",
                     [ Row_mismatch [ r ] ] )
          | Range_elems { lo; hi }, [], [] ->
              (* Slack window: after dividing by the closed rows' product, the remaining total is 1
                 iff the actual total falls within the window. *)
              if lo <= 1 && 1 <= hi then Settled (Env_result.make [] env)
              else
                let size = if hi < 1 then "big" else "small" in
                raise
                @@ Shape_error
                     ( explain_draw_range ~partial:false draw range d
                         ("apply_row_constraint: Total_elems slack window failed, shape is too "
                        ^ size),
                       [ Row_mismatch [ r ] ] )
          | Num_elems n, [ v ], [] | Num_elems n, [], [ v ] ->
              Settled (Env_result.make [ single_factor_quotient ~site:46 ~origin v n ] env)
          | Num_elems 1, vs1, vs2 ->
              Settled
                (Env_result.make
                   (unit_quotients ~eager:Eager_closed_row ~site:46 ~origin (vs1 @ vs2))
                   env)
          | _ -> Pending ([], env)
        with Given_up -> Pending ([], env))
    (* Once held on [v] ([On_var _]), [constr] is what [v] holds: the conjunction of the constraint
       reduced by [r]'s flanks with [v]'s earlier one, no longer a constraint on [r]. Matching it
       against [r]'s flanks would close [v] to empty and pair its dims with the flank axes
       (gh-ocannl-2632), so an [On_var { updated = true }] [Exact] falls through to the open-row
       fallback below, returning what the store phase derived (the flank equations among it).
       ([On_var { updated = false }] and [In_extras] already returned in the first arm.)

       Equality, not [>=]: a row longer than the constraint never gets here, because the store phase
       always runs [reduce_row_constraint] on an open row, which refuses a longer row naming both
       counts (gh-ocannl-2740). *)
    | Open_row { beg_dims; dims; v; extras; retention = Unretained }, Exact exact_dims
      when List.length beg_dims + List.length dims = List.length exact_dims ->
        Settled
          (Env_result.make
             (close_row_var_empty ~origin v r.prov
              :: List.map2_exn exact_dims (beg_dims @ dims) ~f:(fun d1 d2 ->
                  Dim_eq { d1; d2; origin })
             @ extras)
             env)
    | ( Open_row { v; extras; retention = Unretained | On_var { updated = true }; _ },
        Total_elems { numerator = Strided_var { coeff; var = _; denom; _ }; divided_by = []; _ } )
      when is_stage2_up stage && Utils.is_safe_val coeff && Utils.safe_force coeff > denom -> (
        (* A forced coefficient may close in the store phase. Use the same candidate as later
           closing, including bounds reached through intervening result rows. *)
        match candidate env v with
        | Some (Bounds_row { glb = Some ({ bcast = Broadcastable; _ } as glb); _ }) -> (
            let glb_dims = glb.beg_dims @ glb.dims in
            (* Check if all GLB dimensions are known *)
            match collect_factors glb_dims with
            | Some (_known_product, []) ->
                (* Check if GLB has at most one dimension greater than 1 *)
                let greater_than_one =
                  List.filter glb_dims ~f:(fun dim ->
                      Option.exists (solved_extent_of_dim ~check_valid_window:true dim) ~f:(fun d ->
                          d > 1))
                in
                if List.length greater_than_one <= 1 then
                  (* Closing the middle to its GLB does not discharge the total: an [Unretained]
                     total still constrains the counter and all flanks of [r], so the arm stays
                     [Pending] and [conclude] requeues it when [Unretained]. *)
                  Pending (Row_eq { r1 = row_of_var v r.prov; r2 = glb; origin } :: extras, env)
                else Pending (extras, env)
            | _ -> Pending (extras, env))
        | _ -> Pending (extras, env))
    | ( Open_row { extras; retention = Unretained | On_var { updated = true }; _ },
        (Exact _ | Total_elems _) ) ->
        Pending (extras, env)
    | Closed_row { beg_dims; dims }, Exact exact_dims -> (
        let row_dims = beg_dims @ dims in
        (* A closed row takes exactly the constraint's axes: no row variable absorbs a surplus. *)
        match List.map2 exact_dims row_dims ~f:(fun d1 d2 -> Dim_eq { d1; d2; origin }) with
        | Ok eqs -> Settled (Env_result.make eqs env)
        | Unequal_lengths ->
            let row_len = List.length row_dims and exact_len = List.length exact_dims in
            raise
            @@ Shape_error
                 ( [%string
                     "apply_row_constraint: Exact constraint failed, the closed row has \
                      %{row_len#Int} axes but the constraint has %{exact_len#Int} axes"],
                   [
                     Row_mismatch
                       [
                         r;
                         { beg_dims = []; dims = exact_dims; bcast = Broadcastable; prov = r.prov };
                       ];
                   ] ))

(* A packed draw's total ([Uint4x32_to_prec]): a round-up [Total_elems] over a block counter. *)
let packed_draw_counter = function
  | Total_elems { numerator = Strided_var { round_up = true; var; _ }; _ } -> Some var
  | _ -> None

let is_packed_draw_constr constr = Option.is_some (packed_draw_counter constr)
let is_range_total = function Total_elems { numerator = Range_elems _; _ } -> true | _ -> false

(* A packed draw's row total: either an open round-up [Strided_var] or its substituted [Range_elems]
   slack window on a draw row ([resolve_at_use] or parameter). Unmarked single-row [Range_elems]
   stores stay outside this predicate (gh-ocannl-3077). *)
let is_packed_draw_row env v constr =
  is_packed_draw_constr constr
  || is_range_total constr
     && (is_resolve_at_use v
        ||
        match find_row env.row_env v with
        | Some (Bounds_row { is_in_param = true; _ }) -> true
        | _ -> false)

let%track5_sexp apply_rows_constraint ~candidate ~stage origin (rows : Substituted_row.group)
    (constr : row_constraint) env : Env_result.t =
  (* Mark variables in Total_elems to prevent premature guessing *)
  let env = mark_total_elems_vars constr env in
  let apply_multi_vars (rows : Substituted_row.group) all_dims row_vars ~peel_single env :
      Env_result.t =
    (* Record multi-row packed-draw members in [env] so incremental Stage1 [propagate_inline] calls
       recognize opposite open bounds before the multi-row total is stored on any single row
       (gh-ocannl-3084). *)
    let env =
      if is_packed_draw_constr constr || is_range_total constr then
        let is_range = is_range_total constr in
        let vars =
          List.fold row_vars ~init:row_var_set_empty ~f:(fun acc (v, _) ->
              if (not is_range) || is_packed_draw_row env v constr then Set.add acc v else acc)
        in
        add_packed_draw_rows env vars
      else env
    in
    match constr with
    | Exact dims when List.length dims < List.length all_dims ->
        (* Case 1: Exact dims has fewer axes than all_dims - raise mismatch *)
        let rows_len = List.length all_dims and exact_len = List.length dims in
        raise
        @@ Shape_error
             ( [%string
                 "apply_rows_constraint: Exact constraint failed, the rows together have at least \
                  %{rows_len#Int} axes but the constraint has %{exact_len#Int} axes"],
               [ Row_mismatch (Substituted_row.group_to_list rows) ] )
    | Exact dims when List.length dims = List.length all_dims ->
        (* Case 2: Exact dims has same length as all_dims - derive pairwise equations *)
        let dim_eqs = List.map2_exn dims all_dims ~f:(fun d1 d2 -> Dim_eq { d1; d2; origin }) in
        let row_eqs = List.map row_vars ~f:(fun (v, prov) -> close_row_var_empty ~origin v prov) in
        Env_result.make (dim_eqs @ row_eqs) env
    | Total_elems { numerator = Num_elems n; divided_by; keep_axis } -> (
        (* Case 3: Total_elems with known numerator *)
        fail_if_total_elems_over_sym all_dims;
        match collect_factors all_dims with
        | None ->
            Env_result.make
              [ Rows_constr { r = Substituted_row.group_to_row_group rows; constr; origin } ]
              env
            (* Give up on complex cases *)
        | Some (known_product, product_vars) ->
            (* Move divided_by variables to the other side by combining with product_vars *)
            let all_product_vars = product_vars @ divided_by in
            if n % known_product <> 0 then
              raise
              @@ Shape_error
                   ( [%string
                       "Total_elems constraint: %{n#Int} not divisible by known product \
                        %{known_product#Int}"],
                     [] )
            else if n = known_product then
              (* Equate all product vars to d=1 and add Total_elems 1 for each row var *)
              let var_eqs = unit_quotients ~site:45 ~origin all_product_vars in
              (* The identity-reshape preference survives only if no axes were consumed, and goes to
                 a single row variable: the sole one, or the last output-kind one (mirroring the
                 preference in [eliminate_rows_constraint]). *)
              let keep_axis = keep_axis && List.is_empty all_dims in
              let keep_var =
                if not keep_axis then None
                else
                  match row_vars with
                  | [ (v, _) ] -> Some v
                  | _ ->
                      Option.map ~f:(fun (_, (v, _)) -> v)
                      @@ List.findi (List.rev row_vars) ~f:(fun _ (_, prov) ->
                          prov_has_kind `Output prov)
              in
              let row_constrs =
                List.map row_vars ~f:(fun (v, id) ->
                    Rows_constr
                      {
                        r = One_row (row_of_var v id);
                        constr =
                          Total_elems
                            {
                              numerator = Num_elems 1;
                              divided_by = [];
                              keep_axis =
                                Option.value_map keep_var ~default:false ~f:(equal_row_var v);
                            };
                        origin;
                      })
              in
              Env_result.make (var_eqs @ row_constrs) env
            else
              (* Cannot deduce no_further_axes, return unchanged *)
              Env_result.make
                [ Rows_constr { r = Substituted_row.group_to_row_group rows; constr; origin } ]
                env)
    | Exact [ single_dim ] -> peel_single single_dim env
    | _ ->
        Env_result.make
          [ Rows_constr { r = Substituted_row.group_to_row_group rows; constr; origin } ]
          env
  in
  let peel_last ~rows ~last ~prefix ~continue single_dim env =
    (* Handle exact single dimension constraint, preferring non-empty output rows. *)
    match (last : Substituted_row.t :> row) with
    | { beg_dims = []; dims = []; bcast = Broadcastable; prov = _ } -> continue env
    | { beg_dims = []; dims = []; bcast = Row_var v; prov } when prov_has_kind `Input prov ->
        Env_result.prepend [ close_row_var_empty ~origin v prov ] (continue env)
    | { beg_dims = []; dims = []; bcast = Row_var v; prov } when prov_has_kind `Output prov ->
        Env_result.make
          (Row_eq
             {
               r1 = row_of_var v prov;
               r2 = { beg_dims = []; dims = [ single_dim ]; bcast = Broadcastable; prov };
               origin;
             }
          :: List.concat_map
               ~f:(fun (r : Substituted_row.t) -> check_empty_row ~origin (r :> row))
               prefix)
          env
    | { dims = _; bcast = Row_var _; prov; _ } when prov_has_kind `Output prov ->
        raise
        @@ Shape_error
             ( "apply_rows_constraint: shape too big (non-empty output leading flank)",
               [ Row_mismatch (Substituted_row.group_to_list rows) ] )
    | _ ->
        raise
        @@ Shape_error
             ( "apply_rows_constraint: shape too big",
               [ Row_mismatch (Substituted_row.group_to_list rows) ] )
  in
  let apply_one r env =
    let single_row =
      match Substituted_row.group_to_row_or_vars (Subst_one r) with
      | Either.First single_row -> single_row
      | Either.Second _ -> assert false
    in
    apply_row_constraint ~candidate stage origin single_row constr env
  in
  let apply_two r1 r2 env =
    let rows = Substituted_row.Subst_two (r1, r2) in
    match Substituted_row.group_to_row_or_vars rows with
    | Either.First single_row -> apply_row_constraint ~candidate stage origin single_row constr env
    | Either.Second (all_dims, row_vars) ->
        apply_multi_vars rows all_dims row_vars env ~peel_single:(fun single_dim env ->
            peel_last ~rows ~last:r2 ~prefix:[ r1 ] ~continue:(apply_one r1) single_dim env)
  in
  match rows with
  | Subst_one r -> apply_one r env
  | Subst_two (r1, r2) -> apply_two r1 r2 env
  | Subst_three (r1, r2, r3) -> (
      match Substituted_row.group_to_row_or_vars rows with
      | Either.First single_row ->
          apply_row_constraint ~candidate stage origin single_row constr env
      | Either.Second (all_dims, row_vars) ->
          apply_multi_vars rows all_dims row_vars env ~peel_single:(fun single_dim env ->
              peel_last ~rows ~last:r3 ~prefix:[ r2; r1 ] ~continue:(apply_two r1 r2) single_dim env)
      )

let rec dim_var_occurs_in_dim (v : dim_var) (d : dim) : bool =
  match d with
  | Var v' -> equal_dim_var v v'
  | Dim _ | Sym _ -> false
  | Affine { over; conv = None; _ } -> dim_var_occurs_in_dim v over
  | Affine { over; conv = Some { kernel; _ }; _ } ->
      dim_var_occurs_in_dim v over || dim_var_occurs_in_dim v kernel
  | Concat dims -> List.exists dims ~f:(dim_var_occurs_in_dim v)
  | Window_pair_offset { over; _ } -> dim_var_occurs_in_dim v over

(* gh-ocannl-2040: a pair [window_pair_equation] defers, with both outputs open, that fails once the
   closing stages run. Nothing sized the extent or either output, so closing sized the outputs on
   their own, and the plain arms' [mismatch] or [incompatible stride] names neither window nor the
   fix. Name both, and the widths that fit them: [w = s1 * (o1 - 1) + span1 = s2 * (o2 - 1) + span2]
   with both outputs at least 1, the smallest such [w] and every [lcm s1 s2] after it (the deferral
   means [gcd s1 s2] divides [span1 - span2], so one exists below [max span + lcm]). Only a failure
   of sizes: an output closing sized whose read width the other window cannot fit. [None] for
   anything else, whose own message stands. *)
let unsized_window_pair_message env (d1, d2) =
  match (pair_window d1, pair_window d2) with
  | Some (s1, span1, o1), Some (s2, span2, o2)
    when s1 % s2 <> 0
         && s2 % s1 <> 0
         && (not (Set.is_empty (vars_of_dim o1)))
         && not (Set.is_empty (vars_of_dim o2)) -> (
      let var_to_string (v : Dim_var.t) = Option.value v.name ~default:(Dim_var.to_string v) in
      let show d = dim_to_string ~var_to_string Axis_size d in
      let fits ~s ~span w = w >= span && (w - span) % s = 0 in
      let closed o ~s ~span =
        match subst_dim env o with
        | Dim { d; _ } -> Some ([%string "%{show o} at %{d#Int}"], (s * (d - 1)) + span)
        | _ -> None
      in
      let sized =
        match (closed o1 ~s:s1 ~span:span1, closed o2 ~s:s2 ~span:span2) with
        | Some (c1, w1), Some (c2, w2) when w1 <> w2 ->
            Some [%string "%{c1} and %{c2}, which read %{w1#Int} and %{w2#Int} cells"]
        | Some (c, w), None when not (fits ~s:s2 ~span:span2 w) ->
            Some [%string "%{c}, which reads %{w#Int} cells, a width %{show d2} cannot read"]
        | None, Some (c, w) when not (fits ~s:s1 ~span:span1 w) ->
            Some [%string "%{c}, which reads %{w#Int} cells, a width %{show d1} cannot read"]
        | _ -> None
      in
      match sized with
      | None -> None
      | Some sized ->
          let g = Utils.gcd s1 s2 in
          let lcm = s1 / g * s2 in
          (* The widths the first window reads from [max span] on, [s1] apart: [s2 / g] of them
             cover every residue modulo [s2] the first can reach, so no list of [lcm] widths. *)
          let lowest = Int.max span1 span2 in
          let first = lowest + ((span1 - lowest) % s1) in
          let rec search k =
            if k >= s2 / g then None
            else
              let w = first + (k * s1) in
              if fits ~s:s2 ~span:span2 w then Some w else search (k + 1)
          in
          let fit =
            Option.value_map (search 0) ~default:"" ~f:(fun w ->
                [%string " The widths both fit are %{w#Int} and every %{lcm#Int} after it."])
          in
          Some
            [%string
              "the windows %{show d1} and %{show d2} read one input extent with strides %{s1#Int} \
               and %{s2#Int}, which divide neither way, so neither output determines the other, \
               and nothing sized the extent or either output before shape inference closed. \
               Closing sized the outputs on their own: %{sized}. Give the input a width both \
               windows fit, or size one output (capture it with the spec's trailing label list and \
               Shape.set_dim it) for the other to follow.%{fit}"])
  | _ -> None

(* Substituting a solution (gh-ocannl-1904). A solution [v := value] visits the entries it can
   change -- those mentioning [v], and the pending ones (see {!environment}) for a dimension
   solution -- rather than mapping over the whole environment, which made inference quadratic in the
   number of variables. [Bounds_env]'s visits run [Utils.Tree_map.sparse_mapi], which keeps the
   tree's shape and the whole map's visiting order, so the environment and the emitted constraints,
   in their order, are those the whole map produced. [with_whole_env_substitution] runs the whole
   map, for tests; the [shape_substitution_cross_check] setting runs both at every solution and
   fails on any difference. Not session state -- a test switch, set only around a test's own run. *)
let subst_whole_env = ref false

let with_whole_env_substitution f =
  let saved = !subst_whole_env in
  subst_whole_env := true;
  Exn.protect ~f ~finally:(fun () -> subst_whole_env := saved)

(* The inequalities row solutions' visits emitted since the last reset (gh-ocannl-1977), reported by
   [Shape.registration_counts]. Not session state -- a work counter of solution substitution. *)
let row_visit_emission_count = ref 0
let row_visit_emissions () = !row_visit_emission_count
let reset_row_visit_emissions () = row_visit_emission_count := 0

let subst_cross_check =
  lazy (Utils.get_global_flag ~default:false ~arg_name:"shape_substitution_cross_check")

(* Not session state -- a test switch, set only around a test's own run. *)
let subst_cross_check_forced = ref false
let substitution_cross_checked () = !subst_cross_check_forced || Lazy.force subst_cross_check

let with_substitution_cross_check f =
  let saved = !subst_cross_check_forced in
  subst_cross_check_forced := true;
  Exn.protect ~f ~finally:(fun () -> subst_cross_check_forced := saved)

let check_index ~what env =
  match index_misses env with
  | [] -> ()
  | misses ->
      failwith
        [%string
          "shape_substitution_cross_check: %{what} leaves index misses or stale solved mentions: \
           %{Sexp.to_string_hum (Sexp.List misses)}"]

(* Runs [visit] -- one of [Bounds_env]'s visits -- whole under [subst_whole_env]; under the
   cross-check also whole, as the reference the indexed visit's bindings and emissions must equal.
   The indexed visit must also leave every entry's unsolved mentions in the index and no entry
   mentioning a solved variable outside a [Total_elems] tie ({!index_misses}): an entry the index
   misses is a visit some later solution skips, and a stale solved variable outside a tie is a
   missed substitution or stale write, either of which the whole-vs-indexed diff catches only
   indirectly, if at all. *)
let checked_visit ~what ~compare ~equal ~sexp_of_key ~sexp_of_data ~bindings visit =
  let visit () = visit ~whole:!subst_whole_env in
  if !subst_whole_env || not (substitution_cross_checked ()) then visit ()
  else
    (* The reference visit is not substitution's work: the counter keeps the indexed one's. *)
    let run whole =
      let saved = !subst_whole_env and visits = !subst_visit_count in
      subst_whole_env := whole;
      Exn.protect
        ~f:(fun () -> Result.try_with visit)
        ~finally:(fun () ->
          subst_whole_env := saved;
          if whole then subst_visit_count := visits)
    in
    let reference = run true in
    let indexed = run false in
    let fail detail =
      failwith
        [%string "shape_substitution_cross_check: the indexed %{what} visit differs: %{detail}"]
    in
    match (reference, indexed) with
    | Ok (env1, emitted1), Ok ((env2, emitted2) as result) ->
        let alist = bindings in
        let sexp_of_alist m =
          List.sexp_of_t (fun (k, d) -> Sexp.List [ sexp_of_key k; sexp_of_data d ]) (alist m)
        in
        let entry_equal (k1, d1) (k2, d2) = compare k1 k2 = 0 && equal d1 d2 in
        if not (List.equal entry_equal (alist env1) (alist env2)) then
          fail
            (Sexp.to_string_hum
               (Sexp.List
                  [ Sexp.Atom "whole"; sexp_of_alist env1; Sexp.Atom "indexed"; sexp_of_alist env2 ]));
        if not (List.equal equal_constraint_ emitted1 emitted2) then
          fail
            (Sexp.to_string_hum
               (Sexp.List
                  [
                    Sexp.Atom "whole";
                    [%sexp_of: constraint_ list] emitted1;
                    Sexp.Atom "indexed";
                    [%sexp_of: constraint_ list] emitted2;
                  ]));
        check_index ~what:[%string "the indexed %{what} visit"] env2;
        result
    | Error e1, Error e2 ->
        if not (Sexp.equal (Exn.sexp_of_t e1) (Exn.sexp_of_t e2)) then
          fail (Exn.to_string e1 ^ " vs. " ^ Exn.to_string e2);
        raise e2
    | Ok _, Error e -> fail ("only the indexed visit raised: " ^ Exn.to_string e)
    | Error e, Ok _ -> fail ("only the whole visit raised: " ^ Exn.to_string e)

(* The dimension solution [v := value]'s visits: of the dim entries, then of the row entries.
   Boundary 2 of the valid-window kernel >= 1 rule (gh-ocannl-2950): validate every rewritten stored
   dim/row/Exact binding so late kernel substitution refuses immediately even while the window's
   output stays open. *)
let visit_dims_for_dim_solution env v ~value =
  checked_visit ~what:"dim-entry" ~compare:compare_dim_var ~equal:equal_dim_entry
    ~sexp_of_key:sexp_of_dim_var ~sexp_of_data:sexp_of_dim_entry
    ~bindings:(fun env -> dim_bindings env.dim_env)
    (fun ~whole ->
      visit_dims_for_dim ~whole env v
        ~subst:(fun in_ ->
          let d = s_dim_one v ~value ~in_ in
          validate_valid_windows d;
          d)
        ~emit:(s_dim_one_entry_emissions v ~value))

let visit_rows_for_dim_solution ~stage env v ~value =
  checked_visit ~what:"row-entry (dimension solution)" ~compare:compare_row_var
    ~equal:equal_row_entry ~sexp_of_key:sexp_of_row_var ~sexp_of_data:sexp_of_row_entry
    ~bindings:(fun env -> row_bindings env.row_env)
    (fun ~whole ->
      visit_rows_for_dim ~whole env v
        ~subst:(fun in_ ->
          let r = s_dim_one_in_row v ~value in_ in
          validate_valid_windows_in_row r;
          r)
        ~subst_constr:(fun ~key ~origin constr ->
          let constr', emitted = s_dim_one_in_bounds_constr stage v ~value ~key ~origin constr in
          (match constr' with Exact dims -> List.iter dims ~f:validate_valid_windows | _ -> ());
          (constr', emitted)))

(* The environment after the dimension solution [v := value], from the environment its visits
   returned. *)
let record_dim_solution env v ~value =
  validate_valid_windows value;
  let env =
    match Map.find env.param_dims v with
    | None -> env
    | Some { direct; inherited } ->
        let targets = Set.to_list (vars_of_dim value) in
        let env = add_param_dim_sites env ~direct:true direct targets in
        add_param_dim_sites env ~direct:false inherited targets
  in
  let env = solve_dim env ~key:v value in
  if (not !subst_whole_env) && substitution_cross_checked () then check_index ~what:"solve_dim" env;
  env

let visit_rows_for_row_solution env v ~value =
  checked_visit ~what:"row-entry (row solution)" ~compare:compare_row_var ~equal:equal_row_entry
    ~sexp_of_key:sexp_of_row_var ~sexp_of_data:sexp_of_row_entry
    ~bindings:(fun env -> row_bindings env.row_env)
    (fun ~whole ->
      visit_rows_for_row ~whole env v
        ~subst:(fun in_ -> s_row_one v ~value ~in_)
        ~emit:(s_row_one_entry_emissions ~value))

(* From [solve_inequalities], at a fixpoint: an equation that leaves a window's output or kernel
   open takes the first tag whose consequences [fits] accepts, and [settled] says one did
   (gh-ocannl-1968). With [merge_pairs], a window pair with both outputs open applies its size
   equation instead (gh-ocannl-2038); that pass comes only after no open tag would settle, since a
   tag settled first can solve one output and leave the pair to the solved arms, which are exact. *)
type settling = {
  mutable settled : bool;
  merge_pairs : bool;
  fits : constraint_ list -> environment -> bool;
}

(* Shared alias-class membership over [env.dims_mentioning]: true when [v]'s representative or a
   variable [w] stored in [env.dim_env] referencing it (via [Var repr] or a [Concat] matched by
   [match_concat]) belongs to [set] (gh-ocannl-2316, gh-ocannl-2368, gh-ocannl-2418,
   gh-ocannl-2948). Uses [env.dims_mentioning] so unrelated axes avoid scanning [set]. *)
let marked_with env set ~match_concat v =
  if Set.is_empty set then false
  else
    match subst_dim env (Var v) with
    | Var repr ->
        Set.mem set repr
        || Option.exists (Map.find env.dims_mentioning repr) ~f:(fun candidates ->
            let small, large =
              if Set.length candidates <= Set.length set then (candidates, set)
              else (set, candidates)
            in
            Set.exists small ~f:(fun w ->
                Set.mem large w
                &&
                match subst_dim env (Var w) with
                | Var r -> equal_dim_var repr r
                | Concat dims -> match_concat repr dims
                | _ -> false))
    | _ -> Set.mem set v

let marked env set v =
  marked_with env set v ~match_concat:(fun repr dims ->
      Option.exists (zero_padded_var_of_concat dims) ~f:(equal_dim_var repr))

(* Alias- and zero-padded-concat-aware [resolve_at_use_dim] reader (gh-ocannl-544, gh-ocannl-2271,
   gh-ocannl-2948): recognizes marks carried through stored [c := Concat [a; 0]] and [c := Concat
   [affine(a); 0]] solutions regardless of whether the zero arrived before or after binding [c]. *)
let is_resolve_at_use_dim_in env v =
  is_resolve_at_use_dim v
  || marked_with env (Session.get resolve_at_use_dim) v ~match_concat:(fun repr dims ->
      match zero_padded_single_of_concat dims with
      | Some (Var r) -> equal_dim_var repr r
      | Some ((Affine _ | Window_pair_offset _) as aff) ->
          Set.mem (collect_dim_vars ~extent_only:true aff) repr
      | _ -> false)

(* A variable appearing both as a concatenation component and as a required standalone or affine
   axis of an einsum-family or [Block] spec (or an alias of one): may never take size 0, overriding
   [emptiable_vars] / [discardable_vars] across shared captures without affecting plain non-concat
   specs (gh-ocannl-2418). *)
let is_non_zero env v = marked env env.non_zero_vars v

let refuse_zero_dim v dim2 =
  raise
  @@ Shape_error
       ( [%string
           "dimension %{Dim_var.to_string v} is sized 0, which only a concatenation component its \
            spec lets be empty may take"],
         [ Dim_mismatch [ Var v; dim2 ] ] )

let add_zero_permissions ?(discardable_vars = dim_var_set_empty)
    ?(emptiable_vars = dim_var_set_empty) ?(non_zero_vars = dim_var_set_empty) env =
  if Set.is_empty discardable_vars && Set.is_empty emptiable_vars && Set.is_empty non_zero_vars then
    env
  else (
    Set.iter non_zero_vars ~f:(fun v ->
        match subst_dim env (Var v) with Dim { d = 0; _ } as d0 -> refuse_zero_dim v d0 | _ -> ());
    add_zero_permission_sets env ~discardable_vars ~emptiable_vars ~non_zero_vars)

(* Closure's guess-to-0 permission: a [Block] spec's discardable component, or an alias of one,
   unless the class also holds a required standalone/affine axis. Read by closure's four guess
   sites, [refuse_concat_component_guess]'s exemption, and [concat_bounded_waiting] (gh-ocannl-2368,
   gh-ocannl-2418). [solve_dim_ineq]'s discardable count, which keeps a broadcast inequality rather
   than an equation, is not a zero rule and reads plain membership. *)
let closure_guesses_empty env v = marked env env.discardable_vars v && not (is_non_zero env v)

(* Structural permission to take size 0: a component whose spec allows it to be empty
   ([env.emptiable_vars], which holds [env.discardable_vars] as a subset by construction), or an
   alias of one, unless the class also holds a required standalone/affine axis. Read by
   [stated_zero] and by concatenation arithmetic's zero residuals; unlike [closure_guesses_empty],
   it does not license closure to guess an unsized component to 0 (gh-ocannl-2418). *)
let may_be_empty env v = marked env env.emptiable_vars v && not (is_non_zero env v)

(* Transfer structural empty permission from [src] to [dst], blocking on a required non-zero
   variable and leaving [env] physically unchanged when nothing is added (gh-ocannl-3000,
   gh-ocannl-3070). *)
let share_emptiable_var env ~src ~dst =
  if may_be_empty env src && (not (is_non_zero env dst)) && not (may_be_empty env dst) then
    add_zero_permissions ~emptiable_vars:(Set.singleton (module Dim_var) dst) env
  else env

(* A component of a concatenated einsum axis, or a variable equated with one (gh-ocannl-2418). *)
let is_concat_component env v =
  refuse_retired_read ~table:"concat_component_vars" v.Dim_var.id;
  marked env (Session.get concat_component_vars) v

(* gh-ocannl-2368, gh-ocannl-2418: a constraint that states a 0 for a variable: one side substitutes
   to a variable [v], the other is a concrete 0 that mentions no variable ([0], [Concat []]). The
   statement binds [v] only when [v] may be empty ([may_be_empty]); otherwise [Some v]. A 0 that
   reaches a variable through a variable already sized 0 ([u = w] after [w = 0], or a row equation
   substituting [w]) is not a statement here: every 0 binding passed this rule, so it is inherited,
   as the alias rule of [may_be_empty] has it. The solver's own zeros meet the arithmetic rules
   instead ([unify_dim]'s zero residuals). *)
let stated_zero env d1 d2 =
  let concrete_zero d =
    Set.is_empty (vars_of_dim d)
    && match subst_dim env d with Dim { d = 0; _ } -> true | _ -> false
  in
  let check dv dz =
    match subst_dim env dv with
    | Var v when concrete_zero dz && not (may_be_empty env v) -> Some v
    | _ -> None
  in
  match check d1 d2 with Some _ as v -> v | None -> check d2 d1

(* A stated 0 that does not bind waits while constraints register, then is refused from stage 5,
   where closure starts sizing what is left. Waiting, as gh-ocannl-2316's zero residual does, keeps
   one verdict when an alias to an emptiable variable, or the emptiable mark itself, arrives after
   the 0. The held constraint bypasses [stated_zero] in one place: [settle_window] probes every held
   [Dim_eq] through [unify_dim] at a fixpoint, which binds the 0 in the probe's environment. That is
   safe because only a window pair sets [settling.settled]: an unsettled probe drops its environment
   and restores the globals. A settling arm that could fire on a bare [Var] = [Dim] equation would
   have to skip a held stated 0. *)
let zero_waits ~stage held env v =
  if is_stage5_up stage then refuse_zero_dim v (get_default_dim ~d:0 ()) else ([ held ], env)

(* Bind [v := dim2] in [unify_dim]: occurs check, non-zero check, use-site mark transfer, dim/row
   substitution visits, bound re-emission and immediate unification of any newly produced [Dim_eq]s.
   Recursion into [unify_dim] stays explicit so this arm body lives above [unify_dim]. *)
let%track6_sexp solve_var_dim ~unify_dim ~stage origin env (v : dim_var) (dim2 : dim) :
    constraint_ list * _ =
  if dim_var_occurs_in_dim v dim2 then
    raise
    @@ Shape_error
         ( "occurs check failed: dimension variable occurs in its own definition",
           [ Dim_mismatch [ Var v; dim2 ] ] );
  (match dim2 with Dim { d = 0; _ } when is_non_zero env v -> refuse_zero_dim v dim2 | _ -> ());
  (* Preserve structural empty permission on [v] and its direct [Var] aliases before [visit_dims]
     rewrites those links to [Dim 0], since [marked_with] reads direct membership once a variable is
     concrete (gh-ocannl-3070). *)
  let env =
    match dim2 with
    | Dim { d = 0; _ } when may_be_empty env v ->
        let aliases =
          match Map.find env.dims_mentioning v with
          | None -> dim_var_set_empty
          | Some candidates ->
              Set.filter candidates ~f:(fun u ->
                  match find_dim env.dim_env u with
                  | Some (Solved_dim (Var r)) -> equal_dim_var r v
                  | _ -> false)
        in
        let missing = Set.diff (Set.add aliases v) env.emptiable_vars in
        if Set.is_empty missing then env else add_zero_permissions ~emptiable_vars:missing env
    | _ -> env
  in
  (* Unification merges the axes, so use-site resolvability is shared (gh-ocannl-544). A marked axis
     equated to a window passes the mark to the variables that determine its extent
     (gh-ocannl-2271). A padded kernel needs its own sizing use because the padded extent depends
     only on the output axis and stride. *)
  (match dim2 with
  | Var v2 ->
      if is_resolve_at_use_dim v then add_resolve_at_use_dim v2;
      if is_resolve_at_use_dim v2 then add_resolve_at_use_dim v
  | (Affine _ | Window_pair_offset _) when is_resolve_at_use_dim v ->
      Set.iter (collect_dim_vars ~extent_only:true dim2) ~f:add_resolve_at_use_dim
  | _ -> ());
  let ineqs = ref [] in
  (* The dim entries' visit, then the row entries': the order the whole maps ran in. *)
  let visit_dims env =
    let env, more = visit_dims_for_dim_solution env v ~value:dim2 in
    ineqs := more @ !ineqs;
    env
  in
  let visit_rows env =
    let env, more = visit_rows_for_dim_solution ~stage env v ~value:dim2 in
    (* Last of the emissions, so the row entries' re-emissions lead. *)
    ineqs := more @ !ineqs;
    env
  in
  let env =
    match find_dim env.dim_env v with
    | None -> record_dim_solution (visit_rows (visit_dims env)) v ~value:dim2
    | Some (Solved_dim _) -> assert false
    | Some (Bounds_dim { is_in_param; res; opnd; glb; constr; origin = origin1; _ } as in_) ->
        let origin = merge_origins origin origin1 in
        if is_in_param then ineqs := Terminal_dim (true, dim2, origin) :: !ineqs;
        let from_ = [%sexp_of: dim_var * dim_entry] (v, drop_origin in_) in
        (* The row visit takes the dim visit's environment; the constraint below reads the
           environment before both. *)
        let visited = visit_dims env in
        List.iter res ~f:(fun res ->
            ineqs := Dim_ineq { res = Var res; opnd = dim2; from_; origin } :: !ineqs);
        List.iter opnd ~f:(fun opnd ->
            ineqs := Dim_ineq { res = dim2; opnd = Var opnd; from_; origin } :: !ineqs);
        Option.iter glb ~f:(fun glb ->
            ineqs := Dim_ineq { res = glb; opnd = dim2; from_; origin } :: !ineqs);
        let extras, constr = apply_dim_constraint ~source:Equation ~stage dim2 constr env in
        let extras =
          if is_unconstrained_dim constr then extras
          else Dim_constr { d = dim2; constr; origin } :: extras
        in
        ineqs := extras @ !ineqs;
        record_dim_solution (visit_rows visited) v ~value:dim2
  in
  let dim_eqs, ineqs =
    List.partition_map !ineqs ~f:(function
      | Dim_eq { d1; d2; origin } -> Either.First ((d1, d2), origin)
      | ineq -> Either.Second ineq)
  in
  let f (ineqs, env) (ds, origin) =
    let more_ineqs, env = unify_dim ?settling:None ~stage origin ds env in
    (more_ineqs @ ineqs, env)
  in
  List.fold ~init:(ineqs, env) dim_eqs ~f

(* The GLB equality trial in [merge_by_equality] first commits at Stage 4. Give the Stage 2/3
   fixpoints the ambiguous tags before then: a trial can bind a component even when the equation
   that needs a different size is elsewhere on the worklist. *)
let defers_concat_tags ~stage = not (is_stage4_up stage)

let neutral_concat_pair xs ys =
  (* A variable can become a rigid symbol while the pair waits. Its identity survives neutral
     padding without requiring symbolic sum arithmetic. *)
  let endpoint dims =
    match neutral_zero_padded_var_of_concat dims with
    | Some v -> Some (Var v)
    | None -> (
        match partition_solved_dims (flatten_concat dims) with
        | solved, [ (Sym _ as sym) ]
          when List.for_all solved ~f:(fun s -> s.d = 0 && Option.is_none (concat_claim s)) ->
            Some sym
        | _ -> None)
  in
  Option.both (endpoint xs) (endpoint ys)

(* Equal sums need equal claims, but [default] and [bcast_if_1] fold alike at 0 and 1. Let each
   variable take its own tag first. The [merge_pairs] tier links both open window outputs and concat
   pairs only after the individual tag choices are exhausted. *)
let claim_pair ~unify_dim ?settling ~stage origin ~held env x y =
  if equal_dim_var x y then ([], env)
  else
    let link () = unify_dim ?settling:None ~stage origin (Var x, Var y) env in
    match settling with
    | Some s when s.merge_pairs ->
        let result = link () in
        s.settled <- true;
        result
    | _ when defers_concat_tags ~stage -> ([ held ], env)
    | _ -> link ()

(* Arithmetic equality of two concatenated axes in [unify_dim]. Cancel structurally-equal
   components, then reconcile the residual sums: a fully-solved side reduces to a [Dim] comparison;
   mixed solved/unsolved subtracts the solved part. A sole variable pair after cancelling only
   solved components waits for tag settlement. Nested stacking links the oldest variables first. *)
let%track6_sexp unify_concat_concat ~unify_dim ?settling ~stage origin ~held ~mismatch env
    (xs : dim list) (ys : dim list) : constraint_ list * _ =
  let xs = flatten_concat xs and ys = flatten_concat ys in
  let xs, ys, cancelled_open = cancel_common_dims xs ys in
  let solved_x, rest_x = partition_solved_dims xs in
  let solved_y, rest_y = partition_solved_dims ys in
  let sum_x = List.sum (module Int) solved_x ~f:(fun s -> s.d) in
  let sum_y = List.sum (module Int) solved_y ~f:(fun s -> s.d) in
  let basis_of solved =
    match reduce_solved_basis solved with
    | Some b -> b
    | None -> raise @@ mismatch "concat: conflicting dimension bases"
  in
  let basis_x = basis_of solved_x and basis_y = basis_of solved_y in
  let exceed () = raise @@ mismatch concat_excess_msg in
  let cancelled_zero = cancelled_open && sum_x = sum_y in
  let same_basis = String.equal basis_x basis_y in
  let named b = not (String.equal b default_basis) in
  (* A cancelled component can supply a missing claim on either side. Two different claims already
     conflict. Even after sizing an empty segment we still owe the original check: [k; u; 0_rgb] =
     [k; 0_rgb] cannot admit [k = 4_hsv]. *)
  let one_side dims sum basis =
    (* Check the residual even when the original sum must wait. An impossible zero (a rigid symbol
       or a window with a positive minimum) must still make a GLB trial demote. *)
    let more, env' =
      unify_dim ?settling ~stage origin (Concat dims, get_dim ~d:sum ~basis ()) env
    in
    if not (cancelled_zero && (defers_concat_tags ~stage || (same_basis && named basis_x))) then
      (more, env')
    else if phys_equal env' env then ([ held ], env)
    else (held :: more, env')
  in
  match (rest_x, rest_y) with
  | ([], _ | _, []) when cancelled_zero && defers_concat_tags ~stage && not same_basis ->
      if named basis_x && named basis_y then raise @@ mismatch "concat: conflicting dimension bases";
      ([ held ], env)
  | [], [] ->
      if cancelled_zero && named basis_x && same_basis then ([ held ], env)
      else
        unify_dim ?settling:None ~stage origin
          (get_dim ~d:sum_x ~basis:basis_x (), get_dim ~d:sum_y ~basis:basis_y ())
          env
  | [], _ ->
      (* The other side meets the solved size whole, its own solved claims included. *)
      if sum_x < sum_y then exceed ();
      one_side ys sum_x basis_x
  | _, [] ->
      if sum_y < sum_x then exceed ();
      one_side xs sum_y basis_y
  | [ Var x ], [ Var y ]
    when (not cancelled_open) && List.is_empty solved_x && List.is_empty solved_y ->
      (* Only solved, claim-free summands cancelled. Keep [x] = [y] as sums: unit tags can differ,
         and a named zero must still supply the other side's claim at total zero. An open summand
         could later supply that claim itself. Use [claim_pair] here so Stage 4 GLB trials link
         immediately, before a deferred arithmetic equation would be revisited. *)
      let held = Dim_eq { d1 = Concat rest_x; d2 = Concat rest_y; origin } in
      claim_pair ~unify_dim ?settling ~stage origin ~held env x y
  | _, _
    when let is_var = function Var _ -> true | _ -> false in
         (* The pure-nested-stacking case (PR #64): both residuals variables-only, of equal arity,
            with several pairs or a cancelled open component. This arm fires at any stage because
            the nested-stacking components are linked only through this equation. The incremental
            Stage1 solver (propagate_shapes / derive_projections) relies on it resolving early;
            gating it to stage 4 makes inference loop (Test 5 [[x1;x2];[x1;x2]]). Pairing discharges
            such an equation whole: no component is left for arithmetic to size, and no solved claim
            is asked of the variables (pairing across one dropped it: [[u; 2] = [k; 2_rgb]] paired
            [u = k] and refused [[2] = [2_rgb]], though [k = 3] arriving first gives [u = 3_rgb],
            gh-ocannl-2191).

            Everything else waits in the arithmetic arm below (gh-ocannl-2368). A residual holding a
            non-variable component (an unresolved [Affine] from a strided axis) is genuinely
            underdetermined (Codex P2). So is unequal arity or a solved size on a side: a stage-4+
            generalization once paired those too, and the leftover took whatever the arithmetic then
            gave it. [[a; b; c] = [d; e]] sized [c] to 0, which only a discardable component may
            take; [[a; b] = [4; e]] chose the split [b = 4]; [[a; b; 2] = [d; e]] refused a
            satisfiable equation. The constraints decide none of these. Equal solved sums need no
            pairing: the arithmetic arm cancels them and leaves the variables-only residuals, which
            this arm or the single-component unwrap discharges ([[s; a; b] = [s; c]] gives [c = a +
            b]). *)
         List.for_all rest_x ~f:is_var && List.for_all rest_y ~f:is_var && List.is_empty solved_x
         && List.is_empty solved_y
         && List.length rest_x = List.length rest_y ->
      (* After cancellation no variable appears on both sides, so linking the oldest pair strictly
         shrinks the free-variable count. Re-enter on the residual lists only. *)
      let oldest rest =
        List.filter_map rest ~f:(function Var v -> Some v | _ -> None)
        |> List.min_elt ~compare:compare_dim_var
      in
      let vx = Option.value_exn ~here:[%here] (oldest rest_x) in
      let vy = Option.value_exn ~here:[%here] (oldest rest_y) in
      let eq_constr, env = unify_dim ?settling:None ~stage origin (Var vx, Var vy) env in
      (* A sole pair here followed open cancellation. The link discharges the residual; re-entering
         on the original sums would reintroduce the cancelled component. *)
      if List.length rest_x = 1 then (eq_constr, env)
      else
        let more, env = unify_dim ?settling:None ~stage origin (Concat rest_x, Concat rest_y) env in
        (eq_constr @ more, env)
  | _, _ -> (
      (* Both sides still have unsolved residuals (and at least one side carries a solved size or a
         non-variable residual). Normalize the solved [Dim] components by cancelling the common
         solved size from both sides, so at most one side carries the remaining solved size
         (proposal: "normalize solved Dim components so that only one side carries the remaining
         solved size"). Distinct claims conflict. Each side keeps its own claim on its own residual,
         so the normalized equation demands what the original does. A side whose claim would be
         dropped (a zero residual, or a size-1 [bcast_if_1] one, which is the claim-free top) defers
         the equation unchanged: moving the claim across, or dropping it, decides a basis by
         whichever equation arrived first (gh-ocannl-2191). No negative size can arise here since
         the cancelled amount is the smaller of the two sums. *)
      let common = Int.min sum_x sum_y in
      if
        (not (String.equal basis_x default_basis))
        && (not (String.equal basis_y default_basis))
        && not (String.equal basis_x basis_y)
      then raise @@ mismatch "concat: conflicting dimension bases";
      let with_residual rest sum basis =
        let r = sum - common in
        let claims = not (String.equal basis default_basis) in
        let res = { d = r; basis; proj_id = None; site = None } in
        if claims && (r = 0 || Option.is_none (concat_claim res)) then None
        else if r = 0 then Some (Concat rest)
        else Some (Concat (rest @ [ Dim res ]))
      in
      match (with_residual rest_x sum_x basis_x, with_residual rest_y sum_y basis_y) with
      | Some d1, Some d2 -> ([ Dim_eq { d1; d2; origin } ], env)
      | _ -> ([ held ], env))

(* A concatenated axis equals a solved size in [unify_dim]: subtract the solved components and bind,
   settle or defer the residual. [held] and [mismatch] preserve the caller's original [(dim1, dim2)]
   orientation across both sides of the mirrored or-pattern. *)
let%track6_sexp unify_concat_dim ~unify_dim ~settle_open ?settling ~stage origin ~held ~mismatch env
    (xs : dim list) (n : solved_dim) : constraint_ list * _ =
  let d = Dim n in
  let xs = flatten_concat xs in
  let solved, rest = partition_solved_dims xs in
  let sum = List.sum (module Int) solved ~f:(fun s -> s.d) in
  let solved_basis =
    match reduce_solved_basis solved with
    | Some b -> b
    | None -> raise @@ mismatch "concat: conflicting dimension bases"
  in
  let residual = n.d - sum in
  if residual < 0 then raise @@ mismatch concat_excess_msg;
  let conflict () = raise @@ mismatch "concat: conflicting dimension bases" in
  (* The residual takes [n]'s own tag, the only basis the whole sum can meet [n] under once solved:
     a solved claim other than [n]'s is refused now, as the fully solved arm below refuses it later,
     [n]'s [default] included (gh-ocannl-2191; merging the claim into the residual accepted [[1_a;
     u] = 4_default] while [[1_a; 3_a] = 4_default] is refused). Lazy: a fully solved sum keeps the
     solved arm's own refusal ([different bases]). *)
  let top = String.equal n.basis bcast_if_1 && n.d <= 1 in
  (* Under [sum_solved_components], a concrete [Concat] never folds to [0_(bcast_if_1)] or
     [1_(bcast_if_1)]: [concat_claim] is [None] for [bcast_if_1] at size <= 1, so the sum takes
     [default_basis] (or a named claim). Reject open [Concat = 0/1_(bcast_if_1)] immediately so
     residual inference cannot produce a binding that answer-first replay refuses
     (gh-ocannl-2948). *)
  if top && not (List.is_empty rest) then
    raise @@ mismatch "solved dimensions for axis: different bases";
  let residual_basis =
    lazy
      (if String.equal solved_basis default_basis || String.equal solved_basis n.basis then n.basis
       else conflict ())
  in
  (* [n]'s claim must land on an unsolved component when no solved one carries it. A size-1
     [bcast_if_1] residual is the claim-free top: one unknown component cannot carry the claim, and
     several defer unchanged until one is solved. A zero residual carries no claim unless an
     explicit named zero is stated on an emptiable variable (handled below). *)
  let lost_claim () =
    Option.is_some (concat_claim n)
    && String.equal solved_basis default_basis
    && (residual = 0
       || Option.is_none
            (concat_claim
               { d = residual; basis = Lazy.force residual_basis; proj_id = None; site = None }))
  in
  match rest with
  (* An explicitly stated named zero (e.g. [0_rgb]) on an emptiable variable can satisfy a
     zero-residual claim under [sum_solved_components]; hold while emptiability aliases can still
     register (Stage 1) or while [v] may be empty, rather than speculating the claim or conflicting
     prematurely (gh-ocannl-2948). At total extent zero, the only remaining component must supply
     the named zero. A positive total keeps the existing lost-claim rule. *)
  | [ Var v ]
    when residual = 0
         && Option.is_some (concat_claim n)
         && String.equal solved_basis default_basis
         && (may_be_empty env v || not (is_stage2_up stage)) ->
      if
        (* This tag is forced, so supply it before settlement can choose an optional zero default
           for the same component in another sum. *)
        n.d = 0 && is_stage2_up stage && may_be_empty env v
      then (
        let result = unify_dim ?settling:None ~stage origin (Var v, d) env in
        Option.iter settling ~f:(fun s -> s.settled <- true);
        result)
      else ([ held ], env)
  | [ _ ] when lost_claim () -> conflict ()
  | _ :: _ :: _ when lost_claim () -> ([ held ], env)
  | [ Var v ] when residual = 0 -> (
      (* Concatenation arithmetic never sizes a non-emptiable component to 0, which is not a size an
         axis may have (gh-ocannl-2316, gh-ocannl-2418): only a component whose spec lets it be
         empty may take 0, also under an alias it was equated with ([may_be_empty]). The basis is
         decided first, so a conflicting claim still refuses (and a GLB merge still demotes to the
         broadcast top). Hold as [Dim_eq] until the Stage 2+ fixpoint ([settling]) so explicit zero
         equations and bounds register first and any conflicting zero basis (e.g. [0_hsv] against
         [4_rgb]) is caught rather than accepted by a basis-free [Dim_size 0]; at fixpoint, adopt a
         compatible [Dim 0] GLB basis or fall back to [0_default] (gh-ocannl-2948). When [v] may not
         be empty, wait so a stated [0] meets the same verdict in every order. *)
      ignore (Lazy.force residual_basis : string);
      match settling with
      | Some settling when may_be_empty env v && is_stage2_up stage ->
          let sized =
            match find_dim env.dim_env v with
            | Some (Bounds_dim { glb = Some (Dim ({ d = 0; _ } as g)); _ })
              when Option.is_none (concat_claim g) || String.equal g.basis solved_basis ->
                Dim g
            | _ -> get_default_dim ~d:0 ()
          in
          let constrs, env' = unify_dim ?settling:None ~stage origin (Var v, sized) env in
          settling.settled <- true;
          (constrs, env')
      | _ -> ([ held ], env))
  | [] ->
      (* Fully solved: the sum meets [d] under [solved_basis], not [residual_basis]. A residual
         component is a variable, and binding it records the merged tag, so a named size claims it
         once and for all. A solved sum records nothing: were its [default] claim-free here, an
         all-integer [2^3] would take [rgb 5] and later [hsv 5] alike, merging the two named bases
         silently. So [2^3] keeps [default] and is refused against a named size, while [2^a] is
         accepted with [a] taking the claim (gh-ocannl-2093). [subst_dim] usually sums such an axis
         before it gets here, by the same rule ([sum_solved_components]). The principled answer, an
         integer component taking a slice of its partner's basis, is gh-ocannl-2095. *)
      unify_dim ?settling:None ~stage origin (get_dim ~d:sum ~basis:solved_basis (), d) env
  | [ c ]
    when (Option.is_some settling || defers_concat_tags ~stage)
         && residual = 1
         && String.equal (Lazy.force residual_basis) default_basis ->
      (* Inside [settle_window] (e.g. [2*Concat[i] = 2] or [window ~kernel:2_rgb [1_default; x] =
         3_rgb] with [4_default ⊑ x]), both [1_default] and [1_(bcast_if_1)] are claim-free and fold
         to [1_default] under [sum_solved_components]. Try [default] first and fall back to
         [bcast_if_1] via [settle_open], which also holds the ordinary equation until settlement
         during registration (gh-ocannl-3000). *)
      let solve_res basis = unify_dim ?settling ~stage origin (c, get_dim ~d:1 ~basis ()) env in
      settle_open [ default_basis; bcast_if_1 ] ~solve:solve_res
  | [ c ] ->
      (* Subtracting solved components leaves an equivalent equation: a window in the residual still
         needs to settle as part of the original equation. *)
      unify_dim ?settling ~stage origin
        (c, get_dim ~d:residual ~basis:(Lazy.force residual_basis) ())
        env
  | _ ->
      (* Multiple unsolved components remain: defer the NORMALIZED residual (solved components
         subtracted) unless subtracting solved components would turn a named claim into the
         claim-free broadcast top ([0/1_(bcast_if_1)]) or lose the solved claim on a zero residual
         (gh-ocannl-2191, gh-ocannl-2948). *)
      let basis = Lazy.force residual_basis in
      if
        (String.equal basis bcast_if_1 && residual <= 1)
        || (residual = 0 && not (String.equal solved_basis default_basis))
      then ([ held ], env)
      else ([ Dim_eq { d1 = Concat rest; d2 = get_dim ~d:residual ~basis (); origin } ], env)

let%track6_sexp rec unify_dim ?settling ~stage origin (eq : dim * dim) env : constraint_ list * _ =
  let dim1 : dim = subst_dim env @@ fst eq and dim2 : dim = subst_dim env @@ snd eq in
  (* When an alias [Var x = Var w] arrives after [w] was already bound to [Dim 0], preserve [w]'s
     structural empty permission onto [x] (unless [x] is required non-zero) before [solve_var_dim]
     binds [x := Dim 0], matching the alias-before-zero order (gh-ocannl-3070). *)
  let env =
    if Set.is_empty env.emptiable_vars then env
    else
      match (eq, dim1, dim2) with
      | (Var src, Var dst), Dim { d = 0; _ }, Var _ -> share_emptiable_var env ~src ~dst
      | (Var dst, Var src), Var _, Dim { d = 0; _ } -> share_emptiable_var env ~src ~dst
      | _ -> env
  in
  let held = Dim_eq { d1 = dim1; d2 = dim2; origin } in
  let mismatch msg = Shape_error (msg, [ Dim_mismatch [ dim1; dim2 ] ]) in
  let input_extent_of = function Dim { d; _ } -> Some d | _ -> None in
  validate_valid_windows
    ~trace:[ Dim_mismatch [ dim1; dim2 ] ]
    ?input_extent:(input_extent_of dim2) dim1;
  validate_valid_windows
    ~trace:[ Dim_mismatch [ dim1; dim2 ] ]
    ?input_extent:(input_extent_of dim1) dim2;
  (* Two windows over one extent say their inputs coincide, and their outputs need not: the basis
     rule is not injective, so [1_(bcast_if_1)] and [1_default] under [default] kernels both derive
     a [default] input. The size equation is a whole-dim equation, which would equate the outputs'
     tags too, and its helper window's [default] kernel carries a tag the windows do not
     (gh-ocannl-2038: refused pair-first and accepted solved-first, and an inert [2_(bcast_if_1)]
     became the top at size 1, accepted pair-first and refused solved-first). So while an output is
     open the pair waits: once a side is solved, the solved arms decide sizes and tags exactly, the
     other output's tag through [window_bases]. Only at a closing fixpoint, where nothing else will
     solve either output and closure would size each one on its own, does the size equation apply;
     the pair stays with it, to check the tags once closure solves the outputs (gh-ocannl-1968's
     reason as well). Rigid outputs are decided at once, since nothing would ever solve them: their
     tags are fixed, so the equation is exact unless a kernel claims a tag, which keeps the pair. *)
  let window_pair ?(kernels = []) ~s1 ~span1 ~o1 ~s2 ~span2 ~o2 () =
    match window_pair_equation ~s1 ~span1 ~o1 ~s2 ~span2 ~o2 with
    | `Equate eq -> (
        let is_open = not (Set.is_empty (Set.union (vars_of_dim o1) (vars_of_dim o2))) in
        match settling with
        | _ when not is_open ->
            let constrs, env' = unify_dim ~stage origin eq env in
            if List.for_all kernels ~f:is_claim_free then (constrs, env')
            else if phys_equal env' env then ([ held ], env)
            else (held :: constrs, env')
        | None -> ([ held ], env)
        | Some { merge_pairs = false; _ } -> ([ held ], env)
        | Some settling ->
            (* The settling goes along: outputs that are windows themselves reduce to a nested pair,
               which would wait again without it. *)
            let constrs, env' = unify_dim ~settling ~stage origin eq env in
            if phys_equal env' env then ([ held ], env)
            else (
              settling.settled <- true;
              (held :: constrs, env')))
    | `Defer -> ([ held ], env)
    | `Refuse msg -> raise @@ mismatch msg
  in
  (* Several tags satisfy the equation. [default] suits every window, but a bound on the variable or
     a nested window can rule it out, so it goes first and the rest follow. A candidate must bind
     something: one waiting on a nested window's kernel settles nothing, and this equation stays
     with it. The last candidate needs no vetting, since the solver will say what is wrong with it.
     A deferral leaves the environment as it was. A refused candidate -- one binding nothing, one
     [fits] refuses, one raising before the next is tried -- also leaves the module-level inference
     state as it was: its solve can share a use-site mark across a [Var = Var] merge before it fails
     (gh-ocannl-2129). *)
  let settle_open bases ~solve =
    match settling with
    | None -> ([ held ], env)
    | Some settling -> (
        let attempt ~vet basis =
          let saved = capture_globals () in
          match solve basis with
          | constrs, env'
            when (not (phys_equal env' env)) && ((not vet) || settling.fits constrs env') ->
              Some (constrs, env')
          | _ ->
              (Restore.globals [@alert "-session_boundary"]) saved;
              None
          | exception (Shape_error _ as e) when vet ->
              (Restore.globals [@alert "-session_boundary"]) saved;
              raise e
        in
        let rec first_fit = function
          | [] -> assert false
          | [ basis ] -> attempt ~vet:false basis
          | basis :: rest -> (
              match attempt ~vet:true basis with
              | Some _ as fit -> fit
              | None -> first_fit rest
              | exception Shape_error _ -> first_fit rest)
        in
        let others = List.filter bases ~f:(Fn.non (String.equal default_basis)) in
        let fit = first_fit (default_basis :: others) in
        settling.settled <- Option.is_some fit;
        match fit with None -> ([ held ], env) | Some result -> result)
  in
  (* The bases a solved side leaves the open one: none refuses the equation with [conflict], one
     decides it, and [settle_open] tries several in turn. *)
  let solve_by_bases ~conflict ~solve ?(settle = solve) bases =
    match bases with
    | [] -> raise @@ mismatch conflict
    | [ basis ] -> solve basis
    | bases -> settle_open bases ~solve:settle
  in
  (* Settling a window's output on [basis] solves it, then re-unifies the equation it sizes. *)
  let then_reunify solve basis =
    let constrs, env = solve basis in
    let more, env = unify_dim ~stage origin (dim1, dim2) env in
    (constrs @ more, env)
  in
  match (dim1, dim2) with
  | Dim { d = d1; basis = b1; _ }, Dim { d = d2; basis = b2; _ } when not (String.equal b1 b2) ->
      (* Strict equality checks sizes too, even against the broadcast top. Do not blame its tag when
         the extents already disagree (gh-ocannl-2132). *)
      let reason = if d1 = d2 then "different bases" else "different sizes" in
      raise @@ mismatch ("solved dimensions for axis: " ^ reason)
  | Dim { d = d1; basis = _; _ }, Dim { d = d2; basis = _; _ } when d1 = d2 ->
      (* Basis is total now: equality of two solved dims requires both equal size and equal tag (the
         preceding arm already rejected unequal tags). There is no unspecified ([None]) side to
         propagate a basis onto, so the old upgrade-var pass is gone — variable solving records the
         already-total [Dim] exactly. *)
      ([], env)
  | Sym { sym = s1; sym_basis = b1; _ }, Sym { sym = s2; sym_basis = b2; _ }
    when Ir.Indexing.equal_static_symbol s1 s2 ->
      (* A symbolic dimension is a rigid constant: equal only to itself (and, mirroring [Dim],
         requiring equal basis tags). Distinct symbols and [Sym] vs. concrete [Dim] fall through to
         the final mismatch arm. *)
      if String.equal b1 b2 then ([], env)
      else raise @@ mismatch "solved dimensions for axis: different bases"
  | Var v1, Var v2 when equal_dim_var v1 v2 -> ([], env)
  (* Two arms, not an or-pattern: a guard failing on the first alternative would skip the second. An
     arm that rewrites the equation into an equivalent one passes [settling] on, so a window or a
     window pair inside it settles as this equation would (gh-ocannl-2038). *)
  | Affine { stride; over; conv; stride_offset = _ }, dim when is_identity_window ~stride ~conv ->
      unify_dim ?settling ~stage origin (over, dim) env
  | dim, Affine { stride; over; conv; stride_offset = _ } when is_identity_window ~stride ~conv ->
      unify_dim ?settling ~stage origin (over, dim) env
  (* Nonidentity strides are not injective in their basis: cancelling common strides while outputs
     are open would equate the top with [default]. The general padded pair arm below holds their
     size equation until closure, as it does for valid windows. *)
  | Affine { stride; over = Dim s; conv = None | Some { use_padding = true; _ }; _ }, dim
  | dim, Affine { stride; over = Dim s; conv = None | Some { use_padding = true; _ }; _ } ->
      (* stride_offset doesn't contribute to shapes when conv = None or use_padding = true *)
      unify_dim ?settling ~stage origin
        (get_dim ~d:(stride * s.d) ~basis:(stride_input_basis ~stride s) (), dim)
        env
  | Affine { stride; over; conv = (None | Some { use_padding = true; _ }) as conv; _ }, Dim s
  | Dim s, Affine { stride; over; conv = (None | Some { use_padding = true; _ }) as conv; _ } ->
      (* stride_offset doesn't contribute to shapes when conv = None or use_padding = true *)
      if s.d >= 0 && s.d % stride = 0 then
        let d = s.d / stride in
        let solve_over basis = unify_dim ?settling ~stage origin (get_dim ~d ~basis (), over) env in
        solve_by_bases ~conflict:"stride: conflicting dimension bases" ~solve:solve_over
          ~settle:(then_reunify solve_over)
          (window_bases ~size:d ~tags:[ s.basis ] ~derives:(fun extent ->
               String.equal (stride_input_basis ~stride extent) s.basis))
      else raise @@ mismatch (incompatible_stride_message ~conv ~stride ~input_size:s.d)
  | Window_pair_offset { stride; over = Dim s; span }, dim
  | dim, Window_pair_offset { stride; over = Dim s; span } ->
      let basis =
        derived_window_basis s { d = span; basis = default_basis; proj_id = None; site = None }
      in
      let d = (stride * (s.d - 1)) + span in
      if d < 1 then raise @@ mismatch "solved dimensions for axis: incompatible stride";
      unify_dim ?settling ~stage origin (get_dim ~d ~basis (), dim) env
  | Window_pair_offset { stride; over; span }, Dim s
  | Dim s, Window_pair_offset { stride; over; span } ->
      let numerator : int = s.d - span in
      if numerator >= 0 && numerator % stride = 0 then
        let d = (numerator / stride) + 1 in
        let solve_over basis = unify_dim ?settling ~stage origin (get_dim ~d ~basis (), over) env in
        let kernel = { d = span; basis = default_basis; proj_id = None; site = None } in
        solve_by_bases
          ~conflict:"convolution: conflicting dimension bases between stride and kernel"
          ~solve:solve_over ~settle:(then_reunify solve_over)
          (window_output_bases ~size:d ~input:s ~kernel)
      else raise @@ mismatch "solved dimensions for axis: incompatible stride"
  | ( Affine
        { stride; over = Dim s; conv = Some { dilation; kernel = Dim k; use_padding = false }; _ },
      dim )
  | ( dim,
      Affine
        { stride; over = Dim s; conv = Some { dilation; kernel = Dim k; use_padding = false }; _ } )
    ->
      (* input_size = stride * (output_size - 1) + effective_kernel_span; entry validation above has
         already enforced [k.d >= 1]. *)
      let span = effective_kernel_span ~dilation ~kernel_size:k.d in
      let basis = derived_window_basis s k in
      unify_dim ?settling ~stage origin
        (get_dim ~d:((stride * (s.d - 1)) + span) ~basis (), dim)
        env
  | Affine { stride; over; conv = Some { dilation; kernel = Dim k; use_padding = false }; _ }, Dim s
  | Dim s, Affine { stride; over; conv = Some { dilation; kernel = Dim k; use_padding = false }; _ }
    ->
      (* Reverse: solve for output_size given input_size s. input_size = stride * (output_size - 1)
         + effective_kernel_span output_size = (input_size - effective_kernel_span) / stride + 1 *)
      let span : int = effective_kernel_span ~dilation ~kernel_size:k.d in
      let numerator : int = s.d - span in
      if numerator >= 0 && numerator % stride = 0 then
        let d = (numerator / stride) + 1 in
        let solve_over basis = unify_dim ?settling ~stage origin (get_dim ~d ~basis (), over) env in
        solve_by_bases
          ~conflict:"convolution: conflicting dimension bases between stride and kernel"
          ~solve:solve_over ~settle:(then_reunify solve_over)
          (window_output_bases ~size:d ~input:s ~kernel:k)
      else raise @@ mismatch "solved dimensions for axis: incompatible stride"
  | ( (Affine { stride; over = Dim s; conv = Some { dilation; kernel; use_padding = false }; _ } as
       window),
      Dim i )
  | ( Dim i,
      (Affine { stride; over = Dim s; conv = Some { dilation; kernel; use_padding = false }; _ } as
       window) ) -> (
      (* Infer kernel dimension from the relationship: input_size = stride * (output_size - 1) +
         effective_kernel_span effective_kernel_span = input_size - stride * (output_size - 1) *)
      let span = i.d - (stride * (s.d - 1)) in
      match
        kernel_size_of_span
          ~trace:[ Dim_mismatch [ dim1; dim2 ] ]
          ~window ~stride ~dilation ~kernel
          ~output_extent:(fun () -> Some s.d)
          ~span ()
      with
      | Some k ->
          (* The sizes pick the kernel's size, and the rule its tag, as for an open output. The
             equation is re-unified with the kernel solved, for the identity's basis
             (gh-ocannl-1824: a kernel solved before the equation met the solved arms' check, one
             inferred here skipped it). *)
          let solve_kernel basis =
            (* A nested stride may itself need a basis choice at the fixpoint. Its inverse is part
               of this window equation, so it receives the same settling capability. *)
            let constrs, env' =
              unify_dim ?settling ~stage origin (kernel, get_dim ~d:k ~basis ()) env
            in
            (* A composite kernel can defer its own equation. Re-enter the window only once
               substitution sizes it. With no binding, the window already carries that equation:
               adding its deferred inverse each pass would grow the list forever. *)
            match subst_dim env' kernel with
            | Dim _ ->
                let more, env' = unify_dim ~stage origin (dim1, dim2) env' in
                (constrs @ more, env')
            | _ when phys_equal env' env -> ([ held ], env')
            | _ -> (constrs @ [ held ], env')
          in
          solve_by_bases
            ~conflict:"convolution: conflicting dimension bases between stride and kernel"
            ~solve:solve_kernel
            (window_kernel_bases ~stride ~dilation ~size:k ~input:i ~extent:s)
      | None -> raise @@ mismatch "solved dimensions for axis: cannot infer kernel dimension")
  | d1, d2 when Option.is_some (pair_window d1) && Option.is_some (pair_window d2) ->
      (* Shared window-pair reduction (gh-ocannl-1823, gh-ocannl-2038, gh-ocannl-2950): a padded
         window or plain affine spans its stride and goes first against a valid window or
         {!Window_pair_offset}; otherwise preserve operand order so nested reductions keep
         origin/master's closing dependency. *)
      let is_padded = function
        | Affine { conv = None | Some { use_padding = true; _ }; _ } -> true
        | _ -> false
      in
      let kernel_of = function
        | Affine { conv = Some { kernel = Dim k; use_padding = false; _ }; _ } -> [ k ]
        | _ -> []
      in
      let d1, d2 = if is_padded d2 && not (is_padded d1) then (d2, d1) else (d1, d2) in
      let s1, span1, o1 = Option.value_exn (pair_window d1)
      and s2, span2, o2 = Option.value_exn (pair_window d2) in
      window_pair ~kernels:(kernel_of d1 @ kernel_of d2) ~s1 ~span1 ~o1 ~s2 ~span2 ~o2 ()
  (* A kernel can be a concatenation residual or a window itself. Rigid symbolic kernels have no
     variables to solve and still take the ordinary mismatch check. Keep the guarded arms separate:
     either side may be a window, and a failed or-pattern guard would skip the other side. *)
  | Affine { conv = Some { kernel; use_padding = false; _ }; _ }, _
    when not (Set.is_empty (vars_of_dim kernel)) ->
      ([ held ], env)
  | _, Affine { conv = Some { kernel; use_padding = false; _ }; _ }
    when not (Set.is_empty (vars_of_dim kernel)) ->
      ([ held ], env)
  (* gh-ocannl-2916, gh-ocannl-2948: hold a bare-variable neutral zero-padded self-equation
     symmetrically before the occurs check until [v] is solved, so [sum_solved_components] decides
     basis compatibility once [v] is concrete (e.g. accepting [4_default] and [0_rgb] while refusing
     [0_(bcast_if_1)] and [1_(bcast_if_1)]). *)
  | Var v, Concat dims when is_zero_padded_var v dims -> ([ held ], env)
  | Concat dims, Var v when is_zero_padded_var v dims -> ([ held ], env)
  | Var v, dim2 | dim2, Var v -> solve_var_dim ~unify_dim ~stage origin env v dim2
  | Concat [], d | d, Concat [] ->
      (* An empty concat is the size-0 axis. *)
      unify_dim ?settling ~stage origin (get_default_dim ~d:0 (), d) env
  | Concat xs, Concat ys -> (
      (* Keep neutral pairs together before singleton peeling: [x := [y; 0]] would give the
         component the folded sum's tag (gh-ocannl-2948, gh-ocannl-3000). *)
      match neutral_concat_pair xs ys with
      | Some (Var x, Var y) -> claim_pair ~unify_dim ?settling ~stage origin ~held env x y
      | Some pair -> unify_dim ?settling ~stage origin pair env
      | None -> (
          match (xs, ys) with
          | [ x ], dims | dims, [ x ] -> unify_dim ?settling ~stage origin (x, Concat dims) env
          | _ -> unify_concat_concat ~unify_dim ?settling ~stage origin ~held ~mismatch env xs ys))
  (* Against a [Dim], keep even a singleton under the sum's basis and zero rules. *)
  | Concat [ x ], ((Sym _ | Affine _ | Window_pair_offset _) as d)
  | ((Sym _ | Affine _ | Window_pair_offset _) as d), Concat [ x ] ->
      unify_dim ?settling ~stage origin (x, d) env
  | Concat xs, Dim n | Dim n, Concat xs ->
      unify_concat_dim ~unify_dim ~settle_open ?settling ~stage origin ~held ~mismatch env xs n
  | Concat _, Sym _ | Sym _, Concat _ ->
      (* gh-490 v1: reconciling a concatenation's component sum with a symbolic extent requires
         symbolic arithmetic; fail fast rather than defer forever. (A concat whose components cancel
         structurally against another concat's [Sym] components is already handled above.) *)
      raise @@ mismatch "concat axis cannot be equated with a symbolic dimension"
  | Concat _, _ | _, Concat _ ->
      (* Concat against a not-yet-reducible dimension (e.g. an unresolved affine): defer rather than
         reject, so a later substitution can make progress. *)
      ([ Dim_eq { d1 = dim1; d2 = dim2; origin } ], env)
  | _ ->
      (* Note: at the unify_dim phase, it's strict equality (no broadcasting). *)
      raise @@ mismatch "solved dimensions for axis: mismatch"

let drop_from_end l n = List.rev @@ List.drop (List.rev l) n
let take_from_end (l : dim list) (n : int) : dim list = List.rev @@ List.take (List.rev l) n
let kind_name = function `Batch -> "batch" | `Input -> "input" | `Output -> "output"

let format_param_sites sites =
  (* A quoted name escapes its own quotes and backslashes, so [Shape.error_to_string_hum] can tell
     where it ends (gh-ocannl-2769). *)
  let quoted name =
    "\""
    ^ String.concat_map name ~f:(function '"' -> "\\\"" | '\\' -> "\\\\" | c -> String.of_char c)
    ^ "\""
  in
  match sites with
  | [] -> None
  | [ { param_name; param_kind } ] ->
      Some ([%string "parameter %{quoted param_name} (%{kind_name param_kind})"], false)
  | sites ->
      let parts =
        List.map sites ~f:(fun { param_name; param_kind } ->
            [%string "%{quoted param_name} (%{kind_name param_kind})"])
      in
      Some ("parameters " ^ String.concat ~sep:", " parts, true)

(* The refusal of parameter axes nothing sized; [what] names them and what became of them. *)
let hidden_dims_error what trace =
  Shape_error ("You forgot to specify the hidden dimension(s): " ^ what, trace)

let check_parameter_outputs env =
  List.iter (Session.get parameter_outputs) ~f:(fun (r, origin) ->
      let sized = subst_row env r in
      if List.is_empty (sized.beg_dims @ sized.dims) then
        let who =
          match format_param_sites (param_sites_of_origin ~all:true origin) with
          | Some (s, _) -> s
          | None -> "parameter output row"
        in
        raise
        @@ hidden_dims_error (who ^ " closed empty")
             [ Constraint_failed (Terminal_row (true, r, origin)); Row_mismatch [ sized ] ])

(* Both marks read through aliases: a component equated with a fresh representative is still refused
   here ([is_concat_component]), while one whose class may be guessed to 0 ([closure_guesses_empty],
   [Block]'s discardable vars only) is exempt; structural emptiability alone does not license
   closure to guess a component to 0 (gh-ocannl-2368, gh-ocannl-2418). *)
let refuse_concat_component_guess env v =
  if is_concat_component env v && not (closure_guesses_empty env v) then
    raise
    @@ Shape_error
         ( [%string
             "the size of the concatenation component %{Dim_var.to_string v} is not determined, \
              and closure does not guess one: it is a segment of the axis, not a broadcast. Size \
              it: capture the component (the spec's trailing label list) and Shape.set_dim it, \
              write its size as an integer component (e.g. 2^o => o), or pass the operation's \
              result dims explicitly"],
           [ Dim_mismatch [ Var v ] ] )

(* Solve [d1 = d2], putting what it leaves ahead of the accumulated constraints. *)
let solve_dim_eq ~stage origin ~eq_origin (ineqs, env) (d1, d2) : constraint_ list * _ =
  let origin = merge_origins eq_origin origin in
  let more_ineqs, env = unify_dim ~stage origin (d1, d2) env in
  (* [unify_dim] solves everything it can eagerly (recursing internally); any [Dim_eq] it RETURNS is
     a deferral that cannot progress in the current env (e.g. a conv axis whose kernel dimension is
     still a variable, or a concat residual). Deferrals are idempotent, so re-solving them here
     would loop forever (gh-496) — accumulate them for the driver's next pass instead. *)
  (more_ineqs @ ineqs, env)

(* Equate the last [len] axes of [dims1] and [dims2]. *)
let unify_suffix ~stage origin init dims1 dims2 len : constraint_ list * _ =
  let dims1 = take_from_end dims1 len and dims2 = take_from_end dims2 len in
  List.fold ~init ~f:(fun acc (d1, d2) ->
      try solve_dim_eq ~stage origin ~eq_origin:origin acc (d1, d2)
      with Shape_error (s, trace) ->
        raise @@ Shape_error (s, Constraint_failed (Dim_eq { d1; d2; origin }) :: trace))
  @@ List.zip_exn dims1 dims2

(* What a row equation is once [match_flanks] has equated the axes its two sides' flanks share.
   [Solves value]: the open side's flanks are used up, so its variable equals [value]. [Crosses]:
   each side has axes left for the other side's variable to cover, and neither variable is
   solved. *)
type matched_flanks = Solves of row | Crosses of crossing

(* [lead.<lead_var> = <trail_var>.trail], both flanks nonempty and the variables distinct: a word
   equation whose residue depends on the eventual rank, |lead| + |lead_var| = |trail_var| +
   |trail|. *)
and crossing = {
  lead : dim list;
  lead_var : row_var;
  trail_var : row_var;
  trail : dim list;
  crossing_prov : provenance;
}
[@@deriving sexp_of]

(* Match the flanks of [r1], open over [v], against [r2]. The caller orients the equation: an open
   [r2] is over another variable and has more trailing axes than [r1], or as many and no fewer
   leading ones; a closed [r2] has at least as many axes as [r1]'s flanks. *)
let%debug5_sexp match_flanks ~stage origin ~(v : row_var) ~(r1 : row) ~(r2 : row) env :
    matched_flanks * (constraint_ list * _) =
  let { beg_dims = beg_dims1; dims = dims1; bcast = _; prov = _ } : row = r1 in
  let dims1_l : int = List.length dims1 and beg_dims1_l : int = List.length beg_dims1 in
  let dims2_l : int = List.length r2.dims and beg_dims2_l : int = List.length r2.beg_dims in
  let prov = merge_provenance r1.prov r2.prov in
  match r2.bcast with
  | Row_var v2 ->
      refuse_retired_read ~table:"the row-variable marks" (row_var_id v);
      refuse_retired_read ~table:"the row-variable marks" (row_var_id v2);
      if Set.mem (Session.get safe_to_guess) v2 then add_safe_to_guess v;
      if Set.mem (Session.get used_in_spec_or_compose) v2 then add_used_in_spec_or_compose v;
      if Set.mem (Session.get used_in_pointwise) v2 then add_used_in_pointwise v;
      if Set.mem (Session.get safe_to_guess) v then add_safe_to_guess v2;
      if Set.mem (Session.get used_in_spec_or_compose) v then add_used_in_spec_or_compose v2;
      if Set.mem (Session.get used_in_pointwise) v then add_used_in_pointwise v2;
      (* Unification merges the rows, so use-site resolvability is shared. *)
      if is_resolve_at_use v2 then add_resolve_at_use v;
      if is_resolve_at_use v then add_resolve_at_use v2;
      let result =
        try unify_suffix ~stage origin ([], env) dims1 r2.dims dims1_l
        with Shape_error (s, trace) -> raise @@ Shape_error (s, Row_mismatch [ r1; r2 ] :: trace)
      in
      let dims = drop_from_end r2.dims dims1_l in
      let beg_dims_l = min beg_dims1_l beg_dims2_l in
      let result =
        unify_suffix ~stage origin result (List.rev beg_dims1) (List.rev r2.beg_dims) beg_dims_l
      in
      let matched =
        match List.drop beg_dims1 beg_dims_l with
        | [] -> Solves { beg_dims = List.drop r2.beg_dims beg_dims_l; dims; bcast = r2.bcast; prov }
        | lead ->
            (* [r2]'s leading flank is the shorter one here, so none of it is left. *)
            Crosses { lead; lead_var = v; trail_var = v2; trail = dims; crossing_prov = prov }
      in
      (matched, result)
  | Broadcastable ->
      (* r2 is closed with structural flanks beg_dims2/dims2. We match r1.beg_dims1 outer-left and
         r1.dims1 outer-right against r2's flat axis list. The middle (axes absorbed by v) preserves
         r2's structural split: anything remaining in r2.beg_dims becomes value.beg_dims; anything
         remaining in r2.dims becomes value.dims. r1's flanks may spill over into r2's other flank
         if r1's flank length exceeds r2's matching flank length — handled below. *)
      let r2_flat = r2.beg_dims @ r2.dims in
      (* [unify_row]'s axis-count check raised for a closed [r2] too short for [r1]'s flanks. *)
      let beg_overlap = min beg_dims1_l beg_dims2_l in
      let end_overlap = min dims1_l dims2_l in
      let beg_spill = beg_dims1_l - beg_overlap in
      let end_spill = dims1_l - end_overlap in
      let value_beg_dims =
        r2.beg_dims |> Fn.flip List.drop beg_overlap |> Fn.flip drop_from_end end_spill
      in
      let value_dims =
        r2.dims |> Fn.flip List.drop beg_spill |> Fn.flip drop_from_end end_overlap
      in
      let result =
        List.zip_exn beg_dims1 (List.take r2_flat beg_dims1_l)
        @ List.zip_exn dims1 (take_from_end r2_flat dims1_l)
        |> List.fold ~init:([], env) ~f:(solve_dim_eq ~stage origin ~eq_origin:origin)
      in
      (Solves { beg_dims = value_beg_dims; dims = value_dims; bcast = Broadcastable; prov }, result)

(* Commit [v = value], [value] being what {!match_flanks} left of the equation between [rows]. The
   result is the constraints that stay in flight as they are, then those the caller solves on top of
   them in the resulting environment: [ineqs], what [v]'s bounds and constraint say of [value], and
   what the solution's visit of the other entries emitted. *)
let%debug5_sexp record_row_solution ~(stage : stage) origin ~(rows : row list) (v : row_var)
    (value : row) ((ineqs : constraint_ list), env) : constraint_ list * constraint_ list * _ =
  (* Flank unification can have solved a dimension variable that also occurs in [value]'s absorbed
     axes: re-substitute in the post-flank [env] before handing it to [apply_row_constraint],
     [visit_rows_for_row_solution], or [solve_row] ([apply_row_constraint] writes no [Solved_dim] or
     [Solved_row], so [value] stays current). *)
  let value_subst = Substituted_row.subst env value in
  let value : row = (value_subst :> row) in
  validate_valid_windows_in_row ~trace:[ Row_mismatch rows ] value;
  let ineqs : constraint_ list ref = ref ineqs in
  let open_retry, env =
    match find_row env.row_env v with
    | None -> ([], env)
    | Some (Solved_row _) ->
        (* The equation was substituted on entry, so [v] had no solution then, and the flanks solve
           dimensions only. Those can still rewrite [v]'s bounds, so the entry is read here and not
           before the flanks. *)
        assert false
    | Some (Bounds_row { res; opnd; glb; closing_flanks; constr; origin = origin1; _ }) ->
        let origin = merge_origins origin origin1 in
        let env =
          if
            is_stage6b_up stage
            && (not (List.is_empty (value.beg_dims @ value.dims)))
            && (is_packed_draw_row env v constr || Set.mem env.packed_draw_rows v
              || Set.mem env.packed_draw_results v)
          then add_packed_draw_results env res
          else env
        in
        List.iter res ~f:(fun res ->
            ineqs := Row_ineq { res = row_of_var res value.prov; opnd = value; origin } :: !ineqs);
        List.iter opnd ~f:(fun opnd ->
            ineqs := Row_ineq { opnd = row_of_var opnd value.prov; res = value; origin } :: !ineqs);
        Option.iter glb ~f:(fun glb ->
            let emit res = ineqs := Row_ineq { res; opnd = value; origin } :: !ineqs in
            match (closing_flanks, value) with
            | Some (l, r), { bcast = Row_var _; beg_dims = []; dims = []; _ } ->
                (* A bare alias transfers the closing choice as well as the flat bound. Replay the
                   same word with its two extreme marker positions. Either checks exactly the
                   original word, and the usual merge takes the minima (l,r) together with any
                   bounds already on the survivor. *)
                let flat = glb.beg_dims @ glb.dims in
                let split i =
                  let beg_dims, dims = List.split_n flat i in
                  emit { glb with beg_dims; dims }
                in
                split l;
                split (List.length flat - r)
            | _ -> emit glb);
        let extras, env =
          Env_result.to_pair
            (apply_row_constraint ?draw:(draw_peer env [ v ]) stage origin value_subst constr env)
        in
        ineqs := extras @ !ineqs;
        let _bound_elim_ineqs : constraint_ list = !ineqs in
        (* Preserve the whole-row retry (at the base of the fold, ahead of [Row_ineq]s after driver
           reversal) when transferring a non-[Unconstrained] constraint onto an open row and
           [apply_row_constraint] did not already requeue it on [v2]: [row_conjunction] can drop
           [keep_axis] (Case 9c), and Stage3+ incremental solves need [eliminate_rows_constraint] to
           see [v2] (e.g. Stage7 [Exact] transfers, Cases 8a–8b). Closed rows, [Unconstrained]
           entries, and already-requeued open constraints ([In_extras] / [Unretained]) need no
           second [Rows_constr]. *)
        let open_retry =
          match value.bcast with
          | Row_var v2
            when (not (is_unconstrained constr))
                 && not
                      (List.exists extras ~f:(function
                        | Rows_constr { r = One_row { bcast = Row_var u; _ }; _ } ->
                            equal_row_var u v2
                        | _ -> false)) ->
              [ Rows_constr { r = One_row value; constr; origin = origin1 } ]
          | _ -> []
        in
        (open_retry, env)
  in
  (* [v = value] makes [value]'s axes [v]'s own, so they take [v]'s role: a row that resolves at its
     use sites passes the mark to the variables that determine the extents it absorbs
     (gh-ocannl-2247, gh-ocannl-2271). Without it, a draw read through an einsum spec ([u ++ "ab =>
     ba"]) took the spec's axes, minted for the operation's result, and closed minimal with them.
     This is the one write of a [Solved_row]: a crossing commits nothing itself, and every binding
     it emits reaches this function. The value's row variable already shares the mark
     ([match_flanks]). *)
  if is_resolve_at_use v then
    Set.iter (dim_vars_of_row ~extent_only:true value) ~f:add_resolve_at_use_dim;
  (* Substituting reads [v = value] into every entry bounded by [v], so it belongs here alone: a
     crossing's remainder is what is left of the other side, and [v] is not it (gh-ocannl-1955). *)
  let env, more = visit_rows_for_row_solution env v ~value in
  row_visit_emission_count := !row_visit_emission_count + List.length more;
  ineqs := more @ !ineqs;
  (match value.bcast with
  | Row_var u -> add_rank_edge ~rows v u (List.length value.beg_dims + List.length value.dims)
  | Broadcastable -> ());
  let env =
    match Map.find env.param_rows v with
    | None -> env
    | Some { direct; inherited } ->
        let transfer ~direct sites env =
          let env =
            match value.bcast with
            | Row_var u -> add_param_row_sites env ~direct sites [ u ]
            | Broadcastable -> env
          in
          add_param_dim_sites env ~direct sites (Set.to_list (dim_vars_of_row value))
        in
        env |> transfer ~direct:true direct |> transfer ~direct:false inherited
  in
  let env = solve_row env ~key:v value in
  if (not !subst_whole_env) && substitution_cross_checked () then check_index ~what:"solve_row" env;
  (open_retry, !ineqs, env)

(* The binding that aligns an unbalanced crossing, sound at any stage. When [|trail| > |lead|],
   [|lead_var| = |trail_var| + |trail| - |lead| >= |trail| - |lead|], so the last [|trail| - |lead|]
   axes of [lead_var] provably lie within [trail]'s coverage: they are [trail]'s last ones, over a
   fresh variable. Symmetrically, when [|lead| > |trail|] the first [|lead| - |trail|] axes of
   [trail_var] come from [lead]. *)
let%debug5_sexp crossing_alignment ~origin
    ({ lead; lead_var; trail_var; trail; crossing_prov = prov } : crossing) : constraint_ =
  let s = List.length lead and t = List.length trail in
  let bcast = Row_var (get_row_var ()) in
  let var, value =
    if t > s then (lead_var, { beg_dims = []; dims = take_from_end trail (t - s); bcast; prov })
    else (trail_var, { beg_dims = List.take lead (s - t); dims = []; bcast; prov })
  in
  Row_eq { r1 = row_of_var var prov; r2 = value; origin }

(* Equate two rows, no broadcasting. Does not resolve inequalities. *)
let%debug5_sexp rec unify_row ~(stage : stage) origin (eq : t * t) env : constraint_ list * _ =
  let solve = solve_equation ~stage origin in
  let r1 = subst_row env @@ fst eq and r2 = subst_row env @@ snd eq in
  validate_valid_windows_in_row ~trace:[ Row_mismatch [ r1; r2 ] ] r1;
  validate_valid_windows_in_row ~trace:[ Row_mismatch [ r1; r2 ] ] r2;
  let l = List.length in
  match (r1, r2) with
  | r1, r2 when equal_row r1 r2 -> ([], env)
  | ( { beg_dims = beg_dims1; dims = dims1; bcast = Row_var v1; prov = _ },
      { beg_dims = beg_dims2; dims = dims2; bcast = Row_var v2; prov = _ } )
    when equal_row_var v1 v2 ->
      let dims1_l = l dims1
      and dims2_l = l dims2
      and beg_dims1_l = l beg_dims1
      and beg_dims2_l = l beg_dims2 in
      if beg_dims1_l + dims1_l <> beg_dims2_l + dims2_l then
        raise
        @@ self_reference_error ~rows:[ r1; r2 ]
             ~surplus:(abs (beg_dims1_l + dims1_l - (beg_dims2_l + dims2_l)))
             ~what:"a row would have to equal itself with more axes" ()
      else if beg_dims1_l <> beg_dims2_l then
        (* Equal total flank lengths but shifted splits: the equation is l1.<v>.r1 = l2.<v>.r2 whose
           surplus flank words rotate through [v]'s value (the word equation x ++ t = s ++ x), so
           the residue depends on [v]'s eventual length. Resolve by deferral into the closing
           policy: keep the equation in flight; if [v] is solved by other constraints, the
           substituted closed-closed (flat) check is exact; otherwise stage 6 closes [v] upward --
           the least-material disjunct -- after which the re-emitted equation requires the two
           surplus words to be equal. Eagerly binding [v] to the empty row here would be unsound: a
           later [v = [3]] is jointly satisfiable with [3].<v> = <v>.[3]. (This case was once
           silently dropped, accepting the unsatisfiable [3].<v> = <v>.[5] with no dimension
           checked.) *)
        if is_stage6_up stage then
          (* Emission order matters: the driver reverses the accumulated list each round, so the
             closing binding must come SECOND here to be processed FIRST next round (same idiom as
             [solve_row_ineq]'s stage-6 branch); otherwise the re-emitted equation reproduces the
             pair against the still-unsolved variable and the fixpoint stalls. *)
          ([ Row_eq { r1; r2; origin }; close_row_var_empty ~origin v1 r1.prov ], env)
        else ([ Row_eq { r1; r2; origin } ], env)
      else
        let result = unify_suffix ~stage origin ([], env) dims1 dims2 @@ min dims1_l dims2_l in
        (* Leading flank: outer-anchor (the reversed-then-take_from_end pair below pairs the OUTER
           prefixes of each list elementwise; see [unify_suffix] which is symmetric and the
           double-reverse cancels). *)
        unify_suffix ~stage origin result (List.rev beg_dims1) (List.rev beg_dims2)
        @@ min beg_dims1_l beg_dims2_l
  | ({ beg_dims = beg_dims1; dims = dims1; bcast = Row_var v; prov = _ } as r1), r2
  | r2, ({ beg_dims = beg_dims1; dims = dims1; bcast = Row_var v; prov = _ } as r1) ->
      let dims1_l : int = l dims1
      and dims2_l : int = l r2.dims
      and beg_dims1_l : int = l beg_dims1 in
      let beg_dims2_l : int = l r2.beg_dims in
      if
        is_row_var r2.bcast
        && (dims1_l > dims2_l || (dims1_l = dims2_l && beg_dims1_l > beg_dims2_l))
      then unify_row ~stage origin (r2, r1) env
      else if (not (is_row_var r2.bcast)) && dims1_l + beg_dims1_l > dims2_l + beg_dims2_l then
        (* A closed r2 is flat: only the total axis count can rule the equation out ([match_flanks]
           aligns r1's flanks against the flat axis list, so e.g. r1.dims may exceed r2.dims by
           matching into r2.beg_dims). *)
        raise @@ Shape_error ("Number of axes mismatch", [ Row_mismatch [ r1; r2 ] ])
      else
        let matched, (ineqs, env) = match_flanks ~stage origin ~v ~r1 ~r2 env in
        let unsolved, ineqs, env =
          match matched with
          | Solves value -> record_row_solution ~stage origin ~rows:[ r1; r2 ] v value (ineqs, env)
          | Crosses crossing ->
              let unsolved, env = unify_crossing ~stage origin ~rows:[ r1; r2 ] crossing env in
              (unsolved, ineqs, env)
        in
        List.fold ~init:(unsolved, env) ~f:solve ineqs
  | ({ bcast = Broadcastable; _ } as r1), ({ bcast = Broadcastable; _ } as r2) -> (
      (* Two closed rows must equal axis-by-axis, including both flanks. *)
      let r1_flat = r1.beg_dims @ r1.dims in
      let r2_flat = r2.beg_dims @ r2.dims in
      match List.zip r1_flat r2_flat with
      | Unequal_lengths ->
          raise @@ Shape_error ("Mismatching number of axes", [ Row_mismatch [ r1; r2 ] ])
      | Ok eqs ->
          List.fold ~init:([], env)
            ~f:(fun acc (d1, d2) -> solve acc (Dim_eq { d1; d2; origin }))
            eqs)

(* Solve an equation on top of the accumulated constraints, which any other constraint joins. *)
and solve_equation ~stage origin (ineqs, env) (constr : constraint_) : constraint_ list * _ =
  match constr with
  | Dim_eq { d1; d2; origin = eq_origin } ->
      solve_dim_eq ~stage origin ~eq_origin (ineqs, env) (d1, d2)
  | Row_eq { r1; r2; origin = eq_origin } ->
      let origin = merge_origins eq_origin origin in
      let more_ineqs, env = unify_row ~stage origin (r1, r2) env in
      (more_ineqs @ ineqs, env)
  | ( Dim_size _ | Dim_ineq _ | Row_ineq _ | Dim_constr _ | Rows_constr _ | Terminal_dim _
    | Terminal_row _ | Shape_row _ ) as ineq ->
      (ineq :: ineqs, env)

(* Progress on a crossing left of the equation between [rows], or the crossing itself when it has to
   wait. *)
and unify_crossing ~stage origin ~(rows : row list) (crossing : crossing) env : constraint_ list * _
    =
  let { lead; lead_var; trail_var; trail; crossing_prov = prov } = crossing in
  let residual =
    Row_eq
      {
        r1 = { beg_dims = lead; dims = []; bcast = Row_var lead_var; prov };
        r2 = { beg_dims = []; dims = trail; bcast = Row_var trail_var; prov };
        origin;
      }
  in
  if List.length lead <> List.length trail then
    (* Solving the alignment eagerly (rather than emitting it) lets the re-solved residual reduce to
       the balanced form in the same pass, so the aligned dims reach e.g. param terminals before any
       stage-4 guessing closes their row variables. *)
    let aligned = solve_equation ~stage origin ([], env) (crossing_alignment ~origin crossing) in
    solve_equation ~stage origin aligned residual
  else (
    (* gh-ocannl-2985: balanced crossings equate ranks even when the axes must wait. The unbalanced
       case above binds the longer variable and immediately revisits this crossing with the fresh
       remainder. Without both zero edges, alternating growths can leave two disconnected chains of
       strict binding edges forever. *)
    add_rank_edge ~source:Pending_crossing ~rows lead_var trail_var 0;
    add_rank_edge ~source:Pending_crossing ~rows trail_var lead_var 0;
    if is_stage6_up stage then commit_least_overlap ~stage origin crossing ~residual env
    else ([ residual ], env))

(* A balanced crossing's rank stays ambiguous, so earlier stages defer it (the residual reproduces
   itself verbatim). A solution exists at every overlap k in 0..s, s being the length of both
   flanks, whose overlap equations lead[k+i] = trail[i] (i < s - k) hold: k = 0 is the empty close
   (rank s), k = s the always-satisfiable principal family trail_var = lead.<m>, lead_var =
   <m>.trail. Stage 6 commits the least-material disjunct the solver does not refute: the smallest k
   whose commit raises nothing (an unconditional empty close would reject satisfiable stores like
   [3].<v> = <v2>.[5], whose least solution is v2 = [3], v = [5]). Binding [trail_var] and
   re-solving the residual derives the overlap equations and [lead_var]'s value through
   [match_flanks]'s closed arm in the same pass, so the commit itself is the test: the overlap
   equations hold or fail together, as [unify_dim] decides them, with both variables' bounds -- not
   pair by pair, which missed two occurrences of one variable forced apart, as in [x; x].<v> =
   <v2>.[3; 5] at k = 0 (gh-ocannl-2037). A refused trial leaves nothing behind: its environment is
   dropped and the module-level inference state is put back ([restore_globals]; fresh ids and the
   mutation serial only move forward). "Not refused" is not "satisfiable": a constraint the commit
   defers can still fail, and one later in the closing can refute the overlap; inside
   [solve_closing_stages] the trial is a choice point, which a replay can start at a larger overlap
   (gh-ocannl-2154). *)
and commit_least_overlap ~stage origin (crossing : crossing) ~(residual : constraint_) env :
    constraint_ list * _ =
  let { lead; lead_var = _; trail_var; trail = _; crossing_prov = prov } = crossing in
  let s = List.length lead in
  let commit k =
    let value : row =
      if k = s then { beg_dims = lead; dims = []; bcast = Row_var (get_row_var ()); prov }
      else { beg_dims = []; dims = List.take lead k; bcast = Broadcastable; prov }
    in
    let binding = Row_eq { r1 = row_of_var trail_var prov; r2 = value; origin } in
    solve_equation ~stage origin (solve_equation ~stage origin ([], env) binding) residual
  in
  let index = !trial_count in
  Int.incr trial_count;
  let record k = trial_log := Map.set !trial_log ~key:index ~data:(k, s) in
  let rec first_fit k =
    if k >= s then (
      record s;
      commit s)
    else
      let saved = capture_globals () in
      match commit k with
      | result ->
          record k;
          result
      | exception Shape_error _ ->
          (Restore.globals [@alert "-session_boundary"]) saved;
          first_fit (k + 1)
  in
  first_fit (Option.value (Map.find !trial_floors index) ~default:0)

let%track5_sexp solve_dim_ineq ~(stage : stage) origin ~(res : dim) ~(opnd : dim) env :
    constraint_ list * _ =
  (* Would [res ⊑ opnd] close a cycle: is [opnd_v] below some of [ress]? Nothing here depends on the
     path taken, so each variable is visited once: the walk this replaces enumerated paths, which
     every residual connection multiplies (gh-ocannl-1891). *)
  let cyclic ~opnd_v ~ress =
    let visited = Hash_set.create (module Dim_var) in
    let rec below ress =
      List.exists ress ~f:(fun res_v ->
          equal_dim_var opnd_v res_v
          || (!unmemoized_cycle_search || not (Hash_set.mem visited res_v))
             &&
             (Hash_set.add visited res_v;
              Int.incr dim_cycle_visit_count;
              match find_dim env.dim_env res_v with
              | None | Some (Solved_dim (Dim _)) | Some (Solved_dim (Sym _)) -> false
              | Some (Solved_dim (Var v)) -> equal_dim_var opnd_v v
              | Some (Solved_dim (Affine _)) | Some (Solved_dim (Window_pair_offset _)) ->
                  false (* Affine dimensions can't be cyclic *)
              | Some (Solved_dim (Concat _)) -> false (* Concat dimensions can't be cyclic *)
              | Some (Bounds_dim { res = ress; _ }) -> below ress))
    in
    (not (List.is_empty ress)) && below ress
  in
  (* The relation enforced here is [res ⊑ opnd] (res the result side that refines, opnd the
     broadcastable operand side). The broadcast order is now a flat partial order: [res ⊑ opnd] iff
     they are equal as dims (same size AND same tag) or [opnd = 1_(bcast_if_1)] (the claim-free top,
     above everything). There is no longer a wildcard that matches any same-size dim. Inequality
     records no basis update by design: every dimension carries a concrete tag at construction time,
     so there is no unspecified ([None]) side to propagate onto — the leak that was latent under
     [None] is closed by construction. *)
  validate_valid_windows ~trace:[ Dim_mismatch [ res; opnd ] ] res;
  validate_valid_windows ~trace:[ Dim_mismatch [ res; opnd ] ] opnd;
  match (res, opnd) with
  | res, opnd when equal_dim res opnd -> ([], env)
  | _, Dim { d = 1; basis; _ } when String.equal basis bcast_if_1 ->
      (* opnd is the top: [res ⊑ top] for every res. Accept, record nothing. *)
      ([], env)
  | (Dim { d = 1; basis; _ } as res), _ when String.equal basis bcast_if_1 ->
      (* res is the top: [top ⊑ opnd] only by equality — the top refines only itself; force it. *)
      ([ Dim_eq { d1 = opnd; d2 = res; origin } ], env)
  | Dim { basis = b1; _ }, Dim { basis = b2; _ } when not (String.equal b1 b2) ->
      raise
      @@ Shape_error
           ("dimension comparison for axis: different bases", [ Dim_mismatch [ res; opnd ] ])
  | Affine _, _ | _, Affine _ | Window_pair_offset _, _ | _, Window_pair_offset _ ->
      ([ Dim_eq { d1 = opnd; d2 = res; origin } ], env)
  | Var res_v, Var opnd_v -> (
      match (find_dim env.dim_env res_v, find_dim env.dim_env opnd_v) with
      | Some (Bounds_dim { res = res1; _ }), _ when List.mem ~equal:equal_dim_var res1 opnd_v ->
          ([ Dim_eq { d1 = res; d2 = opnd; origin } ], env)
      | _, Some (Bounds_dim { opnd = opnd2; _ }) when List.mem ~equal:equal_dim_var opnd2 res_v ->
          ([ Dim_eq { d1 = res; d2 = opnd; origin } ], env)
      (* No equation follows from two variables bounding only each other (gh-ocannl-2141, the
         dimension twin of gh-ocannl-2126): [res ⊑ opnd] admits [opnd = 1_(bcast_if_1)] as well as
         [res = opnd], and which one holds is for the closing stages to decide. A guess here matched
         only a recorded edge, so it fired only on a re-processed bound and made a solve depend on
         whether a bound was repeated. What it stood in for was a closing order: a leaf axis bounded
         below by a packed draw's block counter (the [range_over_offsets] under [uniform_at]) must
         close after the draw sizes the counter, which [solve_inequalities] ensures by deferring it
         ([draw_counter_leaves]). *)
      | ( Some (Bounds_dim { res = ress; origin = origin1; _ }),
          Some (Bounds_dim { res = recorded; _ }) )
      (* A recorded edge passed this search when it was added, and repeating it adds no path: a
         merge re-emits a solved variable's bounds as inequalities, so what a merge adds comes
         through here too. A trace's end validation repeats every edge. *)
        when (!unmemoized_cycle_search || not (List.mem recorded res_v ~equal:equal_dim_var))
             && cyclic ~opnd_v ~ress ->
          let origin = merge_origins origin origin1 in
          ([ Dim_eq { d1 = opnd; d2 = res; origin } ], env)
      | entry1, entry2 ->
          (* Record the edge [res_v ⊑ opnd_v] on both entries, a variable without one starting from
             a fresh entry; what the edge does not change stays as it was, the [Total_elems] mark
             ([has_uniq_constr_unless], from [mark_total_elems_vars]) included, and only a fresh
             entry starts unmarked. The rule (gh-ocannl-2634, the maintainer's decision), shared
             with [solve_row_ineq]: the parameter flag must not depend on the order the constraints
             arrive in. The result inherits it, [iip1 || iip2], whether or not it already had an
             entry, and a result that gains it here passes it down the bounds already recorded below
             it ({!flag_dims_in_param}); the operand takes nothing from its result. *)
          let stored_origin = function
            | Some (Bounds_dim { origin; _ }) -> Some origin
            | _ -> None
          in
          let origin =
            Option.merge (stored_origin entry1) (stored_origin entry2) ~f:merge_origins
            |> Option.value_map ~default:origin ~f:(merge_origins origin)
          in
          let from_glb, b1_constr =
            match entry1 with
            | Some (Solved_dim _) -> assert false
            | None -> ([], Unconstrained_dim)
            | Some (Bounds_dim b1 as in_) ->
                (* [glb1 ⊑ res_v ⊑ opnd_v] gives [glb1 ⊑ opnd_v]; its provenance is built only
                   then. *)
                let from_glb =
                  Option.to_list b1.glb
                  |> List.map ~f:(fun res ->
                      let from_ =
                        [%sexp_of: dim_var * dim_var * dim_entry] (res_v, opnd_v, drop_origin in_)
                      in
                      Dim_ineq { res; opnd; from_; origin })
                in
                (from_glb, b1.constr)
          in
          let b2_constr, b2_is_in_param =
            match entry2 with
            | Some (Solved_dim _) -> assert false
            | None -> (Unconstrained_dim, false)
            | Some (Bounds_dim b2) -> (b2.constr, b2.is_in_param)
          in
          let from_constr1, constr1 = apply_dim_constraint ~source:Opnd ~stage opnd b1_constr env in
          let from_constr2, constr2 = apply_dim_constraint ~source:Res ~stage res b2_constr env in
          let env =
            add_dim_bound_edge env ~res_v ~opnd_v ~res_constr:constr1 ~opnd_constr:constr2 ~origin
          in
          let env =
            if b2_is_in_param then
              match Map.find env.param_dims opnd_v with
              | None -> env
              | Some { direct; inherited } ->
                  add_param_dim_sites env ~direct:false
                    (merge_param_sites direct inherited)
                    [ res_v ]
            else env
          in
          (from_constr1 @ from_constr2 @ from_glb, env))
  | _, Var opnd_v -> (
      match find_dim env.dim_env opnd_v with
      | None -> ([], set_fresh_dim env ~key:opnd_v ~glb:(Some res) ~origin ())
      | Some (Solved_dim _) -> assert false
      | Some (Bounds_dim { glb = Some glb2; constr = constr2; origin = origin2; _ }) -> (
          let origin = merge_origins origin origin2 in
          (* Commit the merged GLB [glb] for a still-bounded [opnd_v], threading [extra] constraints
             (the GLB-forcing equation plus any constraints produced by an equality attempt). [env]
             is the environment to extend, so a successful [unify_dim] attempt reads and updates
             [opnd_v]'s post-attempt entry directly (gh-ocannl-2738, gh-ocannl-2860), keeping its
             flags and surviving links without restoring links to variables the attempt solved, and
             keeping [env']'s substituted GLB so no solved variable from [glb2] is written back into
             the environment. *)
          let commit ~glb ~extra env =
            let from_constr, constr2 = apply_dim_constraint ~source:Res ~stage res constr2 env in
            ( from_constr @ extra,
              update_dim_bounds env ~key:opnd_v ~glb:(Some glb) ~constr:constr2 ~origin () )
          in
          (* Demote the bound to the broadcast top 1_(bcast_if_1): the two bounds are incompatible,
             so these axes broadcast. *)
          let demote () =
            let glb = get_bcast_dim ~d:1 ~site:47 () in
            commit ~glb ~extra:[ Dim_eq { d1 = opnd; d2 = glb; origin } ] env
          in
          (* Equality-attempt-first GLB merge for non-[Dim] bounds (AC1): try to unify the incoming
             bound [res] with the existing GLB [glb2]. On failure the two are irreconcilable ->
             demote to broadcast-top (mirroring the differing-[Dim] arm). On success keep the
             possibility that they resolve equal-as-sizes: below stage 4 postpone (re-defer the
             inequality, leaving the bound un-demoted, using the same idiom as the
             [discardable_vars] concat case); at stage 4+ commit the unification, threading [more]
             alongside. If [opnd_v] stayed bounded, keep its post-attempt entry and force [opnd =
             glb2]. If the attempt solved [opnd_v] itself, its solution stands: [unify_dim] already
             substituted [opnd_v] and re-emitted its old links, [glb2 ⊑ opnd], [constr2] (applied to
             the solution via [~source:Equation], re-emitting [Dim_constr] when still constrained),
             and parameter provenance into [more] (gh-ocannl-2813). Re-emitting the incoming [res ⊑
             opnd] instead of forcing [opnd = glb2] fixes both directions (gh-ocannl-2860, pinned in
             [test_concat_dim_solver]): it accepts a broadcast-top solution ([B(3) ⊑ v], [[v; B(2)]
             ⊑ v] -> [v = 1(bcast_if_1)]), and it catches a basis mismatch when [res] and [glb2]
             diverge under [sum_solved_components] ([[u; v] ⊑ v], [[u; B(1)] ⊑ v], [u = 0_rgb]).
             Omitting [apply_dim_constraint ~source:Res] on the solved branch drops no check: for a
             concrete solution [unify_dim] checked [constr2] immediately and any [res] below [d_min]
             then fails [res ⊑ opnd]; for an open [Concat] solution [unify_dim] re-emitted
             [Dim_constr] into [more], which [solve_inequalities] retains until the components solve
             (gh-ocannl-2916). The merge remains incomplete: when the attempt solves [opnd_v] to a
             non-top value violating the bounds (e.g. [4 ⊑ v], [[v; 1] ⊑ v] -> [v = 3]), the
             re-checked inequality refuses it rather than searching for another solution. The
             attempt's module-level effects (a use-site mark shared across a [Var = Var] merge, say)
             go with its environment: put back on a refusal, and on a postponement, which drops
             [env'] (gh-ocannl-2129). *)
          (* [defers_concat_tags] ends at this commit threshold. Testing [more] alone
             would miss a pending unit sum when this trial binds its component to 4. *)
          let merge_by_equality () =
            let saved = capture_globals () in
            let incoming = Dim_ineq { res; opnd; from_ = Sexp.List []; origin } in
            match
              try `Ok (unify_dim ~stage origin (res, glb2) env) with Shape_error _ -> `Failed
            with
            | `Failed ->
                (Restore.globals [@alert "-session_boundary"]) saved;
                demote ()
            | `Ok (more, env') ->
                if is_stage4_up stage then
                  match find_dim env'.dim_env opnd_v with
                  | Some (Solved_dim _) -> (incoming :: more, env')
                  | Some (Bounds_dim { glb = Some glb'; _ }) ->
                      commit ~glb:glb' ~extra:(Dim_eq { d1 = opnd; d2 = glb'; origin } :: more) env'
                  | Some (Bounds_dim { glb = None; _ }) | None -> assert false
                else (
                  (Restore.globals [@alert "-session_boundary"]) saved;
                  ([ incoming ], env))
          in
          match (res, glb2) with
          | Dim _, Dim _ when equal_dim res glb2 ->
              (* Same size and same tag: keep the existing bound. (Basis is total now, so there is
                 no wildcard "one side unspecified, prefer the other" case to handle here.) *)
              commit ~glb:res ~extra:[] env
          | Sym _, Sym _ when equal_dim res glb2 ->
              (* Same symbolic dimension: keep the existing bound. *)
              commit ~glb:res ~extra:[] env
          | Dim _, Dim _ (* different size or different basis *) ->
              (* Intentional broadcast semantics: conflicting bases (or different sizes) demote to
                 the broadcast top 1_(bcast_if_1), meaning these axes are incompatible and should be
                 broadcast. This is NOT a bug — do not tighten to raise Shape_error. *)
              demote ()
          | Sym _, Sym _ | Sym _, Dim _ | Dim _, Sym _ ->
              (* A symbolic dimension is a rigid atom: incompatible with a different rigid bound, so
                 these axes broadcast (mirroring the differing-[Dim] arm). *)
              demote ()
          | Var _, _ -> assert false
          | _, Var _
          | Affine _, _
          | _, Affine _
          | Window_pair_offset _, _
          | _, Window_pair_offset _
          | Concat _, _
          | _, Concat _ ->
              (* [glb2] can collapse to a bare [Var _] when [s_dim_one] collapses an identity
                 window; merge it by equality just like an uncollapsed composite GLB. *)
              merge_by_equality ())
      | Some (Bounds_dim { opnd = opnd2; glb = None; constr = constr2; origin = origin2; _ } as in_)
        ->
          let origin = merge_origins origin origin2 in
          let from_ = [%sexp_of: dim_var * dim_entry] (opnd_v, drop_origin in_) in
          let from_constr, constr2 = apply_dim_constraint ~source:Res ~stage res constr2 env in
          ( from_constr
            @ List.map opnd2 ~f:(fun opnd_v -> Dim_ineq { res; opnd = Var opnd_v; from_; origin }),
            update_dim_bounds env ~key:opnd_v ~glb:(Some res) ~constr:constr2 ~origin () ))
  | Var _, (Dim _ | Sym _) (* when d2 > 1 or based *) ->
      ([ Dim_eq { d1 = res; d2 = opnd; origin } ], env)
  | Concat dims1, Concat dims2 when List.length dims1 = List.length dims2 ->
      (* AC2: do not force pointwise element equalities (which over-constrains positionally). Emit a
         single [Concat = Concat] equation so [unify_dim]'s [Concat = Concat] branch handles it via
         structural cancellation, its arithmetic and its nested-stacking pairing. *)
      ([ Dim_eq { d1 = Concat dims1; d2 = Concat dims2; origin } ], env)
  | _, Concat dims
    when List.count dims ~f:(function Var v -> Set.mem env.discardable_vars v | _ -> false)
         >= List.length dims - 1 ->
      (* Concat in opnd position with all-but-one (or all) components being discardable vars:
         preserve inequality so the solver can infer the variables *)
      ([ Dim_ineq { res; opnd; from_ = Sexp.List []; origin } ], env)
  | Concat _, _ | _, Concat _ ->
      (* Defer to dimension equality for concat with non-concat *)
      ([ Dim_eq { d1 = res; d2 = opnd; origin } ], env)
  | (Dim _ | Sym _), (Dim _ | Sym _) ->
      (* Includes symbolic dimensions vs. concrete ones, and two distinct symbolic dimensions: a
         [Sym] is a rigid atom equal only to itself. *)
      raise
      @@ Shape_error ("dimension comparison for axis: mismatch", [ Dim_mismatch [ res; opnd ] ])

let equal_modulo_proj (r1 : t) (r2 : t) =
  let rec erase = function
    | Dim d -> Dim { d with proj_id = None; site = None }
    | Sym s -> Sym { s with sym_proj_id = None }
    | Var _ as d -> d
    | Affine { stride; over; conv; stride_offset } ->
        let conv =
          Option.map conv ~f:(fun { dilation; kernel; use_padding } ->
              { dilation; kernel = erase kernel; use_padding })
        in
        Affine { stride; over = erase over; conv; stride_offset }
    | Concat dims -> Concat (List.map dims ~f:erase)
    | Window_pair_offset { stride; over; span } ->
        Window_pair_offset { stride; over = erase over; span }
  in
  let erase_row r =
    { r with beg_dims = List.map r.beg_dims ~f:erase; dims = List.map r.dims ~f:erase }
  in
  equal_row (erase_row r1) (erase_row r2)

let same_glb_axes (r1 : t) (r2 : t) =
  let same_dim d1 d2 =
    match (d1, d2) with
    | Var _, Var _ -> true
    | _ ->
        equal_modulo_proj
          { beg_dims = []; dims = [ d1 ]; bcast = Broadcastable; prov = [] }
          { beg_dims = []; dims = [ d2 ]; bcast = Broadcastable; prov = [] }
  in
  List.equal same_dim r1.beg_dims r2.beg_dims
  && List.equal same_dim r1.dims r2.dims
  &&
  match (r1.bcast, r2.bcast) with
  | Broadcastable, Broadcastable | Row_var _, Row_var _ -> true
  | _ -> false

(* Join two literal axes of closed results. Keep the stored axis on a tie. *)
let join_literal (x : solved_dim) (y : solved_dim) =
  if x.d = 1 && String.equal x.basis bcast_if_1 then Dim x
  else if y.d = 1 && String.equal y.basis bcast_if_1 then Dim y
  else if x.d <> y.d then get_bcast_dim ~d:1 ~site:48 ()
  else if not (String.equal x.basis y.basis) then get_bcast_dim ~d:1 ~site:63 ()
  else Dim y

(* A static symbol is also a rigid atom. Composite axes may still reduce. *)
let join_rigid d1 d2 =
  match (d1, d2) with
  | Dim x, Dim y -> join_literal x y
  | Sym _, Sym _ when equal_dim d1 d2 -> d1
  | Sym _, Sym _ | Sym _, Dim _ | Dim _, Sym _ -> get_bcast_dim ~d:1 ~site:64 ()
  | _ -> d2

(* Zero erasure can turn [Concat [a; z]] into [a] after an outer check was emitted but before it
   runs. A positive literal component prevents this. *)
let replayable_sum = function
  | Concat dims -> not (List.exists dims ~f:(function Dim { d; _ } -> d > 0 | _ -> false))
  | _ -> false

let may_become_pair a b =
  let flexible = function
    | Var _ | Affine _ | Window_pair_offset _ -> true
    | d -> replayable_sum d
  in
  match (a, b) with Concat _, _ | _, Concat _ -> flexible a && flexible b | _ -> false

(* Pointwise templates can still agree across opposite markers. Only ordinary result remainders are
   candidates for the empty guess below. A leaf or a separate total must keep its own closing
   choice. *)
let opposite_draw_bounds env ~v constr (stored : t) (incoming : t) =
  let ordinary = function
    | Broadcastable -> true
    | Row_var v -> (
        (not (is_resolve_at_use v))
        &&
        match find_row env.row_env v with
        | None | Some (Bounds_row { is_in_param = false; constr = Unconstrained; _ }) -> true
        | _ -> false)
  in
  (is_packed_draw_row env v constr || Set.mem env.packed_draw_rows v)
  && ordinary stored.bcast && ordinary incoming.bcast
  &&
  match (stored.beg_dims, stored.dims, incoming.beg_dims, incoming.dims) with
  | (_ :: _ as left), [], [], (_ :: _ as right) | [], (_ :: _ as right), (_ :: _ as left), [] ->
      List.length left = List.length right
      && List.for_all2_exn left right ~f:(fun a b ->
          match (a, b) with
          | Var _, (Dim _ | Var _) | Dim _, Var _ -> true
          | Dim _, Dim _ -> equal_dim a b
          | _ -> false)
  | _ -> false

let%debug5_sexp solve_row_ineq ~(stage : stage) origin ~(res : t) ~(opnd : t) env :
    constraint_ list * _ =
  validate_valid_windows_in_row ~trace:[ Row_mismatch [ res; opnd ] ] res;
  validate_valid_windows_in_row ~trace:[ Row_mismatch [ res; opnd ] ] opnd;
  let l = List.length in
  let res_dims_l : int = l res.dims and opnd_dims_l : int = l opnd.dims in
  let res_beg_dims = res.beg_dims and opnd_beg_dims = opnd.beg_dims in
  let res_beg_dims_l = l res_beg_dims and opnd_beg_dims_l = l opnd_beg_dims in
  let beg_dims_l = min res_beg_dims_l opnd_beg_dims_l in
  let dims_l = min res_dims_l opnd_dims_l in
  let from_ = sexp_of_constraint_ (drop_constraint_origin (Row_ineq { res; opnd; origin })) in
  (* Outer-anchor alignment on BOTH flanks: leading flank uses [List.take] (outer-left prefix);
     trailing flank uses [take_from_end] (outer-right suffix). This is symmetric with
     [unify_row]. *)
  let ineqs =
    List.map2_exn
      ~f:(fun res opnd -> Dim_ineq { res; opnd; from_; origin })
      (List.take res_beg_dims beg_dims_l)
      (List.take opnd_beg_dims beg_dims_l)
    @ List.map2_exn
        ~f:(fun res opnd -> Dim_ineq { res; opnd; from_; origin })
        (take_from_end res.dims dims_l) (take_from_end opnd.dims dims_l)
  in
  let middle (r : row) =
    if beg_dims_l = 0 && dims_l = 0 then r
    else
      {
        r with
        beg_dims = List.drop r.beg_dims beg_dims_l;
        dims = (if dims_l = 0 then r.dims else drop_from_end r.dims dims_l);
      }
  in
  (* gh-ocannl-2986: both sides grow at the marker. Each outer pair therefore stays paired, and
     removing it preserves the rank gap and padding. A Concat comparison can itself defer, so let
     its emitted scalar job own it. Reissuing it on every row retry can grow the worklist
     indefinitely. Keep the other pairs in order: their later stages can still transfer fixed-index
     minima and sites through stored bounds. [from_] above retains the original rows for scalar
     diagnostics. *)
  let concat_pair = function
    | Dim_ineq { res; opnd; _ } -> (
        match (res, opnd) with
        | Concat _, _ | _, Concat _ -> not (may_become_pair res opnd)
        | _ -> false)
    | _ -> false
  in
  let retry ?(origin = origin) () =
    if not (List.exists ineqs ~f:concat_pair) then Row_ineq { res; opnd; origin }
    else
      let keep pairs =
        List.filter_map pairs ~f:(function
          | Dim_ineq { res; opnd; _ } as pair when not (concat_pair pair) -> Some (res, opnd)
          | _ -> None)
        |> List.unzip
      in
      let prefix, suffix = List.split_n ineqs beg_dims_l in
      let rp, op = keep prefix and rs, os = keep suffix in
      let restore r left right =
        let r = middle r in
        { r with beg_dims = left @ r.beg_dims; dims = r.dims @ right }
      in
      Row_ineq { res = restore res rp rs; opnd = restore opnd op os; origin }
  in
  (* A held comparison normally closes its first remaining variable empty. For opposite bounds first
     settle the two result remainders, including a stored one with no bound of its own (independent
     reductions). Only agreeing words may then bypass the empty guess and reach the ordinary flat
     join. *)
  let empty_guess =
    if not (is_stage6b_up stage) then None
    else
      match (res.bcast, opnd.bcast) with
      | Row_var v, _
        when Set.mem env.packed_draw_results v
             && res_dims_l + res_beg_dims_l < opnd_dims_l + opnd_beg_dims_l ->
          None
      | Row_var v, _ -> Some (v, res.prov)
      | Broadcastable, Broadcastable -> None
      | Broadcastable, Row_var v -> (
          let default = Some (v, opnd.prov) in
          match find_row env.row_env v with
          | Some (Bounds_row { glb = Some g; constr; _ })
            when opnd_dims_l = 0 && opnd_beg_dims_l = 0 && opposite_draw_bounds env ~v constr g res
            -> (
              match g.bcast with
              | Row_var tail -> Some (tail, g.prov)
              | Broadcastable
                when List.equal equal_dim (g.beg_dims @ g.dims) (res.beg_dims @ res.dims) ->
                  None
              | Broadcastable -> default)
          | _ -> default)
  in
  match (res, opnd) with
  | _ when Option.is_some empty_guess ->
      let v, prov = Option.value_exn empty_guess in
      (retry () :: close_row_var_empty ~origin v prov :: ineqs, env)
  | res, opnd when equal_row res opnd -> ([], env)
  | { bcast = Row_var res_v; _ }, { bcast = Row_var opnd_v; _ } when equal_row_var res_v opnd_v ->
      let res_l = res_dims_l + res_beg_dims_l and opnd_l = opnd_dims_l + opnd_beg_dims_l in
      if res_l < opnd_l then
        (* The operand has more axes than its own result around the variable: [rank res >= rank
           opnd] fails for every value of it. *)
        raise
        @@ self_reference_error ~rows:[ res; opnd ] ~surplus:(opnd_l - res_l) ~equation:false
             ~what:"an operand would need more axes than its own broadcast result" ()
      else if res_l > opnd_l then
        (* The result has more axes than its operand around the variable (gh-ocannl-2036):
           satisfiable, e.g. [<v>.[2] >= <v>] at [v = []], where the operand broadcasts into the
           result's surplus. As in the shifted case below, the residue is a pointwise chain through
           the variable's value: defer, keeping the outer-anchored overlaps. *)
        (retry () :: ineqs, env)
      else if res_dims_l <> opnd_dims_l then
        (* Equal totals but shifted splits around the shared variable: the residue is a pointwise
           chain through the variable's value, so it cannot be finalized here. Defer: if the
           variable is solved by other constraints the substituted check applies; otherwise the
           stage-6 branch above closes it upward (the least-material disjunct) and the constraint
           reduces to the closed-closed check below. (This case was once silently dropped, accepting
           the unsatisfiable [3].<v> <= <v>.[5].) *)
        (retry () :: ineqs, env)
      else (ineqs, env)
  | { bcast = Row_var res_v; _ }, { bcast = Row_var opnd_v; _ }
    when res_dims_l = opnd_dims_l && res_beg_dims_l = opnd_beg_dims_l -> (
      add_rank_edge ~rows:[ res; opnd ] res_v opnd_v 0;
      (* Propagate a constraint only when the first result admits safe composition. *)
      let glb_forward glb1 =
        Option.to_list (Option.filter glb1 ~f:forwardable)
        |> List.map ~f:(fun glb ->
            Row_ineq { res = glb; opnd = row_of_var opnd_v opnd.prov; origin })
      in
      match (find_row env.row_env res_v, find_row env.row_env opnd_v) with
      | Some (Bounds_row { res = res1; origin = origin1; _ }), _
        when List.mem ~equal:equal_row_var res1 opnd_v ->
          let origin = merge_origins origin origin1 in
          ( Row_eq { r1 = row_of_var opnd_v opnd.prov; r2 = row_of_var res_v res.prov; origin }
            :: ineqs,
            env )
      | _, Some (Bounds_row { opnd = opnd2; origin = origin2; _ })
        when List.mem ~equal:equal_row_var opnd2 res_v ->
          let origin = merge_origins origin origin2 in
          ( Row_eq { r1 = row_of_var opnd_v opnd.prov; r2 = row_of_var res_v res.prov; origin }
            :: ineqs,
            env )
      | Some (Bounds_row { opnd = opnd1; _ }), _ when List.mem ~equal:equal_row_var opnd1 opnd_v ->
          (ineqs, env)
      | _, Some (Bounds_row { res = res2; _ }) when List.mem ~equal:equal_row_var res2 res_v ->
          (ineqs, env)
      | entry1, entry2 ->
          (* Record the edge [res_v ⊑ opnd_v] on both entries, a variable without one starting from
             a fresh entry; what the edge does not change stays as it was. The rule (gh-ocannl-2634,
             the maintainer's decision), shared with [solve_dim_ineq]: the parameter flag must not
             depend on the order the constraints arrive in. The result inherits it, [iip1 || iip2],
             whether or not it already had an entry -- a bound must not collapse on the parameter
             below it -- and a result that gains it here passes it down the bounds already recorded
             below it ({!flag_rows_in_param}); the operand takes nothing from its result. *)
          let stored_origin = function
            | Some (Bounds_row { origin; _ }) -> Some origin
            | _ -> None
          in
          let origin =
            Option.merge (stored_origin entry1) (stored_origin entry2) ~f:merge_origins
            |> Option.value_map ~default:origin ~f:(merge_origins origin)
          in
          let b1_glb =
            match entry1 with
            | Some (Solved_row _) -> assert false
            | None -> None
            | Some (Bounds_row b1) -> b1.glb
          in
          let b2_is_in_param =
            match entry2 with
            | Some (Solved_row _) -> assert false
            | None -> false
            | Some (Bounds_row b2) -> b2.is_in_param
          in
          let env = add_row_bound_edge env ~res_v ~opnd_v ~origin in
          let env =
            if b2_is_in_param then
              match Map.find env.param_rows opnd_v with
              | None -> env
              | Some { direct; inherited } ->
                  add_param_row_sites env ~direct:false
                    (merge_param_sites direct inherited)
                    [ res_v ]
            else env
          in
          (glb_forward b1_glb @ ineqs, env))
  | { bcast = Row_var v; beg_dims = []; dims = []; _ }, { bcast = Broadcastable; _ }
    when equal_stage stage Stage1
         && opnd_dims_l + opnd_beg_dims_l > 0
         &&
         match find_row env.row_env v with
         | Some (Bounds_row { glb = Some ({ bcast = Broadcastable; _ } as cap); _ }) ->
             (not (forwardable cap))
             && opnd_dims_l + opnd_beg_dims_l <= List.length cap.beg_dims + List.length cap.dims
         | _ -> false ->
      (* Growing at the last operand's split would pick a marker before a later pin. If no split can
         fit its rank, let the ordinary expansion below expose the contradiction. *)
      ([ Row_ineq { res; opnd; origin } ], env)
  | { bcast = Row_var res_v; dims; _ }, _
    when res_dims_l + res_beg_dims_l < opnd_dims_l + opnd_beg_dims_l ->
      (* The template below commits [rank res_v >= rank opnd_v + deficit] with [deficit > 0]: record
         it (and detect rank cycles) before minting fresh template variables. *)
      (match opnd.bcast with
      | Broadcastable -> ()
      | Row_var opnd_v ->
          add_rank_edge ~rows:[ res; opnd ] res_v opnd_v
            (opnd_dims_l + opnd_beg_dims_l - (res_dims_l + res_beg_dims_l)));
      let budget = opnd_dims_l + opnd_beg_dims_l - (res_dims_l + res_beg_dims_l) in
      let more_dims_l = min budget @@ max 0 (opnd_dims_l - res_dims_l) in
      let more_dims : dim list =
        Array.(to_list @@ init more_dims_l ~f:(fun _ -> Var (get_var ())))
      in
      let budget = budget - more_dims_l in
      let more_beg_dims_l = min budget @@ max 0 (opnd_beg_dims_l - res_beg_dims_l) in
      let more_beg_dims : dim list =
        Array.(to_list @@ init more_beg_dims_l ~f:(fun _ -> Var (get_var ())))
      in
      (* The key of the template cache reflects that res_v will end up substituted by
         {dims=more_dims; bcast=Row_var templ_v}. TODO: should we cache more_dims also? *)
      let templ_key : row_var * int * int =
        (res_v, opnd_dims_l - res_dims_l, opnd_beg_dims_l - res_beg_dims_l)
      in
      refuse_retired_read ~table:"global_template_cache" (row_var_id res_v);
      let templ_v : row_var =
        match Map.find (Session.get global_template_cache) templ_key with
        | Some v -> v
        | None ->
            let v = get_row_var () in
            Session.set global_template_cache
              (Map.set (Session.get global_template_cache) ~key:templ_key ~data:v);
            v
      in
      if more_dims_l > 0 then add_safe_to_guess templ_v;
      let template : t =
        {
          beg_dims = res_beg_dims @ more_beg_dims;
          dims = more_dims @ dims;
          bcast = Row_var templ_v;
          prov = res.prov;
        }
      in
      (* The emitted inequality has equal TOTAL flank lengths, so the fresh middle has at least the
         operand middle's rank. Record that fact now. Retrying may see an already grown operand, and
         shifted flanks can defer forever without meeting the aligned zero-edge arm. This rank fact
         alone does not align any dimensions. *)
      (match opnd.bcast with
      | Broadcastable -> ()
      | Row_var opnd_v -> add_rank_edge ~rows:[ template; opnd ] templ_v opnd_v 0);
      (* We don't need to add any dimension inequalities, because they'll be captured by the extra
         row inequalities. *)
      ( [ Row_eq { r1 = res; r2 = template; origin }; Row_ineq { res = template; opnd; origin } ],
        env )
  | { bcast = Broadcastable; _ }, _ when res_dims_l + res_beg_dims_l < opnd_dims_l + opnd_beg_dims_l
    ->
      raise
      @@ Shape_error
           ( "Too many axes in an operand; maybe using * instead of *.?",
             [ Row_mismatch [ res; opnd ] ] )
  | _, { bcast = Row_var opnd_v; _ }
    when opnd_dims_l <= res_dims_l && opnd_beg_dims_l <= res_beg_dims_l -> (
      (* GLB residue: drop the OUTER matched prefix from beg_dims and the OUTER matched suffix from
         dims — symmetric with the per-axis match. Note: no rank edge is recorded here — the
         entailed fact [rank res_v >= rank opnd_v - surplus] has a nonpositive weight, which the
         rank graph (nonnegative weights only) cannot represent. *)
      let r_res = middle res in
      (* The same guard applies when the edge predates the cap. *)
      let forward_glb_to_operands glb ws =
        if not (forwardable glb) then []
        else List.map ws ~f:(fun w -> Row_ineq { res = glb; opnd = row_of_var w opnd.prov; origin })
      in
      match find_row env.row_env opnd_v with
      | None -> (ineqs, set_fresh_row env ~key:opnd_v ~glb:(Some r_res) ~origin ())
      | Some (Bounds_row { opnd = opnd2; glb = None; origin = origin2; _ }) ->
          let origin = merge_origins origin origin2 in
          ( forward_glb_to_operands r_res opnd2 @ ineqs,
            update_row_bounds (mark_inheriting env opnd2) ~key:opnd_v ~glb:(Some r_res) ~origin ()
          )
      | Some
          (Bounds_row { opnd = opnd2; glb = Some glb2; closing_flanks; constr; origin = origin2; _ })
        -> (
          let origin = merge_origins origin origin2 in
          (* Row-level bound merge: prefer generality for broadcasting. The broadcast top
             [1_(bcast_if_1)] is most general; conflicting sizes or conflicting (named) bases
             generalize to that top — the deliberate-broadcast case (incompatible caps join to the
             top), not a basis-checking gap. The same join applies on both flanks. *)
          (* gh-ocannl-2180: a join of two different variables keeps the existing GLB's, and taken
             alone would drop the incoming one's relation to [opnd_v]: [dv ⊒ d1 ∧ dv ⊒ d2] is not
             [dv ⊒ d2]. While the row is only a variable that relation has nowhere to live, so the
             incoming inequality is held, unchanged, until the variable is solved (a row closing to
             its GLB by role, [role_template]), when it relates the axes themselves. Re-processing
             a held inequality joins the same variables again: the store and the held list stay as
             they were. Dropped, a draw with two consumers behind literals ([(u + 1) + (u *. 2)])
             took the size of one and broadcast into the other: inference accepted it and
             projection refused [3 = 1]. *)
          (* gh-ocannl-2224: a concrete axis wins a mixed join, or a draw takes the result
             variable's minimal extent instead. Keep the displaced variable's bound too: the
             incoming inequality when it supplied the variable, the old GLB otherwise. Holding
             only the incoming inequality loses the old variable in the latter orientation. *)
          let both_closed = is_broadcastable r_res.bcast && is_broadcastable glb2.bcast in
          let hold_incoming = ref false in
          let hold_old_glb = ref false in
          let join_dim d1 d2 =
            let hold_mixed kind =
              (* Give equalities a chance to reconcile the bounds before rows close by role. From
                 Stage6b on, the open-row arm above emits an equation for the middle before this arm
                 can run. *)
              if equal_stage stage Stage6a then
                raise
                  (Shape_error
                     ( Printf.sprintf
                         "Row GLB cannot join a dimension variable with a %s (gh-ocannl-2269)" kind,
                       [ Dim_mismatch [ d1; d2 ] ] ));
              hold_incoming := true;
              d2
            in
            match (d1, d2) with
            | Var v1, Var v2 when not (equal_dim_var v1 v2) ->
                hold_incoming := true;
                d2
            | Var _, Var _ -> d1
            | (Dim _ | Sym _), (Dim _ | Sym _) -> join_rigid d1 d2
            | Dim { d = 1; basis; _ }, _ when String.equal basis bcast_if_1 -> d1
            | _, Dim { d = 1; basis; _ } when String.equal basis bcast_if_1 -> d2
            | ( Affine
                  {
                    stride;
                    over = Dim s;
                    conv = Some { use_padding = true; _ } | None;
                    stride_offset = _;
                  },
                Dim s' )
            | ( Dim s',
                Affine
                  {
                    stride;
                    over = Dim s;
                    conv = Some { use_padding = true; _ } | None;
                    stride_offset = _;
                  } )
              when stride * s.d <> s'.d ->
                get_bcast_dim ~d:1 ~site:49 ()
            | ( Affine
                  {
                    stride;
                    over = Dim s;
                    conv = Some { kernel = Dim k; dilation; use_padding = false };
                    stride_offset = _;
                  },
                Dim s' )
            | ( Dim s',
                Affine
                  {
                    stride;
                    over = Dim s;
                    conv = Some { kernel = Dim k; dilation; use_padding = false };
                    stride_offset = _;
                  } )
              when (stride * (s.d - 1)) + effective_kernel_span ~dilation ~kernel_size:k.d <> s'.d
              ->
                get_bcast_dim ~d:1 ~site:50 ()
            | ( Affine
                  {
                    stride = stride1;
                    over = Dim s1;
                    conv = Some { use_padding = true; _ } | None;
                    stride_offset = _;
                  },
                Affine
                  {
                    stride = stride2;
                    over = Dim s2;
                    conv = Some { use_padding = true; _ } | None;
                    stride_offset = _;
                  } )
              when stride1 * s1.d <> stride2 * s2.d ->
                get_bcast_dim ~d:1 ~site:51 ()
            | ( Affine
                  {
                    stride = stride1;
                    over = Dim s1;
                    conv = Some { kernel = Dim k1; dilation = dilation1; use_padding = false };
                    stride_offset = _;
                  },
                Affine
                  {
                    stride = stride2;
                    over = Dim s2;
                    conv = Some { kernel = Dim k2; dilation = dilation2; use_padding = false };
                    stride_offset = _;
                  } )
              when (stride1 * (s1.d - 1))
                   + effective_kernel_span ~dilation:dilation1 ~kernel_size:k1.d
                   <> (stride2 * (s2.d - 1))
                      + effective_kernel_span ~dilation:dilation2 ~kernel_size:k2.d ->
                get_bcast_dim ~d:1 ~site:52 ()
            | Var _, Dim _ ->
                hold_incoming := true;
                d2
            | Dim _, Var _ ->
                hold_old_glb := true;
                d1
            | Var _, Sym _ | Sym _, Var _ -> hold_mixed "symbolic dimension"
            | Var _, (Affine _ | Window_pair_offset _) | (Affine _ | Window_pair_offset _), Var _ ->
                hold_mixed "stride or window"
            | Var _, Concat _ | Concat _, Var _ -> hold_mixed "concatenation"
            (* An unresolved composite can still disagree after substitution. Prefer a rigid axis
               and retain whichever comparison the join would discard. For two composites keep the
               stored one, so a retry never exchanges them. *)
            | (Dim _ | Sym _), (Affine _ | Window_pair_offset _ | Concat _) when both_closed ->
                hold_old_glb := true;
                d1
            | (Affine _ | Window_pair_offset _ | Concat _), _ when both_closed ->
                if not (equal_dim d1 d2) then hold_incoming := true;
                d2
            | _, Dim _ -> d2
            | _ -> d1
          in
          let glb =
            if both_closed then (
              (* A closed result is rigid. Equal ranks join flat, independent of either result
                 marker (gh-ocannl-2981). Keep distinct splits for closing. At unequal ranks the
                 prefix and suffix obligations can disagree. Keep the shorter bound and hold the
                 longer one until we know the operand's split (gh-ocannl-2984). Retrying that
                 comparison just holds it again. *)
              let rank r = List.length r.beg_dims + List.length r.dims in
              match Int.compare (rank r_res) (rank glb2) with
              | 0 ->
                  let beg_dims, dims =
                    if List.length r_res.beg_dims = List.length glb2.beg_dims then
                      (r_res.beg_dims, r_res.dims)
                    else List.split_n (r_res.beg_dims @ r_res.dims) (List.length glb2.beg_dims)
                  in
                  {
                    glb2 with
                    beg_dims = List.map2_exn beg_dims glb2.beg_dims ~f:join_dim;
                    dims = List.map2_exn dims glb2.dims ~f:join_dim;
                  }
              | x when x < 0 ->
                  hold_old_glb := true;
                  r_res
              | _ ->
                  hold_incoming := true;
                  glb2)
            else if
              opnd_dims_l = 0 && opnd_beg_dims_l = 0
              && opposite_draw_bounds env ~v:opnd_v constr glb2 r_res
            then
              (* Store an open comparison and retry the other. When both are open, only the leading
                 one waits for its remainder at Stage6a. *)
              if
                is_broadcastable r_res.bcast
                || ((not (is_broadcastable glb2.bcast)) && List.is_empty r_res.beg_dims)
              then (
                hold_incoming := true;
                glb2)
              else (
                hold_old_glb := true;
                r_res)
            else
              let len1 = List.length r_res.dims and len2 = List.length glb2.dims in
              let glb_len = min len1 len2 in
              let beg_len1 = List.length r_res.beg_dims and beg_len2 = List.length glb2.beg_dims in
              let glb_beg_len = min beg_len1 beg_len2 in
              let glb_is_res =
                len1 + beg_len1 < len2 + beg_len2
                || (len1 + beg_len1 = len2 + beg_len2 && is_broadcastable res.bcast)
              in
              let glb_prov = if glb_is_res then r_res.prov else glb2.prov in
              let glb_bcast = if glb_is_res then r_res.bcast else glb2.bcast in
              let glb_beg_dims =
                List.map2_exn
                  (List.take r_res.beg_dims glb_beg_len)
                  (List.take glb2.beg_dims glb_beg_len)
                  ~f:join_dim
              in
              let glb_dims =
                List.map2_exn
                  (take_from_end r_res.dims glb_len)
                  (take_from_end glb2.dims glb_len) ~f:join_dim
              in
              { beg_dims = glb_beg_dims; dims = glb_dims; bcast = glb_bcast; prov = glb_prov }
          in
          (* Flank minima describe the old leaf-closing choice. They are never a rank limit. Keeping
             just these counts avoids parking a redundant equal-rank comparison that would trigger
             stage 6b's empty guess. *)
          let closing_flanks =
            if not both_closed then None
            else
              let flanks r = (List.length r.beg_dims, List.length r.dims) in
              let left, right = match closing_flanks with Some lr -> lr | None -> flanks glb2 in
              let l, r = flanks r_res in
              let choice = (min left l, min right r) in
              if [%equal: int * int] choice (flanks glb) then None else Some choice
          in
          let env = update_row_bounds env ~key:opnd_v ~glb:(Some glb) ~closing_flanks ~origin () in
          let ineqs =
            (* Only a change of axes counts: the join mints a fresh broadcast top each time, and two
               GLBs differing only in their variables would otherwise trade places forever along a
               diamond (the join kept the incoming side's variable before gh-ocannl-2180; it keeps
               the existing one now, and mixed concrete/variable joins retain the concrete axis). *)
            if same_glb_axes glb glb2 then ineqs else forward_glb_to_operands glb opnd2 @ ineqs
          in
          let ineqs =
            if not !hold_incoming then ineqs
            else if not both_closed then retry ~origin () :: ineqs
            else Row_ineq { res = r_res; opnd = row_of_var opnd_v opnd.prov; origin } :: ineqs
          in
          let ineqs =
            if !hold_old_glb then
              Row_ineq { res = glb2; opnd = row_of_var opnd_v opnd.prov; origin } :: ineqs
            else ineqs
          in
          (* A singleton still admits the empty operand. Only rank zero forces an equation between
             closed caps. Leave the open-tail guess unchanged. *)
          match (both_closed, glb) with
          | _, { beg_dims = []; dims = []; bcast = Broadcastable; _ }
          | false, { beg_dims = []; dims = [ Dim { d = 1; _ } ]; bcast = Broadcastable; _ } ->
              (Row_eq { r1 = row_of_var opnd_v opnd.prov; r2 = glb; origin } :: ineqs, env)
          | _ -> (ineqs, env))
      | Some (Solved_row _) -> assert false)
  | _
    when res_beg_dims_l > beg_dims_l
         && (not (is_stage7 stage))
         && not (is_broadcastable res.bcast && is_broadcastable opnd.bcast) ->
      (* A leading result surplus over an open row aligns only once the row is known. Two closed
         rows are aligned already, by the flat pairing below: holding them to stage 7 let the final
         closing guess a result axis before the operand's axis bounded it (gh-ocannl-2154). *)
      (retry () :: ineqs, env)
  | { bcast = Broadcastable; _ }, { bcast = Broadcastable; _ }
    when opnd_dims_l + opnd_beg_dims_l <= res_dims_l + res_beg_dims_l ->
      (* Both closed: the operand broadcasts only by inserting claim-free padding at its marker, so
         its EXPLICIT material always pins the corresponding result positions, aligned on the
         result's flat axis list from the outer edges; only the inserted middle positions are
         unconstrained. The structural beg-to-beg/dims-to-dims overlap pairs (in [ineqs]) are a
         subset of these flat pairs, so we emit the flat pairs alone. This replaces a vacuous accept
         that never compared cross-flank material, accepting the unsatisfiable [3].<closed> <=
         <closed>.[5] at equal ranks where no padding is inserted at all. *)
      let res_flat = res.beg_dims @ res.dims in
      ( List.map2_exn
          ~f:(fun res opnd -> Dim_ineq { res; opnd; from_; origin })
          (List.take res_flat opnd_beg_dims_l)
          opnd_beg_dims
        @ List.map2_exn
            ~f:(fun res opnd -> Dim_ineq { res; opnd; from_; origin })
            (take_from_end res_flat opnd_dims_l)
            opnd.dims,
        env )
  | { bcast = Row_var _; _ }, { bcast = Broadcastable; _ }
    when opnd_dims_l + opnd_beg_dims_l <= res_dims_l + res_beg_dims_l
         && (opnd_beg_dims_l > beg_dims_l || opnd_dims_l > dims_l) ->
      (* Open result, closed operand with explicit material outside the structural-flank overlap:
         the residual pairings depend on the variable's value. Defer -- at stage 6 the result row is
         closed upward and the constraint reduces to the closed-closed check above. *)
      (retry () :: ineqs, env)
  | _, { bcast = Broadcastable; _ }
    when opnd_dims_l + opnd_beg_dims_l <= res_dims_l + res_beg_dims_l ->
      (ineqs, env)
  | { bcast = Row_var _ | Broadcastable; _ }, { bcast = Row_var _ | Broadcastable; _ } ->
      (retry () :: ineqs, env)

(** Check if a dimension variable can be guessed to 1. A variable with has_uniq_constr_unless can
    only be guessed if at least one of the "unless" variables is also prevented from guessing (to
    break cycles). *)
let can_guess_dim_to_one env has_uniq_constr_unless =
  match has_uniq_constr_unless with
  | None -> true (* No restriction *)
  | Some unless_vars ->
      (* Can guess if at least one "unless" variable is also prevented from guessing *)
      Set.exists unless_vars ~f:(fun unless_v ->
          match find_dim env.dim_env unless_v with
          | Some (Bounds_dim { has_uniq_constr_unless = Some _; _ }) -> true
          | _ -> false)

(* gh-ocannl-2318: the entry-level half of gh-ocannl-2229's stage-7 selection, shared with it: a
   non-parameter axis with a fixed-index minimum ([At_least_dim]), no GLB yet, that may be guessed.
   Only Stage 7 itself considers a minimum of 1, when a packed range can raise it. The selection's
   other two conditions need the whole store, so the early uses here ([below_pending_minimum], the
   packed draw's role arm) do not check them: an axis in a parameter's bound component or held by a
   window or concat equation keeps its minimal rule at stage 7, and a leaf or draw that waited on it
   then closes minimal too, only later. *)
let pending_minimum_size ?(include_unit = false) env v =
  match find_dim env.dim_env v with
  | Some
      (Bounds_dim
         { is_in_param = false; glb; constr = At_least_dim { d_min; _ }; has_uniq_constr_unless; _ })
    when Option.is_none (non_self_glb v glb)
         && (include_unit || d_min > 1)
         && can_guess_dim_to_one env has_uniq_constr_unless ->
      Some d_min
  | _ -> None

let pending_minimum env v = Option.is_some (pending_minimum_size env v)

(* gh-ocannl-2318: whether a result above [v], through the bounds' [res] links and outside
   parameters, has a {!pending_minimum}. A leaf axis below one waits for it instead of guessing 1
   before stage 7. Not when the walk meets an axis a held window or concatenation equation defers
   ([deferred_dims]): the leaf then keeps its broadcast guess, which that equation may need, as
   gh-ocannl-2229's own closing respects those dependencies. Stage 7 does not close such an axis to
   its minimum first, so waiting would end in the same guess, only later. No program reaching the
   guard was found; [test_row_glb_reach]'s held-window store pins it (gh-ocannl-2370). *)
let below_pending_minimum ~deferred_dims env v =
  let exception Held in
  let rec go seen = function
    | [] -> false
    | v :: rest when Set.mem seen v -> go seen rest
    | v :: rest -> (
        let seen = Set.add seen v in
        match find_dim env.dim_env v with
        | Some (Bounds_dim { is_in_param = false; res; _ }) ->
            if List.exists res ~f:(Set.mem deferred_dims) then raise Held;
            List.exists res ~f:(pending_minimum env) || go seen (res @ rest)
        | _ -> go seen rest)
  in
  try go dim_var_set_empty [ v ] with Held -> false

(* Stable formatting for error messages: avoids internal [$id] numbers so messages stay
   deterministic across arrival orders and test runs. *)
let stable_dim_to_string d =
  dim_to_string ~var_to_string:(fun v -> Option.value v.name ~default:"?") Axis_size d

let stable_row_to_string (r : row) =
  let dims_s ds = List.map ds ~f:stable_dim_to_string in
  let parts =
    dims_s r.beg_dims
    @ (match r.bcast with Broadcastable -> [] | Row_var _ -> [ ".." ])
    @ dims_s r.dims
  in
  "[" ^ String.concat ~sep:", " parts ^ "]"

let opnd_closure (ops : ('v, 'cmp) param_provenance_ops) env v =
  let rec go seen = function
    | [] -> seen
    | w :: rest when Set.mem seen w -> go seen rest
    | w :: rest ->
        let seen = Set.add seen w in
        let _, opnd = ops.find_links env w in
        go seen (opnd @ rest)
  in
  go ops.empty_set [ v ]

let collect_param_sites (ops : ('v, 'cmp) param_provenance_ops) ~origin env v =
  let opnds = opnd_closure ops env v in
  let upstream = Set.remove opnds v in
  let map = ops.get_map env in
  let own = Map.find map v |> Option.value ~default:empty_param_provenance in
  let direct_from_outputs =
    List.concat_map (Session.get parameter_outputs) ~f:(fun (param_r, param_origin) ->
        let sized = subst_row env param_r in
        if Set.mem (ops.row_vars_of_output sized) v then
          param_sites_of_origin ~all:true param_origin
        else [])
  in
  let direct =
    List.dedup_and_sort ~compare:compare_param_site
      (own.direct @ param_sites_of_origin origin @ direct_from_outputs)
  in
  let inherited_from_env =
    Set.fold upstream ~init:own.inherited ~f:(fun acc w ->
        match Map.find map w with None -> acc | Some { direct = d; inherited = i } -> d @ i @ acc)
  in
  let inherited_from_outputs =
    List.concat_map (Session.get parameter_outputs) ~f:(fun (param_r, param_origin) ->
        let sized = subst_row env param_r in
        if not (Set.is_empty (Set.inter upstream (ops.row_vars_of_output sized))) then
          param_sites_of_origin ~all:true param_origin
        else [])
  in
  let inherited =
    List.dedup_and_sort ~compare:compare_param_site (inherited_from_env @ inherited_from_outputs)
    |> List.filter ~f:(fun s -> not (List.mem direct s ~equal:equal_param_site))
  in
  { direct; inherited }

let collect_dim_param_sites = collect_param_sites dim_param_ops
let collect_row_param_sites = collect_param_sites row_param_ops

let format_param_who ~unnamed ~constrained { direct; inherited } =
  match (format_param_sites direct, format_param_sites inherited) with
  | Some (d, plural), None -> (d, plural)
  | Some (d, plural), Some (i, _) -> ([%string "%{d} (also constrained by %{i})"], plural)
  | None, Some (i, _) -> ([%string "%{constrained} constrained by %{i}"], false)
  | None, None -> (unnamed, false)

let has_pending_total_elems env v =
  match Map.find env.rows_mentioning_dim v with
  | None -> false
  | Some rvs ->
      Set.exists rvs ~f:(fun rv ->
          match find_row env.row_env rv with
          | Some (Bounds_row { constr = Total_elems _ as constr; _ }) ->
              Set.mem (row_constraint_dim_vars constr) v
          | _ -> false)

let describe_var_bounds ~noun ~opnd ~res =
  match (opnd, res) with
  | [], [] -> None
  | _ :: _, _ :: _ -> Some [%string "unsolved operand and result %{noun} bounds"]
  | [ _ ], [] -> Some [%string "an unsolved operand %{noun} bound"]
  | _ :: _ :: _, [] -> Some [%string "unsolved operand %{noun} bounds"]
  | [], [ _ ] -> Some [%string "an unsolved result %{noun} bound"]
  | [], _ :: _ :: _ -> Some [%string "unsolved result %{noun} bounds"]

let with_dim_trace v trace =
  match trace with
  | Dim_mismatch [ Var v' ] :: _ when equal_dim_var v v' -> trace
  | _ -> Dim_mismatch [ Var v ] :: trace

(* [bounds] describes what sizing bounds the parameter axes [who] still have. *)
let left_unsized_error ~who ~plural bounds trace =
  let verb = if plural then "are" else "is" in
  let bound_desc = match bounds with [] -> "no sizing bound" | xs -> String.concat ~sep:", " xs in
  hidden_dims_error [%string "%{who} %{verb} left unsized (%{bound_desc})"] trace

(* gh-ocannl-1508, gh-ocannl-2680: a parameter dimension still open at the final stage. When what
   kept it open is a fixed-index lower bound -- [At_least_dim] is minted only for the fixed-index
   axes of einsum specs ([Shape.einsum_slot_spec_to_dims_bio]) -- the generic "hidden dimension"
   message points nowhere near the cause, so name the spec(s) the bound came from. They travel on
   the bound itself ([At_least_dim]'s [sites]), not among the capped origins, so the message holds
   at any [max_shape_error_origins] and graph depth (gh-ocannl-2044). Otherwise name the parameter
   and the bound(s) that left the axis unsized. *)
let unresolved_param_dim_error ?(origin = []) env v trace =
  match find_dim env.dim_env v with
  | Some (Bounds_dim { constr = At_least_dim { d_min; sites }; _ }) ->
      let specs =
        List.map sites ~f:(fun { spec; kind } ->
            [%string "a fixed-index %{kind_name kind} axis of einsum spec \"%{spec}\""])
        |> List.dedup_and_sort ~compare:String.compare
      in
      let where =
        match specs with
        | [] -> "a fixed-index axis of an einsum spec"
        | _ -> String.concat ~sep:"; " specs
      in
      Shape_error
        ( [%string
            "Unresolved parameter dimension: a parameter axis is sized only by %{where}. A fixed \
             index bounds an axis from below (here: at least %{d_min#Int}) but does not determine \
             its size; reduce the axis away instead of fixing an index, or specify the parameter's \
             dimension explicitly"],
          with_dim_trace v trace )
  | entry ->
      let who, plural =
        format_param_who ~unnamed:"an unnamed parameter axis" ~constrained:"an axis"
          (collect_dim_param_sites ~origin env v)
      in
      let bounds =
        match entry with
        | Some (Bounds_dim { glb; opnd; res; _ }) ->
            List.filter_opt
              [
                Option.map glb ~f:(fun d -> "GLB " ^ stable_dim_to_string (subst_dim env d));
                Option.some_if (has_pending_total_elems env v) "an unsolved Total_elems constraint";
                describe_var_bounds ~noun:"variable" ~opnd ~res;
              ]
        | _ -> []
      in
      left_unsized_error ~who ~plural bounds (with_dim_trace v trace)

let unresolved_param_row_error ?(origin = []) env v trace =
  let who, plural =
    format_param_who ~unnamed:"an unnamed parameter row" ~constrained:"a row"
      (collect_row_param_sites ~origin env v)
  in
  let bounds =
    match find_row env.row_env v with
    | Some (Bounds_row { glb; constr; opnd; res; _ }) ->
        let constr_desc =
          match constr with
          | Unconstrained -> None
          | Total_elems _ -> Some "an unsolved Total_elems constraint"
          | Exact exact_dims ->
              let n = List.length exact_dims in
              Some [%string "an Exact constraint of %{n#Int} axes"]
        in
        List.filter_opt
          [
            Option.map glb ~f:(fun r -> "GLB " ^ stable_row_to_string (subst_row env r));
            constr_desc;
            describe_var_bounds ~noun:"row" ~opnd ~res;
          ]
    | _ -> []
  in
  left_unsized_error ~who ~plural bounds trace

let%debug5_sexp rec close_dim_terminal ~deferred_dims ~(stage : stage) ~is_param origin env
    (dim : dim) : constraint_ list =
  match dim with
  | Dim _ | Sym _ -> []
  | Var v -> (
      match find_dim env.dim_env v with
      | Some (Solved_dim _) -> assert false
      | Some (Bounds_dim { glb; _ }) when is_stage4_up stage && Option.is_some (non_self_glb v glb)
        ->
          [ Dim_eq { d1 = dim; d2 = Option.value_exn (non_self_glb v glb); origin } ]
      | Some
          (Bounds_dim { is_in_param; has_uniq_constr_unless; glb; constr = Unconstrained_dim; _ })
        when is_stage5_up stage && Option.is_none (non_self_glb v glb) ->
          (* Check if we can guess this variable to 1 (or 0 for discardable_vars) *)
          if not (can_guess_dim_to_one env has_uniq_constr_unless) then
            [ Terminal_dim (is_param, dim, origin) ]
          else if is_param || is_in_param then
            (* A use-site row may not yield its axes until stage 6. Parameter membership must
               prevent guessing, without refusing before those bounds have arrived. *)
            if is_stage7 stage then
              raise
              @@ unresolved_param_dim_error
                   ~origin:(if is_param then origin else [])
                   env v [ Dim_mismatch [ dim ] ]
            else [ Terminal_dim (is_param, dim, origin) ]
          else if Set.mem deferred_dims v then [ Terminal_dim (is_param, dim, origin) ]
          else if (not (is_stage7 stage)) && below_pending_minimum ~deferred_dims env v then
            [ Terminal_dim (is_param, dim, origin) ]
          else (
            refuse_concat_component_guess env v;
            let guess_d = if closure_guesses_empty env v then 0 else 1 in
            [ Dim_eq { d1 = dim; d2 = get_bcast_dim ~d:guess_d ~site:53 (); origin } ])
      | _ when not (is_stage6_up stage) -> [ Terminal_dim (is_param, dim, origin) ]
      | _ -> [])
  | Affine _ | Window_pair_offset _ ->
      (* The input dimension itself cannot be dim-1, and the over dimension doesn't become
         transitively terminal. *)
      []
  | Concat dims -> (
      (* For concatenation, filter out dimension-0 components and if one remains, close it. TODO:
         Consider guessing discardable_vars components to 0 at stage 6, but wait until needed. *)
      let non_zero_dims =
        List.filter (flatten_concat dims) ~f:(function Dim { d = 0; _ } -> false | _ -> true)
      in
      match non_zero_dims with
      | [ single ] -> close_dim_terminal ~deferred_dims ~stage ~is_param origin env single
      | _ -> [])

let last_dim_is dims p = match List.last dims with Some (Dim { d; _ }) -> p d | _ -> false

let row_var_is_in_param v env =
  match find_row env.row_env v with
  | Some (Bounds_row { is_in_param; _ }) -> is_in_param
  | _ -> false

let dim_var_is_in_param v env =
  match find_dim env.dim_env v with
  | Some (Bounds_dim { is_in_param; _ }) -> is_in_param
  | _ -> false

let is_safe_to_guess v =
  refuse_retired_read ~table:"safe_to_guess" (row_var_id v);
  Set.mem (Session.get safe_to_guess) v
  || Set.mem (Session.get used_in_pointwise) v
     && not (Set.mem (Session.get used_in_spec_or_compose) v)

let subst_dim_vars env vars =
  Set.fold vars ~init:dim_var_set_empty ~f:(fun vars v ->
      Set.union vars (vars_of_dim (subst_dim env (Var v))))

(* The dimension variables a [Total_elems] constraint mentions, substituted. *)
let total_vars env = function
  | Total_elems _ as constr -> subst_dim_vars env (row_constraint_dim_vars constr)
  | _ -> dim_var_set_empty

(* The rows other than [draw] whose stored total mentions the (substituted) [counter]: the draws
   sharing a packed block counter with [draw]. *)
let counter_sharers env ~draw counter =
  Set.to_list (mentioning env.rows_mentioning_dim counter ~empty:row_var_set_empty)
  |> List.filter ~f:(fun w ->
      (not (equal_row_var w draw))
      &&
      match find_row env.row_env w with
      | Some (Bounds_row { constr; _ }) -> Set.mem (total_vars env constr) counter
      | _ -> false)

(* gh-ocannl-2319: whether the block [counter]'s own dimension bounds admit [blocks]: no other
   result bound, a GLB of that size if any, and a minimum it meets. Operands must be absent unless
   the caller can establish they follow the counter. *)
let counter_accepts_blocks ?(accept_operand = fun _ -> false) env counter blocks =
  match find_dim env.dim_env counter with
  | None -> true
  | Some (Bounds_dim { res = []; opnd; glb; constr; _ }) when List.for_all opnd ~f:accept_operand
    -> (
      let demand = get_default_dim ~d:blocks () in
      Option.for_all glb ~f:(fun glb -> equal_dim (subst_dim env glb) demand)
      &&
      match constr with
      | Unconstrained_dim -> true
      | At_least_dim { d_min; _ } -> blocks >= d_min)
  | Some _ -> false

(* The variables a dimension variable's [entry] links it to: its [res] and [opnd] bounds and its
   GLB's variables, or its solution's. A bound component is closed under these links. *)
let bound_links env (entry : dim_entry option) =
  let vars d = Set.to_list (vars_of_dim (subst_dim env d)) in
  match entry with
  | Some (Bounds_dim { res; opnd; glb; _ }) -> res @ opnd @ Option.value_map glb ~default:[] ~f:vars
  | Some (Solved_dim d) -> vars d
  | None -> []

(* gh-ocannl-2370: whether [v]'s unresolved bound component, through [res], [opnd] and GLB links,
   reaches a parameter's axis. Stage 7 does not close such an axis to its minimum first
   (gh-ocannl-2236), so the minimum is no prediction of its size. *)
let in_param_bound_component env v =
  let rec go seen = function
    | [] -> false
    | v :: rest when Set.mem seen v -> go seen rest
    | v :: rest -> (
        match find_dim env.dim_env v with
        | Some (Bounds_dim { is_in_param = true; _ }) -> true
        | entry -> go (Set.add seen v) (bound_links env entry @ rest))
  in
  go dim_var_set_empty [ v ]

(* gh-ocannl-2319, gh-ocannl-2370: the blocks of [counter] that [cells] take under a packed draw's
   total [constr], with the draw's own coefficient. [None] unless [constr] is a plain round-up over
   [counter] (substituted). *)
let round_up_blocks env constr ~counter cells =
  match constr with
  | Total_elems
      { numerator = Strided_var { coeff; var; denom; round_up = true }; divided_by = []; _ }
    when equal_dim (subst_dim env (Var var)) (Var counter) ->
      let coeff_val = Utils.safe_force coeff in
      if coeff_val > 0 then solve_strided_var ~coeff_val ~denom ~round_up:true cells else None
  | _ -> None

(* gh-ocannl-2319, gh-ocannl-2370: the dimension variables of the totals still pending among
   [ineqs]. After substitution, a counter they mention has a sharer [counter_sharers] cannot see,
   since it reads only totals stored in row bounds. *)
let pending_total_vars ?(init = dim_var_set_empty) ineqs =
  List.fold ineqs ~init ~f:(fun acc -> function
    | Rows_constr { constr = Total_elems _ as constr; _ } ->
        Set.union acc (row_constraint_dim_vars constr)
    | _ -> acc)

let pending_one_row_totals ?(init = row_var_set_empty) ineqs =
  List.fold ineqs ~init ~f:(fun acc -> function
    | Rows_constr { r = One_row { bcast = Row_var v; _ }; constr = Total_elems _; _ } ->
        Set.add acc v
    | _ -> acc)

let subst_row_group env group =
  Substituted_row.group_to_row_group (Substituted_row.subst_group env group)

(* Pending [Total_elems] constraints on the worklist, for live multi-row packed-draw membership and
   self-excluding counter-sharer checks (gh-ocannl-3077, gh-ocannl-3084). *)
type pending_packed_group = { group : row_group; constr : row_constraint }

type packed_group_lookup = {
  get_totals : unit -> (row_group * row_constraint) list;
  groups_of : environment -> row_var -> pending_packed_group list;
  has_other_pending_total : environment -> group:row_group -> dim_var -> bool;
}

let pending_total_constrs ?(init = []) ineqs =
  List.fold ineqs ~init ~f:(fun acc -> function
    | Rows_constr { r; constr = Total_elems _ as constr; _ } -> (r, constr) :: acc
    | _ -> acc)

let pending_multi_row_packed_groups totals =
  List.filter_map totals ~f:(function
    | ((Two_rows _ | Three_rows _) as group), constr
      when is_packed_draw_constr constr || is_range_total constr ->
        Some { group; constr }
    | _ -> None)

let pending_multi_row_range_vars ?(init = row_var_set_empty) ineqs =
  List.fold ineqs ~init ~f:(fun acc -> function
    | Rows_constr { r = (Two_rows _ | Three_rows _) as r; constr; _ } when is_range_total constr ->
        List.fold (row_group_to_list r) ~init:acc ~f:(fun acc -> function
          | { bcast = Row_var v; _ } -> Set.add acc v
          | { bcast = Broadcastable; _ } -> acc)
    | _ -> acc)

let multi_row_packed_vars_in env ineqs =
  List.fold ineqs ~init:row_var_set_empty ~f:(fun acc -> function
    | Rows_constr { r = (Two_rows _ | Three_rows _) as r; constr; _ }
      when is_packed_draw_constr constr || is_range_total constr ->
        let is_range = is_range_total constr in
        List.fold (row_group_to_list r) ~init:acc ~f:(fun acc r ->
            match (subst_row env r).bcast with
            | Row_var v when (not is_range) || is_packed_draw_row env v constr -> Set.add acc v
            | _ -> acc)
    | _ -> acc)

let make_packed_group_lookup ~get_totals =
  let groups_cache = ref None in
  let groups_of env v =
    let totals = get_totals () in
    if List.is_empty totals then []
    else
      let by_var =
        match !groups_cache with
        | Some (cached_row_env, cached_totals, map)
          when phys_equal cached_row_env env.row_env && phys_equal cached_totals totals ->
            map
        | _ ->
            let map =
              List.fold
                (pending_multi_row_packed_groups totals)
                ~init:(Map.empty (module Row_var))
                ~f:(fun acc ({ group; _ } as entry) ->
                  let open_vars =
                    List.fold (row_group_to_list group) ~init:row_var_set_empty ~f:(fun s r ->
                        match (subst_row env r).bcast with
                        | Row_var u -> Set.add s u
                        | Broadcastable -> s)
                  in
                  Set.fold open_vars ~init:acc ~f:(fun acc u ->
                      Map.add_multi acc ~key:u ~data:entry))
            in
            groups_cache := Some (env.row_env, totals, map);
            map
      in
      Map.find_multi by_var v
  in
  let has_other_pending_total env ~group counter =
    let self_group = subst_row_group env group in
    List.exists (get_totals ()) ~f:(fun (other_group, other_constr) ->
        Set.mem (total_vars env other_constr) counter
        && not (equal_row_group self_group (subst_row_group env other_group)))
  in
  { groups_of; has_other_pending_total; get_totals }

(* The dropped axes are the middle of the original closed word between the retained [beg_dims]
   prefix and [dims] suffix. Keeping the original also distinguishes a dropped unresolved last axis
   from a genuine rank-zero bound (gh-ocannl-3002). *)
type closing_cut = Uncut | Truncated of row [@@deriving sexp_of]

let closing_cut (original : row) (target : row) =
  if
    is_broadcastable original.bcast
    && (List.length target.beg_dims < List.length original.beg_dims
       || List.length target.dims < List.length original.dims)
  then Truncated original
  else Uncut

(* Use the common outer flanks only as a closing choice. The full flat cap and the held comparisons
   still validate any explicit binding, including a longer one. Computing the candidate from the
   outside in also handles the different ranks of gh-ocannl-2984 without treating the shorter word
   as the only constraint. *)
let closing_target ~held_caps env v (glb : row) =
  let original = glb in
  let glb =
    match find_row env.row_env v with
    | Some (Bounds_row { closing_flanks = Some (l, r); _ }) when is_broadcastable glb.bcast ->
        { glb with beg_dims = List.take glb.beg_dims l; dims = take_from_end glb.dims r }
    | _ -> glb
  in
  let target =
    match Map.find !(Lazy.force held_caps) v with
    | None -> glb
    | Some caps ->
        let glb = subst_row env glb in
        if not (is_broadcastable glb.bcast) then
          (* A held closed word forbids sizing the draw from the opposite open flank alone. Keep its
             pending remainder until the comparison runs. *)
          match find_row env.row_env v with
          | Some (Bounds_row { constr; _ })
            when List.exists caps ~f:(opposite_draw_bounds env ~v constr glb) ->
              { glb with beg_dims = []; dims = [] }
          | _ -> glb
        else
          let join stored extra = join_rigid extra stored in
          List.fold caps ~init:glb ~f:(fun target cap ->
              let cap = subst_row env cap in
              let l = min (List.length target.beg_dims) (List.length cap.beg_dims) in
              let r = min (List.length target.dims) (List.length cap.dims) in
              {
                target with
                beg_dims =
                  List.map2_exn (List.take target.beg_dims l) (List.take cap.beg_dims l) ~f:join;
                dims =
                  List.map2_exn (take_from_end target.dims r) (take_from_end cap.dims r) ~f:join;
              })
  in
  (target, closing_cut original target)

let packed_counter_accept_operand env counter x =
  match find_dim env.dim_env x with
  | Some
      (Bounds_dim
         { res = [ parent ]; glb = None; constr = Unconstrained_dim; is_in_param = false; _ }) ->
      equal_dim_var counter parent
  | _ -> false

(* Normalize a packed [Total_elems] constraint against the current dimension environment (e.g., when
   its [Strided_var] counter solved to a concrete dimension earlier in the same pass, turning it
   into [Range_elems]), skipping normalization when a symbolic dimension would raise during
   speculative sizing (gh-ocannl-3077, gh-ocannl-3084). *)
let normalize_packed_constr env constr =
  let has_sym_divisor divided_by =
    List.exists divided_by ~f:(fun d ->
        match subst_dim env (Var d) with Sym _ -> true | _ -> false)
  in
  match constr with
  | Total_elems { numerator = Strided_var { var; round_up = true; _ }; divided_by; _ } -> (
      match subst_dim env (Var var) with
      | Sym _ -> constr
      | _ when has_sym_divisor divided_by -> constr
      | _ -> subst_row_constraint Stage2 env constr)
  | Total_elems { numerator = Range_elems _; divided_by = _ :: _ as divided_by; _ } ->
      if has_sym_divisor divided_by then constr else subst_row_constraint Stage2 env constr
  | _ -> constr

(* A pointwise key and the offsets under [uniform_at] follow the block count. Only unbounded
   operands whose sole result is the counter can do so freely. When the block count has already
   solved into a [Range_elems] slack window, keep any agreed concrete word and let
   [apply_row_constraint] validate its product against the window, rather than falling back to a cut
   empty candidate that could broadcast. This also holds when another draw fixed the shared counter
   (gh-ocannl-3077, gh-ocannl-3103). *)
let packed_can_fill ~held_totals env v constr (glb : row) =
  let constr = normalize_packed_constr env constr in
  match constr with
  | Total_elems { numerator = Range_elems _; divided_by = []; _ }
    when is_packed_draw_row env v constr -> (
      match collect_factors (glb.beg_dims @ glb.dims) with Some (_, []) -> true | _ -> false)
  | _ -> (
      match packed_draw_counter constr with
      | None -> false
      | Some var -> (
          match (subst_dim env (Var var), collect_factors (glb.beg_dims @ glb.dims)) with
          | Var counter, Some (cells, []) ->
              (not (Set.mem (held_totals env) counter))
              && List.is_empty (counter_sharers env ~draw:v counter)
              && Option.exists
                   (round_up_blocks env constr ~counter cells)
                   ~f:
                     (counter_accepts_blocks
                        ~accept_operand:(packed_counter_accept_operand env counter)
                        env counter)
          | _ -> false))

(* Multi-row counterpart of {!packed_can_fill} for an open draw row whose [Total_elems] still spans
   multiple rows on the worklist (gh-ocannl-3077, gh-ocannl-3084). For [Range_elems] it keeps any
   agreed concrete word; for open-counter round-up [Strided_var] it runs the same counter-sharer
   (excluding this group's own pending [Rows_constr]) and counter-bound checks. *)
let packed_can_fill_group ~packed_groups env v (glb : row) { group; constr } =
  let constr = normalize_packed_constr env constr in
  match constr with
  | Total_elems { numerator = Range_elems _; divided_by = []; _ } -> (
      match collect_factors (glb.beg_dims @ glb.dims) with Some (_, []) -> true | _ -> false)
  | _ -> (
      match packed_draw_counter constr with
      | None -> false
      | Some var -> (
          match (subst_dim env (Var var), collect_factors (glb.beg_dims @ glb.dims)) with
          | Var counter, Some (cells, []) -> (
              let group_rows = List.map (row_group_to_list group) ~f:(subst_row env) in
              let closed_dims = List.concat_map group_rows ~f:(fun r -> r.beg_dims @ r.dims) in
              let other_open_has_glb =
                List.exists group_rows ~f:(function
                  | { bcast = Row_var w; _ } when not (equal_row_var w v) -> (
                      match find_row env.row_env w with
                      | Some (Bounds_row { glb = Some g; _ }) -> (
                          match subst_row env g with
                          | { beg_dims = []; dims = []; bcast = Broadcastable; _ } -> false
                          | _ -> true)
                      | _ -> false)
                  | _ -> false)
              in
              let counter_has_upper_glb =
                match find_dim env.dim_env counter with
                | Some (Bounds_dim { glb = Some _; _ }) -> true
                | _ -> false
              in
              let v_occurrences =
                List.count group_rows ~f:(function
                  | { bcast = Row_var w; _ } -> equal_row_var w v
                  | { bcast = Broadcastable; _ } -> false)
              in
              (not (counter_has_upper_glb && other_open_has_glb))
              && (not (packed_groups.has_other_pending_total env ~group counter))
              && List.is_empty (counter_sharers env ~draw:v counter)
              && v_occurrences > 0
              &&
              match collect_factors closed_dims with
              | Some (closed_cells, []) ->
                  let total_cells =
                    Fn.apply_n_times ~n:v_occurrences (fun acc -> acc * cells) closed_cells
                  in
                  Option.exists
                    (round_up_blocks env constr ~counter total_cells)
                    ~f:
                      (counter_accepts_blocks
                         ~accept_operand:(packed_counter_accept_operand env counter)
                         env counter)
              | _ -> false)
          | _ -> false))

(* A marker affects how much of a bound survives the common-flank join, but not which cells a packed
   draw must supply. Compare the uncut words before that join loses axes. [packed_can_fill] also
   requires the agreed word to have a known product. *)
let same_flat_axes a b =
  let flat r = { r with beg_dims = []; dims = r.beg_dims @ r.dims } in
  same_glb_axes (flat a) (flat b)

(* Inherited result sizes are closing hints only. Each direct bound contributes its own local
   candidate, including held comparisons and the common flanks of flat joins. A direct bound does
   not hide a shorter upstream bound. Follow [res] links once per node, also through diamonds and
   cycles. No speculative comparison enters the store. *)
let sizing_entry_with_cut ?packed_groups ?held_totals ~held_caps env v =
  match find_row env.row_env v with
  | Some (Bounds_row { may_inherit; res; glb; constr; is_in_param; _ } as entry) -> (
      let combine a b =
        let l = min (List.length a.beg_dims) (List.length b.beg_dims)
        and r = min (List.length a.dims) (List.length b.dims) in
        let join stored extra =
          match (stored, extra) with
          | Var _, (Dim _ | Sym _) -> extra
          | _ -> join_rigid extra stored
        in
        let shortest =
          if
            List.length a.beg_dims + List.length a.dims
            <= List.length b.beg_dims + List.length b.dims
          then a
          else b
        in
        {
          shortest with
          beg_dims = List.map2_exn (List.take a.beg_dims l) (List.take b.beg_dims l) ~f:join;
          dims = List.map2_exn (take_from_end a.dims r) (take_from_end b.dims r) ~f:join;
        }
      in
      let observe (word : [ `Skip | `First | `Word of row ]) u bound =
        match (word, bound) with
        | `Skip, _ -> `Skip
        | _ when Map.mem !(Lazy.force held_caps) u -> `Skip
        | _, None -> word
        | _, Some r when not (is_broadcastable r.bcast) -> `Skip
        | `First, Some r -> `Word r
        | `Word first, Some r -> if same_flat_axes first r then word else `Skip
      in
      let local u r = fst (closing_target ~held_caps env u r) in
      let rec visit seen hint word = function
        | [] -> (hint, word)
        | u :: us when Set.mem seen u -> visit seen hint word us
        | u :: us -> (
            let seen = Set.add seen u in
            match find_row env.row_env u with
            | Some (Bounds_row { glb; may_inherit; res; _ }) ->
                let bound = Option.map glb ~f:(subst_row env) in
                let hint = Option.merge hint (Option.map bound ~f:(local u)) ~f:combine in
                visit seen hint (observe word u bound) (if may_inherit then res @ us else us)
            | _ -> visit seen hint word us)
      in
      let direct = Option.map glb ~f:(subst_row env) in
      let hint = Option.map direct ~f:(local v) in
      let multi_row_groups =
        match packed_groups with
        | Some pg when is_in_param || is_resolve_at_use v -> pg.groups_of env v
        | _ -> []
      in
      let word =
        if
          (not (List.is_empty multi_row_groups))
          || (Option.is_some held_totals && is_packed_draw_row env v constr)
        then observe `First v direct
        else `Skip
      in
      let glb, word =
        if may_inherit && not (List.is_empty res) then
          visit (Set.singleton (module Row_var) v) hint word res
        else (hint, word)
      in
      let agreed_can_fill full =
        if not (List.is_empty multi_row_groups) then
          let pg = Option.value_exn packed_groups in
          List.for_all multi_row_groups ~f:(packed_can_fill_group ~packed_groups:pg env v full)
        else
          match held_totals with
          | Some held_totals -> packed_can_fill ~held_totals env v constr full
          | None -> false
      in
      match (word, glb) with
      | `Word full, Some cand when (not (same_glb_axes full cand)) && agreed_can_fill full ->
          (Some (update_row_entry entry ~glb:(Some full) ()), Uncut)
      | _ ->
          (* Measure a cut against [v]. Discarded inherited axes say nothing about its last axis. *)
          let cut =
            match (direct, glb) with
            | Some original, Some target -> closing_cut original target
            | _ -> Uncut
          in
          (Some (update_row_entry entry ~glb ()), cut))
  | entry -> (entry, Uncut)

(* Sizing hints, including sibling closeability, use just the common flanks (or the agreed flat word
   when [packed_groups] supplies a fitting multi-row packed draw total, gh-ocannl-3077,
   gh-ocannl-3084). *)
let sizing_entry ?packed_groups ~held_caps env v =
  let entry, (_ : closing_cut) = sizing_entry_with_cut ?packed_groups ~held_caps env v in
  entry

let trailing_glb_dims = function
  | { bcast = Broadcastable; dims = []; beg_dims; _ } -> beg_dims
  | { dims; _ } -> dims

let rigid_trailing_dim r =
  match List.last (trailing_glb_dims r) with Some ((Dim _ | Sym _) as d) -> Some d | _ -> None

let fold_held_caps ~held_caps env v init =
  let join_rigid_opt a b =
    match (a, b) with None, x | x, None -> x | Some d1, Some d2 -> Some (join_rigid d2 d1)
  in
  List.fold
    (Option.value (Map.find !(Lazy.force held_caps) v) ~default:[])
    ~init
    ~f:(fun acc cap -> join_rigid_opt acc (rigid_trailing_dim (subst_row env cap)))

(* A singleton in [dims] aligns with the full flat cap's last axis even when only a prefix survived
   closing (gh-ocannl-2981/2984/3002). *)
let dropped_suffix cut (cand : row) =
  match cut with
  | Truncated original when List.is_empty cand.dims -> Some original
  | Uncut | Truncated _ -> None

(* gh-ocannl-3050: only a marker change on the direct bound licenses its full word. Respect a held
   comparison or a shorter inherited hint. *)
let mixed_word ~held_caps env v ~cut (cand : row) =
  match cut with
  | Uncut -> None
  | Truncated original -> (
      match find_row env.row_env v with
      | Some (Bounds_row { closing_flanks = Some (l, r); _ })
        when l = List.length cand.beg_dims
             && r = List.length cand.dims
             && not (Map.mem !(Lazy.force held_caps) v) ->
          Some original
      | _ -> None)

let total_from_candidate ~fixed ~held_caps ~stage env v ~d ~cut (cand : row) =
  (* A mixed split can hide a complete fit, e.g. [6; 1] cut to [1]. Keep a working singleton and a
     candidate whose product is still open. *)
  let fallback () =
    match mixed_word ~held_caps env v ~cut cand with
    | Some original when fixed && is_stage3_up stage -> (
        match
          ( collect_factors (cand.beg_dims @ cand.dims),
            collect_factors (original.beg_dims @ original.dims) )
        with
        | Some (short, []), Some (full, []) when short <> d && full = d -> `Full original
        | _ -> `Keep_constraint)
    | _ -> `Keep_constraint
  in
  if d = 1 then `Keep_constraint
  else
    match dropped_suffix cut cand with
    | Some original -> (
        match fold_held_caps ~held_caps env v (rigid_trailing_dim original) with
        | Some (Dim axis as dim) when axis.d = d -> `Matching (Some dim)
        | None when is_stage3_up stage -> `Default
        | None | Some _ -> fallback ())
    | None when last_dim_is (trailing_glb_dims cand) (( = ) d) ->
        `Matching (fold_held_caps ~held_caps env v (rigid_trailing_dim cand))
    | None
      when fixed && is_stage3_up stage && is_broadcastable cand.bcast
           && match List.last (trailing_glb_dims cand) with Some (Var _) -> true | _ -> false ->
        `Default
    | None -> fallback ()

(* gh-ocannl-3001: keep a closed bound's rank if its known product leaves a possible quotient for
   the open factors. Even an impossible bound must reach the ordinary check unless elimination can
   replace it with a singleton or the full word satisfying the fixed total. *)
let closing_total ~held_caps ~stage env v ~cut (cand : row) constr =
  match constr with
  | Total_elems { numerator = Num_elems d as numerator; divided_by = []; _ }
    when d <> 1 && is_broadcastable cand.bcast -> (
      let dims = cand.beg_dims @ cand.dims in
      let fallback () =
        match total_from_candidate ~fixed:true ~held_caps ~stage env v ~d ~cut cand with
        | `Matching _ | `Default | `Full _ -> `Eliminate
        | `Keep_constraint -> `Keep
      in
      match collect_factors dims with
      | None -> `Keep
      | Some (product, vars) -> (
          match total_elems_divide numerator product with
          | exception Shape_error _ -> fallback ()
          | Num_elems n when List.is_empty vars && n <> 1 -> fallback ()
          | Num_elems 1 -> (
              match vars with
              | [ x ] when List.exists dims ~f:(function Var _ -> true | _ -> false) ->
                  `Unit_axis x
              | _ -> `Keep)
          | _ -> `Keep))
  | _ -> `Keep

let overrides_rank = function `Eliminate -> true | `Keep | `Unit_axis _ -> false

(* gh-ocannl-2370: predict the demand of the same closing candidate used by [process_shape_row].
   Held comparisons can turn a stored extent into a broadcast singleton and change the block count.
   Count those axes at their least sizes: a concrete axis at its size, a {!pending_minimum} at its
   minimum when stage 7 closes it there first -- not an axis a held window or concatenation equation
   defers ([deferred_dims]), nor one in a parameter's bound component. [None] when the GLB is
   missing, has an open remainder or another axis, or [w]'s total is not a plain round-up over
   [counter]. *)
let packed_minimum_demand ~held_caps ~deferred_dims env w counter =
  match sizing_entry ~held_caps env w with
  | Some (Bounds_row { glb = Some glb; constr; _ }) -> (
      let glb = subst_row env glb in
      let least = function
        | Dim { d; _ } -> Some d
        (* Neither exclusion is pinned: the staged stores tried for them (a held stride-one window
           sizing a 12-cell axis to 13, four blocks; a parameter-bound minimum) are refused on the
           base too, since a draw under a GLB row closes to it at stage 7 whatever this arm did.
           They keep the prediction to the axes stage 7 closes at their minima first. *)
        | Var x when Set.mem deferred_dims x || in_param_bound_component env x -> None
        | Var x -> pending_minimum_size env x
        | Sym _ | Affine _ | Window_pair_offset _ | Concat _ -> None
      in
      match (glb.bcast, Option.all (List.map (glb.beg_dims @ glb.dims) ~f:least)) with
      | Broadcastable, Some sizes ->
          round_up_blocks env constr ~counter (List.fold sizes ~init:1 ~f:( * ))
      | _ -> None)
  | _ -> None

(* gh-ocannl-2318, gh-ocannl-2370: whether a minimum may size the packed draw [v]. Two conversions
   of the same bits share a counter, and sizing it for one commits the other's block count too
   (gh-ocannl-2257). So a minimum sizes a draw whose counter is its own, or one whose every sharer,
   at its GLB's least sizes, needs the same number of blocks as [v], a number the counter's bounds
   admit: the closings that follow then agree on the counter, as gh-ocannl-2319's agreeing
   remainders do. Demands that differ can require scalar broadcasting: no counter holds both draws
   at their minima (a round-up total over [k] blocks of [c] cells holds [c(k-1)+1] to [ck] cells),
   and serving the smaller from the larger demand would grow its result past the minimum. A shared
   counter that a total still pending in the pass mentions ([held_totals], {!pending_total_vars})
   has a sharer [counter_sharers] cannot see, so it takes no minimum, as gh-ocannl-2319's held
   totals take no remainder. A counter with no stored sharer keeps gh-ocannl-2318's rule as it
   landed. Pinned at stages 6a and 6b in [test_row_glb_reach], including an in-pass counter rename
   (gh-ocannl-2420). *)
let packed_minimum_policy ~held_caps ~deferred_dims ~held_totals env v constr =
  match Option.map (packed_draw_counter constr) ~f:(fun c -> subst_dim env (Var c)) with
  | Some (Var counter) -> (
      let demand w = packed_minimum_demand ~held_caps ~deferred_dims env w counter in
      match counter_sharers env ~draw:v counter with
      | [] -> `Size
      | _ :: _ when Set.mem (held_totals env) counter -> `Wait
      | sharers -> (
          match (demand v, Option.all (List.map sharers ~f:demand)) with
          | Some blocks, Some demands when List.for_all demands ~f:(Int.equal blocks) ->
              if counter_accepts_blocks env counter blocks then `Size else `Wait
          | Some _, Some _ when counter_accepts_blocks env counter 1 -> `Broadcast
          | _ -> `Wait))
  | _ -> `Wait

let packed_counter_minimum_sizes ~held_caps ~deferred_dims ~held_totals env v constr =
  match packed_minimum_policy ~held_caps ~deferred_dims ~held_totals env v constr with
  | `Size -> true
  | `Wait | `Broadcast -> false

(* gh-ocannl-2318: a use site bounds an axis with a GLB of its own, and, when [minimum], also an
   axis with a {!pending_minimum}. *)
let dim_has_use_bound ~minimum env v =
  match find_dim env.dim_env v with
  | Some (Bounds_dim { glb = Some _; _ }) -> true
  | _ -> minimum && pending_minimum env v

(* gh-ocannl-2180: the axes of [glb] (substituted) that a row closing to it by role takes as its
   own: plain [Var]s that [own] selects. *)
let role_axes ~own env (glb : row) =
  let glb = subst_row env glb in
  (glb, List.exists (glb.beg_dims @ glb.dims) ~f:(function Var v -> own v | _ -> false))

(* gh-ocannl-2244: whether [glb] (substituted) has an axis a use site bounds, for a packed draw's
   stage-6a closing: a concrete or symbolic axis, or a variable with a GLB of its own. A concrete
   axis counts as much as a bounded variable: once the use site's axes are solved, the GLB carries
   them as they are, and a draw that waited on them past stage 6a was closed empty by the result
   above it closing at stage 6b ([relu u *. c[|2,5]]). *)
let glb_has_bounded_axis ~minimum env (glb : row) =
  let glb = subst_row env glb in
  List.exists (glb.beg_dims @ glb.dims) ~f:(function
    | Dim _ | Sym _ -> true
    | Var v -> dim_has_use_bound ~minimum env v
    | Affine _ | Window_pair_offset _ | Concat _ -> false)

(* gh-ocannl-2180: what a row that resolves at its use sites closes to, given its GLB. The GLB's
   dimension variables belong to the operation results that minted them and carry their role (a
   result's axis closes minimal); the row's own axes must carry the row's role. So each selected
   axis ([role_axes]) is replaced by a fresh variable that resolves at its use sites, bounded by the
   GLB's axis ([glb ⊑ template]) instead of being it. Concrete, symbolic and composite axes, the
   axes [own] leaves, and the GLB's remainder are taken as they are. [None] when no axis is
   selected: taking the GLB is then the same thing. *)
let role_template ?(own = fun _ -> true) env origin (glb : row) : (row * constraint_ list) option =
  let glb, any = role_axes ~own env glb in
  if not any then None
  else
    let fresh = function
      | Var v when own v ->
          let v = get_var () in
          add_resolve_at_use_dim v;
          Var v
      | d -> d
    in
    let template =
      { glb with beg_dims = List.map glb.beg_dims ~f:fresh; dims = List.map glb.dims ~f:fresh }
    in
    Some (template, [ Row_ineq { res = glb; opnd = template; origin } ])

(* The closing equation of row variable [v]'s row [r1] to [glb], by role ([role_template]). *)
let close_to_glb_by_role ?own env origin ~r1 ~glb =
  match role_template ?own env origin glb with
  | None -> [ Row_eq { r1; r2 = glb; origin } ]
  | Some (template, ineqs) -> Row_eq { r1; r2 = template; origin } :: ineqs

(* [eliminate_row_constraint]'s reading of the GLB of [v]'s row, whose flanks are [beg_dims] and
   [dims]: [(glb, pending_glb, from_refuted, cut)]. [glb] is the GLB its arms inspect. [pending_glb]
   is the bound the round-up arms must wait for: an open tail is as unresolved as a variable in a
   flank, since axes may still arrive there (gh-ocannl-1961). [from_refuted]: [glb] is a refuted
   GLB's flank. *)
let%track5_sexp elimination_glb ~held_caps env v ~beg_dims ~dims (constr : row_constraint)
    (glb : (row * closing_cut) option) : row option * row option * bool * closing_cut =
  (* If glb is not provided from context, try to get it from the row environment. This is critical
     for non-terminal shapes where GLBs are populated through inequalities but wouldn't otherwise be
     available until Stage 6. However, we only use the environment GLB if it has fully resolved
     dimensions (no dimension variables), as partially resolved GLBs can prevent proper constraint
     resolution. *)
  let flanks_known (glb : row) = known_dims_product (glb.beg_dims @ glb.dims) in
  let unless_tail_open (glb : row) = Option.some_if (not (is_broadcastable glb.bcast)) glb in
  (* gh-ocannl-2035: a GLB the rank facts refute says nothing about [v]'s rank, but its trailing
     flank still bounds [v]'s last axes, as [v]'s alignment against it does at any rank. A row that
     must take axes reads that flank, or the axes it takes can contradict it: a draw fills it, and a
     fixed total takes it when it holds the total. A row free to close empty has no use for it. *)
  let refuted_flank (glb : row) =
    let flank : row = { beg_dims = []; dims = glb.dims; bcast = Broadcastable; prov = glb.prov } in
    match
      ( glb.dims,
        try Some (fst @@ reduce_row_constraint constr ~beg_dims ~dims)
        with Shape_error _ | Given_up -> None )
    with
    | [], _ -> None
    | _, Some (Total_elems { numerator = Strided_var { round_up = true; _ }; divided_by = []; _ })
      ->
        Some flank
    | _, Some (Total_elems { numerator = Num_elems n; divided_by = []; _ }) -> (
        match collect_factors glb.dims with Some (d, []) when d = n -> Some flank | _ -> None)
    | _, Some (Total_elems { numerator = Range_elems { lo; hi }; divided_by = []; _ }) -> (
        match collect_factors glb.dims with
        | Some (d, []) when lo <= d && d <= hi -> Some flank
        | _ -> None)
    | _ -> None
  in
  match glb with
  | Some (ctx_glb, cut) ->
      (* gh-ocannl-1868: a GLB handed down by the caller can be as unresolved as one read from the
         environment below. It stays available to the arms that only inspect its shape, but the
         round-up arms must not take it for settled. *)
      let ctx_glb = subst_row env ctx_glb in
      ( Some ctx_glb,
        (if flanks_known ctx_glb then unless_tail_open ctx_glb else Some ctx_glb),
        false,
        cut )
  | None -> (
      match sizing_entry_with_cut ~held_caps env v with
      | Some (Bounds_row { glb = Some env_glb; _ }), cut ->
          (* We need to substitute environment dimensions into the GLB to see if it's resolved *)
          let env_glb = subst_row env env_glb in
          if rank_refutes_glb v env_glb then
            match refuted_flank env_glb with
            | Some flank when flanks_known flank -> (Some flank, None, true, Uncut)
            | Some flank -> (None, Some flank, false, Uncut)
            | None -> (None, None, false, Uncut)
          else if flanks_known env_glb then (Some env_glb, unless_tail_open env_glb, false, cut)
          else
            (* GLB has unresolved dimension variables or collect_factors failed: bounds exist but
               are still pending (gh-509 task 5) -- round-up guesses below must wait for them to
               resolve rather than committing prematurely. *)
            (None, Some env_glb, false, cut)
      | _ -> (None, None, false, Uncut))

(* What eliminating a row's constraint left of its row variable (gh-ocannl-2842, gh-ocannl-2858,
   gh-ocannl-2949). [Closed_in_place]: the returned environment closes it (or the row had none).
   [Handed_off]: it is still open, and a [Rows_constr] in the residue carries it. [Deferred v']: it
   is still open, and no constraint in the residue carries it -- an equation closing it waits for
   the next pass, or the constraint is stored on [v']. [Waiting_for_glb v']: keep the owner on the
   worklist until [finish_pass] releases the singleton default. *)
type elimination_outcome =
  | Closed_in_place
  | Handed_off
  | Deferred of row_var
  | Waiting_for_glb of row_var
[@@deriving sexp_of]

(* All three owners wait for queued bounds and held sizes before defaulting a fixed total (including
   singleton sites 55 and 60). Only a pass that actually deferred a default requests a release at
   the fixpoint (gh-ocannl-2949/3001). *)
type no_glb_default_mode = Allow_no_glb_default | Defer_no_glb_default of bool ref
[@@deriving sexp_of]

let defer_default = function
  | Defer_no_glb_default deferred ->
      deferred := true;
      true
  | Allow_no_glb_default -> false

(* The outcome of a residue whose effect on [v] only the result shows: [keep_constr]'s application
   and the composite-parts revisit once its equations have run. *)
let outcome_of_elimination v res =
  let ineqs, env = Env_result.to_pair res in
  match (subst_row env (row_of_var v [])).bcast with
  | Broadcastable -> Closed_in_place
  | Row_var v' ->
      let carries = function
        | Rows_constr { r = rows; _ } ->
            List.exists (row_group_to_list rows) ~f:(function
              | { bcast = Row_var v2; _ } -> equal_row_var v' v2
              | { bcast = Broadcastable; _ } -> false)
        | _ -> false
      in
      if List.exists ineqs ~f:carries then Handed_off else Deferred v'

(* Both elimination functions terminate with no depth bound (gh-ocannl-2678):
   [eliminate_rows_constraint] is non-recursive -- in [flatten_now], when [v] is unique among
   [row_vars], flattening every sibling leaves one [Row_var] and dispatches directly to
   [eliminate_row_constraint]; when [v] repeats in [rows], [other_eqs] closes [v] itself empty and
   the constraint is deferred to the next pass after [other_eqs]. [eliminate_row_constraint] never
   calls [eliminate_rows_constraint] ([keep_constr] runs [apply_row_constraint] at most once on a
   freshly derived closed-row [Rows_constr] from [row_conjunction], leaving deferrals unchanged),
   and its only self-call is the composite-parts revisit, where [part_eqs] is non-empty and each
   [Dim_eq] equates an unsolved variable of [subst_dim env (Var var)] to a concrete [Dim] or its
   stored non-[Var]/non-[Affine] GLB; [unify_dim] mints no variables and either raises [Shape_error]
   or solves at least one variable, so recursion depth is bounded by the count of unsolved dimension
   variables in [env]. *)
let%track5_sexp rec eliminate_row_constraint ?draw ?(owner = `Rows_constr) ~held_caps ~deferred_dims
    ~no_glb_default stage origin ~(glb : (row * closing_cut) option) (r_subst : Substituted_row.t)
    (constr : row_constraint) env : Env_result.t * elimination_outcome =
  (* A stored [Strided_var] over a composite counter stays symbolic in [row_env] when a part solves
     outside the composite-parts arm (e.g. Stage7's fixed-index prepass), so [close_row_terminal]
     and [process_shape_row] can pass a stale constraint whose counter is already concrete
     (gh-ocannl-2690). Substitute first (and hand any evicted composite divisor onto the flank,
     gh-ocannl-2930): this elimination is the reapplication. *)
  let r_subst, constr = normalize_evicted_row_constraint stage env r_subst constr in
  let r : row = (r_subst :> row) in
  (* Keep every constraint [apply_row_constraint] derives (gh-ocannl-2627). A [row_conjunction] can
     derive a fresh closed-row [Rows_constr] over difference variables; apply [apply_row_constraint]
     once directly rather than recursing through [eliminate_rows_constraint], which spun on
     unchanged deferrals until the old [depth > 4] guard stopped it (gh-ocannl-2678). *)
  let keep_constr () =
    Env_result.bind
      (apply_row_constraint ?draw ~candidate:(sizing_entry ~held_caps) stage origin r_subst constr
         env)
      ~f:(fun ineqs env ->
        Env_result.fold_concat_map env ineqs ~f:(fun env -> function
          | Rows_constr
              {
                r = One_row { beg_dims; dims; bcast = Broadcastable; prov };
                constr = constr';
                origin;
              }
            when not (is_broadcastable r.bcast) ->
              apply_row_constraint stage origin
                (Substituted_row.of_closed ~beg_dims ~dims ~prov)
                constr' env
          | ineq -> Env_result.make [ ineq ] env))
  in
  match r with
  | { bcast = Broadcastable; _ } -> (keep_constr (), Closed_in_place)
  | { beg_dims; dims; bcast = Row_var v; prov } -> (
      let r1 = row_of_var v prov in
      (* [r] arrives substituted, so [v] is open in [env]: an arm that leaves [env] as it is and
         emits no [Rows_constr] carrying [v] defers it; one whose emissions carry it hands it
         off. *)
      let deferred ineqs = (Env_result.make ineqs env, Deferred v) in
      let handed_off ineqs = (Env_result.make ineqs env, Handed_off) in
      let classified res = (res, outcome_of_elimination v res) in
      let glb, pending_glb, from_refuted, cut =
        elimination_glb ~held_caps env v ~beg_dims ~dims constr glb
      in
      let glb_pending = Option.is_some pending_glb in
      let glb_has_axes =
        Option.exists glb ~f:(fun glb -> not (List.is_empty (glb.beg_dims @ glb.dims)))
      in
      let opt_row_error () =
        if row_var_is_in_param v env && not (is_safe_to_guess v) then
          raise @@ unresolved_param_row_error env v [ Row_mismatch [ r ] ]
      in
      let no_further_axes ~guess () =
        if guess then opt_row_error ();
        (* Close the bare row variable to empty Broadcastable; the original row's beg_dims is
           preserved at substitution time by s_row_one's uniform composition. *)
        close_row_var_empty ~origin v prov
      in
      (* Note: the reduced constraint applies to just the row variable. *)
      match reduce_row_constraint ?draw constr ~beg_dims ~dims with
      | exception Given_up ->
          (* The row's composite axes must resolve before reducing its total. This also precedes the
             composite-numerator hold below (gh-ocannl-2159): do not guess numerator parts while the
             row's own factors are unavailable. *)
          handed_off [ Rows_constr { r = One_row r; constr; origin } ]
      | Total_elems { numerator; divided_by; keep_axis }, _no_flank_pairs -> (
          let _divided_by : dim_var list = divided_by in
          (* A range can emerge here when a stored counter solves. Its upper endpoint is a guess, so
             retain the original site 55 gate for Rows_constr alone and keep the fixed-total
             defaults out of this path. *)
          let numerator, fixed =
            match numerator with Range_elems { hi; _ } -> (Num_elems hi, false) | n -> (n, true)
          in
          let numerator, divided_by =
            cancel_strided_var
              ~can_force:(fun coeff -> Utils.is_safe_val coeff || is_stage2_up stage)
              ~error_trace:[ Row_mismatch [ r ] ] numerator divided_by
          in
          let fold_held_caps = fold_held_caps ~held_caps env v in
          let singleton_row_eq ~d ~site rigid =
            let basis =
              match rigid with
              | Some (Dim { d = d'; basis; _ }) when d' = d -> basis
              | _ -> default_basis
            in
            let dim = get_dim ~d ~basis ~site () in
            deferred
              [
                Row_eq
                  {
                    r1;
                    r2 = { beg_dims = []; dims = [ dim ]; bcast = Broadcastable; prov };
                    origin;
                  };
              ]
          in
          let defer_or_default ?(site = 55) ~d rigid =
            let gated =
              match owner with `Rows_constr -> true | `Terminal_row | `Shape_row -> fixed
            in
            if gated && defer_default no_glb_default then (Env_result.make [] env, Waiting_for_glb v)
            else singleton_row_eq ~d ~site rigid
          in
          (* gh-ocannl-3077: a packed draw whose counter has already solved to a [Range_elems]
             window waits through Stage 5 (mirroring round-up [Strided_var]) so use-site bounds and
             sibling rows settle first, and at Stage 6a+ closes to its full GLB rather than
             truncating via [last_dim_is] or closing empty on [Range_elems 1..1]. Unmarked non-draw
             ranges and [Terminal_row] keep their existing Stage 3 rules. *)
          let is_packed_draw_range =
            (not fixed) && (not from_refuted)
            && (match owner with `Rows_constr | `Shape_row -> true | `Terminal_row -> false)
            && (is_resolve_at_use v || row_var_is_in_param v env)
          in
          if is_packed_draw_range && not (is_stage6_up stage) then classified (keep_constr ())
          else if is_packed_draw_range && glb_pending then (
            if not (is_stage7 stage) then classified (keep_constr ())
            else
              let pending = Option.value_exn pending_glb in
              fail_if_total_elems_over_sym (pending.beg_dims @ pending.dims);
              handed_off
                [ Rows_constr { r = One_row r; constr; origin }; Shape_row (pending, origin) ])
          else if is_packed_draw_range && glb_has_axes then
            match glb with
            | Some ({ bcast = Broadcastable; _ } as cand) ->
                (* Retain [Rows_constr] alongside [Row_eq]: a single-row [Rows_constr] first
                   reaching elimination at Stage 6a+ (e.g. after a multi-row total's last sibling
                   closes) is not yet stored in [env], so emitting [Row_eq] alone would drop the
                   slack-window check. Order [Rows_constr] first so [solve_inequalities]'s
                   [List.rev] runs [Row_eq] first and validates the closed row against [constr]. *)
                handed_off
                  [
                    Rows_constr { r = One_row r; constr; origin }; Row_eq { r1; r2 = cand; origin };
                  ]
            | _ -> classified (keep_constr ())
          else
            match (numerator, divided_by, glb) with
            | Num_elems 1, [], (None | Some { beg_dims = []; dims = []; _ })
              when keep_axis && is_stage5_up stage ->
                (* Identity-reshape preference (gh-460): a 1-element data terminal whose rows
                   received no other shape information keeps a single dim-1 axis instead of
                   collapsing to a scalar. *)
                if fixed && Option.is_none glb then defer_or_default ~d:1 ~site:60 None
                else singleton_row_eq ~d:1 ~site:60 None
            | Num_elems 1, [], None when fixed && is_stage5_up stage && defer_default no_glb_default
              ->
                (* A queued [1] can select the unit shortcut instead of the scalar default. *)
                (Env_result.make [] env, Waiting_for_glb v)
            | Num_elems 1, vs, _ when is_stage5_up stage ->
                deferred (no_further_axes ~guess:false () :: unit_quotients ~site:54 ~origin vs)
            | Num_elems d, [], None when d <> 1 && is_stage3_up stage ->
                (* gh-ocannl-2949: after ordinary worklist passes and held sizes settle, combine
                   rigid trailing evidence from [pending_glb] (untruncated flat closed GLB when
                   [closing_target] dropped its suffix) and settled [held_caps] (handling
                   unequal-rank held caps from gh-ocannl-2984) so a matching named basis is
                   preserved uniformly with [site:56], while conflicting caps demote to top and
                   leave ordinary refusal intact. *)
                let evidence =
                  Option.bind pending_glb ~f:(fun cand ->
                      rigid_trailing_dim (Option.value (dropped_suffix cut cand) ~default:cand))
                in
                defer_or_default ~d (fold_held_caps evidence)
            | Num_elems d, [], Some cand -> (
                match total_from_candidate ~fixed ~held_caps ~stage env v ~d ~cut cand with
                | `Full r2 -> deferred [ Row_eq { r1; r2; origin } ]
                | `Matching rigid -> singleton_row_eq ~d ~site:56 rigid
                | `Default -> defer_or_default ~d (fold_held_caps None)
                | `Keep_constraint when from_refuted && is_stage3_up stage ->
                    (* The flank alone holds the total even though rank refutes the full bound. *)
                    deferred [ Row_eq { r1; r2 = cand; origin } ]
                | `Keep_constraint -> classified (keep_constr ()))
            | Num_elems d, [ dv ], None when is_stage4_up stage ->
                deferred
                  (no_further_axes ~guess:true ()
                  :: [ single_factor_quotient ~site:65 ~origin dv d ])
            | Num_elems d, [ v ], Some ({ bcast = Broadcastable; _ } as r2)
              when last_dim_is (trailing_glb_dims r2) (fun d2 -> d2 > 0 && d % d2 = 0)
                   &&
                   match collect_factors (r2.beg_dims @ r2.dims) with
                   | Some (row_prod, []) -> row_prod > 0 && d % row_prod = 0
                   | _ -> false ->
                let row_prod =
                  match collect_factors (r2.beg_dims @ r2.dims) with
                  | Some (row_prod, []) -> row_prod
                  | _ -> assert false
                in
                let row_eq, quotient =
                  if d = row_prod && is_stage5_up stage then (no_further_axes ~guess:false (), d)
                  else (Row_eq { r1; r2; origin }, d / row_prod)
                in
                deferred (row_eq :: [ single_factor_quotient ~site:66 ~origin v quotient ])
            | Strided_var { round_up = true; _ }, [], _ when glb_pending && not (is_stage7 stage) ->
                (* gh-509 task 5: the row variable has registered bounds that have not resolved yet
                   (e.g. a composite parameter initializer over an inferred shape, where the bounds
                   settle only once the surrounding shapes do). Guessing the counter now would
                   commit the result prematurely; defer through the stored-constraint path (which
                   dedups, so the per-stage solver loop still terminates). *)
                classified (keep_constr ())
            | Strided_var { round_up = true; _ }, [], _ when glb_pending ->
                (* gh-ocannl-1961: the final stage does not guess either, or a fixed-index axis
                   closing in this same stage would repeat the draw along it. Close the bound by its
                   own rules and come back: the arm consuming a known GLB derives the rest. The
                   stored path re-fires on the constraint's own variables only, so this one is
                   re-emitted, and its value is stable: with no progress the list reaches the
                   solver's fixpoint and [Shape.refuse_unsolved] reports it. Nothing can size a
                   symbolic extent. *)
                let pending = Option.value_exn pending_glb in
                fail_if_total_elems_over_sym (pending.beg_dims @ pending.dims);
                handed_off
                  [ Rows_constr { r = One_row r; constr; origin }; Shape_row (pending, origin) ]
            | Strided_var { coeff; var; denom; round_up = true }, [], None
              when is_stage5_up stage && denom > 1 && denom % Utils.safe_force coeff <> 0 ->
                (* Round-up totality: the known-axes product [denom] is not a multiple of [coeff];
                   instead of inventing an extra axis (the legacy arm below), close the leftover row
                   variable empty and give the counter [ceil(denom / coeff)] blocks -- the last
                   block is consumed partially. *)
                let coeff = Utils.safe_force coeff in
                let d2 = get_default_dim ~d:((denom + coeff - 1) / coeff) () in
                deferred [ Dim_eq { d1 = Var var; d2; origin }; no_further_axes ~guess:false () ]
            | Strided_var { coeff; var; denom; _ }, [], None
              when is_stage5_up stage
                   && (Utils.safe_force coeff > denom || denom % Utils.safe_force coeff <> 0) ->
                let coeff = Utils.safe_force coeff in
                let gcd = Utils.gcd coeff denom in
                let d = denom / gcd in
                let d2 = get_default_dim ~d () in
                let d3 = get_default_dim ~d:(coeff / gcd) () in
                deferred
                  [
                    Dim_eq { d1 = Var var; d2; origin };
                    Row_eq
                      {
                        r1;
                        r2 = { beg_dims = []; dims = [ d3 ]; bcast = Broadcastable; prov };
                        origin;
                      };
                  ]
            | Strided_var { coeff; var; denom; round_up }, [], _
              when is_stage6_up stage
                   && denom % Utils.safe_force coeff = 0
                   && not (round_up && glb_has_axes) -> (
                (* gh-ocannl-1868: a round-up total (packed uniform) whose use sites give the row
                   variable axes belongs to the GLB arm below, also when the already-closed axes'
                   product [denom] happens to be a multiple of [coeff]: closing the variable empty
                   here left a [28 -> 28] parameter's draw at 28 elements, broadcast along the other
                   axis. *)
                match subst_dim env (Var var) with
                | (Affine _ | Window_pair_offset _ | Concat _) as dim
                  when denom = Utils.safe_force coeff && not (Set.is_empty (vars_of_dim dim)) ->
                    (* gh-ocannl-2159: do not force a composite with open parts to 1. Larger totals
                       keep the exact-solving path below: known row axes can size the parts. Close
                       free affine parts here, before operation results close at stage 6b. Revisit
                       the total explicitly: its stored form mentions only [var], so a part's
                       solution alone need not visit it. *)
                    let part_eqs =
                      match dim with
                      | Affine _ | Window_pair_offset _ ->
                          Set.to_list (vars_of_dim dim)
                          |> List.concat_map ~f:(fun v ->
                              match find_dim env.dim_env v with
                              | None when Set.mem deferred_dims v -> []
                              | None ->
                                  refuse_concat_component_guess env v;
                                  let d = if closure_guesses_empty env v then 0 else 1 in
                                  [ Dim_eq { d1 = Var v; d2 = get_bcast_dim ~d (); origin } ]
                              | Some _ ->
                                  close_dim_terminal ~deferred_dims ~stage ~is_param:false origin
                                    env (Var v))
                          |> List.filter ~f:(function Dim_eq _ -> true | _ -> false)
                      | _ -> []
                    in
                    if not (List.is_empty part_eqs) then
                      (* Apply both moves before the next shape in this pass can close: merely
                         emitting the equations lets a consumer see the still-open row. *)
                      let apply_equations eqs env =
                        List.fold eqs ~init:([], env) ~f:(fun (pending, env) eq ->
                            let more, env =
                              match eq with
                              | Dim_eq { d1; d2; origin } -> unify_dim ~stage origin (d1, d2) env
                              | Row_eq { r1; r2; origin } -> unify_row ~stage origin (r1, r2) env
                              | _ -> ([ eq ], env)
                            in
                            (pending @ more, env))
                      in
                      let pending, env = apply_equations part_eqs env in
                      (* The revisit's own outcome predates the equations it emits: the outcome is
                         the residue's once they have run, except [Waiting_for_glb], which must
                         propagate so the outer owner retains its worklist item. *)
                      let res, outcome =
                        eliminate_row_constraint ~owner ~held_caps ~deferred_dims ~no_glb_default
                          stage origin ~glb:None (Substituted_row.subst env r) constr env
                      in
                      let res =
                        Env_result.bind res ~f:(fun more env ->
                            let more, env = apply_equations more env in
                            Env_result.make (pending @ more) env)
                      in
                      match outcome with
                      | Waiting_for_glb v' -> (res, Waiting_for_glb v')
                      | Closed_in_place | Handed_off | Deferred _ -> classified res
                    else if
                      is_stage7 stage
                      && not (Set.is_empty (Set.inter deferred_dims (vars_of_dim dim)))
                    then
                      (* Keep an explicit revisit until the window settles. Storing the constraint
                         alone can lose that visit; appending a fresh [Shape_row] on every retry
                         prevents cyclic windows from reaching the final fixpoint. *)
                      handed_off [ Rows_constr { r = One_row r; constr; origin } ]
                    else if is_stage7 stage then
                      handed_off
                        [
                          Rows_constr { r = One_row r; constr; origin };
                          Shape_row
                            ({ beg_dims = []; dims = [ dim ]; bcast = Broadcastable; prov }, origin);
                        ]
                    else classified (keep_constr ())
                | _ ->
                    let d2 = get_default_dim ~d:(denom / Utils.safe_force coeff) () in
                    if dim_var_is_in_param var env then
                      raise @@ unresolved_param_dim_error env var [ Dim_mismatch [ Var var ] ]
                    else if Set.mem deferred_dims var then classified (keep_constr ())
                    else
                      deferred
                        [ Dim_eq { d1 = Var var; d2; origin }; no_further_axes ~guess:true () ])
            | ( Strided_var { coeff; var; denom; round_up },
                [],
                Some ({ beg_dims = glb_beg; dims = glb_dims; bcast = _; prov = glb_prov } as glb) )
              when is_stage5_up stage && (Utils.safe_force coeff > denom || round_up) -> (
                (* gh-509 task 5: under round-up this arm must also fire with [coeff <= denom]:
                 already-closed axes fold into [denom] (e.g. denom 10 from a 10-row parameter with
                 coeff 4), and no other arm consumes a Strided_var against a resolved GLB, so the
                 constraint would sit stored forever, leaving the counter variable unsolved. *)
                (* Check if coeff > denom * product of known dimensions of the GLB. The constraint is:
                 coeff * var / denom = total_elements(row). So: var = total_elements * denom / coeff
                 (rounded up for a round-up constraint). *)
                match collect_factors (glb_beg @ glb_dims) with
                | Some (known_product, []) ->
                    let coeff_val = Utils.safe_force coeff in
                    if (not round_up) && coeff_val > denom * known_product then
                      deferred [ Row_eq { r1; r2 = glb; origin } ]
                    else
                      (* Equate the row variable to the dimensions of the GLB, and compute var from
                         the total elements *)
                      let var_value =
                        match solve_strided_var ~coeff_val ~denom ~round_up known_product with
                        | Some v -> v
                        | None -> known_product * denom / coeff_val
                      in
                      deferred
                        [
                          Row_eq
                            {
                              r1;
                              r2 =
                                {
                                  beg_dims = glb_beg;
                                  dims = glb_dims;
                                  bcast = Broadcastable;
                                  prov = glb_prov;
                                };
                              origin;
                            };
                          Dim_eq { d1 = Var var; d2 = get_default_dim ~d:var_value (); origin };
                        ]
                | _ -> classified (keep_constr ()))
            | Strided_var { coeff; _ }, _, _ when is_stage5_up stage ->
                (* Not the catch-all's twin (pinned by [row_elimination_arms], gh-ocannl-2678):
                   forcing the coefficient here lets [keep_constr]'s [apply_row_constraint] take its
                   GLB shortcut, which reads only a forced coefficient ([Utils.is_safe_val]). *)
                ignore (Utils.safe_force coeff : int);
                classified (keep_constr ())
            | _ -> classified (keep_constr ()))
      | Exact dims, flank_pairs ->
          deferred
            (Row_eq { r1; r2 = { beg_dims = []; dims; bcast = Broadcastable; prov }; origin }
            :: flank_equations ~origin flank_pairs)
      | Unconstrained, _ -> deferred [])

let%track5_sexp eliminate_rows_constraint ?draw ~held_caps ~packed_groups ~deferred_dims
    ~no_glb_default stage origin ~glb (rows : Substituted_row.group) (constr : row_constraint) env :
    Env_result.t =
  match Substituted_row.group_to_row_or_vars rows with
  | Either.First single_row -> (
      let res, outcome =
        eliminate_row_constraint ?draw ~held_caps ~deferred_dims ~no_glb_default stage origin ~glb
          single_row constr env
      in
      match outcome with
      | Waiting_for_glb _ ->
          Env_result.prepend [ Rows_constr { r = One_row (single_row :> row); constr; origin } ] res
      | Closed_in_place | Handed_off | Deferred _ -> res)
  | Either.Second (all_dims, row_vars) -> (
      let rev_row_vars = List.rev row_vars in
      match
        (constr, List.findi rev_row_vars ~f:(fun _ (_, prov) -> prov_has_kind `Output prov))
      with
      | Total_elems _, Some (idx, (v, v_prov)) when is_stage3_up stage -> (
          (* TODO: in stage 3, consider restricting to a strided dimension variable case. *)
          (* gh-509 task 5: a round-up total (packed uniform) whose result shape is inferred
               gets its rows' bounds only once the surrounding shapes settle. Closing sibling rows
               empty on stage progression alone would discard axes that are still arriving (the
               result would silently repeat random values along them), so for round-up numerators
               a sibling with a pending GLB keeps the constraint deferred until stage 7, and only
               one without closes earlier. Not before stage 5 (gh-ocannl-1961): a variable shared
               with another row's [Total_elems] shows no bound at all until that stage sizes the
               row, and from then on [solve_inequalities] runs draws at quiescence. *)
          let round_up_numerator = is_packed_draw_constr constr in
          let range_numerator = is_range_total constr in
          let packed_total = round_up_numerator || range_numerator in
          let other_vars : (row_var * provenance) list =
            List.filteri rev_row_vars ~f:(fun i _ -> i <> idx)
          in
          let sibling_entry (v, _prov) =
            let packed_groups = Option.some_if packed_total packed_groups in
            sizing_entry ?packed_groups ~held_caps env v
          in
          let closeable vp =
            match sibling_entry vp with
            | None
            | Some
                (Bounds_row { glb = Some { beg_dims = []; dims = []; bcast = Broadcastable; _ }; _ })
              ->
                true
            | Some (Bounds_row { is_in_param = false; glb = None; _ }) -> true
            | _ -> false
          in
          let has_non_empty_glb vp =
            match sibling_entry vp with
            | None
            | Some (Bounds_row { glb = None; _ })
            | Some
                (Bounds_row { glb = Some { beg_dims = []; dims = []; bcast = Broadcastable; _ }; _ })
              ->
                false
            | Some _ -> true
          in
          let has_glb_axes vp =
            match sibling_entry vp with
            | Some (Bounds_row { glb = Some { beg_dims; dims; _ }; _ }) ->
                not (List.is_empty (beg_dims @ dims))
            | _ -> false
          in
          (* gh-ocannl-2025: a fixed total whose kept row is bounded by a closed use site holding
             fewer elements than the total cannot close its one sibling empty: the kept row's
             product divides its bound's, so that would refuse a satisfiable store ([c * a] with [c
             : 3 <- 4] and [a] a 12-element reshape). The kept row takes the bound, the widest
             reading of its use sites, which its own [Shape_row] would read at stage 6, and the
             sibling the rest. *)
          let kept_bounded_short =
            match (constr, other_vars) with
            | Total_elems { numerator = Num_elems n; divided_by = []; _ }, [ _ ]
              when is_resolve_at_use v || row_var_is_in_param v env -> (
                match (collect_factors all_dims, sizing_entry ~held_caps env v) with
                | Some (closed, []), Some (Bounds_row { glb = Some glb; _ })
                  when closed > 0 && n % closed = 0 -> (
                    let rest = n / closed in
                    match subst_row env glb with
                    | { bcast = Broadcastable; beg_dims; dims; _ } as glb -> (
                        match collect_factors (beg_dims @ dims) with
                        | Some (bound, []) when bound > 0 && bound < rest && rest % bound = 0 ->
                            Some glb
                        | _ -> None)
                    | _ -> None)
                | _ -> None)
            | _ -> None
          in
          match kept_bounded_short with
          | Some glb ->
              Env_result.make
                [
                  Row_eq { r1 = row_of_var v v_prov; r2 = glb; origin };
                  Rows_constr { r = Substituted_row.group_to_row_group rows; constr; origin };
                ]
                env
          | None ->
              let may_close_early = (not packed_total) || is_stage5_up stage in
              (* gh-ocannl-3077: for a solved packed draw ([Range_elems]), never close a sibling
                 with a non-empty GLB empty, even at Stage 7: dropping a batch axis would turn a
                 refusal into a repeated draw. *)
              let close_sibling vp =
                if range_numerator then
                  (is_stage5_up stage && closeable vp)
                  || (is_stage7 stage && not (has_non_empty_glb vp))
                else if round_up_numerator then
                  (is_stage5_up stage && closeable vp) || (is_stage7 stage && not (has_glb_axes vp))
                else is_stage5_up stage || (may_close_early && closeable vp)
              in
              let other_eqs : constraint_ list =
                List.concat_map other_vars ~f:(fun ((v, prov) as vp) ->
                    if close_sibling vp then [ close_row_var_empty ~origin v prov ] else [])
              in
              let kept_is_unique =
                not (List.exists other_vars ~f:(fun (v', _) -> equal_row_var v' v))
              in
              let flatten_now =
                if range_numerator then
                  (is_stage5_up stage && List.for_all other_vars ~f:closeable)
                  || is_stage7 stage
                     && List.for_all other_vars ~f:(fun vp ->
                         closeable vp || not (has_non_empty_glb vp))
                else if round_up_numerator then
                  (is_stage5_up stage && List.for_all other_vars ~f:closeable)
                  || is_stage7 stage
                     && List.for_all other_vars ~f:(fun vp -> closeable vp || not (has_glb_axes vp))
                else is_stage5_up stage
              in
              if flatten_now && kept_is_unique then
                let rows =
                  Substituted_row.map_group rows ~f:(fun r ->
                      match (r :> row) with
                      | { bcast = Row_var v'; _ } when equal_row_var v' v -> r
                      | { beg_dims; dims; prov; _ } ->
                          Substituted_row.of_closed ~beg_dims:[] ~dims:(beg_dims @ dims) ~prov)
                in
                let single_row =
                  match Substituted_row.group_to_row_or_vars rows with
                  | Either.First single_row -> single_row
                  | Either.Second _ -> assert false
                in
                let res, outcome =
                  eliminate_row_constraint ?draw ~held_caps ~deferred_dims ~no_glb_default stage
                    origin ~glb single_row constr env
                in
                match outcome with
                | Waiting_for_glb _ ->
                    (* Emit [Rows_constr] before [other_eqs] so [solve_inequalities]'s [List.rev]
                       runs [other_eqs] first on the next pass, matching the non-unique
                       [flatten_now] branch. *)
                    Env_result.append
                      (Env_result.prepend
                         [ Rows_constr { r = One_row (single_row :> row); constr; origin } ]
                         res)
                      other_eqs
                | Closed_in_place | Handed_off | Deferred _ -> Env_result.prepend other_eqs res
              else if flatten_now then
                (* [v] repeats in [rows], so [other_eqs] closes [v] itself empty; emit [Rows_constr]
                   before [other_eqs] so [solve_inequalities]'s [List.rev] runs [other_eqs] first on
                   the next pass, avoiding both a false fixpoint and binding a flank variable to
                   [default] before a same-pass named-basis equation. *)
                Env_result.make
                  (Rows_constr { r = Substituted_row.group_to_row_group rows; constr; origin }
                  :: other_eqs)
                  env
              else
                Env_result.make
                  (other_eqs
                  @ [ Rows_constr { r = Substituted_row.group_to_row_group rows; constr; origin } ]
                  )
                  env)
      | _ ->
          Env_result.make
            [ Rows_constr { r = Substituted_row.group_to_row_group rows; constr; origin } ]
            env)

(* A row's entry as closing it may read it: a GLB {!rank_refutes_glb} puts out of the variable's
   reach is no target to close it to (gh-ocannl-1955). Its flank still bounds the variable's last
   axes, which [eliminate_row_constraint] reads from the environment where it must give the row axes
   (gh-ocannl-2035). *)
let entry_for_closing ?(terminal = false) ?packed_groups ?held_totals ~held_caps ~stage env v =
  let entry, cut =
    match find_row env.row_env v with
    | Some (Bounds_row { is_in_param = false; constr = Unconstrained; _ }) as e
      when not (terminal || is_resolve_at_use v) ->
        (e, Uncut)
    | e when not (is_stage3_up stage) -> (e, Uncut)
    | _ -> sizing_entry_with_cut ?packed_groups ?held_totals ~held_caps env v
  in
  match entry with
  | Some (Bounds_row { glb = Some glb; _ } as entry) when rank_refutes_glb v (subst_row env glb) ->
      (Some (update_row_entry entry ~glb:None ()), Uncut)
  | entry -> (entry, cut)

let update_dim_is_param ~origin d is_p env =
  if not is_p then env
  else
    match d with
    | Var v ->
        let env = mark_dim_in_param env v in
        add_param_dim_sites env ~direct:true (param_sites_of_origin origin) [ v ]
    | _ -> env

let%track5_sexp close_row_terminal ~held_caps ~packed_groups ~held_totals ~deferred_dims
    ~has_pending_total_row ~no_glb_default ~(stage : stage) ~is_param origin env
    (r_subst : Substituted_row.t) : Env_result.t =
  let ({ beg_dims; dims; bcast; prov } as _r : row) = (r_subst :> row) in
  let suffix () = List.map dims ~f:(fun d -> Terminal_dim (is_param, d, origin)) in
  match bcast with
  | Broadcastable ->
      Env_result.make
        (if is_stage6_up stage then []
         else List.map beg_dims ~f:(fun d -> Terminal_dim (is_param, d, origin)) @ suffix ())
        env
  | Row_var v -> (
      let term_dims () =
        List.map beg_dims ~f:(fun d -> Terminal_dim (is_param, d, origin)) @ suffix ()
      in
      let r1 : row = row_of_var v prov in
      (* Close the bare row variable to empty Broadcastable; the original row's beg_dims is
         preserved through substitution via s_row_one's uniform composition. *)
      let no_further_axes = close_row_var_empty ~origin v prov in
      let entry, cut =
        entry_for_closing ~terminal:true ~packed_groups ~held_totals ~held_caps ~stage env v
      in
      let choice =
        match entry with
        | Some (Bounds_row { glb = Some cand; constr; _ }) when is_stage3_up stage ->
            closing_total ~held_caps ~stage env v ~cut cand constr
        | _ -> `Keep
      in
      match entry with
      | (Some (Bounds_row { glb = None; constr = Unconstrained; _ }) | None)
        when is_stage4_up stage && has_pending_total_row env v ->
          (* Keep [Terminal_row] while a single-row [Total_elems] on [v] is pending on the worklist
             (e.g. after [Evict_to_flank] or [Given_up], gh-ocannl-2930): closing [v] empty here
             conflicts with the retried total once its composite divisor solves. *)
          Env_result.make (Terminal_row (is_param, r1, origin) :: term_dims ()) env
      | Some (Bounds_row { is_in_param; glb = None; constr = Unconstrained; _ })
        when is_stage4_up stage ->
          if (is_param || is_in_param) && not (is_safe_to_guess v) then
            if is_stage7 stage then
              raise
              @@ unresolved_param_row_error
                   ~origin:(if is_param then origin else [])
                   env v [ Row_mismatch [ _r ] ]
            else Env_result.make (Terminal_row (is_param, r1, origin) :: term_dims ()) env
          else (
            [%log6 "terminal row: closing", (_r : row)];
            Env_result.make (no_further_axes :: term_dims ()) env)
      | Some (Bounds_row { glb; constr; _ })
        when is_stage2_up stage
             && (not (equal_row_constraint constr Unconstrained))
             && (Option.is_none glb || overrides_rank choice) ->
          (* The environment is the elimination's: the composite-parts arm applies its equations to
             it in place and returns only their residue (gh-ocannl-2629). *)
          (* This is the constraint on the row variable, not on the original row. *)
          let r1_subst = Substituted_row.with_flanks r_subst ~beg_dims:[] ~dims:[] ~prov in
          let res, outcome =
            try
              eliminate_row_constraint ~owner:`Terminal_row ~held_caps ~deferred_dims
                ~no_glb_default stage origin r1_subst
                ~glb:(Option.map glb ~f:(fun g -> (g, cut)))
                constr env
            with Shape_error (s, trace) -> raise @@ Shape_error (s, Row_mismatch [ r1 ] :: trace)
          in
          Env_result.bind res ~f:(fun ineqs env ->
              (* Keep [Terminal_row] until elimination closes [v] in place or hands [v] off to a
                 [Rows_constr] on the worklist (gh-ocannl-2690, gh-ocannl-2858). Dropping it at
                 Stage6a lost the revisit for any total still open there (a [Concat] counter, a
                 deferred or [At_least_dim]/param [Affine] part, a pending refuted-GLB flank, or an
                 underdetermined divisor list) and dropped [is_param] propagation onto dims exposed
                 by a closing [Row_eq]. Ordering [keep_terminal] before [ineqs] (reversed by
                 [solve_inequalities]) lets a closing [Row_eq] run first on the next pass so
                 [Terminal_row] then hits the [Broadcastable] arm and drops cleanly; dropping when
                 [v] already solved in place avoids a false fixpoint leaving a solved [Terminal_row]
                 pending; dropping unconditionally on [Handed_off] avoids duplicating [Rows_constr]
                 every pass (from [close_row_terminal]'s empty-flank call, only Stage 7 arms hand
                 off, and keeping [Terminal_row] on a handoff at any stage would livelock;
                 [update_row_is_param] already marked [v] on entry). *)
              let solved_r1 = subst_row env r1 in
              let newly_exposed = solved_r1.beg_dims @ solved_r1.dims in
              let env =
                List.fold newly_exposed ~init:env ~f:(fun env d ->
                    update_dim_is_param ~origin d is_param env)
              in
              let solved_term_dims =
                if is_stage6_up stage then []
                else List.map newly_exposed ~f:(fun d -> Terminal_dim (is_param, d, origin))
              in
              let keep_terminal =
                match outcome with
                | Closed_in_place | Handed_off -> []
                | Deferred v' | Waiting_for_glb v' ->
                    [ Terminal_row (is_param, row_of_var v' prov, origin) ]
              in
              Env_result.make (keep_terminal @ solved_term_dims @ term_dims () @ ineqs) env)
      | Some (Solved_row _) -> assert false
      | Some (Bounds_row { glb = Some _; constr = Total_elems { numerator = Num_elems 1; _ }; _ })
        when is_stage3_up stage ->
          Env_result.make (term_dims ()) env
      | Some (Bounds_row { glb = Some glb; origin = glb_origin; _ }) when is_stage3_up stage -> (
          let origin = merge_origins origin glb_origin in
          let close glb =
            let closing = close_to_glb_by_role env origin ~r1 ~glb in
            (* Keep the original terminal until substitution exposes its actual axes. A terminal on
               the equation's remainder can instead mark an initializer's private axes. *)
            if is_param && not (is_stage7 stage) then
              Env_result.make (closing @ [ Terminal_row (true, _r, origin) ]) env
            else Env_result.make (closing @ term_dims ()) env
          in
          (* The total fixes the terminal's own unit axis, not the use site's size or basis. A
             strict default 1 would reject a later non-unit bound. *)
          match choice with
          | `Unit_axis x -> close (s_dim_one_in_row x ~value:(get_bcast_dim ~d:1 ()) glb)
          | `Keep | `Eliminate -> close glb)
      | _ when is_stage6_up stage -> Env_result.make [] env
      | _ ->
          [%log6 "terminal row: keeping", (_r : row), "as", (r1 : row)];
          Env_result.make (Terminal_row (is_param, r1, origin) :: term_dims ()) env)

let bound_component env seeds =
  let rec visit seen = function
    | [] -> seen
    | v :: rest when Set.mem seen v -> visit seen rest
    | v :: rest -> visit (Set.add seen v) (bound_links env (find_dim env.dim_env v) @ rest)
  in
  visit dim_var_set_empty seeds

(* Only the early pass sees all pending relations. A plain Shape_row closes a bare row empty. Count
   every occurrence in a total so a second product never gets to choose that row's size. *)
let indexed_dependencies env ineqs =
  let held_dims, held_rows, closing, products =
    List.fold ineqs
      ~init:(dim_var_set_empty, row_var_set_empty, row_var_set_empty, Map.empty (module Row_var))
      ~f:(fun ((dims, rows, closing, products) as acc) -> function
        | Shape_row (r, _) -> (
            match (subst_row env r).bcast with
            | Broadcastable -> acc
            | Row_var u -> (dims, rows, Set.add closing u, products))
        | Rows_constr { r; constr = Total_elems _; _ } ->
            let products =
              List.fold
                (row_group_to_list (subst_row_group env r))
                ~init:products
                ~f:(fun counts r ->
                  match r.bcast with
                  | Broadcastable -> counts
                  | Row_var u -> Map.update counts u ~f:(function None -> 1 | Some n -> n + 1))
            in
            (dims, rows, closing, products)
        | c ->
            let ds, rs = constraint_vars c in
            let dims = Set.union dims (subst_dim_vars env (Set.of_list (module Dim_var) ds)) in
            let dims, rows =
              List.fold rs ~init:(dims, rows) ~f:(fun (dims, rows) u ->
                  let r = subst_row env (row_of_var u []) in
                  let dims = Set.union dims (dim_vars_of_row r) in
                  match r.bcast with
                  | Broadcastable -> (dims, rows)
                  | Row_var u -> (dims, Set.add rows u))
            in
            (dims, rows, closing, products))
  in
  let closes_empty u =
    Set.mem closing u
    && (not (Set.mem held_rows u))
    && Option.equal Int.equal (Map.find products u) (Some 1)
    && Option.is_none (find_row env.row_env u)
  in
  (held_dims, closes_empty)

(* A draw that has closed by role leaves its range on the worklist and its mark on the axis. Through
   a pointwise chain or at index zero the range can still be on the draw row, with its prospective
   axes in the closed GLB. Read either form without closing the row or changing the broadcast
   inequalities. *)
let indexed_totals ?(closes_empty = fun _ -> false) env totals =
  (* A total that cannot supply a size still competes for it. In particular a second draw can
     constrain the product of two indexed axes. Retain its variables even when its remaining rows
     only expose them through their bounds. *)
  let add_row vars (r : row) =
    let vars = Set.union vars (dim_vars_of_row r) in
    match r.bcast with
    | Broadcastable -> vars
    | Row_var u -> (
        match find_row env.row_env u with
        | Some (Bounds_row { glb = Some glb; _ }) ->
            Set.union vars (dim_vars_of_row (subst_row env glb))
        | _ -> vars)
  in
  let inspect ~marked rows constr =
    let vars = List.fold rows ~init:(total_vars env constr) ~f:add_row in
    let interval =
      match constr with
      | Total_elems { numerator = Range_elems { lo; hi }; divided_by = []; _ } -> (
          let dims = List.concat_map rows ~f:(fun r -> r.beg_dims @ r.dims) in
          let closed = List.for_all rows ~f:(fun r -> is_broadcastable r.bcast) in
          (* With two open, non-output rows the total is requeued, leaving their ordinary Shape_row
             closings in charge. A single remaining row can absorb the quotient. *)
          let empty_remainders =
            match List.filter rows ~f:(fun r -> not (is_broadcastable r.bcast)) with
            | [
             { bcast = Row_var u; beg_dims = []; dims = []; prov = p };
             { bcast = Row_var w; beg_dims = []; dims = []; prov = q };
            ] ->
                (not (prov_has_kind `Output p || prov_has_kind `Output q))
                && closes_empty u && closes_empty w
            | _ -> false
          in
          match collect_factors dims with
          | Some (product, [ x ])
            when product > 0 && marked x && (closed || empty_remainders)
                 && List.for_all dims ~f:(function Dim _ | Var _ -> true | _ -> false) ->
              Some (Int.((lo / product) + Bool.to_int (lo % product <> 0)), hi / product, closed)
          | _ -> None)
      | _ -> None
    in
    (vars, interval)
  in
  List.map totals ~f:(fun (group, constr) ->
      inspect ~marked:(is_resolve_at_use_dim_in env)
        (row_group_to_list (subst_row_group env group))
        constr)
  @ List.filter_map (row_bindings env.row_env) ~f:(function
    | u, Bounds_row { glb; constr = Total_elems _ as constr; is_in_param; _ } ->
        let rows = List.map (Option.to_list glb) ~f:(subst_row env) in
        let marked _ =
          (not is_in_param) && is_resolve_at_use u && not (List.exists rows ~f:(rank_refutes_glb u))
        in
        Some (inspect ~marked rows constr)
    | _ -> None)

(* A range sizes only an operand of the indexed axis. A result outside the operand chain may follow
   it, but any independent demand on that branch vetoes the guess. *)
let indexed_extent ?held env ?(operands_of = opnd_closure dim_param_ops env)
    ?(remember = fun _ _ -> ()) totals v d_min =
  let component = if List.is_empty totals then dim_var_set_empty else bound_component env [ v ] in
  let touching = List.filter totals ~f:(fun (vars, _) -> Set.exists vars ~f:(Set.mem component)) in
  if List.is_empty touching then (
    (* Starting at a reachable member can only visit a subset of this component. *)
    remember component None;
    d_min)
  else
    let operands = operands_of v in
    let can_extend = Option.exists held ~f:(fun held -> Set.are_disjoint component held) in
    let supplied_by operands =
      List.for_all touching ~f:(fun (vars, _) -> Set.is_subset vars ~of_:operands)
    in
    (* solve_dim_ineq propagates the same fixed-index minimum up to a reader. All its copies close
       in this pass, so each must see the same draws. Do not coalesce separate sites, minima without
       sites, or a draw minimum with one on its result. The draw and its result can be indexed
       independently, even with the same spec and axis kind. *)
    let draw_axis w = List.exists touching ~f:(fun (vars, _) -> Set.mem vars w) in
    let free w =
      match find_dim env.dim_env w with
      | Some (Bounds_dim { glb = None; is_in_param = false; constr; _ }) -> (
          equal_dim_var w v
          || equal_dim_constraint constr Unconstrained_dim
          || can_extend
             && (not (draw_axis v || draw_axis w))
             &&
             match (constr, find_dim env.dim_env v) with
             | ( At_least_dim { d_min = n; sites = [ a ] },
                 Some (Bounds_dim { constr = At_least_dim { sites = [ b ]; _ }; _ }) ) ->
                 n = d_min && compare_fixed_index_site a b = 0 && supplied_by (operands_of w)
             | _ -> false)
      | _ -> false
    in
    let independent = supplied_by operands && Set.for_all component ~f:free in
    (* Once [free] succeeds, every other minimum in this component has the same size and sees
       exactly the same totals. A veto need not travel backwards through a directed GLB link, so
       never share one. *)
    let choose hi =
      let d = Int.max d_min hi in
      if can_extend then remember component (Some d);
      d
    in
    match (independent, Option.all (List.map touching ~f:snd)) with
    | true, Some [ (_, hi, closed) ] when (closed && Set.equal component operands) || can_extend ->
        choose hi
    | true, Some (_ :: _ :: _ as ranges) when can_extend ->
        let ranges = List.map ranges ~f:(fun (lo, hi, _) -> (lo, hi)) in
        let lo, hi =
          List.fold ranges ~init:(Int.min_value, Int.max_value) ~f:(fun (lo, hi) (l, h) ->
              (Int.max lo l, Int.min hi h))
        in
        (* Only blame disagreement between individually feasible draws. The total's own check
           explains a short capacity or an impossible factor, and a unit may broadcast. *)
        if lo <= hi then choose hi
        else if List.exists ranges ~f:(fun (l, h) -> l > h || l <= 1) then d_min
        else
          let windows =
            List.dedup_and_sort ranges ~compare:[%compare: int * int]
            |> List.map ~f:(fun (l, h) -> [%string "%{l#Int}..%{h#Int}"])
            |> String.concat ~sep:", "
          in
          raise
            (Shape_error
               ( [%string
                   "The fixed index requires at least %{d_min#Int} cells. The packed draws have no \
                    common size in %{windows}. Specify compatible draw sizes or use matching block \
                    counts."],
                 [ Dim_mismatch [ Var v ] ] ))
    | _ -> d_min

let%debug5_sexp eliminate_dim_entry ~get_totals stage origin env v ~defer_guess ~glb constr =
  let glb = non_self_glb v glb in
  let guess_dim () =
    refuse_concat_component_guess env v;
    if closure_guesses_empty env v then get_default_dim ~d:0 ~site:56 ()
    else get_bcast_dim ~d:1 ~site:59 ()
  in
  match (glb, constr) with
  | Some (Dim { d; _ } as glb), At_least_dim { d_min = d2; _ } when d2 > d ->
      raise
      @@ Shape_error
           ( [%string "dereferenced at dimension %{d2#Int}, higher than use site"],
             [ Dim_mismatch [ glb; Var v ] ] )
  | Some _, At_least_dim { d_min = 1; _ } ->
      (* Direct access at 0 is a strong heuristic for dimension 1 axis (e.g. result of a
         reduction). *)
      if is_stage7 stage && not defer_guess then
        Some (Dim_eq { d1 = Var v; d2 = get_bcast_dim ~d:1 ~site:57 (); origin })
      else None
  | Some glb, At_least_dim _ when is_stage6_up stage ->
      (* Direct indexing is a dim-carrying use: meet the use sites regardless of marking. *)
      Some (Dim_eq { d1 = Var v; d2 = glb; origin })
  | Some glb, Unconstrained_dim when is_stage6_up stage && is_resolve_at_use_dim_in env v ->
      Some (Dim_eq { d1 = Var v; d2 = glb; origin })
  | Some _, Unconstrained_dim when is_stage7 stage && not defer_guess ->
      (* gh-ocannl-544, dim-level: an unmarked, unconstrained operation-result axis closes minimal
         instead of widening to its use sites' GLB (e.g. a learning-rate expression's axis meeting a
         single parameter shape closes to 1 and broadcasts). Deferred to stage 7 — not stage 6 —
         because stage-6 row closings still propagate concrete dims through equality chains (einsum
         specs), and an eager guess-to-1 would conflict with a dim that arrives within the same
         stage (box_muller's interior axes). *)
      Some (Dim_eq { d1 = Var v; d2 = guess_dim (); origin })
  | Some _, Unconstrained_dim when is_stage6_up stage -> None
  | None, At_least_dim { d_min = d; _ } when is_stage7 stage && not defer_guess ->
      let d = indexed_extent env (indexed_totals env (get_totals ())) v d in
      Some (Dim_eq { d1 = Var v; d2 = get_default_dim ~d ~site:58 (); origin })
  | None, _ when is_stage7 stage && not defer_guess ->
      Some (Dim_eq { d1 = Var v; d2 = guess_dim (); origin })
  | _ -> None

let%track5_sexp process_shape_row ~held_caps ~held_bounds ~packed_groups ~deferred_dims ~held_totals
    ~has_pending_total_row ~no_glb_default ~(stage : stage) origin env (r_subst : Substituted_row.t)
    : Env_result.t =
  let ({ beg_dims; dims; bcast; prov } as r : row) = (r_subst :> row) in
  let final = is_stage7 stage in
  let rec finalize_dim_bounds = function
    | Dim _ | Sym _ -> []
    | Affine { over; conv = None; _ } -> finalize_dim_bounds over
    | Affine { over; conv = Some { kernel; _ }; _ } ->
        finalize_dim_bounds over @ finalize_dim_bounds kernel
    | Window_pair_offset { over; _ } -> finalize_dim_bounds over
    | Concat dims -> List.concat_map dims ~f:finalize_dim_bounds
    | Var v -> (
        let defer_guess = Set.mem deferred_dims v in
        let guess_dim () =
          refuse_concat_component_guess env v;
          if closure_guesses_empty env v then get_default_dim ~d:0 ~site:61 ()
          else get_bcast_dim ~d:1 ~site:62 ()
        in
        match find_dim env.dim_env v with
        | Some (Bounds_dim { is_in_param = true; _ }) when final ->
            raise @@ unresolved_param_dim_error env v [ Row_mismatch [ r ] ]
        | Some (Bounds_dim { glb; constr; has_uniq_constr_unless; _ })
          when is_stage4_up stage && can_guess_dim_to_one env has_uniq_constr_unless ->
            Option.to_list
            @@ eliminate_dim_entry ~get_totals:packed_groups.get_totals stage origin env v
                 ~defer_guess ~glb constr
        | Some (Solved_dim _) -> assert false
        | Some (Bounds_dim { has_uniq_constr_unless; _ })
          when final && (not defer_guess) && can_guess_dim_to_one env has_uniq_constr_unless ->
            [ Dim_eq { d1 = Var v; d2 = guess_dim (); origin } ]
        | None when final && not defer_guess -> [ Dim_eq { d1 = Var v; d2 = guess_dim (); origin } ]
        | _ -> [])
  in
  let rec has_dim_var = function
    | Dim _ | Sym _ -> false
    | Affine { over; conv = None; _ } -> has_dim_var over
    | Affine { over; conv = Some { kernel; _ }; _ } -> has_dim_var over || has_dim_var kernel
    | Window_pair_offset { over; _ } -> has_dim_var over
    | Concat dims -> List.exists dims ~f:has_dim_var
    | Var _ -> true
  in
  let process_dims dims = List.concat_map dims ~f:finalize_dim_bounds in
  (* A row product can be waiting on a dimension which is absent from its physical axes. *)
  let pending_dims =
    match bcast with
    | Row_var v -> (
        match find_row env.row_env v with
        | Some (Bounds_row { constr; _ }) ->
            Set.union (dim_vars_of_row r) (row_constraint_dim_vars constr)
        | _ -> dim_vars_of_row r)
    | Broadcastable -> dim_vars_of_row r
  in
  let pending_window = not (Set.is_empty (Set.inter deferred_dims pending_dims)) in
  match bcast with
  | Broadcastable ->
      let keep =
        if pending_window || ((not final) && List.exists (beg_dims @ dims) ~f:has_dim_var) then
          [ Shape_row (r, origin) ]
        else []
      in
      Env_result.make (keep @ process_dims beg_dims @ process_dims dims) env
  | Row_var v -> (
      let dim_eqs = process_dims beg_dims @ process_dims dims in
      let r1 : row = row_of_var v prov in
      (* When an arm closes the row variable but the row still has unresolved dim vars (whose
         elimination may be deferred to a later stage, e.g. the [At_least_dim 1] guess-to-1 at stage
         7), re-emit the [Shape_row] so those vars get revisited: consuming the constraint here
         would leave them unresolved forever. *)
      let keep = if final && not pending_window then [] else [ Shape_row (r, origin) ] in
      let entry, cut = entry_for_closing ~packed_groups ~held_totals ~held_caps ~stage env v in
      match entry with
      | (Some (Bounds_row { constr = Unconstrained; _ }) | None) when has_pending_total_row env v ->
          (* Do not close [v] as unconstrained while a single-row [Total_elems] on [v] sits pending
             on the worklist (e.g. after [Evict_to_flank] or [Given_up], gh-ocannl-2930). *)
          Env_result.make (Shape_row (r, origin) :: dim_eqs) env
      | Some (Bounds_row { glb = None; is_in_param = true; _ })
        when (not (is_safe_to_guess v)) && not final ->
          Env_result.make (Shape_row (r, origin) :: dim_eqs) env
      | Some (Bounds_row { glb = Some _; constr = Unconstrained; is_in_param; _ })
        when equal_stage stage Stage6a && not (is_in_param || is_resolve_at_use v) ->
          (* An operation result closes after its arguments (gh-ocannl-2126). Closed here, while a
             row that resolves at its use sites under it is still taking its bound, the result would
             end with fewer axes than its own operand, refusing a satisfiable program ("Too many
             axes in an operand", [(u + v) *. c] with two draws). *)
          Env_result.make (Shape_row (r, origin) :: dim_eqs) env
      | Some (Bounds_row { glb = Some glb; constr = Unconstrained; is_in_param; _ })
        when is_stage6_up stage ->
          (* gh-ocannl-544: only rows that resolve at use sites (terminal rows of leaves and
             parameters, parameter-initialization cones, explicit [stretch]) close to the GLB of
             their use sites' rows. Operation results close to an empty remainder: a use site must
             broadcast the result in, not silently widen it (the gh-ocannl-540 cast-twin trap). *)
          let glb_subst = subst_row env glb in
          let multi_groups =
            if is_in_param || is_resolve_at_use v then packed_groups.groups_of env v else []
          in
          let wait_for_open_glb =
            (not (is_broadcastable glb_subst.bcast))
            && List.exists multi_groups ~f:(fun { constr = g_constr; _ } ->
                let g_constr = normalize_packed_constr env g_constr in
                if is_range_total g_constr then true
                else
                  (* Multi-row round-up [Strided_var]: wait on an open GLB at Stage 6a only when a
                     held opposite-marker comparison bounds [v], so the opposite remainders settle
                     at Stage 6b before [v] closes while non-opposite draws (such as [(u + 1) *.
                     c[5|3]]) keep their Stage 6a closing before intermediate operation results
                     close at Stage 6b (gh-ocannl-3084). *)
                  match find_row env.row_env v with
                  | Some (Bounds_row { glb = Some raw_glb; constr = raw_constr; _ }) ->
                      let raw_glb = subst_row env raw_glb in
                      List.exists
                        (Map.find_multi !(Lazy.force held_bounds) v)
                        ~f:(fun res ->
                          opposite_draw_bounds env ~v raw_constr raw_glb (subst_row env res))
                  | _ -> false)
          in
          if wait_for_open_glb then Env_result.make (Shape_row (r, origin) :: dim_eqs) env
          else
            let closing =
              if is_in_param || is_resolve_at_use v then close_to_glb_by_role env origin ~r1 ~glb
              else [ close_row_var_empty ~origin v prov ]
            in
            Env_result.make (keep @ closing @ dim_eqs) env
      | Some (Bounds_row { constr = Unconstrained; _ }) when not final ->
          Env_result.make (Shape_row (r, origin) :: dim_eqs) env
      | Some (Bounds_row { constr = Unconstrained; _ }) when final ->
          Env_result.make (keep @ (close_row_var_empty ~origin v prov :: dim_eqs)) env
      | Some
          (Bounds_row
             {
               glb =
                 Some
                   ({
                      beg_dims = [];
                      dims = [] | [ Dim { d = 1; _ } ];
                      bcast = Broadcastable;
                      prov = _;
                    } as glb);
               constr;
               _;
             })
        when not (overrides_rank (closing_total ~held_caps ~stage env v ~cut glb constr)) ->
          Env_result.make (keep @ (Row_eq { r1; r2 = glb; origin } :: dim_eqs)) env
      | Some (Bounds_row { glb = Some glb; constr; is_in_param = false; _ })
        when equal_stage stage Stage6a && is_packed_draw_constr constr && is_resolve_at_use v
             && glb_has_bounded_axis ~minimum:true env glb
             &&
             match packed_minimum_policy ~held_caps ~deferred_dims ~held_totals env v constr with
             | `Broadcast -> true
             | `Wait | `Size -> false ->
          (* All conversions have a known demand, but the demands conflict. A shared one-block draw
             broadcasts to each of their use sites. Previously an extra forwarded inequality chose
             this implicitly. *)
          Env_result.make (keep @ (close_row_var_empty ~origin v prov :: dim_eqs)) env
      | Some (Bounds_row { glb = Some glb; constr; is_in_param; _ })
        when (is_packed_draw_constr constr || is_range_total constr)
             && is_stage6_up stage
             && (is_in_param || is_resolve_at_use v)
             && (let glb = subst_row env glb in
                 is_broadcastable glb.bcast
                 || (is_packed_draw_constr constr && List.is_empty glb.beg_dims))
             && glb_has_bounded_axis
                  ~minimum:
                    ((not is_in_param)
                    && (is_range_total constr
                       || packed_counter_minimum_sizes ~held_caps ~deferred_dims ~held_totals env v
                            constr))
                  env glb ->
          (* gh-ocannl-2180: a packed draw's row closes to its GLB only once the GLB's axes are
             known, and an axis still open then is closed by its own rules (gh-ocannl-1961) -- for a
             result's axis, minimal. Taking the axes by role first gives the draw axes of its own,
             which take the use sites' bound at stage 6; the block count follows from them (or, when
             the counter already solved to [Range_elems], the closed row validates against that
             slack window, gh-ocannl-3077). Only an axis a use site bounds is taken by role: one
             nothing bounds has nothing to take, and an axis of its own would be sized by the block
             arithmetic (a whole block of 4 for [uniform () + 1] alone) instead of closing minimal
             with the result; an axis already concrete is bounded too, and is taken as it is
             ({!glb_has_bounded_axis}). A GLB with leading axes over an open middle waits: aligning
             its flanks is a balanced-flank choice still to be made ([solve_closing_stages]); taken
             here, it refused [contraction_pointwise_closing]'s satisfiable program. Retry after
             stage 6a too (gh-ocannl-2224): the tail can first close at stage 6b while a bounded
             axis is still a variable. Generic elimination then waits for stage 7, where that result
             axis closes minimal; taking it by role first preserves its bound instead. A draw (not a
             parameter) also takes by role an axis a fixed index bounds below by more than 1, when
             its block counter is its own (gh-ocannl-2318), already solved ([Range_elems]), or every
             draw sharing it needs as many blocks at its minima (gh-ocannl-2370,
             {!packed_counter_minimum_sizes}): a resolve-at-use row between it and that axis
             ([stretch u *. 2]) closes to it by role at this stage, and the held inequality from it
             closed the waiting draw empty at stage 6b. The axis gets its size at stage 7
             (gh-ocannl-2229), and the draw's own axis follows it. *)
          let minimum =
            (not is_in_param)
            && (is_range_total constr
               || packed_counter_minimum_sizes ~held_caps ~deferred_dims ~held_totals env v constr)
          in
          let closing =
            close_to_glb_by_role ~own:(dim_has_use_bound ~minimum env) env origin ~r1 ~glb
          in
          Env_result.make (keep @ closing @ dim_eqs) env
      | Some (Bounds_row { glb; constr; _ }) ->
          let r1_subst = Substituted_row.with_flanks r_subst ~beg_dims:[] ~dims:[] ~prov in
          let glb = Option.map glb ~f:(fun g -> (g, cut)) in
          let res, outcome =
            try
              eliminate_row_constraint ~owner:`Shape_row ~held_caps ~deferred_dims ~no_glb_default
                stage origin r1_subst ~glb constr env
            with Shape_error (s, trace) -> raise @@ Shape_error (s, Row_mismatch [ r1 ] :: trace)
          in
          let keep =
            match outcome with
            | Waiting_for_glb _ -> [ Shape_row (r, origin) ]
            | Closed_in_place | Deferred _ | Handed_off -> keep
          in
          Env_result.prepend keep (Env_result.append res dim_eqs)
      | Some (Solved_row _) -> assert false
      | _ when final -> Env_result.make (keep @ (close_row_var_empty ~origin v prov :: dim_eqs)) env
      | _ -> Env_result.make (Shape_row (r, origin) :: dim_eqs) env)

let update_row_is_param ~origin r is_p env =
  if not is_p then env
  else
    match r with
    | { bcast = Row_var v; _ } ->
        let env = mark_row_in_param env v in
        add_param_row_sites env ~direct:true (param_sites_of_origin origin) [ v ]
    | _ -> env

let is_draw_total env = function
  | Rows_constr { r; constr; _ } -> (
      is_packed_draw_constr constr
      || is_range_total constr
         &&
         match Substituted_row.group_to_row_or_vars (Substituted_row.subst_group env r) with
         | Either.Second _ -> true
         | Either.First r -> (
             match (r :> row).bcast with
             | Row_var v -> is_resolve_at_use v || row_var_is_in_param v env
             | Broadcastable -> false))
  | _ -> false

(* gh-ocannl-2141: the leaf axes that wait for a packed draw to size its block counter. A round-up
   [Total_elems] (a packed draw, [Uint4x32_to_prec]) sizes its counter [var] only once its own bound
   is known, which can be in the final stage itself; a leaf axis that resolves at its use sites and
   is bounded below by that counter (whatever its other lower bounds) -- the [range_over_offsets]
   axis under [uniform_at], which [role_template] gave an axis of its own -- has no GLB until then,
   and the final stage's guess would close it to 1 first: the counter's blocks would all read one
   offset and repeat the draw. Such an axis waits; when the draw solves the counter, the re-emitted
   bound gives it its GLB. It is a closing order, not an equation: the axis is only kept from
   guessing, and the final fixpoint's [next_guess] still releases it if nothing sizes the counter.

   Boundary: only the final stage (the only one that guesses such an axis), only a counter's direct
   upper bounds, and only an unconstrained, unbounded, non-parameter axis that resolves at use. A
   wider rule -- any such axis waits for any open lower bound -- refuses satisfiable programs with a
   fixed index over the draw (13 in [shape_program_sweep]). *)
let draw_counter_leaves ineqs env =
  let add_counter acc constr =
    Option.fold (packed_draw_counter constr) ~init:acc ~f:(fun acc var ->
        Set.union acc (vars_of_dim (subst_dim env (Var var))))
  in
  let counters =
    List.fold ineqs ~init:dim_var_set_empty ~f:(fun acc -> function
      | Rows_constr { constr; _ } -> add_counter acc constr
      | _ -> acc)
  in
  let counters =
    List.fold (row_bindings env.row_env) ~init:counters ~f:(fun acc -> function
      | _, Bounds_row { constr; _ } -> add_counter acc constr
      | _, Solved_row _ -> acc)
  in
  Set.fold counters ~init:dim_var_set_empty ~f:(fun acc counter ->
      match find_dim env.dim_env counter with
      | Some (Bounds_dim { opnd; _ }) ->
          List.fold opnd ~init:acc ~f:(fun acc v ->
              match find_dim env.dim_env v with
              | Some (Bounds_dim { glb = None; constr = Unconstrained_dim; is_in_param = false; _ })
                when is_resolve_at_use_dim_in env v ->
                  Set.add acc v
              | _ -> acc)
      | _ -> acc)

(* gh-ocannl-2223: one free component on each side of a concatenation with the same solved claim is
   a closing dependency, not a basis-preserving subtraction. Keep both claims on the original
   equation. The side with the smaller solved sum waits while the other free component closes; the
   equation then determines its size and basis. Returns the waiting variable, the closing one, the
   solved-sum difference and the shared claim. Boundary: exactly one plain variable per side, equal
   non-default solved claims, unequal solved sums. Bounds can change which side closes first at
   stage 7: see [concat_bounded_waiting]. The driver's final-fixpoint cycle breaker remains
   available. *)
let concat_closing_dependent d1 d2 =
  match (d1, d2) with
  | Concat xs, Concat ys -> (
      let sx, rx = partition_solved_dims (flatten_concat xs)
      and sy, ry = partition_solved_dims (flatten_concat ys) in
      match (rx, ry, reduce_solved_basis sx, reduce_solved_basis sy) with
      | [ Var vx ], [ Var vy ], Some bx, Some by
        when String.equal bx by && not (String.equal bx default_basis) ->
          let sum_x = List.sum (module Int) sx ~f:(fun s -> s.d)
          and sum_y = List.sum (module Int) sy ~f:(fun s -> s.d) in
          if sum_x > sum_y then Some (vy, vx, sum_x - sum_y, bx)
          else if sum_y > sum_x then Some (vx, vy, sum_y - sum_x, bx)
          else None
      | _ -> None)
  | _ -> None

let closing_dim_dependencies ineqs env =
  let waiting_on_window (waiting, kernels) extent window =
    match (extent, window) with
    | Var v, Affine { conv = Some { kernel; use_padding = false; _ }; _ }
      when not (Set.is_empty (vars_of_dim kernel)) ->
        (Set.add waiting v, kernels)
    | Dim _, Affine { over; conv = Some { kernel; use_padding = false; _ }; _ }
      when not (Set.is_empty (vars_of_dim over)) ->
        let kernel_vars = vars_of_dim kernel in
        (Set.union waiting kernel_vars, Set.union kernels kernel_vars)
    | _ -> (waiting, kernels)
  in
  List.fold ineqs ~init:(dim_var_set_empty, dim_var_set_empty) ~f:(fun waiting -> function
    | Dim_eq { d1; d2; _ } ->
        let d1 = subst_dim env d1 and d2 = subst_dim env d2 in
        let waiting, kernels = waiting_on_window (waiting_on_window waiting d1 d2) d2 d1 in
        let waiting =
          match concat_closing_dependent d1 d2 with
          | Some (v, _, _, _) -> Set.add waiting v
          | None -> waiting
        in
        (waiting, kernels)
    | _ -> waiting)

(* gh-ocannl-2268: the waiting side of a [concat_closing_dependent] pair with a solved use-site GLB
   closes to that GLB at the final stage, before the closing side guesses. The sum forces it: the
   waiting variable is the closing one plus the solved-sum difference, the closing one is at least
   1, so the waiting one exceeds 1 and cannot be the broadcast top its bound otherwise admits. Its
   GLB is then its only value. With a single bound the equation sizes the closing component under
   the shared claim, which is also accepted when stated up front. Closing the other side first, at
   the bound shifted by the difference, would size the waiting variable through the equation, where
   it takes the shared claim and meets its own GLB's tag.

   Above the minimum, take a [default] closing GLB at the exact residual together with the waiting
   GLB if the latter is [default] or already carries the shared claim (gh-ocannl-2317,
   gh-ocannl-2369). Neither component can broadcast at that residual size and the solved components
   already carry the claim. Closing just the waiting component would let the residual equation give
   the other component a tag its bound refuses.

   At the minimum, a [default] waiting bound also closes first when the closing component has no
   bound of its own. The positive residual takes the shared claim. A closing bound above 1 admits
   only the broadcast top at size one, whatever the bound's tag (gh-ocannl-2369, gh-ocannl-2419).
   Install that top with the waiting GLB. A waiting GLB already carrying the claim can reach the top
   in the ordinary closing order. Below the minimum the residual would go under 1.

   These choices require independent dimension entries. A competing held relation can supply a
   component's tag after a fixed-index minimum closes. The existing closing pass handles those
   components. The new choices also require a closing component that closure would not guess to 0,
   including through an alias ([closure_guesses_empty]). The usual close applies to one that may be
   guessed empty too (gh-ocannl-2368): the waiting variable exceeds the difference, so an empty
   closing component would size it to the difference under the shared claim, which its GLB refutes;
   a guess of 0 could only be refused. Skipping such a component by plain membership refused [[u;
   4_a] = [k; 2_a] ; k >= 5] with [u] equated to a discardable [w] when [w] represented the two, and
   accepted [u = 3_a] otherwise. *)
let concat_bounded_waiting ~parameter_axes ineqs env =
  let ordinary_glb v =
    if Set.mem parameter_axes v then None
    else
      match find_dim env.dim_env v with
      | None -> Some None
      | Some
          (Bounds_dim
             {
               is_in_param = false;
               has_uniq_constr_unless = None;
               res = [];
               opnd = [];
               constr = Unconstrained_dim;
               glb;
               _;
             }) ->
          Some glb
      | _ -> None
  in
  let held_by_dim =
    lazy
      (let subst_vars vars = vars_of_dims (List.map vars ~f:(fun v -> subst_dim env (Var v))) in
       let row_bounds r =
         match r.bcast with Broadcastable -> None | Row_var v -> find_row env.row_env v
       in
       let row_dims v =
         let r = subst_row env (row_of_var v empty_provenance) in
         let bound_vars =
           Option.value_map (row_bounds r) ~default:dim_var_set_empty ~f:(fun entry ->
               subst_vars (Set.to_list (row_entry_dim_mentions entry)))
         in
         Set.union (dim_vars_of_row r) bound_vars
       in
       let shape_only = function
         | Dim_constr { constr = At_least_dim _; _ } ->
             (* A retained whole-sum minimum post-checks the extent and supplies no basis. *)
             true
         | Shape_row (r, _) -> (
             (* A shape-only row asks for ordinary closure. Its banked bounds or product can supply
                dimensions independently, just as an explicit row constraint can. *)
             match row_bounds (subst_row env r) with
             | None
             | Some (Bounds_row { glb = None; constr = Unconstrained; res = []; opnd = []; _ }) ->
                 true
             | Some _ -> false)
         | _ -> false
       in
       List.fold ineqs
         ~init:(Map.empty (module Dim_var))
         ~f:(fun held c ->
           if shape_only c then held
           else
             let dims, rows = constraint_vars c in
             let vars =
               Set.union_list (module Dim_var) (subst_vars dims :: List.map rows ~f:row_dims)
             in
             let equation =
               match c with
               | Dim_eq { d1; d2; _ } -> Some (subst_dim env d1, subst_dim env d2)
               | _ -> None
             in
             Set.fold vars ~init:held ~f:(fun held v -> Map.add_multi held ~key:v ~data:equation)))
  in
  let competing_equation lhs rhs v =
    List.exists
      (Map.find_multi (Lazy.force held_by_dim) v)
      ~f:(function
        | None -> true
        | Some (d1, d2) ->
            not ((equal_dim d1 lhs && equal_dim d2 rhs) || (equal_dim d1 rhs && equal_dim d2 lhs)))
  in
  List.concat_map ineqs ~f:(function
    | Dim_eq { d1; d2; origin } -> (
        let d1 = subst_dim env d1 and d2 = subst_dim env d2 in
        match concat_closing_dependent d1 d2 with
        | Some (waiting, closing, diff, claim) -> (
            match find_dim env.dim_env waiting with
            | Some (Bounds_dim { glb = Some (Dim { d; basis; _ } as glb); _ }) when d > diff ->
                let residual = d - diff in
                let wait_eq = Dim_eq { d1 = Var waiting; d2 = glb; origin } in
                let usual = if residual > 1 then [ wait_eq ] else [] in
                if Option.is_some (ordinary_glb waiting) && not (closure_guesses_empty env closing)
                then
                  let waiting_plain = String.equal basis default_basis in
                  let independent () =
                    not (competing_equation d1 d2 closing || competing_equation d1 d2 waiting)
                  in
                  let close_both d2 = [ wait_eq; Dim_eq { d1 = Var closing; d2; origin } ] in
                  match (residual, ordinary_glb closing) with
                  | 1, Some None when waiting_plain && independent () -> [ wait_eq ]
                  | 1, Some (Some (Dim { d; _ })) when waiting_plain && d > 1 && independent () ->
                      close_both (get_bcast_dim ~d:1 ())
                  | _, Some (Some (Dim { d; basis = closing_basis; _ } as close_glb))
                    when residual > 1 && d = residual
                         && String.equal closing_basis default_basis
                         && (waiting_plain || String.equal basis claim)
                         && independent () ->
                      close_both close_glb
                  | _ -> usual
                else usual
            | _ -> [])
        | _ -> [])
    | _ -> [])

(* gh-ocannl-2229: a fixed-index input without a use-site GLB takes its stage 7 default (the minimum
   unless a packed draw supplies a range, gh-ocannl-3102). Do that before unconstrained result axes
   guess to 1, then let the existing leaf-before-result stages propagate the concrete bound.
   Otherwise an intermediate result in [(u *. 2) *. 2] guesses 1 before the outer result's index
   sizes it, so [u] repeats.

   Boundary: only non-parameter axes outside a parameter's unresolved bound component, with no GLB
   and a chosen size above 1. This also respects held window and shared-claim concat dependencies.
   It is a closing order, not a stronger broadcast inequality: an operand may still be top. In
   particular [=> ...|0] outputs keep their stage-7 minimal rule (layer_norm's mean must broadcast),
   and a fixed index alone still cannot size a parameter. *)
let%debug4_sexp early_stage7_closings ~(stage : stage) (ineqs : constraint_ list) env :
    constraint_ list =
  if not (is_stage7 stage) then []
  else
    let waiting, _ = closing_dim_dependencies ineqs env in
    let entries = dim_bindings env.dim_env in
    (* A minimum chosen for a result can flow back through its broadcast bounds and size a
       parameter. Exclude that whole unresolved bound component from this early guess, without
       changing its members' roles or the later closing rules (gh-ocannl-2236). *)
    let parameter_axes =
      List.filter_map entries ~f:(function
        | v, Bounds_dim { is_in_param = true; _ } -> Some v
        | _ -> None)
      @ List.concat_map ineqs ~f:(function
        | Terminal_row (true, r, _) -> Set.to_list (dim_vars_of_row (subst_row env r))
        | Terminal_dim (true, d, _) -> Set.to_list (vars_of_dim (subst_dim env d))
        | _ -> [])
      |> bound_component env
    in
    (* A propagated minimum can make every reader inspect every other reader. They all see this same
       environment until we submit the fixed equations. *)
    let decisions = Hashtbl.create (module Dim_var) in
    let remember component choice =
      Set.iter component ~f:(fun key -> Hashtbl.set decisions ~key ~data:choice)
    in
    let closures = Hashtbl.create (module Dim_var) in
    let operands_of v =
      Hashtbl.find_or_add closures v ~default:(fun () -> opnd_closure dim_param_ops env v)
    in
    let dependencies = lazy (indexed_dependencies env ineqs) in
    let totals =
      lazy
        (let closes_empty u = (snd (Lazy.force dependencies)) u in
         indexed_totals ~closes_empty env (pending_total_constrs ineqs))
    in
    let fixed =
      entries
      |> List.filter_map ~f:(fun (v, entry) ->
          match (entry, pending_minimum_size ~include_unit:true env v) with
          | Bounds_dim { origin; _ }, Some d_min
            when (not (Set.mem parameter_axes v)) && not (Set.mem waiting v) ->
              let d =
                match (Lazy.force totals, Hashtbl.find decisions v) with
                | [], _ | _, Some None -> d_min
                | _, Some (Some d) -> d
                | totals, None ->
                    indexed_extent
                      ~held:(fst (Lazy.force dependencies))
                      env ~operands_of ~remember totals v d_min
              in
              if d <= 1 then None
              else Some (Dim_eq { d1 = Var v; d2 = get_default_dim ~d (); origin })
          | _ -> None)
    in
    (* gh-ocannl-2268: in the same pass, a bounded waiting concatenation side takes its GLB. *)
    concat_bounded_waiting ~parameter_axes ineqs env @ fixed

(* Check arithmetic without solving a variable or choosing a basis. A held size supplies a number,
   including inside a pending sum or window. Unknown dimensions stay in nonnegative intervals;
   disjoint intervals prove a contradiction. Ordinary constraints have reached their fixpoint before
   this arm runs. Check once per size pass, including when its first constraint is already solved,
   using indexed size lookups. *)
let%debug4_sexp check_held_sizes ~(sizes : constraint_ list) (ineqs : constraint_ list) env : unit =
  (* A held-size pass checks many relations. Attribute each refusal to the relation being compared
     or inverted, before the per-constraint handler can prefix it. *)
  let with_constraint source f =
    try f ()
    with Shape_error (message, trace) ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      Stdlib.Printexc.raise_with_backtrace
        (Shape_error (message, Constraint_failed source :: trace))
        backtrace
  in
  let known, roots =
    List.fold sizes
      ~init:(Map.empty (module Dim_var), dim_var_set_empty)
      ~f:(fun (known, roots) -> function
        | Dim_size { dim; size; _ } ->
            let dim = subst_dim env dim in
            let roots = Set.union roots (vars_of_dim dim) in
            let known = match dim with Var v -> Map.set known ~key:v ~data:size | _ -> known in
            (known, roots)
        | _ -> (known, roots))
  in
  let known = ref known in
  let watchers = ref (Map.empty (module Dim_var)) in
  let pending_relations = Queue.create () and pending_vars = Queue.create () in
  let add (lo1, hi1) (lo2, hi2) =
    (lo1 + lo2, Option.both hi1 hi2 |> Option.map ~f:(fun (a, b) -> a + b))
  in
  let scale k (lo, hi) = (k * lo, Option.map hi ~f:(( * ) k)) in
  let constant n = (n, Some n) in
  let rec numeric dim =
    match subst_dim env dim with
    | Dim { d; _ } -> Some (constant d)
    | Sym _ -> None
    | Var v -> Some (match Map.find !known v with Some n -> constant n | None -> (0, None))
    | Concat dims ->
        List.fold dims
          ~init:(Some (constant 0))
          ~f:(fun acc d -> Option.both acc (numeric d) |> Option.map ~f:(fun (a, b) -> add a b))
    | Affine { stride; over; conv; _ } ->
        Option.bind (numeric over) ~f:(fun over ->
            let over = scale stride over in
            match conv with
            | None | Some { use_padding = true; _ } -> Some over
            | Some { dilation; kernel; use_padding = false } ->
                Option.map (numeric kernel) ~f:(fun kernel ->
                    add (add over (scale dilation kernel)) (constant (1 - dilation - stride))))
    | Window_pair_offset { stride; over; span } ->
        Option.map (numeric over) ~f:(fun over ->
            add (scale stride over) (constant (span - stride)))
  in
  let check ~broadcast d1 d2 =
    match Option.both (numeric d1) (numeric d2) with
    | None -> ()
    | Some ((lo1, hi1), (lo2, hi2)) ->
        (* A size-only operand whose interval includes 1 may be the broadcast top. *)
        let may_be_top =
          broadcast && lo2 <= 1 && Option.value_map hi2 ~default:true ~f:(fun hi -> hi >= 1)
        in
        let below hi lo = Option.value_map hi ~default:false ~f:(fun hi -> hi < lo) in
        if (not may_be_top) && (below hi1 lo2 || below hi2 lo1) then
          let is_concat d = match subst_dim env d with Concat _ -> true | _ -> false in
          let message =
            if (is_concat d1 && below hi2 lo1) || (is_concat d2 && below hi1 lo2) then
              concat_excess_msg
            else "size constraint is numerically inconsistent"
          in
          raise (Shape_error (message, [ Dim_mismatch [ d1; d2 ] ]))
  in
  let exact d =
    Option.bind (numeric d) ~f:(fun (lo, hi) ->
        Option.some_if (Option.equal Int.equal hi (Some lo)) lo)
  in
  let add_relation source ~broadcast d1 d2 =
    let relation = (source, broadcast, d1, d2) in
    let vars = Set.union (vars_of_dim (subst_dim env d1)) (vars_of_dim (subst_dim env d2)) in
    Set.iter vars ~f:(fun v -> watchers := Map.add_multi !watchers ~key:v ~data:relation);
    Queue.enqueue pending_relations relation
  in
  (* Exact numeric facts are local to this check. Inverting a window learns its extent, never its
     tag. Each variable is learned once; only its dependent relations retry. *)
  let rec learn dim size =
    check ~broadcast:false dim (get_default_dim ~d:size ());
    match subst_dim env dim with
    | Var v when not (Map.mem !known v) ->
        known := Map.set !known ~key:v ~data:size;
        List.iter
          (Option.value (Map.find !watchers v) ~default:[])
          ~f:(Queue.enqueue pending_relations);
        Queue.enqueue pending_vars v
    | Affine { stride; over; conv; _ } when stride > 0 ->
        let offset, minimum =
          match conv with
          | None | Some { use_padding = true; _ } -> (Some 0, 0)
          | Some { dilation; kernel; use_padding = false } ->
              ( Option.map (exact kernel) ~f:(fun kernel ->
                    effective_kernel_span ~dilation ~kernel_size:kernel - stride),
                stride )
        in
        Option.iter offset ~f:(fun offset ->
            let remainder = size - offset in
            if remainder < minimum || remainder % stride <> 0 then
              raise
                (Shape_error
                   ( incompatible_stride_message ~conv ~stride ~input_size:size,
                     [ Dim_mismatch [ dim; get_default_dim ~d:size () ] ] ));
            learn over (remainder / stride))
    | Window_pair_offset { stride; over; span } when stride > 0 ->
        let remainder = size - (span - stride) in
        if remainder < stride || remainder % stride <> 0 then
          raise
            (Shape_error
               ( "solved dimensions for axis: incompatible stride",
                 [ Dim_mismatch [ dim; get_default_dim ~d:size () ] ] ));
        learn over (remainder / stride)
    | _ -> ()
  in
  List.iter (ineqs @ sizes) ~f:(fun source ->
      match source with
      | Dim_eq { d1; d2; _ } -> add_relation source ~broadcast:false d1 d2
      | Dim_ineq { res; opnd; _ } -> add_relation source ~broadcast:true res opnd
      | Dim_size { dim; size; _ } ->
          add_relation source ~broadcast:false dim (get_default_dim ~d:size ())
      | _ -> ());
  (* Discover only bounds reachable from held or newly learned sizes. Indexing the relations lets an
     exact affine inverse reach its pointwise bounds without rescanning the model's whole
     environment or repeatedly sweeping all pending equations. *)
  Set.iter roots ~f:(Queue.enqueue pending_vars);
  let seen = ref dim_var_set_empty in
  while not (Queue.is_empty pending_vars && Queue.is_empty pending_relations) do
    match Queue.dequeue pending_vars with
    | Some v when Set.mem !seen v -> ()
    | Some v -> (
        seen := Set.add !seen v;
        match find_dim env.dim_env v with
        | Some (Bounds_dim { glb; opnd; res; origin; _ }) ->
            Option.iter glb ~f:(fun glb ->
                add_relation
                  (Dim_ineq { res = glb; opnd = Var v; from_ = Sexp.Atom "held-size bound"; origin })
                  ~broadcast:true glb (Var v));
            List.iter opnd ~f:(fun w ->
                add_relation
                  (Dim_ineq
                     { res = Var v; opnd = Var w; from_ = Sexp.Atom "held-size bound"; origin })
                  ~broadcast:true (Var v) (Var w));
            let glb_vars =
              Option.value_map glb ~default:[] ~f:(fun d ->
                  Set.elements (vars_of_dim (subst_dim env d)))
            in
            List.iter (glb_vars @ opnd @ res) ~f:(Queue.enqueue pending_vars)
        | Some (Solved_dim d) ->
            Set.iter (vars_of_dim (subst_dim env d)) ~f:(Queue.enqueue pending_vars)
        | None -> ())
    | None ->
        Option.iter (Queue.dequeue pending_relations) ~f:(fun (source, broadcast, d1, d2) ->
            with_constraint source (fun () ->
                check ~broadcast d1 d2;
                let may_be_top =
                  match numeric d2 with
                  | None -> true
                  | Some (lo, hi) ->
                      lo <= 1 && Option.value_map hi ~default:true ~f:(fun n -> n >= 1)
                in
                if not (broadcast && may_be_top) then (
                  Option.iter (exact d1) ~f:(learn d2);
                  Option.iter (exact d2) ~f:(learn d1))))
  done

let permitted_zero_to_open env src dst =
  may_be_empty env src
  && (match subst_dim env (Var src) with Dim { d = 0; _ } -> true | _ -> false)
  && match subst_dim env (Var dst) with Var _ -> true | _ -> false

(* A permitted zero beside positive padding folds to a positive size in both [unify_dim] and
   [subst_row]. Preserve the singleton sums so the next pass can share permission (respecting
   [non_zero]) and see the zero total that forces a named zero (gh-ocannl-3070, gh-ocannl-3101). *)
let recover_padded_zero_pair ~stage ~origin env xs ys =
  if (not (defers_concat_tags ~stage)) || Set.is_empty env.emptiable_vars then (None, env)
  else
    match positive_padded_concat_pair xs ys with
    | Some (x, y) when permitted_zero_to_open env x y || permitted_zero_to_open env y x ->
        (Some (Dim_eq { d1 = Concat [ Var x ]; d2 = Concat [ Var y ]; origin }), env)
    | _ ->
        (* Neutral padding leaves a zero total. Share permission before substitution loses the
           source variable, then let the original dimension or row unifier handle it
           (gh-ocannl-3134). Permission may be new since [share_concat_emptiability] ran. *)
        let env =
          match
            Option.both
              (neutral_zero_padded_var_of_concat xs)
              (neutral_zero_padded_var_of_concat ys)
          with
          | Some (x, y) when permitted_zero_to_open env x y -> share_emptiable_var env ~src:x ~dst:y
          | Some (x, y) when permitted_zero_to_open env y x -> share_emptiable_var env ~src:y ~dst:x
          | _ -> env
        in
        (None, env)

let single_concat_axis (r : row) =
  match (r.bcast, r.beg_dims, r.dims) with
  | Broadcastable, [ Concat xs ], [] | Broadcastable, [], [ Concat xs ] -> Some xs
  | _ -> None

(* Process a single constraint and return new constraints + updated env. The labelled arguments
   belong to the pass that runs it: the [Row_ineq] arm sets [replayed_sum], which the pass reads
   once its constraints are done. *)
let%debug4_sexp process_constraint ~(stage : stage) ~held_caps ~held_bounds ~packed_groups
    ~deferred_dims ~held_totals ~has_pending_total_row ~no_glb_default ~replayed_sum env ineq =
  match ineq with
  | Dim_eq { d1; d2; origin } -> (
      let _ineq : constraint_ = ineq in
      (* gh-ocannl-2368: a 0 stated for a variable that may not be empty waits, then is refused
         ([stated_zero]). *)
      match stated_zero env d1 d2 with
      | Some v -> zero_waits ~stage ineq env v
      | None -> (
          let recovered, env =
            match (d1, d2) with
            | Concat xs, Concat ys -> recover_padded_zero_pair ~stage ~origin env xs ys
            | _ -> (None, env)
          in
          match recovered with
          | Some c -> ([ c ], env)
          | None -> unify_dim ~stage origin (d1, d2) env))
  | Dim_size { dim; size; fallback; origin } -> (
      let dim = subst_dim env dim in
      validate_valid_windows ~trace:[ Dim_mismatch [ dim ] ] ~input_extent:size dim;
      match dim with
      | Dim { d; _ } when d = size -> ([], env)
      | (Var _ | Affine _ | Window_pair_offset _ | Concat _) when not (is_stage2_up stage) ->
          ([ ineq ], env)
      | _ -> (
          (* A quotient's top satisfies every use-site bound of its size ([glb ⊑ top]), and it is
             what the quotient always gave: naming the axis after a GLB could refuse a concatenation
             or a bound the top meets (review of gh-ocannl-2677). *)
          let sized =
            match (dim, fallback) with
            | Dim { basis; _ }, _ -> get_dim ~d:size ~basis ()
            | _, Fallback_broadcast_top { site = Site site; _ } -> get_bcast_dim ~d:size ~site ()
            | Var v, Fallback_default -> (
                match find_dim env.dim_env v with
                | Some (Bounds_dim { glb = Some (Dim { d; basis; _ }); _ }) when d = size ->
                    get_dim ~d:size ~basis ()
                | _ -> get_default_dim ~d:size ())
            | (Sym _ | Affine _ | Window_pair_offset _ | Concat _), Fallback_default ->
                get_default_dim ~d:size ()
          in
          (* A setter's 0 arrives here when its reference has no basis: it meets the statement rule
             as the [Dim_eq] a basis would make it (gh-ocannl-2368). *)
          match if size = 0 then stated_zero env dim (get_default_dim ~d:0 ()) else None with
          | Some v -> zero_waits ~stage ineq env v
          | None -> unify_dim ~stage origin (dim, sized) env))
  | Row_eq { r1; r2; origin } -> (
      (* Only here does one raw axis equation account for the entire row equation. *)
      let recovered, env =
        match (single_concat_axis r1, single_concat_axis r2) with
        | Some xs, Some ys -> recover_padded_zero_pair ~stage ~origin env xs ys
        | _ -> (None, env)
      in
      match recovered with Some c -> ([ c ], env) | None -> unify_row ~stage origin (r1, r2) env)
  | Dim_ineq { res; opnd; origin; _ } ->
      let _ineq : constraint_ = ineq in
      let res = subst_dim env res and opnd = subst_dim env opnd in
      solve_dim_ineq ~stage origin ~res ~opnd env
  | Row_ineq { res; opnd; origin } ->
      let _ineq : constraint_ = ineq in
      let res = subst_row env res and opnd = subst_row env opnd in
      let more, env = solve_row_ineq ~stage origin ~res ~opnd env in
      (match more with
      | Row_ineq _ :: _
        when List.exists more ~f:(function
               | Dim_ineq { res; opnd; _ } -> may_become_pair res opnd
               | _ -> false) ->
          replayed_sum := true
      | _ -> ());
      (more, env)
  | Dim_constr { d; constr = orig_constr; origin } ->
      (* [At_least_dim] constrains extent only, so a zero-padded single-variable [Concat] attaches
         its minimum directly to the surviving variable (gh-ocannl-2948). *)
      let d =
        match subst_dim env d with
        | Concat dims ->
            Option.value_map (zero_padded_var_of_concat dims) ~default:(Concat dims) ~f:(fun v ->
                Var v)
        | d -> d
      in
      validate_valid_windows ~trace:[ Dim_mismatch [ d ] ] d;
      let extras, constr = apply_dim_constraint ~source:Direct ~stage d orig_constr env in
      let extras, env =
        match (constr, d) with
        | Unconstrained_dim, _ | _, Dim _ | _, Sym _ -> (extras, env)
        | At_least_dim { d_min; sites }, (Concat _ | Affine _ | Window_pair_offset _) ->
            if Option.is_some (solved_extent_of_dim ~check_valid_window:true d) then (extras, env)
            else
              let whole = Dim_constr { d; constr = orig_constr; origin } in
              let extras, env =
                match window_minimum d ~d_min with
                | None -> (extras, env)
                | Some (_, n) when n <= 0 -> (extras, env)
                | Some (v, 1) ->
                    (* An explicit [At_least_dim 1] means a direct index at zero and overrides
                       use-site sizing. Only rule out an empty guess here. *)
                    if closure_guesses_empty env v then
                      (extras, add_zero_permissions ~non_zero_vars:(Set.add dim_var_set_empty v) env)
                    else (extras, env)
                | Some (v, n) -> (
                    match find_dim_entry env v with
                    | Some (Solved_dim _) -> (extras, env)
                    | Some (Bounds_dim { constr = At_least_dim { d_min; sites = known }; _ })
                      when n <= d_min
                           && List.for_all sites
                                ~f:(List.mem known ~equal:[%compare.equal: fixed_index_site]) ->
                        (extras, env)
                    | _ ->
                        let constr = At_least_dim { d_min = n; sites } in
                        (Dim_constr { d = Var v; constr; origin } :: extras, env))
              in
              (whole :: extras, env)
        | _, Var v -> (
            match find_dim env.dim_env v with
            | Some (Solved_dim _) -> assert false
            | Some (Bounds_dim bounds) ->
                let origin = merge_origins origin bounds.origin in
                (extras, update_dim_bounds env ~key:v ~constr ~origin ())
            | None -> (extras, set_fresh_dim env ~key:v ~constr ~origin ()))
      in
      (extras, env)
  | Rows_constr { r = rows; constr; origin } ->
      let substituted_rows, constr =
        normalize_evicted_rows_constraint stage env (Substituted_row.subst_group env rows) constr
      in
      (* Keep the normalized counter before a dimension solution replaces the total by a range. The
         row variables survive even on origin-free retries. *)
      let env =
        match constr with
        | Total_elems
            {
              numerator = Strided_var { var; coeff; round_up = true; denom = 1 };
              divided_by = [];
              _;
            }
          when is_stage2_up stage ->
            List.fold (Substituted_row.group_to_list substituted_rows) ~init:env ~f:(fun env r ->
                match (r :> row).bcast with
                | Row_var v -> add_draw_counter env v var coeff
                | Broadcastable -> env)
        | _ -> env
      in
      List.iter (Substituted_row.group_to_list substituted_rows) ~f:(fun r ->
          validate_valid_windows_in_row (r :> row));
      (match constr with Exact dims -> List.iter dims ~f:validate_valid_windows | _ -> ());
      Env_result.to_pair
        (if is_stage3_up stage then
           let draw =
             if is_range_total constr && not (Map.is_empty env.counter_sources) then
               draw_peer env (snd (constraint_vars ineq))
             else None
           in
           eliminate_rows_constraint ?draw ~held_caps ~packed_groups ~deferred_dims ~no_glb_default
             stage origin ~glb:None substituted_rows constr env
         else
           (* The shared-counter explanation concerns use-site closing. Early fixed shapes can
              instead conflict directly on the two counter equations. *)
           apply_rows_constraint ~candidate:(sizing_entry ~held_caps) ~stage origin substituted_rows
             constr env)
  | Terminal_dim (is_param, d, origin) ->
      let env = update_dim_is_param ~origin d is_param env in
      let d = subst_dim env d in
      validate_valid_windows ~trace:[ Dim_mismatch [ d ] ] d;
      let env =
        if is_param then
          add_param_dim_sites env ~direct:true (param_sites_of_origin origin)
            (Set.to_list (vars_of_dim d))
        else env
      in
      (* Terminal (leaf and parameter) axes resolve at their use sites — protect them from the
         minimal-guess default of [eliminate_dim_entry] (gh-ocannl-544). *)
      Set.iter (vars_of_dim d) ~f:add_resolve_at_use_dim;
      let more_ineqs = close_dim_terminal ~deferred_dims ~stage ~is_param origin env d in
      (more_ineqs, env)
  | Terminal_row (is_param, r, origin) ->
      let env = update_row_is_param ~origin r is_param env in
      let r_subst = Substituted_row.subst env r in
      let r = (r_subst :> row) in
      validate_valid_windows_in_row ~trace:[ Row_mismatch [ r ] ] r;
      let env = update_row_is_param ~origin r is_param env in
      let env =
        List.fold (r.beg_dims @ r.dims) ~init:env ~f:(fun env d ->
            update_dim_is_param ~origin d is_param env)
      in
      let env =
        if is_param then
          add_param_dim_sites env ~direct:true (param_sites_of_origin origin)
            (Set.to_list (dim_vars_of_row r))
        else env
      in
      (* Terminal (leaf and parameter) rows resolve at their use sites — protect them from the
         close-down default of [process_shape_row] (gh-ocannl-544). *)
      (match r.bcast with Row_var v -> add_resolve_at_use v | Broadcastable -> ());
      Env_result.to_pair
        (close_row_terminal ~held_caps ~packed_groups ~held_totals ~deferred_dims
           ~has_pending_total_row ~no_glb_default ~stage ~is_param origin env r_subst)
  | Shape_row (r, origin) ->
      let r_subst = Substituted_row.subst env r in
      validate_valid_windows_in_row ~trace:[ Row_mismatch [ (r_subst :> row) ] ] (r_subst :> row);
      Env_result.to_pair
        (process_shape_row ~held_caps ~held_bounds ~packed_groups ~deferred_dims ~held_totals
           ~has_pending_total_row ~no_glb_default ~stage origin env r_subst)

(* The closed rows bounding a bare row variable in [jobs], by variable: a pass's [held_caps]. *)
let index_caps jobs ~init =
  List.fold jobs ~init ~f:(fun acc -> function
    | Row_ineq
        {
          res = { bcast = Broadcastable; _ } as res;
          opnd = { bcast = Row_var v; beg_dims = []; dims = []; _ };
          _;
        } ->
        Map.add_multi acc ~key:v ~data:res
    | _ -> acc)

(* All [Row_ineq] results (open or closed) bounding a bare row variable in [jobs], for detecting
   held opposite-marker comparisons on multi-row packed draws at Stage 6a (gh-ocannl-3084). *)
let index_held_bounds jobs ~init =
  List.fold jobs ~init ~f:(fun acc -> function
    | Row_ineq { res; opnd = { bcast = Row_var v; beg_dims = []; dims = []; _ }; _ } ->
        Map.add_multi acc ~key:v ~data:res
    | _ -> acc)

(* gh-ocannl-2257: a leading GLB may be waiting only for empty result remainders, as in [relu u + (c
   ++ "a => a...")]. If the unary result closes first, its empty row becomes the draw's bound.
   Settle the GLB's remainder while that result is still open. The remainder and its operands must
   be ordinary unsized result rows linked by stored bare inequalities. A held structural constraint
   could still supply axes or require a flank alignment. A shared counter can settle when every
   total using it is ready to take a GLB that needs the same number of blocks and the counter's
   dimension bounds admit that size. *)
let%debug4_sexp close_packed_glb_remainders ~(stage : stage) (others : constraint_ list)
    (draws : constraint_ list) env : constraint_ list =
  let held_caps = lazy (ref (index_caps others ~init:(Map.empty (module Row_var)))) in
  let row_var r =
    match (subst_row env r).bcast with Row_var v -> Some v | Broadcastable -> None
  in
  let pending_range_rows =
    Set.fold
      (pending_multi_row_range_vars (others @ draws))
      ~init:row_var_set_empty
      ~f:(fun acc u ->
        match (subst_row env (row_of_var u [])).bcast with
        | Row_var u' -> Set.add acc u'
        | Broadcastable -> acc)
  in
  let all_totals = pending_total_constrs (others @ draws) in
  let packed_groups = make_packed_group_lookup ~get_totals:(fun () -> all_totals) in
  let candidates =
    List.filter_map draws ~f:(function
      | Shape_row (r, origin) -> (
          match row_var r with
          | Some v when is_resolve_at_use v -> (
              let entry, (_ : closing_cut) =
                entry_for_closing ~packed_groups ~held_caps ~stage env v
              in
              match entry with
              | Some (Bounds_row { is_in_param = false; glb = Some glb; constr; _ })
                when is_packed_draw_constr constr -> (
                  match subst_row env glb with
                  | { beg_dims = _ :: _ as beg_dims; dims = []; bcast = Row_var tail; prov } -> (
                      match collect_factors beg_dims with
                      | Some (cells, []) -> Some ((tail, prov, origin, false), (v, cells, constr))
                      | _ -> None)
                  | _ -> None)
              | Some (Bounds_row { is_in_param = false; glb = Some glb; constr; _ })
                when is_range_total constr
                     || (equal_row_constraint constr Unconstrained && Set.mem pending_range_rows v)
                -> (
                  match subst_row env glb with
                  | { beg_dims; dims; bcast = Row_var tail; prov }
                    when not (List.is_empty (beg_dims @ dims)) -> (
                      match collect_factors (beg_dims @ dims) with
                      | Some (cells, []) -> Some ((tail, prov, origin, true), (v, cells, constr))
                      | _ -> None)
                  | _ -> None)
              | _ -> None)
          | _ -> None)
      | _ -> None)
  in
  if List.is_empty candidates then []
  else
    let add_row vars r = Option.fold (row_var r) ~init:vars ~f:Set.add in
    let add_row_with_bound vars r =
      match row_var r with
      | Some v -> (
          let vars = Set.add vars v in
          match find_row env.row_env v with
          | Some (Bounds_row { glb = Some glb; _ }) -> add_row vars glb
          | _ -> vars)
      | None -> vars
    in
    let held_rows =
      List.fold (others @ draws) ~init:row_var_set_empty ~f:(fun rows -> function
        | Row_eq { r1; r2; _ } -> add_row_with_bound (add_row_with_bound rows r1) r2
        | Row_ineq { res; opnd; _ } -> add_row_with_bound (add_row_with_bound rows res) opnd
        | Rows_constr { r; _ } -> List.fold (row_group_to_list r) ~init:rows ~f:add_row
        | Terminal_row (_, r, _) -> add_row rows r
        | _ -> rows)
    in
    let held_totals =
      subst_dim_vars env (pending_total_vars ~init:(pending_total_vars draws) others)
    in
    let candidate_draws =
      List.fold candidates
        ~init:(Map.empty (module Row_var))
        ~f:(fun draws ((tail, _, _, _), (draw, cells, constr)) ->
          Map.set draws ~key:draw ~data:(tail, cells, constr))
    in
    let block_demand closings draw counter =
      match Map.find candidate_draws draw with
      | Some (tail, cells, constr) when Map.mem closings tail ->
          round_up_blocks env constr ~counter cells
      | _ -> None
    in
    let counter_can_close closings draw counter =
      match subst_dim env (Var counter) with
      | Var counter when not (Set.mem held_totals counter) ->
          List.for_all (counter_sharers env ~draw counter) ~f:(fun v ->
              Option.exists (block_demand closings draw counter) ~f:(fun blocks ->
                  counter_accepts_blocks env counter blocks
                  && Option.exists (block_demand closings v counter) ~f:(Int.equal blocks)))
      | _ -> false
    in
    (* Stored GLBs already have a reverse index. Extend it locally with the draws reading a tail
       indirectly through a result, once for all passes of [keep_agreeing]. *)
    let users_by_tail =
      Map.fold candidate_draws ~init:env.rows_mentioning_row
        ~f:(fun ~key:draw ~data:(tail, _, _) users ->
          Map.update users tail ~f:(fun old ->
              Set.add (Option.value old ~default:row_var_set_empty) draw))
    in
    let counters_can_close closings tail =
      let users = mentioning users_by_tail tail ~empty:row_var_set_empty in
      Set.for_all users ~f:(fun draw ->
          match sizing_entry ~packed_groups ~held_caps env draw with
          | Some (Bounds_row { glb = Some glb; constr; _ })
            when Option.exists (row_var glb) ~f:(equal_row_var tail) ->
              Option.value_map (packed_draw_counter constr) ~default:true
                ~f:(counter_can_close closings draw)
          | _ -> true)
    in
    let rec unsized_results ~allow_none seen = function
      | [] -> true
      | v :: rest when Set.mem seen v -> unsized_results ~allow_none seen rest
      | v :: rest when not (Set.mem held_rows v || is_resolve_at_use v) -> (
          match find_row env.row_env v with
          | None when allow_none -> unsized_results ~allow_none (Set.add seen v) rest
          | Some
              (Bounds_row { is_in_param = false; glb = None; constr = Unconstrained; res; opnd; _ })
            ->
              unsized_results ~allow_none (Set.add seen v) (res @ opnd @ rest)
          | _ -> false)
      | _ -> false
    in
    let closings =
      List.fold candidates
        ~init:(Map.empty (module Row_var))
        ~f:(fun closings ((tail, prov, origin, is_range), _) ->
          let eligible =
            if is_range then
              match find_row env.row_env tail with
              | None | Some (Bounds_row { res = []; _ }) ->
                  unsized_results ~allow_none:true row_var_set_empty [ tail ]
              | _ -> false
            else
              match find_row env.row_env tail with
              | Some (Bounds_row { res = []; opnd = _ :: _; _ }) ->
                  unsized_results ~allow_none:false row_var_set_empty [ tail ]
              | _ -> false
          in
          if (not (Map.mem closings tail)) && eligible then
            let r1 = row_of_var tail prov in
            Map.set closings ~key:tail
              ~data:(Row_eq { r1; r2 = { r1 with bcast = Broadcastable }; origin })
          else closings)
    in
    (* Dropping a remainder can leave a peer without a ready GLB. Submit the surviving remainders
       together, so all agreeing totals can take their GLBs in the same pass. *)
    let rec keep_agreeing closings =
      let next = Map.filter_keys closings ~f:(counters_can_close closings) in
      if Map.length next = Map.length closings then Map.data next else keep_agreeing next
    in
    keep_agreeing closings

(* A pending neutral pair shares extent, even before it shares a tag. Propagate permission over the
   whole chain before a stated zero can consume its middle. Read the variables of the pending pair
   itself: an earlier registration may already have sized one of them. Only missing permissions are
   added, so the finite set of endpoints bounds the number of changes (gh-ocannl-3000). *)
let share_concat_emptiability ~stage ineqs env =
  if (not (defers_concat_tags ~stage)) || Set.is_empty env.emptiable_vars then env
  else
    let pairs =
      List.filter_map ineqs ~f:(function
        | Dim_eq { d1 = Concat xs; d2 = Concat ys; _ } ->
            Option.both
              (neutral_zero_padded_var_of_concat xs)
              (neutral_zero_padded_var_of_concat ys)
        | _ -> None)
    in
    let rec propagate env =
      let next =
        List.fold pairs ~init:env ~f:(fun env (x, y) ->
            share_emptiable_var (share_emptiable_var env ~src:x ~dst:y) ~src:y ~dst:x)
      in
      if phys_equal next env then env else propagate next
    in
    propagate env

(* The draw that supplies a block equation may close before a peer's opposite bounds. A stated count
   generates no such equation. Remember the source rows so a draw never names itself as its own peer
   (gh-ocannl-3103). *)
let remember_counter_source ~before env source emitted =
  List.fold emitted ~init:env ~f:(fun env -> function
    | Dim_eq { d1 = Var counter; d2 = Dim _; _ } ->
        let from_draw constr =
          Option.exists (packed_draw_counter constr) ~f:(fun v ->
              match get_dim_from_env env v with
              | None -> equal_dim_var v counter
              | Some (Var alias) -> equal_dim_var alias counter
              | Some _ -> false)
        in
        let from_row r =
          match r.bcast with
          | Row_var v -> (
              match find_row before.row_env v with
              | Some (Bounds_row { constr; _ }) -> from_draw constr
              | _ -> false)
          | Broadcastable -> false
        in
        let packed =
          match source with
          | Rows_constr { constr; _ } -> from_draw constr
          | Row_eq { r1; r2; _ } -> from_row r1 || from_row r2
          | Shape_row (r, _) | Terminal_row (_, r, _) -> from_row r
          | _ -> false
        in
        if packed then add_counter_source env counter (snd (constraint_vars source)) else env
    | _ -> env)

let closed_draw_pair_message env counter required message =
  match (Map.find env.counter_sources counter, get_dim_from_env env counter, required) with
  | Some source, Some (Dim { d = have; _ } as settled), Dim { d = need; _ } when have <> need ->
      (* The closed-total arm mints a fresh RHS, and the var-to-dim solve stores it as is. Match
         these witnesses so an ordinary equation for the same size cannot name a draw. *)
      let origins dim =
        List.find_map source.closed_draw_eqs ~f:(fun (rhs, origin) ->
            Option.some_if (phys_equal dim rhs) origin)
      in
      let demand fallback origin blocks =
        (* Uniqueness is relative to the retained list: [merge_origins] can trim a peer origin. *)
        let name =
          if Lazy.force max_origins <= 0 then fallback
          else
            match
              List.filter origin ~f:(fun o ->
                  Option.equal String.equal o.operation (Some packed_draw_total_operation))
            with
            | [ o ] -> "Draw " ^ o.lhs_name
            | _ -> fallback
        in
        [%string "%{name} needs %{format_block_count blocks}."]
      in
      Option.map
        (Option.both (origins settled) (origins required))
        ~f:(fun (have_origin, need_origin) ->
          let first = demand "One draw" have_origin have in
          let second = demand "The other draw" need_origin need in
          [%string
            "Two draws take their bits from the same blocks. Their shared counter cannot satisfy \
             both demands. %{first} %{second} %{match_draw_block_counts} (%{message})"])
  | _ -> None

let%debug4_sexp rec solve_inequalities ~(stage : stage)
    ?(discardable_vars : dim_var_set = dim_var_set_empty)
    ?(emptiable_vars : dim_var_set = dim_var_set_empty)
    ?(non_zero_vars : dim_var_set = dim_var_set_empty) (ineqs : constraint_ list) env :
    constraint_ list * _ =
  let env = add_zero_permissions ~discardable_vars ~emptiable_vars ~non_zero_vars env in
  let ineqs, env =
    match early_stage7_closings ~stage ineqs env with
    | [] -> (ineqs, env)
    | fixed ->
        (* gh-ocannl-2318: the closings propagate before the rest of the pass reads the environment:
           a leaf axis waiting below a minimum ([below_pending_minimum]) then sees the bound as its
           GLB, not a result link the closing has already consumed. *)
        let fixed, env = solve_inequalities ~stage:Stage6a fixed env in
        let ineqs, env = solve_inequalities ~stage:Stage6a (fixed @ ineqs) env in
        solve_inequalities ~stage:Stage6b ineqs env
  in
  (* Counts the unit-claim decisions [solve] has started, so a branch can tell a refusal of its own
     consequences from one after a later decision. *)
  let decisions = ref 0 in

  let rec solve ?(other_jobs = []) ?(extra_total_vars = lazy dim_var_set_empty)
      ?(extra_total_rows = lazy row_var_set_empty) ?(extra_total_constrs = lazy [])
      ?(unblocked_dims = dim_var_set_empty) ?(allow_no_glb_default = false) ineqs
      (env : environment) : constraint_ list * _ =
    let env = share_concat_emptiability ~stage ineqs env in
    let env = add_packed_draw_rows env (multi_row_packed_vars_in env (other_jobs @ ineqs)) in
    let deferred_no_glb_default = ref false in
    let no_glb_default =
      if allow_no_glb_default then Allow_no_glb_default
      else Defer_no_glb_default deferred_no_glb_default
    in
    (* A draw closes in a separate pass from its pending comparisons. Include those, and displaced
       caps emitted earlier in this pass, even after the first lookup. *)
    let held_caps =
      lazy
        (ref
           (let init = index_caps other_jobs ~init:(Map.empty (module Row_var)) in
            index_caps ineqs ~init))
    in
    let held_bounds =
      lazy
        (ref
           (let init = index_held_bounds other_jobs ~init:(Map.empty (module Row_var)) in
            index_held_bounds ineqs ~init))
    in
    let remember_caps more =
      if not (List.is_empty more) then (
        let caps = Lazy.force held_caps in
        caps := index_caps more ~init:!caps;
        let bounds = Lazy.force held_bounds in
        bounds := index_held_bounds more ~init:!bounds)
    in
    let sizes, ineqs = List.partition_tf ineqs ~f:(function Dim_size _ -> true | _ -> false) in
    (* gh-ocannl-2677: a unit quotient's broadcast top satisfies a setter's size-only claim on the
       same axis, while a setter's [default] would refuse the top's consequences. So the top claims
       resolve in tiers of their own ([finish_pass]), and what they emit runs through the ordinary
       worklist before a [default] is spent. *)
    let top_sizes, default_sizes =
      List.partition_tf sizes ~f:(function
        | Dim_size { fallback = Fallback_broadcast_top _; _ } -> true
        | _ -> false)
    in
    let sizes = top_sizes @ default_sizes in
    (* gh-ocannl-2156, gh-ocannl-2223: held window and shared-claim concat equations also constrain
       closing order. A window's plain extent waits for the window; against a fixed extent, an open
       kernel waits for the iterator so kernel inference can use it. Recompute after substitution
       each pass, retaining the closing constraints until those equations settle. *)
    let deferred_dims, deferred_kernels =
      if not (is_stage4_up stage) then (dim_var_set_empty, dim_var_set_empty)
      else closing_dim_dependencies ineqs env
    in
    let deferred_dims =
      if is_stage7 stage then Set.union deferred_dims (draw_counter_leaves ineqs env)
      else deferred_dims
    in
    let deferred_dims = Set.diff deferred_dims unblocked_dims in
    let deferred_kernels = Set.diff deferred_kernels unblocked_dims in
    (* gh-ocannl-2370, gh-ocannl-2420, gh-ocannl-2463: the minimum rule must see the totals held in
       either partition and those emitted earlier in this pass. An equality can move a total from a
       row bound (where [counter_sharers] sees it) to the worklist. Substitute with the current
       dimension bindings, since an earlier equality can also rename the counter. *)
    let pass_total_vars = lazy (pending_total_vars ~init:(Lazy.force extra_total_vars) ineqs) in
    let emitted_total_vars = ref dim_var_set_empty in
    let held_totals_cache = ref None in
    let held_totals env =
      match !held_totals_cache with
      | Some (cached_dim_env, vars) when phys_equal cached_dim_env env.dim_env -> vars
      | _ ->
          let vars =
            subst_dim_vars env (Set.union (Lazy.force pass_total_vars) !emitted_total_vars)
          in
          held_totals_cache := Some (env.dim_env, vars);
          vars
    in
    let pass_total_constrs =
      lazy
        (let init = Lazy.force extra_total_constrs in
         pending_total_constrs ~init:(pending_total_constrs ~init other_jobs) ineqs)
    in
    let emitted_total_constrs = ref [] in
    let all_total_constrs_cache = ref None in
    let get_totals () =
      match !all_total_constrs_cache with
      | Some (emitted, all) when phys_equal emitted !emitted_total_constrs -> all
      | _ ->
          let emitted = !emitted_total_constrs in
          let base = Lazy.force pass_total_constrs in
          let all = if List.is_empty emitted then base else emitted @ base in
          all_total_constrs_cache := Some (emitted, all);
          all
    in
    let packed_groups = make_packed_group_lookup ~get_totals in
    let remember_emitted_totals ~source env ineqs =
      let is_same_as_source (r, constr) =
        match source with
        | Rows_constr { r = r0; constr = c0; _ } ->
            equal_row_constraint c0 constr
            && (phys_equal r r0 || equal_row_group (subst_row_group env r0) r)
        | _ -> false
      in
      let emitted_constrs =
        List.filter (pending_total_constrs ineqs) ~f:(Fn.non is_same_as_source)
      in
      if not (List.is_empty emitted_constrs) then
        emitted_total_constrs := emitted_constrs @ !emitted_total_constrs;
      let emitted = pending_total_vars ineqs in
      if not (Set.is_empty emitted) then (
        emitted_total_vars := Set.union !emitted_total_vars emitted;
        (* A retained total can emit itself again. Update a warm cache with the emitted variables so
           an unchanged dimension environment never needs a full rescan. *)
        match !held_totals_cache with
        | Some (cached_dim_env, vars) when phys_equal cached_dim_env env.dim_env ->
            held_totals_cache := Some (cached_dim_env, Set.union vars (subst_dim_vars env emitted))
        | _ -> held_totals_cache := None)
    in
    let resolve_row_vars env ~init rows =
      Set.fold rows ~init ~f:(fun acc u ->
          match (subst_row env (row_of_var u [])).bcast with
          | Row_var u' -> Set.add acc u'
          | Broadcastable -> acc)
    in
    let pass_total_rows = lazy (pending_one_row_totals ~init:(Lazy.force extra_total_rows) ineqs) in
    let emitted_total_rows = ref row_var_set_empty in
    let held_total_rows_cache = ref None in
    let has_pending_total_row env v =
      let rows =
        match !held_total_rows_cache with
        | Some (cached_row_env, rows) when phys_equal cached_row_env env.row_env -> rows
        | _ ->
            let raw = Set.union (Lazy.force pass_total_rows) !emitted_total_rows in
            let rows = resolve_row_vars env ~init:row_var_set_empty raw in
            held_total_rows_cache := Some (env.row_env, rows);
            rows
      in
      Set.mem rows v
    in
    let remember_emitted_total_rows env more =
      let emitted = pending_one_row_totals more in
      if not (Set.is_empty emitted) then (
        emitted_total_rows := Set.union !emitted_total_rows emitted;
        match !held_total_rows_cache with
        | Some (cached_row_env, rows) when phys_equal cached_row_env env.row_env ->
            held_total_rows_cache := Some (cached_row_env, resolve_row_vars env ~init:rows emitted)
        | _ -> held_total_rows_cache := None)
    in
    let replayed_sum = ref false in
    (* Fold function that processes constraint, propagates origin, and handles errors *)
    let f (emitted, env) ineq =
      (match ineq with
      | Dim_size _ when (not (is_stage2_up stage)) && phys_equal ineq (List.hd_exn sizes) ->
          check_held_sizes ~sizes ineqs env
      | _ -> ());
      try
        let before = env in
        let more_ineqs, env =
          process_constraint ~stage ~held_caps ~held_bounds ~packed_groups ~deferred_dims
            ~held_totals ~has_pending_total_row ~no_glb_default ~replayed_sum env ineq
        in
        let env =
          if is_stage2_up stage then remember_counter_source ~before env ineq more_ineqs else env
        in
        if is_stage2_up stage then remember_caps more_ineqs;
        (* A packed parameter can take the full mixed bound at Stage 3. *)
        if is_stage3_up stage then remember_emitted_totals ~source:ineq env more_ineqs;
        if is_stage4_up stage then remember_emitted_total_rows env more_ineqs;
        (more_ineqs @ emitted, env)
      with Shape_error (s, trace) ->
        (* Add the failing constraint to the error trace *)
        let s =
          match ineq with
          | Dim_eq { d1 = Var counter; d2; _ } ->
              Option.value (closed_draw_pair_message env counter d2 s) ~default:s
          | Dim_eq { d1; d2; _ } when is_stage5_up stage ->
              Option.value (unsized_window_pair_message env (d1, d2)) ~default:s
          | _ -> s
        in
        raise @@ Shape_error (s, Constraint_failed ineq :: trace)
    in
    (* At a fixpoint, from Stage2 on, nothing more will solve what an open window left open, and the
       closing stages need its size. One at a time, in that a choice can solve another window
       (gh-ocannl-1968). Stage1 waits: its constraints are still arriving. A window pair with both
       outputs open relates their sizes only once no open tag settles (gh-ocannl-2038). *)
    (* The probe vetting a candidate discards its environment, so its module-level effects go too,
       whatever its verdict; likewise an equation that settles nothing is dropped and stays held
       (gh-ocannl-2129). The probe reads the candidate's own consequences only: vetting against the
       other held constraints as well changed no verdict over held windows, and made four
       consistently refused concatenation systems order-dependent (gh-ocannl-2129's search). *)
    let rec settle_window ~merge_pairs kept = function
      | [] -> None
      | (Dim_eq { d1; d2; origin } as held) :: rest ->
          let fits constrs env =
            let saved = capture_globals () in
            Exn.protect
              ~finally:(fun () -> (Restore.globals [@alert "-session_boundary"]) saved)
              ~f:(fun () ->
                match solve constrs env with _ -> true | exception Shape_error _ -> false)
          in
          let settling = { settled = false; merge_pairs; fits } in
          let saved = capture_globals () in
          let more, env =
            try unify_dim ~settling ~stage origin (d1, d2) env
            with Shape_error (s, trace) ->
              raise @@ Shape_error (s, Constraint_failed held :: trace)
          in
          if settling.settled then Some (List.rev_append kept (more @ rest), env)
          else (
            (Restore.globals [@alert "-session_boundary"]) saved;
            settle_window ~merge_pairs (held :: kept) rest)
      | held :: rest -> settle_window ~merge_pairs (held :: kept) rest
    in
    let pass_env = env in
    let ineqs', env = List.fold ineqs ~init:([], env) ~f in
    let ineqs' = List.rev ineqs' in
    (* These pairs stay in the row for later variable-to-variable propagation. While a sum is still
       open, keep just the first identical pending scalar job per pass. Distinct origins and
       diagnostic payloads stay distinct. *)
    let ineqs' =
      if not !replayed_sum then ineqs'
      else
        let seen = ref [] in
        List.filter ineqs' ~f:(function
          | (Dim_ineq { res = a; opnd = b; _ } | Dim_eq { d1 = a; d2 = b; _ }) as job
            when may_become_pair a b ->
              if List.mem !seen job ~equal:equal_constraint_ then false
              else (
                seen := job :: !seen;
                true)
          | _ -> true)
    in
    let settle () =
      match settle_window ~merge_pairs:false [] ineqs' with
      | Some _ as settled -> settled
      | None -> settle_window ~merge_pairs:true [] ineqs'
    in
    let finish_pass () =
      (* Give held sizes their turn once the ordinary worklist stops changing. A size can select its
         use-site basis before a retry of an arithmetic total would choose a default. *)
      (* gh-ocannl-2677: the top claims go first. The top forces whatever it bounds ([top ⊑ o] only
         by [o] = top), which a [default] spent in the same fold would refuse, so a top claim that
         binds anything returns to the ordinary worklist before the [default] claims are spent.
         Ordinary equations have run by then, so a data flank's basis is already in place. From
         Stage2 the open top claims are decided by a search (gh-ocannl-2787). A branch commits
         bases for some claims, then the rest of the stage solves from there. A refusal of that
         branch's own consequences, before the next decision starts, restores the checkpoint and
         tries the next branch; with every branch refused the first branch's error is raised. A
         refusal after a later decision propagates: the search does not backtrack across
         decisions, so a refusal costs at most one decision's branches. The branches, in order:
         each deduction's eager answer, its factors still open bound as it bound them ([eager]),
         the deduction with the most open factors first; then, where a pending window,
         concatenation or stored bound needs the factors to part, the subsets of one deduction's
         open factors at the top, larger first, split over the factors something pending mentions
         (the rest join every subset). The order reads only what the fixpoint left open, never
         when a total or an equation arrived: ties go to the sorted targets, then the bases.
         A plain unit concat residual waits, so two singleton deductions can choose tops
         in turn (gh-ocannl-3000). A branch still covers only one deduction. The three
         singleton totals in [solved_capture_basis] pin the lack of backtracking across decisions. *)
      let fold_claims env claims =
        let out, env = List.fold claims ~init:([], env) ~f in
        (List.rev out, env)
      in
      (* A branch is the bases it gives its targets, each target once, sorted: the key that orders
         branches and recognizes two that commit the same. [claims] are what it discharges. *)
      let search_tops env open_claims =
        Int.incr decisions;
        let target = function Dim_size { dim; _ } -> subst_dim env dim | _ -> assert false in
        (* Sorted by stamp only to gather each deduction's claims: the branch order below reads the
           targets and bases, and two deductions with the same key commit the same bases. *)
        let deduction = function
          | Dim_size { fallback = Fallback_broadcast_top { deduction; eager; _ }; _ } ->
              (deduction, eager)
          | _ -> assert false
        in
        let deductions =
          List.sort_and_group open_claims ~compare:(fun c1 c2 ->
              Int.compare (fst (deduction c1)) (fst (deduction c2)))
          |> List.map ~f:(fun claims -> (snd (deduction (List.hd_exn claims)), claims))
        in
        let compare_key =
          List.compare (fun (t1, b1) (t2, b2) ->
              match compare_dim t1 t2 with 0 -> String.compare b1 b2 | c -> c)
        in
        let branch claims basis_of =
          let key =
            List.map claims ~f:(fun c -> (target c, basis_of c))
            |> List.dedup_and_sort ~compare:(fun (t1, _) (t2, _) -> compare_dim t1 t2)
          in
          (key, claims)
        in
        let targets claims =
          List.map claims ~f:target |> List.dedup_and_sort ~compare:compare_dim
        in
        (* As the deduction bound them: a closed row's [default] needs one open factor occurrence,
           so a repeated or aliased factor takes the top, as before gh-ocannl-2787. *)
        let eager_branch (eager, claims) =
          let basis =
            match eager with
            | Eager_closed_row when List.length claims = 1 -> default_basis
            | Eager_top | Eager_closed_row -> bcast_if_1
          in
          branch claims (Fn.const basis)
        in
        let by_priority =
          List.map deductions ~f:(fun d -> (eager_branch d, d))
          |> List.stable_sort ~compare:(fun ((k1, _), _) ((k2, _), _) ->
              match Int.compare (List.length k2) (List.length k1) with
              | 0 -> compare_key k1 k2
              | c -> c)
        in
        (* The [k]-element sublists of [xs] (of length [n]) in order; a suffix too short for [k]
           yields nothing without being walked. *)
        let rec combinations k xs n =
          if k = 0 then Sequence.singleton []
          else if k > n then Sequence.empty
          else if k = n then Sequence.singleton xs
          else
            match xs with
            | [] -> Sequence.empty
            | x :: rest ->
                Sequence.append
                  (Sequence.map (combinations (k - 1) rest (n - 1)) ~f:(fun c -> x :: c))
                  (Sequence.of_lazy (lazy (combinations k rest (n - 1))))
        in
        (* A factor that no pending constraint and no stored bound mentions decides nothing in this
           stage: it joins every subset at the top, so only the coupled factors are split. *)
        let mentioned =
          lazy
            (List.fold (ineqs' @ default_sizes) ~init:dim_var_set_empty ~f:(fun acc c ->
                 List.fold
                   (fst (constraint_vars c))
                   ~init:acc
                   ~f:(fun acc u -> Set.union acc (vars_of_dim (subst_dim env (Var u))))))
        in
        let coupled = function
          | Var v -> (
              Set.mem (Lazy.force mentioned) v
              || Option.exists (Map.find env.dims_mentioning v) ~f:(Fn.non Set.is_empty)
              || Option.exists (Map.find env.rows_mentioning_dim v) ~f:(Fn.non Set.is_empty)
              ||
              match find_dim env.dim_env v with
              | Some (Bounds_dim { glb; opnd; res; _ }) ->
                  Option.is_some glb || not (List.is_empty opnd && List.is_empty res)
              | Some (Solved_dim _) | None -> false)
          | Dim _ | Sym _ | Affine _ | Window_pair_offset _ | Concat _ -> true
        in
        let subsets (_, claims) =
          let split, free = List.partition_tf (targets claims) ~f:coupled in
          Sequence.concat_map
            (Sequence.range ~stride:(-1) ~stop:`inclusive (List.length split) 0)
            ~f:(fun k ->
              Sequence.filter_map
                (combinations k split (List.length split))
                ~f:(fun chosen ->
                  let chosen = chosen @ free in
                  Option.some_if (not (List.is_empty chosen))
                  @@ branch
                       (List.filter claims ~f:(fun c -> List.mem chosen (target c) ~equal:equal_dim))
                       (Fn.const bcast_if_1)))
        in
        let branches =
          Sequence.append
            (Sequence.of_list (List.map by_priority ~f:fst))
            (Sequence.concat_map (Sequence.of_list by_priority) ~f:(fun (_, d) -> subsets d))
        in
        let checkpoint = capture_globals () in
        let commit env (key, claims) =
          List.fold key ~init:([], env) ~f:(fun (acc, env) (dim, basis) ->
              let claim = List.find_exn claims ~f:(fun c -> equal_dim (target c) dim) in
              match claim with
              | Dim_size
                  { size; fallback = Fallback_broadcast_top { site = Site site; _ }; origin; _ } ->
                  f (acc, env) (Dim_eq { d1 = dim; d2 = get_dim ~d:size ~basis ~site (); origin })
              | claim -> f (acc, env) claim)
        in
        let rec search tried first_error branches =
          match Sequence.next branches with
          | None ->
              let error, backtrace = Option.value_exn first_error in
              (Restore.globals [@alert "-session_boundary"]) checkpoint;
              Stdlib.Printexc.raise_with_backtrace error backtrace
          | Some ((key, _), rest)
            when List.mem tried key ~equal:(fun k1 k2 -> compare_key k1 k2 = 0) ->
              search tried first_error rest
          | Some (((key, claims) as branch), rest) -> (
              let started = !decisions in
              let others =
                List.filter top_sizes ~f:(fun c -> not (List.mem claims c ~equal:phys_equal))
              in
              match
                let out, env' = commit env branch in
                solve ~other_jobs ~extra_total_vars ~extra_total_rows ~extra_total_constrs
                  ~unblocked_dims
                  (ineqs' @ List.rev out @ others @ default_sizes)
                  env'
              with
              | result -> result
              | exception (Shape_error _ as error) when !decisions = started ->
                  let backtrace = Stdlib.Printexc.get_raw_backtrace () in
                  (Restore.globals [@alert "-session_boundary"]) checkpoint;
                  search (key :: tried)
                    (Some (Option.value first_error ~default:(error, backtrace)))
                    rest)
        in
        search [] None branches
      in
      let spend_top env =
        if not (is_stage2_up stage) then
          let out, env' = fold_claims env top_sizes in
          if List.equal equal_constraint_up_to_origin out top_sizes then `Unchanged (out, env')
          else `Changed (out, env')
        else if List.is_empty top_sizes then `Unchanged (top_sizes, env)
        else
          (* A claim an ordinary equation already sized is satisfied: it leaves without a search. *)
          let satisfied = function
            | Dim_size { dim; size; _ } -> (
                match subst_dim env dim with Dim { d; _ } -> d = size | _ -> false)
            | _ -> false
          in
          (* A claim, a quotient's or a setter's, that an ordinary equation solved to another size
             refuses here, before the next decision starts, so the branch whose consequence solved
             it is the one retried. An open setter still waits for the top claims. *)
          List.iter (top_sizes @ default_sizes) ~f:(function
            | Dim_size { dim; size; _ } as claim -> (
                match subst_dim env dim with
                | Dim { d; _ } when d <> size ->
                    ignore (f ([], env) claim : constraint_ list * environment)
                | _ -> ())
            | _ -> ());
          let open_claims = List.filter top_sizes ~f:(Fn.non satisfied) in
          if List.is_empty open_claims then `Changed ([], env)
          else `Solved (search_tops env open_claims)
      in
      match spend_top env with
      | `Solved result -> result
      | `Changed (top_sizes', top_env) ->
          solve ~other_jobs ~extra_total_vars ~extra_total_rows ~extra_total_constrs ~unblocked_dims
            (ineqs' @ top_sizes' @ default_sizes)
            top_env
      | `Unchanged (top_sizes', top_env) -> (
          let sizes', sized_env = List.fold default_sizes ~init:([], top_env) ~f in
          let sizes' = top_sizes' @ List.rev sizes' in
          (* An unchanged constraint can still gain information from a binding solved later in the
             pass. Retry it before spending any window or closing choice. *)
          if
            (not (List.equal equal_constraint_up_to_origin sizes' sizes))
            || ((not (List.is_empty ineqs')) && not (bindings_unchanged pass_env sized_env))
          then
            solve ~other_jobs ~extra_total_vars ~extra_total_rows ~extra_total_constrs
              ~unblocked_dims (ineqs' @ sizes') sized_env
          else if !deferred_no_glb_default then
            (* gh-ocannl-2949: ordinary worklist passes, top claims, and held default sizes have
               settled, so every queued bound has updated the real GLB (or stayed held as an
               unresolved variable bound, gh-ocannl-2180). Release row defaults for one pass before
               speculative window settling; any emitted [Row_eq] returns to the normal closed gate
               so newly arising defaults earn their own quiescent pass, and if nothing changes the
               open gate leaves [deferred_no_glb_default] false and terminates. *)
            solve ~other_jobs ~extra_total_vars ~extra_total_rows ~extra_total_constrs
              ~unblocked_dims ~allow_no_glb_default:true (ineqs' @ sizes') sized_env
          else
            match if is_stage2_up stage then settle () else None with
            | Some (ineqs', env) ->
                solve ~other_jobs ~extra_total_vars ~extra_total_rows ~extra_total_constrs
                  ~unblocked_dims (ineqs' @ sizes) env
            | None -> (
                (* Only at the final fixpoint, when nothing else can close, let one waiting
                   dimension use ordinary closing and retry. Prefer a kernel, but a cycle with no
                   fixed extent has only first-arm dependencies. Keep the choice even if it emits no
                   guess. *)
                let next_guess =
                  if not (is_stage7 stage) then None
                  else
                    match Set.min_elt deferred_kernels with
                    | Some _ as kernel -> kernel
                    | None -> Set.min_elt deferred_dims
                in
                match next_guess with
                | Some dim ->
                    solve ~other_jobs ~extra_total_vars ~extra_total_rows ~extra_total_constrs
                      ~unblocked_dims:(Set.add unblocked_dims dim) (ineqs' @ sizes) env
                | None -> (ineqs' @ sizes, env)))
    in
    if List.is_empty ineqs' || List.equal equal_constraint_up_to_origin ineqs' ineqs then
      finish_pass ()
    else
      solve ~other_jobs ~extra_total_vars ~extra_total_rows ~extra_total_constrs ~unblocked_dims
        (ineqs' @ sizes) env
  in
  (* gh-ocannl-1961: what closes a draw's rows reads the environment, which mid-pass lies: a solved
     bound has left its operands' [res] while the [Row_ineq] carrying it is still in the list. So
     from the stage the draw arms start, a draw runs only once everything else has settled. *)
  (* gh-ocannl-2244: from stage 6a a packed draw's row closes to its GLB ([process_shape_row]), which
     reads the environment the same way: it waits for the rest to settle too. Closed first, a draw
     whose row a pending equation still relates to its own bound took a GLB that equation refutes
     (the statistic of [row_closure_guess]'s refuted GLB took the whole spatial row). Every packed
     draw's row waits, not only one that arm will close: whichever arm closes it reads the
     environment, and waiting changes no closing, only its order. *)
  let is_draw_row env ~pending_range_rows = function
    | Shape_row (r, _) when is_stage6_up stage -> (
        match (subst_row env r).bcast with
        | Row_var v -> (
            Set.mem pending_range_rows v
            ||
            match find_row env.row_env v with
            | Some (Bounds_row { constr; _ }) -> is_packed_draw_row env v constr
            | _ -> false)
        | Broadcastable -> false)
    | _ -> false
  in
  let rec draws_at_quiescence ineqs env =
    let pending_range_rows =
      Set.fold (pending_multi_row_range_vars ineqs) ~init:row_var_set_empty ~f:(fun acc u ->
          match (subst_row env (row_of_var u [])).bcast with
          | Row_var u' -> Set.add acc u'
          | Broadcastable -> acc)
    in
    let draws, others =
      List.partition_tf ineqs ~f:(fun c ->
          is_draw_total env c || is_draw_row env ~pending_range_rows c)
    in
    let others, env =
      solve
        ~extra_total_vars:(lazy (pending_total_vars draws))
        ~extra_total_rows:(lazy (pending_one_row_totals draws))
        ~extra_total_constrs:(lazy (pending_total_constrs draws))
        others env
    in
    let draws', env =
      solve ~other_jobs:others
        ~extra_total_vars:(lazy (pending_total_vars others))
        ~extra_total_rows:(lazy (pending_one_row_totals others))
        draws env
    in
    if not (List.equal equal_constraint_up_to_origin draws' draws) then
      draws_at_quiescence (others @ draws') env
    else
      match
        if equal_stage stage Stage6a then close_packed_glb_remainders ~stage others draws env
        else []
      with
      | [] -> (others @ draws, env)
      | closings -> draws_at_quiescence (closings @ others @ draws) env
  in
  match stage with
  | Stage5 | Stage6a | Stage6b -> draws_at_quiescence ineqs env
  | _ -> solve ineqs env

(* The bound on a closing's runs: a store whose choices it does not settle in this many is refused
   with the first run's error. *)
let max_closing_attempts = 32

(* gh-ocannl-2154: the closing stages as one search over the balanced-flank trials' overlaps (see
   [trial_floors]). The first run is [solve_inequalities] over [stages] with no floors: today's
   solver, so a store it accepts returns from it unchanged. When a run raises a [Shape_error], the
   last trial on its path that committed an overlap short of the principal one is the choice to
   revise: the next run pins every earlier trial to the overlap it committed (so the runs agree up
   to that trial, fresh ids aside) and starts that trial one overlap larger. The vectors of
   committed overlaps increase lexicographically, each trial has finitely many and each run
   terminates, so the search is finite; [max_closing_attempts] bounds it as well. When no choice is
   left, or the bound is reached, the first run's error is raised, so a refused store keeps its
   message. Only a [Shape_error] rejects a run. Between runs, and before raising after a replay, the
   module-level inference sets are put back as they were before the first run. The search vets an
   overlap against what these stages derive after it, not against a later refusal
   ([Shape.refuse_unsolved], lowering), and only the balanced-flank trial is a choice: closing to a
   GLB, the empty close, window settling and [merge_by_equality] are not revisited. A refused run
   still mints fresh ids (they only move forward), so after a replay the ids the session prints
   later differ from a run that needed none; the error a refused store raises is the first run's. *)
let solve_closing_stages ~(stages : stage list) (ineqs : constraint_ list) env :
    constraint_ list * environment =
  let saved_floors = !trial_floors and saved_count = !trial_count and saved_log = !trial_log in
  let globals = capture_globals () in
  let run floors =
    trial_floors := floors;
    trial_count := 0;
    trial_log := Map.empty (module Int);
    List.fold stages ~init:(ineqs, env) ~f:(fun (ineqs, env) stage ->
        solve_inequalities ~stage ineqs env)
  in
  let next_floors () =
    (* The log's entries in index order: the path's trials, with what each committed. *)
    let path = Map.to_alist !trial_log in
    match List.rev path |> List.drop_while ~f:(fun (_, (k, s)) -> k >= s) with
    | [] -> None
    | (last, (k, _)) :: earlier ->
        Some
          (List.fold earlier
             ~init:(Map.singleton (module Int) last (k + 1))
             ~f:(fun floors (i, (k, _)) -> Map.set floors ~key:i ~data:k))
  in
  let rec search attempt floors first_error =
    match run floors with
    | result -> result
    | exception (Shape_error _ as error) -> (
        let backtrace = Stdlib.Printexc.get_raw_backtrace () in
        let first = Option.value first_error ~default:(error, backtrace) in
        match next_floors () with
        | Some floors when attempt < max_closing_attempts ->
            (Restore.globals [@alert "-session_boundary"]) globals;
            Int.incr trial_replay_count;
            search (attempt + 1) floors (Some first)
        | _ ->
            if attempt > 1 then (Restore.globals [@alert "-session_boundary"]) globals;
            let error, backtrace = first in
            Stdlib.Printexc.raise_with_backtrace error backtrace)
    | exception error ->
        if attempt > 1 then (Restore.globals [@alert "-session_boundary"]) globals;
        raise error
  in
  Exn.protect
    ~f:(fun () -> search 1 (Map.empty (module Int)) None)
    ~finally:(fun () ->
      trial_floors := saved_floors;
      trial_count := saved_count;
      trial_log := saved_log)

let rec row_to_bases env =
  let rec f = function
    (* Basis is total: return the actual tag (including [default] and [bcast_if_1]) so the
       provenance split is visible to callers. *)
    | Dim { basis = b; _ } -> b
    | Sym { sym_basis = b; _ } -> b
    | Var v -> (
        match find_dim env.dim_env v with
        | None | Some (Bounds_dim _) -> Option.value v.name ~default:""
        | Some (Solved_dim dim) -> f dim)
    | Affine _ | Window_pair_offset _ -> ""
    | Concat dims -> List.map dims ~f |> String.concat ~sep:"^"
  in
  function
  | { beg_dims; dims; bcast = Row_var v; prov } -> (
      match find_row env.row_env v with
      | None | Some (Bounds_row _) -> Array.of_list_map (beg_dims @ dims) ~f
      | Some (Solved_row { beg_dims = beg_dims2; dims = dims2; bcast; _ }) ->
          row_to_bases env { beg_dims = beg_dims @ beg_dims2; dims = dims2 @ dims; bcast; prov })
  | { beg_dims; dims; bcast = Broadcastable; prov = _ } -> Array.of_list_map (beg_dims @ dims) ~f

(* Projection inference is [Row_proj], over this module: it reads a solved environment. *)

let fresh_row_proj r =
  let rec fresh_dim = function
    | Dim sd -> Dim { sd with proj_id = Some (Proj_id.fresh ()) }
    | Sym s -> Sym { s with sym_proj_id = Some (Proj_id.fresh ()) }
    | Var _ as d -> d
    | Affine { stride; over; conv; stride_offset } ->
        let conv =
          Option.map conv ~f:(fun { dilation; kernel; use_padding } ->
              { dilation; kernel = fresh_dim kernel; use_padding })
        in
        Affine { stride; over = fresh_dim over; conv; stride_offset }
    | Concat dims -> Concat (List.map dims ~f:fresh_dim)
    | Window_pair_offset { stride; over; span } ->
        Window_pair_offset { stride; over = fresh_dim over; span }
  in
  { r with beg_dims = List.map r.beg_dims ~f:fresh_dim; dims = List.map r.dims ~f:fresh_dim }

module For_testing = struct
  let default_dim_with_proj_id ~d ~proj_id =
    Dim
      {
        d;
        basis = default_basis;
        proj_id = Some (Proj_id.For_testing.literal proj_id);
        site = None;
      }
end
