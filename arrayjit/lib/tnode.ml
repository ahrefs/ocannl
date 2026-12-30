open Base
module Lazy = Utils.Lazy
module Nd = Ndarray

(* An error in this file, whatever the build's flags say: outside {!Create}, nothing here may reach
   a creator, so no other exported value can create a node without the alert. `@` and not `++`:
   after the root dune's `-alert -frontend_unrecorded`, `++` reports nothing once a file holds a
   waiver. *)
[@@@alert "@frontend_unrecorded"]

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_TNODE=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_TNODE"]

type decision = Virtual | Local | On_device [@@deriving sexp_of, compare, equal]

type request = Observe | Materialize | Inline | Footprint | Require_virtual
[@@deriving sexp, compare, equal]

let request_to_string = function
  | Observe -> "observe"
  | Materialize -> "materialize"
  | Inline -> "inline"
  | Footprint -> "footprint"
  | Require_virtual -> "require_virtual"

let requests_phrase requests =
  let pairs = List.map requests ~f:(fun r -> "(tn, " ^ Sexp.to_string (sexp_of_request r) ^ ")") in
  "~requests:[ " ^ String.concat ~sep:"; " pairs ^ " ]"

module Search_request = struct
  type t = Materialize | Inline | Footprint [@@deriving sexp, compare, equal]

  let to_request = function
    | Materialize -> (Materialize : request)
    | Inline -> Inline
    | Footprint -> Footprint

  let to_string = function
    | Materialize -> "materialize"
    | Inline -> "inline"
    | Footprint -> "footprint"
end

type seed_proposal = [ `Never_virtual | `Local ] [@@deriving sexp, compare, equal]
type hard_request = Hard_materialize | Hard_virtual [@@deriving sexp, compare, equal]
type soft_preference = Pref_inline | Pref_footprint [@@deriving sexp, compare, equal]

type node_requests = { observe : bool; hard : hard_request option; soft : soft_preference option }
[@@deriving sexp, compare, equal]

type memory_mode = Effectively_constant | Virtual | Never_virtual | Local | On_device
[@@deriving sexp_of, equal]

type capture_rejection =
  | Lhs_idcs_differ
  | Index_not_groundable
  | Sibling_escaping_write_index
  | Staged_compilation
  | Sibling_escaping_read_index
  | Escaping_index_symbol
  | Already_non_virtual
  | No_setter
  | Declare_local
  | Affine_not_injective
  | Concat_index
  | Workgroup_barrier
  | Guarded_computation
  | Tile_mma
  | Dynamic_write
  | Enclosing_repetition_loop
  | Scan_recurrence
  | Capture_reads_merge
  | Capture_reads_local
  | Capture_read_uninlinable
  | Capture_cyclic_replay
  | Capture_mid_write_read
[@@deriving equal, enumerate]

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
[@@deriving equal, enumerate]

type rejection = At_capture of capture_rejection | At_instantiation of instantiation_rejection
[@@deriving equal, enumerate]

let capture_rejection_to_string = function
  | Lhs_idcs_differ -> "4:lhs-idcs-differ"
  | Index_not_groundable -> "5:index-not-groundable"
  | Sibling_escaping_write_index -> "7:sibling-escaping-write-index"
  | Staged_compilation -> "8:staged-compilation"
  | Sibling_escaping_read_index -> "9:sibling-escaping-read-index"
  | Escaping_index_symbol -> "10:escaping-index-symbol"
  | Already_non_virtual -> "11:already-non-virtual"
  | No_setter -> "12:no-setter"
  | Declare_local -> "19:declare-local"
  | Affine_not_injective -> "51:affine-not-injective"
  | Concat_index -> "52:concat-index"
  | Workgroup_barrier -> "141:workgroup-barrier"
  | Guarded_computation -> "142:guarded-computation"
  | Tile_mma -> "143:tile-mma"
  | Dynamic_write -> "144:dynamic-write"
  | Enclosing_repetition_loop -> "147:enclosing-repetition-loop"
  | Scan_recurrence -> "148:scan-recurrence"
  | Capture_reads_merge -> "154:capture-reads-merge"
  | Capture_reads_local -> "155:capture-reads-local"
  | Capture_read_uninlinable -> "156:capture-read-uninlinable"
  | Capture_cyclic_replay -> "164:capture-cyclic-replay"
  | Capture_mid_write_read -> "165:capture-mid-write-read"

let instantiation_rejection_to_string = function
  | Call_site_index_mismatch -> "13:call-site-index-mismatch"
  | Empty_inlined_body -> "14:empty-inlined-body"
  | Vector_setter_unsupported -> "140:vector-setter-unsupported"
  | Lane_extract_layout -> "145:lane-extract-layout"
  | Lane_extract_counter -> "146:lane-extract-counter"
  | Scan_at_inline -> "149:scan-at-inline"
  | Guard_fallback_unproven -> "157:guard-fallback-unproven"
  | Accumulation_without_init -> "158:accumulation-without-init"
  | Guard_bound_overflow -> "166:guard-bound-overflow"

let rejection_to_string = function
  | At_capture code -> capture_rejection_to_string code
  | At_instantiation code -> instantiation_rejection_to_string code

let sexp_of_rejection code = Sexp.Atom (rejection_to_string code)

type provenance =
  | Visit_cap
  | Inline_reduction_cap
  | Inline_fanin_cap
  | Observed_reader_reads_local
  | Read_before_write
  | Scope_local
  | Surviving_read
  | Rejected of rejection
  | Site of string
  | Refined of provenance * provenance
[@@deriving sexp_of, equal]

(* A rejection keeps the spelling it had as a [Site]: the price memo's key and dumped placements
   hold this s-expression. *)
let sexp_of_provenance p =
  let rec respelled = function
    | Rejected code -> Site (rejection_to_string code)
    | Refined (prior, refinement) -> Refined (respelled prior, respelled refinement)
    | ( Visit_cap | Inline_reduction_cap | Inline_fanin_cap | Observed_reader_reads_local
      | Read_before_write | Scope_local | Surviving_read | Site _ ) as p ->
        p
  in
  sexp_of_provenance (respelled p)

let rec provenance_to_string = function
  | Visit_cap -> "1:visit-cap"
  | Inline_reduction_cap -> "39:inline-reduction-cap"
  | Inline_fanin_cap -> "41:inline-fanin-cap"
  | Observed_reader_reads_local -> "161:observed-reader-reads-local"
  | Read_before_write -> "36:read-before-write"
  | Scope_local -> "16:scope-local"
  | Surviving_read -> "17:surviving-read"
  | Rejected code -> rejection_to_string code
  | Site s -> s
  | Refined (prior, refinement) ->
      provenance_to_string prior ^ " -> " ^ provenance_to_string refinement

let rec leading_provenance = function
  | Refined (prior, _) -> leading_provenance prior
  | ( Visit_cap | Inline_reduction_cap | Inline_fanin_cap | Observed_reader_reads_local
    | Read_before_write | Scope_local | Surviving_read | Rejected _ | Site _ ) as p ->
      p

type minted_role =
  | Minted_virtual
  | Minted_local
  | Minted_scratch
  | Minted_device
  | Minted_packed_constant
[@@deriving sexp_of, equal]

type kind =
  | Computed
  | Literal_constant of { persistent : bool }
  | Host_data of { mutable_ : bool }
  | Parameter
  | Minted of { role : minted_role; by : provenance }
[@@deriving sexp_of, equal]

module Kind_cell = struct
  type t = { mutable kind : kind; mutable sealed : bool }

  let make ~frontend kind =
    { kind; sealed = ((not frontend) || match kind with Minted _ -> true | _ -> false) }

  let get t = t.kind
  let sexp_of_t t = sexp_of_kind t.kind
  let seal t = t.sealed <- true
  let check_open ~name t = if t.sealed then invalid_arg ("Tnode: kind already fixed for " ^ name ())

  let promote_to_parameter ~name t =
    check_open ~name t;
    t.kind <- Parameter

  (* A snapshot cannot undo closure. The frontend checks the checkpoint epoch, but raw clients can
     also call restore_open directly. *)
  let restore ~name t kind =
    check_open ~name t;
    t.kind <- kind
end

type delayed_prec = Default of Ops.prec | Inferred of Ops.prec Lazy.t | Specified of Ops.prec
[@@deriving sexp_of]

(* Session hook installed by the tensor frontend (gh-ocannl-1624), like [session_gate] below: called
   once per write that changes a node's delayed precision, so the frontend counts it as a session
   mutation. Direct low-level use with no frontend session sees the no-op default. *)
let prec_write_hook : (unit -> unit) ref = ref (fun () -> ())
let set_prec_write_hook f = prec_write_hook := f

module Prec_cell : sig
  type t [@@deriving sexp_of]

  val make : ?stated:Ops.prec option Lazy.t -> delayed_prec -> t
  val get : t -> delayed_prec
  val stated : t -> Ops.prec option
  val storage : t -> Ops.prec Lazy.t
  val update_prec : ?only_if:(Ops.prec -> bool) -> name:(unit -> string) -> t -> Ops.prec -> unit

  val update_infer_prec :
    ?only_if:(Ops.prec -> bool) -> name:(unit -> string) -> t -> Ops.prec Lazy.t -> unit

  val follow : ?only_if:(Ops.prec -> bool) -> name:(unit -> string) -> t -> Ops.prec Lazy.t -> unit
  val follow_if_free : name:(unit -> string) -> t -> Ops.prec Lazy.t -> unit
  val bottom_up : t -> Ops.prec

  type snapshot

  val snapshot : t -> snapshot
  val restore : snapshot -> unit
  val settling_began_since : snapshot -> bool
  val snapshot_changed : snapshot -> bool
end = struct
  (* [settling] is set as forcing [storage] (or [unlinked], in [bottom_up]) begins, before the value
     is read: [Lazy.is_val] alone would miss a force that raised, whose lazy is memoized all the
     same. *)
  type t = {
    mutable value : delayed_prec;
    storage : Ops.prec Lazy.t;
    mutable settling : bool;
    mutable unlinked : Ops.prec Lazy.t option;
        (** Set by [follow]: the precision the cell held before its first such link. *)
    stated_by_operands : Ops.prec option Lazy.t option;
        (** [make]'s [stated]: memoized when first forced, which happens only as a node in its cone
            settles, and at the latest when this cell settles. *)
  }

  let sexp_of_t { value; storage = _; settling = _; unlinked = _; stated_by_operands = _ } =
    sexp_of_delayed_prec value

  let make ?stated value =
    let rec cell =
      {
        value;
        storage =
          lazy
            (cell.settling <- true;
             let prec =
               match cell.value with Default prec | Specified prec | Inferred (lazy prec) -> prec
             in
             (* Settle what the operands state too, so the lazy drops its operand precision cells: a
                settled node must not keep otherwise-dead ancestors alive (gh-ocannl-2028). *)
             Option.iter stated ~f:(fun l -> ignore (Lazy.force l : Ops.prec option));
             prec);
        settling = false;
        unlinked = None;
        stated_by_operands = stated;
      }
    in
    cell

  let get { value; storage = _; settling = _; unlinked = _; stated_by_operands = _ } = value
  let storage { value = _; storage; settling = _; unlinked = _; stated_by_operands = _ } = storage

  let stated cell =
    match cell.value with
    | Specified prec -> Some prec
    | Default _ | Inferred _ -> Option.bind cell.stated_by_operands ~f:Lazy.force

  let set cell value =
    !prec_write_hook ();
    cell.value <- value

  let passes only_if cell =
    match only_if with
    | None -> true
    | Some cond -> (
        match cell.value with
        | Specified old_prec -> cond old_prec
        | Default old_prec -> cond old_prec
        | Inferred old_prec when Lazy.is_val old_prec -> cond @@ Lazy.force old_prec
        | _ -> true)

  let update_prec ?only_if ~name cell prec =
    let settled = cell.storage in
    if passes only_if cell then
      if Lazy.is_val settled then (
        if not @@ Ops.equal_prec (Lazy.force settled) prec then
          raise
          @@ Utils.User_error
               (String.concat
                  [
                    "Tnode.update_prec: setting precision ";
                    Ops.prec_string prec;
                    " for ";
                    name ();
                    " but the settled precision is ";
                    Ops.prec_string (Lazy.force settled);
                  ]))
      else
        match (cell.value, only_if) with
        | Specified old_prec, _ when not @@ Ops.equal_prec old_prec prec ->
            raise
            @@ Utils.User_error
                 (String.concat
                    [
                      "Tnode.update_prec: setting precision ";
                      Ops.prec_string prec;
                      " for ";
                      name ();
                      ", but the precision is already set to ";
                      Ops.prec_string (Lazy.force settled);
                    ])
        | Specified _, _ -> () (* The precision it already holds: no write. *)
        | Inferred old_prec, Some cond ->
            set cell
              (Inferred
                 (lazy
                   (let old = Lazy.force old_prec in
                    if cond old then prec else old)))
        | Default old_prec, Some cond -> if cond old_prec then set cell (Specified prec)
        | _ -> set cell (Specified prec)

  let update_infer_prec ?only_if ~name cell delayed_prec =
    if passes only_if cell then
      match (cell.value, only_if) with
      | Specified _, _ ->
          (* User-specified precision has higher priority, so this link changes nothing, and it
             cannot contradict a read of it either: a settled [Specified] cell is no refusal. *)
          ()
      | _ when Lazy.is_val cell.storage ->
          raise
          @@ Utils.User_error
               (String.concat
                  [
                    "Tnode.update_infer_prec: cannot update precision for ";
                    name ();
                    " because it has already been forced";
                  ])
      | Default old_prec, Some cond -> if cond old_prec then set cell (Inferred delayed_prec)
      | Default _, None -> set cell (Inferred delayed_prec)
      | Inferred old_prec, Some cond ->
          set cell
            (Inferred
               (lazy
                 (let old = Lazy.force old_prec in
                  if cond old then Ops.promote_prec old (Lazy.force delayed_prec) else old)))
      | Inferred old_prec, None ->
          set cell
            (Inferred (lazy (Ops.promote_prec (Lazy.force old_prec) (Lazy.force delayed_prec))))

  let follow ?only_if ~name cell delayed_prec =
    let before = cell.value in
    update_infer_prec ?only_if ~name cell delayed_prec;
    if Option.is_none cell.unlinked && not (phys_equal cell.value before) then
      cell.unlinked <-
        Some
          (match before with Default prec | Specified prec -> lazy prec | Inferred prec -> prec)

  let follow_if_free ~name cell link =
    let own =
      match cell.value with Default prec | Specified prec -> lazy prec | Inferred prec -> prec
    in
    follow ~only_if:Ops.is_float ~name cell
      (lazy
        (let target = Lazy.force link in
         if Ops.is_float target && Option.is_none (stated cell) then target else Lazy.force own))

  let bottom_up cell =
    match (cell.value, cell.unlinked) with
    | (Default _ | Inferred _), Some unlinked ->
        (* Memoized like a force of [storage], so no rewind resets it either. *)
        cell.settling <- true;
        Lazy.force unlinked
    | _ -> Lazy.force cell.storage

  type snapshot = {
    snap_cell : t;
    snap_value : delayed_prec;
    snap_settling : bool;
    snap_unlinked : Ops.prec Lazy.t option;
  }

  let snapshot ({ value; storage = _; settling; unlinked; stated_by_operands = _ } as cell) =
    { snap_cell = cell; snap_value = value; snap_settling = settling; snap_unlinked = unlinked }

  let restore { snap_cell; snap_value; snap_settling = _; snap_unlinked } =
    snap_cell.unlinked <- snap_unlinked;
    if not (phys_equal snap_cell.value snap_value) then set snap_cell snap_value

  let settling_began_since { snap_cell; snap_value = _; snap_settling; snap_unlinked = _ } =
    snap_cell.settling && not snap_settling

  let snapshot_changed { snap_cell; snap_value; snap_settling = _; snap_unlinked = _ } =
    not (phys_equal snap_cell.value snap_value)
end

type bounds_state = Bounds_unknown | Bounds_proposed of Interval.t | Bounds_settled of Interval.t
[@@deriving sexp_of]

let default_namespace = "ocannl"

let validate_namespace ns =
  let ok_first c = Char.is_alpha c || Char.equal c '_' in
  let ok c = Char.is_alphanum c || Char.equal c '_' in
  if String.is_empty ns || not (ok_first ns.[0] && String.for_all ns ~f:ok) then
    invalid_arg
      [%string "Tnode: invalid namespace %{String.escaped ns}: must match [A-Za-z_][A-Za-z0-9_]*"]

(* The ambient namespace stamped on newly created tnodes. Only [Tensor.unsafe_reinitialize
   ~namespace] is meant to change it (via [set_current_namespace]); explicitly-namespaced creation
   ([Persistence.load ~prefix_namespace], schedule-internal tile nodes) bypasses it. *)
let current_namespace = ref default_namespace

let set_current_namespace ns =
  validate_namespace ns;
  current_namespace := ns

let get_current_namespace () = !current_namespace

module Label = struct
  type t = string list [@@deriving sexp_of]

  let empty = []
  let of_string s = [ s ]
  let of_list l = l
  let cons s l = s :: l
  let append = ( @ )
  let concat = List.concat
  let pp ?(sep = "_") fmt l = Stdlib.Format.pp_print_string fmt (String.concat ~sep l)
end

module Namespace = struct
  type t = string [@@deriving sexp_of]

  let pp = Stdlib.Format.pp_print_string
end

module Debug_name = struct
  type t = string [@@deriving sexp_of]

  let pp = Stdlib.Format.pp_print_string
  let output = Stdlib.Out_channel.output_string
end

module Padding = struct
  type t = Ops.axis_padding array [@@deriving sexp_of]

  let of_array margins : t = Array.copy margins
  let to_array (margins : t) = Array.copy margins
end

type t = {
  storage_prec : Ops.prec Lazy.t;
  dims : Indexing.Dims.t Lazy.t;
  padding : (Padding.t * float) option Lazy.t;
  precision_from_data : (bool[@sexp_drop_if fun _ -> true]);
  layout_at_creation : (bool[@sexp_drop_if fun _ -> true]);
  id : int;
  namespace : (Namespace.t[@sexp_drop_if String.equal default_namespace]);
  uid : (int[@sexp_drop_if fun _ -> true]);
  label : Label.t;
  delayed_prec_unsafe : Prec_cell.t;
  mutable bounds : bounds_state;
  kind_cell : Kind_cell.t;
  zero_valid : (bool[@sexp_drop_if not]);
  slice_of : ((t * Indexing.static_symbol) option[@sexp.opaque]);
  mutable code_name : Debug_name.t option;
}
[@@deriving sexp_of]

let compare a1 a2 = compare_int a1.uid a2.uid

(* Session hooks installed by the tensor frontend (gh-ocannl-1301), so the context API can refuse
   work the frontend no longer stands behind without arrayjit depending on it. [session_gate] runs
   before every compile (it raises while the frontend's inference session is inconsistent);
   [validity_check], when installed, raises on a node the frontend discarded, and is applied to
   every node a compiled program references and to host transfers. Direct low-level use with no
   frontend session sees the no-op defaults. *)
let session_gate : (unit -> unit) ref = ref (fun () -> ())
let validity_check : (t -> unit) option ref = ref None
let set_session_gate f = session_gate := f
let run_session_gate () = !session_gate ()
let set_validity_check check = validity_check := check
let get_validity_check () = !validity_check
let check_valid tn = Option.iter !validity_check ~f:(fun check -> check tn)
let int32_max = 2147483647

(* Exact element count of [dims] in [[0, hi]] (default: [[0, Int.max_value]]). Every individual
   dimension must lie in [[0, hi]] even when another dimension is 0, so a 0-extent axis never hides
   a negative or out-of-range peer axis; once every axis is in range, any 0 axis makes the product 0
   regardless of axis order. *)
let checked_numel_list ?(hi = Int.max_value) dims : int option =
  if List.exists dims ~f:(fun d -> Option.is_none (Indexing.Checked.Int.in_range ~lo:0 ~hi d)) then
    None
  else if List.exists dims ~f:(fun d -> d = 0) then Some 0
  else Indexing.Checked.Int.product ~lo:0 ~hi dims

let checked_numel ?hi dims = checked_numel_list ?hi (Indexing.Dims.to_list dims)

let num_elems tn =
  let dims = Lazy.force tn.dims in
  match checked_numel dims with
  | Some n -> n
  | None ->
      invalid_arg
        (Printf.sprintf "Tnode.num_elems: element count for dims %s overflows int or is negative"
           (Indexing.Dims.to_string dims))

let dims_array tn = Indexing.Dims.to_array (Lazy.force tn.dims)

let dims_without_padding tn =
  match Lazy.force tn.padding with
  | None -> dims_array tn
  | Some (padding, _) ->
      let dims = Lazy.force tn.dims in
      Indexing.Dims.map2_exn dims padding ~f:(fun dim { left; right } -> dim - left - right)

let get_padding tn =
  Option.map (Lazy.force tn.padding) ~f:(fun (margins, neutral) ->
      (Padding.to_array margins, neutral))

let ndarray_backed tn = tn.precision_from_data

(* The "n" prefix of numeric idents, qualified by the namespace when non-default: [n42] vs
   [snap1__n42]. Namespace validation guarantees the result is a legal C-family identifier. *)
let ident_prefix namespace =
  if String.equal namespace default_namespace then "n" else namespace ^ "__n"

let id tn = ident_prefix tn.namespace ^ Int.to_string tn.id

let in_id_ident_namespace name =
  let numbered pos =
    let len = String.length name in
    pos < len
    && Char.equal name.[pos] 'n'
    &&
    let stop = ref (pos + 1) in
    while !stop < len && Char.is_digit name.[!stop] do
      Int.incr stop
    done;
    !stop > pos + 1 && (!stop = len || Char.equal name.[!stop] '_')
  in
  numbered 0
  || List.exists (String.substr_index_all name ~may_overlap:true ~pattern:"__") ~f:(fun i ->
      numbered (i + 2))

let label a = String.concat ~sep:"_" a.label

let is_alphanum_ s =
  (not (String.is_empty s)) && String.for_all s ~f:(fun c -> Char.equal c '_' || Char.is_alphanum c)

let no_grad_ident_label label =
  let components = List.filter label ~f:(fun i -> is_alphanum_ i) in
  let digits, components = List.partition_tf components ~f:(fun i -> Char.is_digit i.[0]) in
  let has_grad, result =
    match components @ digits with
    | [] -> (false, None)
    | [ "grad" ] -> (true, None)
    | "grad" :: components -> (true, Some (String.concat ~sep:"_" components))
    | components -> (false, Some (String.concat ~sep:"_" components))
  in
  ( has_grad,
    Option.find_map result ~f:(fun s -> if Char.is_digit s.[0] then Some ("_" ^ s) else Some s) )

let get_debug_name ?code_name ?(namespace = default_namespace) ~id ~label () =
  match code_name with
  | Some code_name -> (
      match String.chop_suffix code_name ~suffix:"_grad" with
      | None -> code_name
      | Some ident -> ident ^ ".grad")
  | None -> (
      let is_grad, ident = no_grad_ident_label label in
      let opt_grad = if is_grad then ".grad" else "" in
      match ident with
      | Some ident -> ident ^ opt_grad
      | None when is_grad -> [%string "%{ident_prefix namespace}%{id - 1#Int}%{opt_grad}"]
      | None -> ident_prefix namespace ^ Int.to_string id)

let pp_label_name_of ?(namespace = default_namespace) ~id fmt label =
  Stdlib.Format.pp_print_string fmt (get_debug_name ~namespace ~id ~label ())

let pp_label_name fmt tn =
  Stdlib.Format.pp_print_string fmt
    (get_debug_name ~namespace:tn.namespace ~id:tn.id ~label:tn.label ())

let debug_name tn =
  get_debug_name ?code_name:tn.code_name ~namespace:tn.namespace ~id:tn.id ~label:tn.label ()

let styled_ident ~repeating_nograd_idents ~repeating_grad_idents style arr =
  let n = id arr in
  match style with
  | `Name_only -> n
  | `Name_and_label ->
      let label = label arr in
      if String.is_empty label then n else [%string "%{n}_%{label}"]
  | `Heuristic_ocannl grad_sep -> (
      let is_grad, ident = no_grad_ident_label arr.label in
      let opt_grad =
        match (grad_sep, is_grad) with
        | `Dot_grad, true -> ".grad"
        | `Under_grad, true -> "_grad"
        | (`Dot_grad | `Under_grad), _ -> ""
      in
      let n_id = if is_grad then arr.id - 1 else arr.id in
      let np = ident_prefix arr.namespace in
      match ident with
      | Some ident ->
          if Hashtbl.mem (if is_grad then repeating_grad_idents else repeating_nograd_idents) ident
          then [%string "%{np}%{n_id#Int}_%{ident}%{opt_grad}"]
          else [%string "%{ident}%{opt_grad}"]
      | None when is_grad -> [%string "%{np}%{n_id#Int}%{opt_grad}"]
      | None -> n)

let update_code_name tn ident =
  match tn.code_name with
  | None -> tn.code_name <- Some ident
  | Some old_name ->
      if
        String.length ident > String.length old_name
        && not (String.is_prefix ~prefix:(id tn) old_name)
        || String.is_prefix ~prefix:(id tn) ident
      then tn.code_name <- Some ident

module Ident_minter = struct
  type t = {
    ident_style :
      [ `Heuristic_ocannl of [ `Dot_grad | `Under_grad ] | `Name_and_label | `Name_only ];
    reserved_prefixes : string list;
    reserved : string -> bool;
    reserve_id_namespace : bool;
    nograd_idents : (string, Set.M(Int).t) Hashtbl.t;
    grad_idents : (string, Set.M(Int).t) Hashtbl.t;
  }

  let create ?(blacklist = []) ?(reserved_prefixes = []) ?(reserved = fun _ -> false)
      ?(reserve_id_namespace = false) ident_style =
    let nograd_idents = Hashtbl.create (module String) in
    let grad_idents = Hashtbl.create (module String) in
    List.iter blacklist ~f:(fun b_ident ->
        (* Consider blacklisted items as already seen with a placeholder ID like -1 to avoid
           clashes. *)
        Hashtbl.set nograd_idents ~key:b_ident ~data:(Set.singleton (module Int) (-1));
        Hashtbl.set grad_idents ~key:b_ident ~data:(Set.singleton (module Int) (-1)));
    { ident_style; reserved_prefixes; reserved; reserve_id_namespace; nograd_idents; grad_idents }

  let visit m tn =
    let is_grad, ident = no_grad_ident_label tn.label in
    let idents = if is_grad then m.grad_idents else m.nograd_idents in
    Option.iter ident ~f:(fun ident ->
        (* A reserved prefix, or a name [reserved] holds, is seen as a repeat, like a blacklisted
           name. When [reserve_id_namespace] is set, a label spelled like a name minted from a node
           id is also reserved (gh-ocannl-2103). *)
        let is_reserved =
          m.reserved ident
          || (m.reserve_id_namespace && in_id_ident_namespace ident)
          || List.exists m.reserved_prefixes ~f:(fun prefix -> String.is_prefix ident ~prefix)
        in
        Hashtbl.update idents ident ~f:(fun old ->
            let ids = Set.add (Option.value ~default:Utils.no_ints old) tn.uid in
            if is_reserved then Set.add ids (-1) else ids))

  let finish ?(register = false) m =
    (* Under the [_grad] separator a gradient of ident [x] is minted [x_grad], which is also what a
       non-gradient label [x_grad] keeps: such a label is a repeat whenever the code holds a
       gradient of ident [x] (gh-ocannl-2103). *)
    (match (m.reserve_id_namespace, m.ident_style) with
    | true, `Heuristic_ocannl `Under_grad ->
        Hashtbl.keys m.nograd_idents
        |> List.iter ~f:(fun ident ->
            match String.chop_suffix ident ~suffix:"_grad" with
            | Some base when Hashtbl.mem m.grad_idents base ->
                Hashtbl.update m.nograd_idents ident ~f:(fun old ->
                    Set.add (Option.value ~default:Utils.no_ints old) (-1))
            | _ -> ())
    | false, _ | true, (`Heuristic_ocannl `Dot_grad | `Name_and_label | `Name_only) -> ());
    let repeating_nograd_idents =
      Hashtbl.filter m.nograd_idents ~f:(fun ids -> Set.length ids > 1)
    in
    let repeating_grad_idents = Hashtbl.filter m.grad_idents ~f:(fun ids -> Set.length ids > 1) in
    let mint = styled_ident ~repeating_nograd_idents ~repeating_grad_idents m.ident_style in
    if register then (fun tn ->
      let ident = mint tn in
      update_code_name tn ident;
      ident)
    else mint
end

let default_ident_style = "heuristic"

let get_style ?(arg_name = "ll_ident_style") ?(no_dots = false) () =
  match Utils.get_global_arg ~arg_name ~default:default_ident_style with
  | "heuristic" -> `Heuristic_ocannl (if no_dots then `Under_grad else `Dot_grad)
  | "name_and_label" -> `Name_and_label
  | "name_only" -> `Name_only
  | _ ->
      invalid_arg @@ "Wrong " ^ arg_name ^ ", must be one of: heuristic, name_and_label, name_only"

let checked_size_in_bytes_peek tn =
  Option.bind
    (checked_numel (Lazy.force tn.dims))
    ~f:(fun elems ->
      Indexing.Checked.Int.mul ~lo:0 elems (Ops.prec_in_bytes (Lazy.force tn.storage_prec)))

let size_in_bytes_peek tn =
  match checked_size_in_bytes_peek tn with
  | Some bytes -> bytes
  | None ->
      let elems = num_elems tn in
      let prec = Lazy.force tn.storage_prec in
      let elem_bytes = Ops.prec_in_bytes prec in
      raise
      @@ Utils.User_error
           [%string
             "Tensor node %{debug_name tn}: byte size (%{elems#Int} elements * %{elem_bytes#Int} \
              bytes at %{Ops.prec_string prec}) overflows int"]

let debug_memory_mode = function
  | None -> "unknown"
  | Some (mem, prov) ->
      (match mem with
        | Effectively_constant -> "Const"
        | Virtual -> "Virt"
        | Never_virtual -> "Non-virt"
        | Local -> "Local"
        | On_device -> "On-dev")
      ^ "/" ^ provenance_to_string prov

let most_local_materialized_mode tn =
  let stack_threshold_in_bytes = Utils.registered_int ~arg_name:"stack_threshold_in_bytes" in
  if
    stack_threshold_in_bytes > 0
    && num_elems tn > stack_threshold_in_bytes / (Ops.prec_in_bytes @@ Lazy.force tn.storage_prec)
  then On_device
  else Local

let is_slice tn = Option.is_some tn.slice_of
let slice_of tn = tn.slice_of
let kind tn = Kind_cell.get tn.kind_cell
let seal_kind tn = Kind_cell.seal tn.kind_cell
let parameter_mode : memory_mode * provenance = (On_device, Site "241:param-value")

let mode_of_kind : kind -> (memory_mode * provenance) option = function
  | Computed -> None
  | Literal_constant _ -> Some (Effectively_constant, Site "24:literal-constant")
  | Host_data _ -> Some (On_device, Site "49:ndarray-backed")
  | Parameter -> Some parameter_mode
  | Minted { role; by } ->
      let mode : memory_mode =
        match role with
        | Minted_virtual -> Virtual
        | Minted_local -> Local
        | Minted_scratch -> Never_virtual
        | Minted_device -> On_device
        | Minted_packed_constant -> Effectively_constant
      in
      Some (mode, by)

let declared_mode tn = mode_of_kind (kind tn)

(* The memory-mode predicates, stated once over a decision: a node's declared intent below, a
   lineage's settled placement in [Placements]. *)
let decision_constant = function Some (Effectively_constant, _) -> true | _ -> false

let decision_non_virtual = function
  | None | Some ((Virtual | Effectively_constant), _) -> false
  | _ -> true

let decision_virtual = function Some (Virtual, _) -> true | _ -> false

let decision_unspecified = function
  | None | Some ((Never_virtual | Effectively_constant), _) -> true
  | _ -> false

let known_constant tn = decision_constant (declared_mode tn)

let known_host_constant tn =
  match kind tn with
  | Literal_constant { persistent = true } | Host_data { mutable_ = false } -> true
  | _ -> known_constant tn

let is_zero_valid tn = tn.zero_valid
let known_non_virtual tn = decision_non_virtual (declared_mode tn)
let known_virtual tn = decision_virtual (declared_mode tn)
let mode_is_unspecified tn = decision_unspecified (declared_mode tn)

let transition_memory_mode ~debug_name:name current mode provenance =
  match (current, mode) with
  | None, _ -> (mode, provenance)
  | Some ((m1, _) as cur), m2 when equal_memory_mode m1 m2 -> cur
  | Some (Never_virtual, prov2), Virtual ->
      raise
      @@ Utils.User_error
           [%string
             "Tnode.Placements.update: update %{provenance_to_string prov2} -> \
              %{provenance_to_string provenance} for %{name}: cannot be virtual"]
  | Some ((Virtual, _) as cur), Effectively_constant -> cur
  | Some (Never_virtual, _), Effectively_constant | Some (Effectively_constant, _), Never_virtual ->
      (* A constant that must be persisted is just a materialized (device-resident) node now; there
         is no separate hosted-constant state. *)
      (On_device, provenance)
  | Some ((On_device, _) as cur), Effectively_constant -> cur
  | Some (Effectively_constant, _), Virtual -> (mode, provenance)
  | Some (Effectively_constant, _), On_device -> (On_device, provenance)
  | Some (Never_virtual, _), mode -> (mode, provenance)
  | Some (Virtual, prov2), Never_virtual ->
      raise
      @@ Utils.User_error
           [%string
             "Tnode.Placements.update: update %{provenance_to_string prov2} -> \
              %{provenance_to_string provenance} for %{name} is already virtual"]
  | Some ((_, _) as cur), Never_virtual -> cur
  | Some (_, prov2), _ ->
      invalid_arg
        [%string
          "Tnode.Placements.update: update %{provenance_to_string prov2} -> %{provenance_to_string \
           provenance} inconsistent for %{name}"]

let promote_to_parameter tn =
  Kind_cell.promote_to_parameter ~name:(fun () -> debug_name tn) tn.kind_cell

let update_prec ?only_if tn prec =
  try Prec_cell.update_prec ?only_if ~name:(fun () -> debug_name tn) tn.delayed_prec_unsafe prec
  with Utils.User_error message when tn.precision_from_data ->
    raise
    @@ Utils.User_error
         (message
        ^ "; precision fixed by initialization data at creation; construct the source at the \
           wanted precision (e.g. ndarray ~prec or wrap ~prec)")

let update_infer_prec ?only_if tn delayed_prec =
  Prec_cell.update_infer_prec ?only_if
    ~name:(fun () -> debug_name tn)
    tn.delayed_prec_unsafe delayed_prec

let follow_prec ?only_if tn delayed_prec =
  Prec_cell.follow ?only_if ~name:(fun () -> debug_name tn) tn.delayed_prec_unsafe delayed_prec

let follow_prec_if_free tn delayed_prec =
  Prec_cell.follow_if_free ~name:(fun () -> debug_name tn) tn.delayed_prec_unsafe delayed_prec

let bottom_up_prec tn = Prec_cell.bottom_up tn.delayed_prec_unsafe
let stated_prec tn = Prec_cell.stated tn.delayed_prec_unsafe

let get_specified_prec tn =
  match Prec_cell.get tn.delayed_prec_unsafe with Specified prec -> Some prec | _ -> None

type open_snapshot = {
  snap_node : t;
  snap_prec : Prec_cell.snapshot;
  snap_bounds : bounds_state;
  snap_kind : kind;
  snap_code_name : string option;
}
(* The record is destructured exhaustively below, so a new field of [t] is a compile error here
   until the snapshot accounts for it (gh-ocannl-903). *)

let snapshot_open
    ({
       storage_prec = _;
       dims = _;
       padding = _;
       precision_from_data = _;
       (* Immutable construction provenance. *)
       layout_at_creation = _;
       id = _;
       namespace = _;
       uid = _;
       label = _;
       delayed_prec_unsafe;
       bounds;
       kind_cell;
       zero_valid = _;
       slice_of = _;
       code_name;
     } as tn) =
  {
    snap_node = tn;
    snap_prec = Prec_cell.snapshot delayed_prec_unsafe;
    snap_bounds = bounds;
    snap_kind = Kind_cell.get kind_cell;
    snap_code_name = code_name;
  }

let open_snapshot_node s = s.snap_node
let open_snapshot_settled s = Prec_cell.settling_began_since s.snap_prec

let restore_open { snap_node = tn; snap_prec; snap_bounds; snap_kind; snap_code_name } =
  Kind_cell.restore ~name:(fun () -> debug_name tn) tn.kind_cell snap_kind;
  Prec_cell.restore snap_prec;
  tn.bounds <- snap_bounds;
  tn.code_name <- snap_code_name

let open_snapshot_differences { snap_node = tn; snap_prec; snap_bounds; snap_kind; snap_code_name }
    =
  List.filter_map
    [
      ("precision", not (Prec_cell.snapshot_changed snap_prec));
      ("bounds", phys_equal tn.bounds snap_bounds);
      ("kind", equal_kind (kind tn) snap_kind);
      ("code_name", phys_equal tn.code_name snap_code_name);
    ]
    ~f:(fun (field, same) -> if same then None else Some (debug_name tn ^ "." ^ field))

let propose_bounds ~what tn iv =
  match tn.bounds with
  | Bounds_unknown -> tn.bounds <- Bounds_proposed iv
  | Bounds_proposed old -> tn.bounds <- Bounds_proposed (Interval.join old iv)
  | Bounds_settled s ->
      if not (Interval.is_within ~outer:s iv) then
        raise
        @@ Utils.User_error
             (String.concat
                [
                  "Tnode.propose_bounds: ";
                  what;
                  " of ";
                  debug_name tn;
                  " has value bounds ";
                  Sexp.to_string_hum (Interval.sexp_of_t iv);
                  " that do not fit the settled bounds ";
                  Sexp.to_string_hum (Interval.sexp_of_t s);
                  " -- already-compiled code discharged an in-range guard against the settled \
                   bounds; write the wider data before compiling readers, or avoid narrowing host \
                   initializations";
                ])

let pin_bounds_top ~what tn = propose_bounds ~what tn Interval.top

let bounds_candidate tn =
  match tn.bounds with Bounds_unknown -> None | Bounds_proposed iv | Bounds_settled iv -> Some iv

let settle_bounds tn =
  match tn.bounds with
  | Bounds_settled _ -> ()
  | Bounds_proposed iv -> tn.bounds <- Bounds_settled iv
  | Bounds_unknown ->
      invalid_arg @@ "Tnode.settle_bounds: no bounds were proposed for " ^ debug_name tn

(* Integer storage only: the current consumers (gather-guard discharge, index-width selection) act
   on integer-valued facts, and the Phase A folding policy ignores float bounds (binding constraint
   8: gate the O(n) scans). *)
let bounds_scan_worthwhile (prec : Ops.prec) =
  match prec with
  | Ops.Byte_prec _ | Ops.Uint16_prec _ | Ops.Int32_prec _ | Ops.Uint32_prec _ | Ops.Int64_prec _
  | Ops.Uint64_prec _ ->
      true
  | Ops.Void_prec | Ops.Uint4x32_prec _ | Ops.Half_prec _ | Ops.Bfloat16_prec _ | Ops.Fp8_prec _
  | Ops.Single_prec _ | Ops.Double_prec _ ->
      false

(* Single pass directly over the bigarray (binding constraint 8), whole buffer including any padding
   margins -- the upload copies the margins too, so the halo fill participates in the node's value
   domain automatically (binding constraint 4). The float view of unsigned storage reinterprets the
   sign bit ([Nd.fold_as_float] reads uint32/uint64 through [Int32.to_float]/[Int64.to_float]), so
   map negative readings back to the unsigned value. Endpoints at or above 2^53 are inexact (strict
   cutoff, binding constraint 6) and nudged outward, covering both the int64-to-float conversion
   error and the unsigned fixup rounding. *)
let scan_host_bounds (prec : Ops.prec) (nd : Nd.t) : Interval.t =
  let fixup =
    match prec with
    | Ops.Uint32_prec _ -> fun v -> if Float.(v < 0.) then v +. 4294967296. else v
    | Ops.Uint64_prec _ -> fun v -> if Float.(v < 0.) then v +. 1.8446744073709552e19 else v
    | _ -> Fn.id
  in
  let lo = ref Float.infinity and hi = ref Float.neg_infinity in
  let integral = ref true and exact = ref true in
  Nd.fold_as_float nd ~init:() ~f:(fun () _idx v ->
      let v = fixup v in
      if Float.(v < !lo) then lo := v;
      if Float.(v > !hi) then hi := v;
      if not (Float.is_integer v) then integral := false;
      if not Float.(abs v < Interval.exact_int_cutoff) then exact := false);
  if Float.(!lo > !hi) then (* no elements *) Interval.top
  else
    let iv = { Interval.lo = !lo; hi = !hi; integral = !integral; exact = !exact } in
    if !exact then iv else Interval.round_out iv

let propose_bounds_from_host tn (nd : Nd.t) =
  let prec = Lazy.force tn.storage_prec in
  if bounds_scan_worthwhile prec then
    match tn.bounds with
    | (Bounds_proposed iv | Bounds_settled iv) when Interval.is_top iv ->
        () (* Pinned or settled-top: scanning cannot narrow nor violate anything. *)
    | Bounds_unknown | Bounds_proposed _ | Bounds_settled _ ->
        propose_bounds ~what:"host upload" tn (scan_host_bounds prec nd)

include Comparator.Make (struct
  type nonrec t = t

  let compare = compare
  let sexp_of_t = sexp_of_t
end)

let equal a1 a2 = equal_int a1.uid a2.uid
let hash nd = Int.hash nd.uid
let hash_fold_t acc nd = hash_fold_int acc nd.uid

module Weak_table = Stdlib.Ephemeron.K1.Make (struct
  type nonrec t = t

  let equal = equal
  let hash = hash
end)

let live_entries table =
  Weak_table.clean table;
  Weak_table.length table

let memo_bucket table tn ~create =
  match Weak_table.find_opt table tn with
  | Some bucket -> bucket
  | None ->
      let bucket = create () in
      Weak_table.replace table tn bucket;
      bucket

module Comp = struct
  type nonrec t = t
  type nonrec comparator_witness = comparator_witness

  let comparator = comparator
end

type t_set = Set.M(Comp).t

let sexp_of_t_set s = [%sexp_of: t Sequence.t] @@ Set.to_sequence s

let merge_seed_proposals (a : seed_proposal) (b : seed_proposal) : seed_proposal =
  match (a, b) with
  | `Local, (`Local | `Never_virtual) | `Never_virtual, `Local -> `Local
  | `Never_virtual, `Never_virtual -> `Never_virtual

let normalize_seed_proposals seeds =
  List.fold seeds
    ~init:(Map.empty (module Comp))
    ~f:(fun acc (tn, seed, prov) ->
      Map.update acc tn ~f:(function
        | None -> (seed, prov)
        | Some (prior, prior_prov) ->
            let merged = merge_seed_proposals prior seed in
            (merged, if equal_seed_proposal merged seed then prov else prior_prov)))
  |> Map.to_alist
  |> List.map ~f:(fun (tn, (seed, prov)) -> (tn, seed, prov))

module Request_map = struct
  open struct
    type tn = t
  end

  type t = node_requests Map.M(Comp).t

  let sexp_of_t m =
    [%sexp_of: (Debug_name.t * node_requests) list]
      (List.map (Map.to_alist m) ~f:(fun (tn, nr) -> (debug_name tn, nr)))

  let empty = Map.empty (module Comp)
  let is_empty = Map.is_empty
  let equal = Map.equal equal_node_requests
  let find = Map.find
  let empty_nr = { observe = false; hard = None; soft = None }
  let is_empty_nr nr = (not nr.observe) && Option.is_none nr.hard && Option.is_none nr.soft

  let merge_node (tn : tn) (a : node_requests) (b : node_requests) : node_requests =
    let hard =
      match (a.hard, b.hard) with
      | None, h | h, None -> h
      | Some Hard_materialize, Some Hard_materialize -> Some Hard_materialize
      | Some Hard_virtual, Some Hard_virtual -> Some Hard_virtual
      | Some Hard_materialize, Some Hard_virtual | Some Hard_virtual, Some Hard_materialize ->
          raise
            (Utils.User_error
               (Stdlib.Format.asprintf
                  "Conflicting placement requests for %a: Materialize and Require_virtual cannot \
                   both be requested on the same node"
                  Debug_name.pp (debug_name tn)))
    in
    let soft =
      match (a.soft, b.soft) with
      | None, s | s, None -> s
      | Some Pref_footprint, _ | _, Some Pref_footprint -> Some Pref_footprint
      | Some Pref_inline, Some Pref_inline -> Some Pref_inline
    in
    { observe = a.observe || b.observe; hard; soft }

  let single_of_request = function
    | Observe -> { empty_nr with observe = true }
    | Materialize -> { empty_nr with hard = Some Hard_materialize }
    | Require_virtual -> { empty_nr with hard = Some Hard_virtual }
    | Inline -> { empty_nr with soft = Some Pref_inline }
    | Footprint -> { empty_nr with soft = Some Pref_footprint }

  let add m (tn : tn) (req : request) : t =
    let single = single_of_request req in
    Map.update m tn ~f:(function None -> single | Some prev -> merge_node tn prev single)

  let of_list xs = List.fold xs ~init:empty ~f:(fun acc (tn, req) -> add acc tn req)

  let merge a b =
    Map.fold b ~init:a ~f:(fun ~key:tn ~data:nr acc ->
        Map.update acc tn ~f:(function None -> nr | Some prev -> merge_node tn prev nr))

  let to_list m =
    Map.fold_right m ~init:[] ~f:(fun ~key:tn ~data:nr acc ->
        let acc =
          match nr.soft with
          | None -> acc
          | Some Pref_inline -> (tn, Inline) :: acc
          | Some Pref_footprint -> (tn, Footprint) :: acc
        in
        let acc =
          match nr.hard with
          | None -> acc
          | Some Hard_materialize -> (tn, Materialize) :: acc
          | Some Hard_virtual -> (tn, Require_virtual) :: acc
        in
        if nr.observe then (tn, Observe) :: acc else acc)

  let filter m ~f =
    Map.filter_mapi m ~f:(fun ~key:tn ~data:nr ->
        let observe = nr.observe && f tn Observe in
        let hard =
          Option.bind nr.hard ~f:(fun h ->
              let req =
                match h with Hard_materialize -> Materialize | Hard_virtual -> Require_virtual
              in
              Option.some_if (f tn req) h)
        in
        let soft =
          Option.bind nr.soft ~f:(fun s ->
              let req = match s with Pref_inline -> Inline | Pref_footprint -> Footprint in
              Option.some_if (f tn req) s)
        in
        let nr' = { observe; hard; soft } in
        Option.some_if (not (is_empty_nr nr')) nr')

  let nodes m = Set.of_list (module Comp) (Map.keys m)
  let fold = Map.fold
end

module Placements = struct
  open struct
    type tn = t

    let sexp_of_tn = sexp_of_t
  end

  (* Two-phase persistent placements (docs/design/gh-ocannl-1000.md §2.1). *)
  type nv_origin = Fresh | Updated [@@deriving sexp_of]
  type aliases = { views : (tn * Indexing.static_symbol) Map.M(Comp).t; parents : t_set }

  let sexp_of_aliases a =
    [%sexp_of: (Debug_name.t * Debug_name.t * Indexing.static_symbol) list]
      (List.map (Map.to_alist a.views) ~f:(fun (view, (parent, idx)) ->
           (debug_name view, debug_name parent, idx)))

  type sealed = {
    aliases : aliases;
    decisions : (decision * provenance) Map.M(Comp).t;
    pending : (provenance * nv_origin) Map.M(Comp).t;
        (** [Never_virtual] constraints on nodes the seal decided nothing for: {!decided} does not
            see them, {!start} hands them to the lineage's next compile. *)
    observed : t_set;  (** Explicit producing-compile [Observe] grants for this lineage. *)
    pending_soft : soft_preference Map.M(Comp).t;
        (** Explicit lineage [Inline]/[Footprint] preferences for undecided or [Virtual] nodes:
            [Virtual] does not settle how later routines serve reads (inlining vs footprint
            scratch), so preferences persist across seals until a node seals [On_device]/[Local]. *)
  }

  type open_ = {
    inherited : sealed;
    aliases : aliases;
    proposals : (decision * provenance) Map.M(Comp).t;
    never_virtual : (provenance * nv_origin) Map.M(Comp).t;
    requests : Request_map.t;
    lineage_soft : soft_preference Map.M(Comp).t;
        (** Explicit lineage preferences set by {!set_soft_preference} (and inherited from
            {!field-pending_soft}), kept separate from per-comp {!field-requests} so per-comp soft
            preferences stay scoped to the current compile while lineage decisions survive seals for
            undecided and [Virtual] nodes. *)
    seed_proposals : (seed_proposal * provenance) Map.M(Comp).t;
    hypothetical : bool;
  }

  let sexp_of_sealed (s : sealed) =
    [%sexp_of: (Debug_name.t * (decision * provenance)) list * aliases * Debug_name.t list]
      ( List.map (Map.to_alist s.decisions) ~f:(fun (tn, d) -> (debug_name tn, d)),
        s.aliases,
        List.map (Set.to_list s.observed) ~f:debug_name )

  let sexp_of_open_ (o : open_) =
    [%sexp_of:
      [ `Inherited of sealed ]
      * [ `Proposals of (Debug_name.t * (decision * provenance)) list ]
      * [ `Never_virtual of (Debug_name.t * (provenance * nv_origin)) list ]
      * [ `Requests of Request_map.t ]
      * [ `Lineage_soft of (Debug_name.t * soft_preference) list ]
      * [ `Seeds of (Debug_name.t * (seed_proposal * provenance)) list ]
      * aliases
      * [ `Hypothetical of bool ]]
      ( `Inherited o.inherited,
        `Proposals (List.map (Map.to_alist o.proposals) ~f:(fun (tn, p) -> (debug_name tn, p))),
        `Never_virtual
          (List.map (Map.to_alist o.never_virtual) ~f:(fun (tn, p) -> (debug_name tn, p))),
        `Requests o.requests,
        `Lineage_soft
          (List.map (Map.to_alist o.lineage_soft) ~f:(fun (tn, p) -> (debug_name tn, p))),
        `Seeds (List.map (Map.to_alist o.seed_proposals) ~f:(fun (tn, s) -> (debug_name tn, s))),
        o.aliases,
        `Hypothetical o.hypothetical )

  type refusal =
    | Already_sealed of {
        node : tn;
        inherited : decision;
        inherited_by : provenance;
        proposed : [ `Decision of decision | `Never_virtual ];
        proposed_by : provenance;
      }
    | Incompatible_constraint of {
        node : tn;
        prior : [ `Never_virtual | `Current_virtual | `Fixed_intent of decision ];
        prior_by : provenance;
        proposed : [ `Decision of decision | `Never_virtual ];
        proposed_by : provenance;
      }
    | Observable_cannot_be_local of { node : tn; proposed_by : provenance }
  [@@deriving sexp_of]

  type intent =
    | Intent_fixed of decision * provenance
    | Intent_constant of provenance
    | Intent_never_virtual of provenance
    | Intent_none

  let intent_of_node (tn : tn) : intent =
    match declared_mode tn with
    | Some (On_device, prov) -> Intent_fixed (On_device, prov)
    | Some (Local, prov) -> Intent_fixed (Local, prov)
    | Some (Virtual, prov) -> Intent_fixed (Virtual, prov)
    | Some (Effectively_constant, prov) -> Intent_constant prov
    | Some (Never_virtual, prov) -> Intent_never_virtual prov
    | None -> Intent_none

  let most_local_decision (tn : tn) : decision =
    match most_local_materialized_mode tn with
    | On_device -> On_device
    | Local -> Local
    | Virtual | Never_virtual | Effectively_constant -> assert false

  let empty_sealed : sealed =
    {
      aliases = { views = Map.empty (module Comp); parents = Set.empty (module Comp) };
      decisions = Map.empty (module Comp);
      pending = Map.empty (module Comp);
      observed = Set.empty (module Comp);
      pending_soft = Map.empty (module Comp);
    }

  let start (sealed : sealed) : open_ =
    let no_pending = Map.empty (module Comp) in
    let no_soft = Map.empty (module Comp) in
    {
      inherited =
        (if Map.is_empty sealed.pending && Map.is_empty sealed.pending_soft then sealed
         else { sealed with pending = no_pending; pending_soft = no_soft });
      proposals = Map.empty (module Comp);
      aliases = sealed.aliases;
      never_virtual = sealed.pending;
      requests = Request_map.empty;
      lineage_soft = sealed.pending_soft;
      seed_proposals = Map.empty (module Comp);
      hypothetical = false;
    }

  let empty = start empty_sealed
  let is_observed (s : sealed) tn = Set.mem s.observed tn
  let is_observed_lineage (o : open_) tn = Set.mem o.inherited.observed tn

  let is_observed_requested (o : open_) tn =
    Option.exists (Request_map.find o.requests tn) ~f:(fun nr -> nr.observe)

  let is_observed_open (o : open_) tn = is_observed_lineage o tn || is_observed_requested o tn

  let soft_preference_of (o : open_) tn =
    match Option.bind (Request_map.find o.requests tn) ~f:(fun nr -> nr.soft) with
    | Some _ as pref -> pref
    | None -> Map.find o.lineage_soft tn

  let is_inline_preferred (o : open_) tn =
    Option.equal equal_soft_preference (soft_preference_of o tn) (Some Pref_inline)

  let is_footprint_preferred (o : open_) tn =
    Option.equal equal_soft_preference (soft_preference_of o tn) (Some Pref_footprint)

  let is_require_virtual (o : open_) tn =
    Option.exists (Request_map.find o.requests tn) ~f:(fun nr ->
        Option.equal equal_hard_request nr.hard (Some Hard_virtual))

  let is_materialize_requested (o : open_) tn =
    Option.exists (Request_map.find o.requests tn) ~f:(fun nr ->
        Option.equal equal_hard_request nr.hard (Some Hard_materialize))

  let seed_proposal_of (o : open_) tn = Map.find o.seed_proposals tn
  let seed_proposals (o : open_) = Map.to_alist o.seed_proposals
  let request_map (o : open_) = o.requests

  let set_soft_preference (o : open_) tn pref =
    { o with lineage_soft = Map.set o.lineage_soft ~key:tn ~data:pref }

  let refuse_hypothetical ~op (o : open_) =
    if o.hypothetical then
      invalid_arg
        ("Tnode.Placements." ^ op
       ^ ": a placement that supposes a withdrawn decision is for pricing only")

  let peek (o : open_) (tn : tn) : decision option =
    match Map.find o.inherited.decisions tn with
    | Some (d, _) -> Some d
    | None -> Option.map (Map.find o.proposals tn) ~f:fst

  let alias_of_open (o : open_) = Map.find o.aliases.views
  let alias_of (s : sealed) = Map.find s.aliases.views
  let is_alias_parent (o : open_) = Set.mem o.aliases.parents

  (* Single compatibility check shared by [propose] and [propose_never_virtual]. *)
  let apply_proposal (o : open_) (tn : tn) (proposed : [ `Decision of decision | `Never_virtual ])
      (prov : provenance) : (open_, refusal) Result.t =
    match Map.find o.inherited.decisions tn with
    | Some (d_inh, p_inh) -> (
        match (d_inh, proposed) with
        | d_inh, `Decision d when equal_decision d_inh d -> Ok o
        | ((Local : decision) | On_device), `Never_virtual -> Ok o
        | _ ->
            Error
              (Already_sealed
                 {
                   node = tn;
                   inherited = d_inh;
                   inherited_by = p_inh;
                   proposed;
                   proposed_by = prov;
                 }))
    | None -> (
        let already_satisfied =
          match proposed with
          | `Decision d -> (
              match Map.find o.proposals tn with
              | Some (d_cur, _) -> equal_decision d_cur d
              | None -> false)
          | `Never_virtual -> Map.mem o.never_virtual tn
        in
        if already_satisfied then Ok o
        else
          match proposed with
          | `Decision (Local : decision) when is_observed_open o tn ->
              Error (Observable_cannot_be_local { node = tn; proposed_by = prov })
          | _ -> (
              let intent_violation =
                let intent =
                  (* A confirmed view's storage or an explicit hard request must survive subsequent
                     revisions within this compile. *)
                  match (Map.find o.proposals tn, Request_map.find o.requests tn) with
                  | Some (On_device, p), _ when is_alias_parent o tn -> Intent_fixed (On_device, p)
                  | Some (On_device, p), Some { hard = Some Hard_materialize; _ } ->
                      Intent_fixed (On_device, p)
                  | Some (Virtual, p), Some { hard = Some Hard_virtual; _ } ->
                      Intent_fixed (Virtual, p)
                  | _ -> intent_of_node tn
                in
                match (intent, proposed) with
                | Intent_fixed ((On_device : decision), p), `Decision ((Virtual : decision) | Local)
                  ->
                    Some (`Fixed_intent (On_device : decision), p)
                | Intent_fixed ((Local : decision), p), `Decision (Virtual : decision) ->
                    Some (`Fixed_intent (Local : decision), p)
                | ( Intent_fixed ((Virtual : decision), p),
                    (`Decision ((Local : decision) | On_device) | `Never_virtual) ) ->
                    Some (`Fixed_intent (Virtual : decision), p)
                | Intent_never_virtual p, `Decision (Virtual : decision) -> Some (`Never_virtual, p)
                | ( Intent_fixed ((On_device : decision), _),
                    (`Decision (On_device : decision) | `Never_virtual) )
                | ( Intent_fixed ((Local : decision), _),
                    (`Decision ((Local : decision) | On_device) | `Never_virtual) )
                | Intent_fixed ((Virtual : decision), _), `Decision (Virtual : decision)
                | ( Intent_never_virtual _,
                    (`Decision ((Local : decision) | On_device) | `Never_virtual) )
                | (Intent_constant _ | Intent_none), _ ->
                    None
              in
              match intent_violation with
              | Some (prior, prior_by) ->
                  Error
                    (Incompatible_constraint
                       { node = tn; prior; prior_by; proposed; proposed_by = prov })
              | None -> (
                  match proposed with
                  | `Decision (Virtual : decision) -> (
                      match Map.find o.never_virtual tn with
                      | Some (p_nv, _) ->
                          Error
                            (Incompatible_constraint
                               {
                                 node = tn;
                                 prior = `Never_virtual;
                                 prior_by = p_nv;
                                 proposed;
                                 proposed_by = prov;
                               })
                      | None ->
                          Ok
                            { o with proposals = Map.set o.proposals ~key:tn ~data:(Virtual, prov) }
                      )
                  | `Decision (((Local : decision) | On_device) as d) ->
                      Ok { o with proposals = Map.set o.proposals ~key:tn ~data:(d, prov) }
                  | `Never_virtual -> (
                      match Map.find o.proposals tn with
                      | Some ((Virtual : decision), p_cur) ->
                          Error
                            (Incompatible_constraint
                               {
                                 node = tn;
                                 prior = `Current_virtual;
                                 prior_by = p_cur;
                                 proposed;
                                 proposed_by = prov;
                               })
                      | None | Some (((Local : decision) | On_device), _) ->
                          Ok
                            {
                              o with
                              never_virtual = Map.set o.never_virtual ~key:tn ~data:(prov, Fresh);
                            }))))

  let propose (o : open_) (tn : tn) (d : decision) (prov : provenance) : (open_, refusal) Result.t =
    apply_proposal o tn (`Decision d) prov

  let propose_never_virtual (o : open_) (tn : tn) (prov : provenance) : (open_, refusal) Result.t =
    apply_proposal o tn `Never_virtual prov

  let request_materialize_prov = Site "1005:request-materialize"
  let request_virtual_prov = Site "1006:request-virtual"
  let request_observe_prov = Site "1007:request-observe"

  let mode_of_decision (d : decision) : memory_mode =
    match d with Virtual -> Virtual | Local -> Local | On_device -> On_device

  (* The entry this value holds for the node, with no fallback to the declared intent. *)
  let entry (o : open_) (tn : tn) : (memory_mode * provenance) option =
    match Map.find o.inherited.decisions tn with
    | Some (d, prov) -> Some (mode_of_decision d, prov)
    | None -> (
        match Map.find o.proposals tn with
        | Some (d, prov) -> Some (mode_of_decision d, prov)
        | None ->
            Option.map (Map.find o.never_virtual tn) ~f:(fun (prov, _) -> (Never_virtual, prov)))

  let get (o : open_) (tn : tn) : (memory_mode * provenance) option =
    match entry o tn with
    | None -> declared_mode tn
    | Some (Never_virtual, prov) as constrained -> (
        (* A constraint proposed beside a declared intent leaves the intent to say which concrete
           mode, as {!resolve_node} reads it. *)
        match (Map.find o.never_virtual tn, intent_of_node tn) with
        | Some (_, Fresh), Intent_fixed (((On_device | Local) as d), intent_prov) ->
            Some (mode_of_decision d, intent_prov)
        | Some (_, Fresh), Intent_constant _ -> Some (On_device, prov)
        | _ -> constrained)
    | decided -> decided

  let apply_requests (o : open_) ?(requests = []) () : (open_, refusal) Result.t =
    let ( let* ) r f = Result.bind r ~f in
    let incoming = Request_map.of_list requests in
    let merged_requests = Request_map.merge o.requests incoming in
    let o = { o with requests = merged_requests } in
    Request_map.fold incoming ~init:(Ok o) ~f:(fun ~key:tn ~data:nr acc ->
        let* o = acc in
        let* o =
          match nr.hard with
          | None -> Ok o
          | Some Hard_materialize -> (
              match Map.find o.proposals tn with
              | Some ((Local as prior), prior_by) ->
                  (* {!propose} revises [Local -> On_device]; a request does not displace what the
                     same compile was asked for. *)
                  Error
                    (Incompatible_constraint
                       {
                         node = tn;
                         prior = `Fixed_intent prior;
                         prior_by;
                         proposed = `Decision On_device;
                         proposed_by = request_materialize_prov;
                       })
              | _ -> propose o tn On_device request_materialize_prov)
          | Some Hard_virtual -> propose o tn Virtual request_virtual_prov
        in
        if nr.observe then
          match get o tn with
          | Some (Local, _) ->
              Error (Observable_cannot_be_local { node = tn; proposed_by = request_observe_prov })
          | _ -> Ok o
        else Ok o)

  let start_with sealed ?requests () = apply_requests (start sealed) ?requests ()

  let refusal_to_string (refusal : refusal) : string =
    match refusal with
    | Already_sealed { node; inherited; inherited_by; proposed; proposed_by } ->
        Stdlib.Format.asprintf
          "Placement request conflict for %a: node is already sealed %s (by %s), incompatible with \
           %s (by %s)"
          Debug_name.pp (debug_name node)
          (Sexp.to_string (sexp_of_decision inherited))
          (provenance_to_string inherited_by)
          (Sexp.to_string
             (match proposed with
             | `Decision d -> sexp_of_decision d
             | `Never_virtual -> Sexp.Atom "Never_virtual"))
          (provenance_to_string proposed_by)
    | Incompatible_constraint { node; prior; prior_by; proposed; proposed_by } ->
        Stdlib.Format.asprintf
          "Placement request conflict for %a: prior constraint %s (by %s) is incompatible with %s \
           (by %s)"
          Debug_name.pp (debug_name node)
          (Sexp.to_string
             (match prior with
             | `Never_virtual -> Sexp.Atom "Never_virtual"
             | `Current_virtual -> Sexp.Atom "Current_virtual"
             | `Fixed_intent d -> sexp_of_decision d))
          (provenance_to_string prior_by)
          (Sexp.to_string
             (match proposed with
             | `Decision d -> sexp_of_decision d
             | `Never_virtual -> Sexp.Atom "Never_virtual"))
          (provenance_to_string proposed_by)
    | Observable_cannot_be_local { node; proposed_by } ->
        Stdlib.Format.asprintf
          "Placement request conflict for %a: an observable node cannot be placed Local (by %s)"
          Debug_name.pp (debug_name node)
          (provenance_to_string proposed_by)

  let ok_or_user_error = function
    | Ok plc -> plc
    | Error refusal -> raise (Utils.User_error (refusal_to_string refusal))

  module For_internal = struct
    let apply_seed_proposals (o : open_) (seed_proposals : (tn * seed_proposal * provenance) list) :
        (open_, refusal) Result.t =
      if List.is_empty seed_proposals then Ok o
      else if not (Map.is_empty o.seed_proposals) then
        invalid_arg
          "Tnode.Placements.For_internal.apply_seed_proposals: placement already carries seed \
           proposals"
      else
        let ( let* ) r f = Result.bind r ~f in
        List.fold (normalize_seed_proposals seed_proposals) ~init:(Ok o)
          ~f:(fun acc (tn, seed, prov) ->
            let* o = acc in
            let* o =
              match seed with
              | `Never_virtual -> propose_never_virtual o tn prov
              | `Local -> propose o tn Local prov
            in
            Ok { o with seed_proposals = Map.set o.seed_proposals ~key:tn ~data:(seed, prov) })
  end

  let rec backing_parent (o : open_) tn =
    match alias_of_open o tn with Some (parent, _) -> backing_parent o parent | None -> tn

  let admit_computation (o : open_) ~requests ~seed_proposals ~resolve_slices =
    (* Validate direct request consistency before touching slice shapes. *)
    let _normalized = Request_map.of_list requests in
    let pre_requests, deferred_slice_requests =
      List.partition_tf requests ~f:(fun (tn, req) ->
          (not (is_slice tn))
          ||
          match req with
          | Inline | Footprint | Require_virtual -> true
          | Materialize | Observe -> false)
    in
    let o = ok_or_user_error (apply_requests o ~requests:pre_requests ()) in
    let o = ok_or_user_error (For_internal.apply_seed_proposals o seed_proposals) in
    let o = resolve_slices o in
    if List.is_empty deferred_slice_requests then o
    else
      let redirected =
        List.map deferred_slice_requests ~f:(fun (tn, req) -> (backing_parent o tn, req))
      in
      ok_or_user_error (apply_requests o ~requests:redirected ())

  (* Sole internal default-policy resolver shared by [seal] and [seal_node]. *)
  let resolve_node (o : open_) (tn : tn) : decision * (provenance -> provenance) =
    let obs = is_observed_open o tn in
    let resolve_never_virtual prior : decision * (provenance -> provenance) =
      let d : decision = if obs then On_device else most_local_decision tn in
      (d, fun seal_prov -> Refined (prior, seal_prov))
    in
    match Map.find o.inherited.decisions tn with
    | Some (d, prov) -> (d, fun _ -> prov)
    | None -> (
        match Map.find o.proposals tn with
        | Some (d, prov) -> (d, fun _ -> prov)
        | None -> (
            match Map.find o.never_virtual tn with
            | Some (prov, Updated) -> resolve_never_virtual prov
            | Some (prov, Fresh) -> (
                match intent_of_node tn with
                | Intent_fixed ((((On_device : decision) | Local) as d), intent_prov) ->
                    (d, fun _ -> intent_prov)
                | Intent_constant _ -> (On_device, fun seal_prov -> Refined (prov, seal_prov))
                | Intent_fixed ((Virtual : decision), _) | Intent_never_virtual _ | Intent_none ->
                    resolve_never_virtual prov)
            | None -> (
                match intent_of_node tn with
                | Intent_fixed (d, prov) -> (d, fun _ -> prov)
                | Intent_constant prov -> (Virtual, fun seal_prov -> Refined (prov, seal_prov))
                | Intent_never_virtual prov -> resolve_never_virtual prov
                | Intent_none ->
                    let d : decision = if obs then On_device else Virtual in
                    (d, fun seal_prov -> seal_prov))))

  let seal_node (o : open_) (tn : tn) : decision = fst (resolve_node o tn)

  let undecided_constraints (o : open_) decisions =
    Map.filter_keys o.never_virtual ~f:(fun tn -> not (Map.mem decisions tn))

  let seal (o : open_) ~(nodes : t_set) ~(writers : t_set) ~(provenance : provenance) : sealed =
    refuse_hypothetical ~op:"seal" o;
    let add_resolved acc tn =
      if Map.mem acc tn then acc
      else
        let d, mk_prov = resolve_node o tn in
        Map.set acc ~key:tn ~data:(d, mk_prov provenance)
    in
    let decisions =
      Map.fold o.proposals ~init:o.inherited.decisions ~f:(fun ~key:tn ~data:_ acc ->
          add_resolved acc tn)
    in
    let decisions = Set.fold nodes ~init:decisions ~f:add_resolved in
    let observed =
      Request_map.fold o.requests ~init:o.inherited.observed ~f:(fun ~key:tn ~data:nr acc ->
          if nr.observe && Set.mem writers tn then Set.add acc tn else acc)
    in
    let keeps_soft tn =
      match Map.find decisions tn with
      | None | Some (Virtual, _) -> true
      | Some ((On_device | Local), _) -> false
    in
    let pending_soft = Map.filter_keys o.lineage_soft ~f:keeps_soft in
    {
      decisions;
      aliases = o.aliases;
      pending = undecided_constraints o decisions;
      observed;
      pending_soft;
    }

  let decided (s : sealed) (tn : tn) : (decision * provenance) option = Map.find s.decisions tn

  let decided_exn (s : sealed) (tn : tn) : decision =
    match Map.find s.decisions tn with
    | Some (d, _) -> d
    | None ->
        invalid_arg
          ("Tnode.Placements.decided_exn: node " ^ debug_name tn ^ " is not present in sealed")

  let in_context (s : sealed) (tn : tn) : bool =
    (* A slice-alias view owns no buffer, so it is never in context. *)
    (not (Map.mem s.aliases.views tn)) && equal_decision (decided_exn s tn) On_device

  let same_alias (a, i) (b, j) = equal a b && Indexing.equal_static_symbol i j

  let propose_alias (o : open_) view ~parent ~batch_idx ~provenance =
    let target = (parent, batch_idx) in
    match alias_of_open o view with
    | Some prior when same_alias prior target -> Ok o
    | Some _ -> invalid_arg ("conflicting slice aliases for " ^ debug_name view)
    | None ->
        let by = match get o parent with Some (On_device, by) -> by | _ -> provenance in
        Result.map (propose o parent On_device by) ~f:(fun o ->
            let aliases =
              {
                views = Map.set o.aliases.views ~key:view ~data:target;
                parents = Set.add o.aliases.parents parent;
              }
            in
            { o with aliases })

  let debug o tn = debug_memory_mode (get o tn)

  (* Records an already judged state. An inherited decision is final: {!transition_memory_mode}
     returns it unchanged or raises. *)
  let record (o : open_) (tn : tn) ((mode, prov) : memory_mode * provenance) : open_ =
    if Map.mem o.inherited.decisions tn then o
    else
      let concrete (d : decision) =
        { o with proposals = Map.set o.proposals ~key:tn ~data:(d, prov) }
      in
      match mode with
      | Virtual -> concrete Virtual
      | Local -> concrete Local
      | On_device -> concrete On_device
      | Never_virtual ->
          { o with never_virtual = Map.set o.never_virtual ~key:tn ~data:(prov, Updated) }
      | Effectively_constant ->
          invalid_arg
            ("Tnode.Placements.update: Effectively_constant is declared intent, not a placement, \
              for " ^ debug_name tn)

  let update (o : open_) (tn : tn) mode provenance : open_ =
    (match mode with
    | Local when is_observed_open o tn ->
        invalid_arg
          (Stdlib.Format.asprintf
             "Tnode.Placements.update: cannot place observable node %a Local (by %s)" Debug_name.pp
             (debug_name tn) (provenance_to_string provenance))
    | _ -> ());
    record o tn (transition_memory_mode ~debug_name:(debug_name tn) (get o tn) mode provenance)

  let withdraw (o : open_) (tn : tn) : open_ =
    {
      o with
      proposals = Map.remove o.proposals tn;
      never_virtual = Map.remove o.never_virtual tn;
      hypothetical = true;
    }

  let commit (o : open_) : open_ =
    refuse_hypothetical ~op:"commit" o;
    if Map.is_empty o.proposals then o
    else
      let decisions =
        Map.fold o.proposals ~init:o.inherited.decisions ~f:(fun ~key ~data acc ->
            Map.set acc ~key ~data)
      in
      {
        aliases = o.aliases;
        inherited =
          {
            decisions;
            aliases = o.aliases;
            pending = Map.empty (module Comp);
            observed = o.inherited.observed;
            pending_soft = Map.empty (module Comp);
          };
        proposals = Map.empty (module Comp);
        never_virtual = undecided_constraints o decisions;
        requests = o.requests;
        lineage_soft =
          Map.filter_keys o.lineage_soft ~f:(fun tn ->
              match Map.find decisions tn with
              | None | Some (Virtual, _) -> true
              | Some ((On_device | Local), _) -> false);
        seed_proposals = o.seed_proposals;
        hypothetical = false;
      }

  let equal_entry (d1, p1) (d2, p2) = equal_decision d1 d2 && equal_provenance p1 p2

  let equal_origin (o1 : nv_origin) (o2 : nv_origin) =
    match (o1, o2) with Fresh, Fresh | Updated, Updated -> true | _ -> false

  let equal_constraint (p1, o1) (p2, o2) = equal_provenance p1 p2 && equal_origin o1 o2
  let equal_seed (s1, p1) (s2, p2) = equal_seed_proposal s1 s2 && equal_provenance p1 p2

  let equal (a : open_) (b : open_) =
    phys_equal a b
    || Bool.equal a.hypothetical b.hypothetical
       && Map.equal same_alias a.aliases.views b.aliases.views
       && Map.equal equal_entry a.inherited.decisions b.inherited.decisions
       && Set.equal a.inherited.observed b.inherited.observed
       && Map.equal equal_entry a.proposals b.proposals
       && Map.equal equal_constraint a.never_virtual b.never_virtual
       && Request_map.equal a.requests b.requests
       && Map.equal equal_soft_preference a.lineage_soft b.lineage_soft
       && Map.equal equal_seed a.seed_proposals b.seed_proposals

  let nodes (o : open_) : t_set =
    let keys m = Set.of_list (module Comp) (Map.keys m) in
    Set.union_list
      (module Comp)
      [ keys o.inherited.decisions; keys o.proposals; keys o.never_virtual ]

  let known_not_materialized p tn =
    match get p tn with Some ((Virtual | Local), _) -> true | _ -> false

  let known_constant p tn = decision_constant (get p tn)
  let known_non_virtual p tn = decision_non_virtual (get p tn)
  let known_virtual p tn = decision_virtual (get p tn)
  let mode_is_unspecified p tn = decision_unspecified (get p tn)
end

let dims_to_string ?(with_axis_numbers = false) arr =
  let dims_s =
    if Lazy.is_val arr.dims then
      let padding = Option.map ~f:fst (Lazy.force arr.padding) in
      Nd.int_dims_to_string ~with_axis_numbers ?padding @@ dims_array arr
    else "<not-in-yet>"
  in
  Ops.prec_string (Lazy.force arr.storage_prec) ^ " prec " ^ dims_s

let header tn =
  (* Derived from the dims and the storage precision whenever the dims are resolved, the same
     condition [dims_to_string] prints them on (gh-ocannl-1369). Display-only: render [<overflow>]
     instead of raising when the byte count overflows [int]. *)
  let mem_size =
    if Lazy.is_val tn.dims then
      match checked_size_in_bytes_peek tn with
      | Some bytes -> Int.to_string_hum bytes
      | None -> "<overflow>"
    else "<not-in-yet>"
  in
  let repeating_nograd_idents = Hashtbl.create ~size:1 (module String) in
  let repeating_grad_idents = Hashtbl.create ~size:1 (module String) in
  [%string
    {|%{id tn} %{label tn} as %{
      styled_ident ~repeating_nograd_idents ~repeating_grad_idents (`Heuristic_ocannl `Dot_grad) tn
    }: %{debug_memory_mode (declared_mode tn)}; %{dims_to_string tn}; mem in bytes: %{mem_size}|}]

module Registry = Stdlib.Weak.Make (struct
  type nonrec t = t

  (* Deliberately keyed by the presentational ([namespace], [id]) pair, not [uid]: [find ~id]
     queries with a mock tnode carrying only the target pair (e.g. to resolve "n42" from debug
     output back to a live node). Note the id-reuse caveat on {!find}. *)
  let equal a1 a2 = equal_int a1.id a2.id && equal_string a1.namespace a2.namespace
  let hash nd = Int.hash nd.id lxor String.hash nd.namespace
end)

let registry = Registry.create 16
let clear_registry () = Registry.clear registry

(* docs/design/signed-index-precision.md: index arithmetic is signed int32 unless [large_models]
   selects int64. Int32 overflow is excluded by contract, not by widening: every index intermediate
   is bounded by some node's extent by projection construction (axis indices by their dims, conv
   affine forms by the padded input dim, flat offsets by numel), so validating the padded element
   count once per node -- here, where dims are forced -- makes every consumer inherit the guarantee.
   Even under [large_models = true], padded dimensions and their product must remain non-negative
   and representable in OCaml [int] so [num_elems] and downstream index arithmetic cannot silently
   wrap. Violation is a hard error naming the node: auto-setting the global flag would be
   inconsistent across already-compiled routines. *)
let validate_padded_numel_contract ~id ~label (dims : Indexing.Dims.t) =
  let name () = get_debug_name ~id ~label () in
  if Indexing.Dims.exists dims ~f:(fun d -> d < 0) then
    raise
    @@ Utils.User_error
         [%string
           "Tensor node %{name ()}: padded dimensions %{Indexing.Dims.to_string dims} contain a \
            negative extent"]
  else if Utils.settings.large_models then
    match checked_numel dims with
    | Some _ -> ()
    | None ->
        raise
        @@ Utils.User_error
             [%string
               "Tensor node %{name ()}: padded element count for dims %{Indexing.Dims.to_string \
                dims} overflows int"]
  else
    match checked_numel ~hi:int32_max dims with
    | Some _ -> ()
    | None -> (
        match checked_numel dims with
        | Some n when n > int32_max ->
            raise
            @@ Utils.User_error
                 [%string
                   "Tensor node %{name ()}: padded element count %{n#Int} exceeds the int32 index \
                    range; set large_models=true to use 64-bit indices"]
        | Some _ ->
            (* Element count is 0 (a 0-extent axis) while another axis exceeds [int32_max]. *)
            raise
            @@ Utils.User_error
                 [%string
                   "Tensor node %{name ()}: padded dimensions %{Indexing.Dims.to_string dims} \
                    exceed the int32 index range; set large_models=true to use 64-bit indices"]
        | None ->
            raise
            @@ Utils.User_error
                 [%string
                   "Tensor node %{name ()}: padded element count for dims \
                    %{Indexing.Dims.to_string dims} overflows int (exceeds the int32 index range)"])

(* The one construction of a node record: every mutable field starts at its fresh-node value. [uid]
   is a parameter rather than minted here: only {!Create} can mint one, and [find_namespaced]'s
   lookup probe is no node. *)
let make ~prec_cell ~dims ~padding ~precision_from_data ~layout_at_creation ~frontend ~kind
    ~zero_valid ?slice_of ~id ~namespace ~uid ~label () =
  let storage_prec = Prec_cell.storage prec_cell in
  {
    delayed_prec_unsafe = prec_cell;
    bounds = Bounds_unknown;
    storage_prec;
    dims;
    padding;
    precision_from_data;
    layout_at_creation;
    id;
    namespace;
    uid;
    label;
    kind_cell = Kind_cell.make ~frontend kind;
    zero_valid;
    slice_of;
    code_name = None;
  }

let namespace_or_current = function
  | Some ns ->
      validate_namespace ns;
      ns
  | None -> !current_namespace

let freeze_padding = Option.map ~f:(fun (margins, neutral) -> (Padding.of_array margins, neutral))

let freeze_lazy_padding padding =
  (* [is_val] also sees an in-progress force as settled. Defer that case until the node needs it. *)
  try Stdlib.Lazy.map_val freeze_padding padding
  with Lazy.Undefined -> Lazy.map padding ~f:freeze_padding

(* tn.dims stores buffer-inclusive (padded) dimensions. *)
let padded_dims ~id ~label ~unpadded_dims ~padding =
  lazy
    (let unpadded = Lazy.force unpadded_dims in
     let padded =
       match Lazy.force padding with
       | None -> unpadded
       | Some (padding_arr, _) ->
           Array.map2_exn unpadded padding_arr ~f:(fun d Ops.{ left; right } ->
               if d < 0 || left < 0 || right < 0 then
                 raise
                 @@ Utils.User_error
                      [%string
                        "Tensor node %{get_debug_name ~id ~label ()}: padded dimension %{d#Int} + \
                         %{left#Int} + %{right#Int} has a negative extent or padding"]
               else
                 match Indexing.Checked.Int.sum ~lo:0 [ d; left; right ] with
                 | Some padded_d -> padded_d
                 | None ->
                     raise
                     @@ Utils.User_error
                          [%string
                            "Tensor node %{get_debug_name ~id ~label ()}: padded dimension \
                             %{d#Int} + %{left#Int} + %{right#Int} overflows int"])
     in
     let padded = Indexing.Dims.of_array padded in
     validate_padded_numel_contract ~id ~label padded;
     padded)

(* The creators, and the only code that can mint a [uid]: [fresh_uid] is defined in here and not
   exported. The alert is on the module, so it covers a creator by the creator being in here; the
   head of this file makes it an error, so a wrapper or alias of a creator outside this module does
   not compile. Add a creator here and to {!Create}'s signature. *)
module Create = struct
  (* The [uid] counter deliberately lives outside any reinitializable session state: uids are never
     reused, so a node-keyed cache entry cannot alias a fresh node. Uids are identity, not data: the
     compiler's choices do not depend on their values or on the gaps between them (gh-ocannl-2053;
     [flip_order_minting] and [build_order_programs] shift them and compare what compiles), so an
     id-neutral window (the frontend's shape-scheme traces, gh-ocannl-1751) mints its discarded
     nodes from this counter too. *)
  let fresh_uid =
    let next_uid = ref 0 in
    fun () ->
      let uid = !next_uid in
      next_uid := uid + 1;
      uid

  let node ?(frontend = false) ?(kind = Computed) ?(zero_valid = false) ?slice_of ?namespace ?stated
      delayed_prec ~id ~label ~unpadded_dims ~padding () =
    let namespace = namespace_or_current namespace in
    let padding = freeze_lazy_padding padding in
    let tn =
      make
        ~prec_cell:(Prec_cell.make ?stated delayed_prec)
        ~dims:(padded_dims ~id ~label ~unpadded_dims ~padding)
        ~padding ~precision_from_data:false ~layout_at_creation:false ~frontend ~kind ~zero_valid
        ?slice_of ~id ~namespace ~uid:(fresh_uid ()) ~label ()
    in
    (* Note: if tensor nodes get non-trivial finalizers, remember to either add an is_finalized flag
       that is checked in the find function, or to convert it to a find_exn function that should
       never be called on potentially GCed nodes. *)
    Registry.add registry tn;
    tn

  (* [from_padded] and [with_reshape] return the tensor node together with a lazy host buffer
     holding the node's initialization data. The buffer is no longer stored on the node; the caller
     (e.g. [Tensor.term], [Persistence.load]) records it in the computation's [host_inits] map so
     each [Context.compile] can upload it into its own context. The laziness is preserved so the
     buffer is shaped only after shape inference completes. *)
  let from_padded ?(frontend = false) ?(mutable_ = true) ?(zero_valid = false) ?namespace ~id ~label
      ~ndarray ~padding () =
    let namespace = namespace_or_current namespace in
    let dims_val = Indexing.Dims.of_array (Nd.dims ndarray) in
    validate_padded_numel_contract ~id ~label dims_val;
    let padding = freeze_padding padding in
    let tn =
      make
        ~prec_cell:(Prec_cell.make (Specified (Nd.get_prec ndarray)))
        ~dims:(lazy dims_val)
        ~padding:(lazy padding)
        ~precision_from_data:true ~layout_at_creation:true ~frontend
        ~kind:(Host_data { mutable_ })
        ~zero_valid ~id ~namespace ~uid:(fresh_uid ()) ~label ()
    in
    Registry.add registry tn;
    (tn, lazy ndarray)

  let with_reshape ?(frontend = false) ?(mutable_ = true) ?(zero_valid = false) ~id ~label
      ~base_ndarray ~unpadded_dims ~padding ~from_padded () =
    let namespace = !current_namespace in
    let node_name = get_debug_name ~namespace ~id ~label () in
    let debug = "Host array for " ^ node_name in
    let prec_val = Nd.get_prec base_ndarray in
    let padding = freeze_lazy_padding padding in
    let dims = padded_dims ~id ~label ~unpadded_dims ~padding in
    let checked_count ~what d =
      match checked_numel_list (Array.to_list d) with
      | Some n -> n
      | None ->
          raise
          @@ Utils.User_error
               [%string
                 "Tensor node %{node_name}: %{what} element count for dims \
                  %{Indexing.dims_to_string d} overflows int or is negative"]
    in
    let init_buffer =
      lazy
        (let semantic_dims = Lazy.force unpadded_dims in
         let padded_dims = Indexing.Dims.to_array (Lazy.force dims) in
         let target_padding = Lazy.force padding in
         match (target_padding, from_padded) with
         | None, _ | _, true ->
             (* Use reshape to conform to inferred dims. [Nd.reshape] rather than a bare
                [Bigarray.reshape]: the view shares the source's bytes, and only the former keeps
                the source -- and hence its host-memory accounting -- alive for the view's
                lifetime. *)
             let total_elems = checked_count ~what:"target" padded_dims in
             let source_total = checked_count ~what:"source" (Nd.dims base_ndarray) in
             if total_elems <> source_total then
               raise
               @@ Utils.User_error
                    [%string
                      "Tnode.Create.with_reshape: target dims %{Nd.int_dims_to_string padded_dims} \
                       require %{total_elems#Int} elements but source has %{source_total#Int} \
                       elements"];
             Nd.reshape base_ndarray padded_dims
         | Some _, false ->
             (* Check total elements match, allowing shape differences, before allocating target. *)
             let source_dims = Nd.dims base_ndarray in
             let source_total = checked_count ~what:"source" source_dims in
             let data_total = checked_count ~what:"target data" semantic_dims in
             if source_total <> data_total then
               invalid_arg
                 [%string
                   "Tnode.Create.with_reshape: source has %{source_total#Int} elements but target \
                    data area has %{data_total#Int} elements"];
             (* Create new bigarray with padding and copy source into non-padding parts.
                semantic_dims are the data area dimensions (without padding). *)
             let target =
               Nd.create_array ~debug prec_val ~dims:padded_dims ~padding:target_padding
             in
             (* Use C function for efficient copying *)
             let source = Nd.reshape base_ndarray semantic_dims in
             Nd.copy_with_padding ~source ~target ~padding:(Option.value_exn target_padding |> fst);
             target)
    in
    let tn =
      make
        ~prec_cell:(Prec_cell.make (Specified prec_val))
        ~dims ~padding ~precision_from_data:true ~layout_at_creation:false ~frontend
        ~kind:(Host_data { mutable_ })
        ~zero_valid ~id ~namespace ~uid:(fresh_uid ()) ~label ()
    in
    Registry.add registry tn;
    (tn, init_buffer)
end
[@@alert frontend_unrecorded "a value that creates a node belongs in module Create"]

let initial_default_prec =
  Ops.prec_of_string (Utils.get_global_arg ~default:"single" ~arg_name:"default_prec")

let find_namespaced =
  let mock =
    make
      ~prec_cell:(Prec_cell.make (Specified initial_default_prec))
      ~dims:(lazy (Indexing.Dims.of_array [||]))
      ~padding:(lazy None)
      ~precision_from_data:false ~layout_at_creation:false ~frontend:false ~kind:Computed
      ~zero_valid:false ~id:(-1) ~namespace:default_namespace ~uid:(-1) ~label:[] ()
  in
  (* Caveat: ([namespace], [id]) pairs are reused across a [Tensor.unsafe_reinitialize] into the
     same namespace, so if a pre-reinitialization node with this pair is still reachable, lookups
     may return it instead of the current session's node. Debug-resolution only; identity-sensitive
     code must hold the tnode itself. *)
  fun ~namespace ~id -> Registry.find_opt registry { mock with id; namespace }

(* Session-internal resolution: the ambient {!current_namespace} is what these callers mean. *)
let find ~id = find_namespaced ~namespace:!current_namespace ~id

(* gh-560: cleanups to run before an accessibility snapshot ([print_accessible_headers]). The
   snapshot's subject is user-code liveness, so caches above this module in the dependency order
   (the [Low_level] analysis cache, rewrite-tier memos) register themselves here to be dropped first
   — nodes retained only by a compiler cache must not report as accessible. *)
let before_accessibility_snapshot : (unit -> unit) list ref = ref []

let register_before_accessibility_snapshot f =
  before_accessibility_snapshot := f :: !before_accessibility_snapshot

let print_accessible_headers ?(pred = fun _ -> true) () =
  Stdio.printf "Tnode: collecting accessible arrays...%!\n";
  List.iter !before_accessibility_snapshot ~f:(fun f -> f ());
  Stdlib.Gc.full_major ();
  let results =
    Registry.fold
      (fun arr acc -> if pred arr then ((arr.namespace, arr.id), header arr) :: acc else acc)
      registry []
  in
  List.sort results ~compare:(fun ((ns_a, a), _) ((ns_b, b), _) ->
      let c = compare_string ns_a ns_b in
      if c <> 0 then c else compare_int a b)
  |> List.iter ~f:(fun (_, header) -> Stdio.print_endline header);
  Stdio.printf "Tnode: Finished printing headers.%!\n"
