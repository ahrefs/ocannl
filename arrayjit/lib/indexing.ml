open Base

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_INDEXING=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_INDEXING"]

type symbol = Symbol of int [@@deriving compare, equal, sexp, hash, variants]

let unique_id = ref 1

let get_symbol () =
  let uid = !unique_id in
  Int.incr unique_id;
  Symbol uid

let discarding_symbols f =
  let saved = !unique_id in
  Exn.protect ~f ~finally:(fun () -> unique_id := saved)

module CompareSymbol = struct
  type t = symbol = Symbol of int [@@deriving compare, equal, sexp, hash]
end

module Symbol = struct
  include CompareSymbol
  include Comparator.Make (CompareSymbol)
end

(* [i386] in [C_syntax.system_macro_idents] is a predefined macro in GNU C on 32-bit x86. It is also
   a free name to the kernel cache's canonicalizer on every target, so emitting it makes just this
   symbol number escape renaming (gh-ocannl-1932). A leading zero keeps the index namespace and is
   injective: no other integer's decimal spelling starts with zero. *)
let symbol_ident (Symbol s) = if s = 386 then "i0386" else "i" ^ Int.to_string s

(* [digits_then_end_or_underscore s ~pos] is whether [s] has one or more digits from [pos], followed
   by the end of [s] or a [_]. *)
let digits_then_end_or_underscore s ~pos =
  let len = String.length s in
  let stop = ref pos in
  while !stop < len && Char.is_digit s.[!stop] do
    Int.incr stop
  done;
  !stop > pos && (!stop = len || Char.equal s.[!stop] '_')

let in_symbol_ident_namespace name =
  String.is_prefix name ~prefix:"i" && digits_then_end_or_underscore name ~pos:1

type 'a environment = 'a Map.M(Symbol).t [@@deriving sexp]

type static_symbol = {
  static_symbol : symbol;
  mutable static_range : int option; [@compare.ignore] [@equal.ignore] [@hash.ignore]
      (** Mutable on purpose, though only tests write it (through {!set_static_range}): the analysis
          caches key on the range ([Low_level.analysis_digest] hashes it), so a re-declared range
          misses rather than reusing an analysis made under the old one (gh-ocannl-1624). *)
  mutable used_as_extent : bool; [@compare.ignore] [@equal.ignore] [@hash.ignore] [@sexp.bool]
      (** The symbol is used as a symbolic dimension (gh-490): its bound value is a size in
          [[0, static_range]] (inclusive -- buffers are sized [static_range]), rather than an index
          in [\[0, static_range)]. Set by [Row.get_sym_dim]. *)
  mutable used_as_slice : bool; [@compare.ignore] [@equal.ignore] [@hash.ignore] [@sexp.bool]
      (** The symbol is used as a batch-slice index ([@|]): its bound value indexes an axis of size
          [static_range], so the strict [\[0, static_range)] validation must apply. Set by the
          [Batch_slice] shape logic; mutually exclusive with [used_as_extent] (a single binding
          cannot be validated both inclusively and strictly). *)
}
[@@deriving compare, equal, sexp, hash]

let make_static_symbol ?static_range ?used_as static_symbol =
  {
    static_symbol;
    static_range;
    used_as_extent = Option.exists used_as ~f:(Poly.equal `Extent);
    used_as_slice = Option.exists used_as ~f:(Poly.equal `Slice);
  }

let set_static_range s static_range = s.static_range <- static_range

type 'a bindings = Empty | Bind of static_symbol * (int -> 'a) bindings [@@deriving sexp_of]

let bound_symbols bs =
  let rec loop : 'a. 'a bindings -> static_symbol list =
   fun (type a) (b : a bindings) -> match b with Empty -> [] | Bind (s, bs) -> s :: loop bs
  in
  (* Reverse order to match [lowered_bindings]. *)
  List.rev @@ loop bs

(** Helps lowering the bindings. *)
type ('r, 'idcs, 'p1, 'p2) variadic =
  | Result of 'r
  | Param_idx of int ref * (int -> 'r, int -> 'idcs, 'p1, 'p2) variadic
  | Param_1 of 'p1 option ref * ('p1 -> 'r, 'idcs, 'p1, 'p2) variadic
  | Param_2 of 'p2 option ref * ('p2 -> 'r, 'idcs, 'p1, 'p2) variadic
  | Param_2f :
      ('p2f -> 'p2) * 'p2f option ref * ('p2 -> 'r, 'idcs, 'p1, 'p2) variadic
      -> ('r, 'idcs, 'p1, 'p2) variadic

type unit_bindings = (unit -> unit) bindings [@@deriving sexp_of]
type lowered_bindings = (static_symbol, int ref) List.Assoc.t [@@deriving sexp_of]

(** [apply run_variadic ()] applies the parameters in reverse order to how they appear in the
    [run_variadic] list. *)
let rec apply : 'r 'idcs 'p1 'p2. ('r, 'idcs, 'p1, 'p2) variadic -> 'r =
 fun (type r idcs p1 p2) (f : (r, idcs, p1, p2) variadic) ->
  match f with
  | Result rf -> rf
  | Param_idx (i, more) -> apply more !i
  | Param_1 ({ contents = Some p1 }, more) -> apply more p1
  | Param_2 ({ contents = Some p2 }, more) -> apply more p2
  | Param_2f (pf, { contents = Some p2 }, more) -> apply more @@ pf p2
  | Param_1 ({ contents = None }, _) -> invalid_arg "Indexing.apply: Param_1 missing value"
  | Param_2 ({ contents = None }, _) -> invalid_arg "Indexing.apply: Param_2 missing value"
  | Param_2f (_, { contents = None }, _) -> invalid_arg "Indexing.apply: Param_2 missing value"

let lowered_bindings bs vs =
  let rec loop : 'r 'idcs. 'idcs bindings * ('r, 'idcs, 'p1, 'p2) variadic -> lowered_bindings =
   fun (type r idcs) (f : idcs bindings * (r, idcs, 'p1, 'p2) variadic) ->
    match f with
    | Empty, Result _ -> []
    | Bind (s, bs), Param_idx (i, vs) -> (s, i) :: loop (bs, vs)
    | bs, Param_1 (_, vs) -> loop (bs, vs)
    | bs, Param_2 (_, vs) -> loop (bs, vs)
    | bs, Param_2f (_, _, vs) -> loop (bs, vs)
    | Empty, _ -> assert false
    | Bind _, Result _ -> assert false
  in
  (* Reverse order because [apply] above also reverses the order! *)
  List.rev @@ loop (bs, vs)

let find_exn (bs : lowered_bindings) = List.Assoc.find_exn ~equal:equal_static_symbol bs

(* gh-ocannl-940: the value a launch parameter's cell holds from linking until the caller assigns
   it. Out of band for every legal value (they are non-negative), so an unassigned parameter is told
   apart from one the caller set to 0 without changing the cell's type -- the caller's [find_exn
   bindings sym := v] stays the way to assign one. *)
let unassigned_launch_value = Int.min_value
let fresh_launch_param () = ref unassigned_launch_value
let launch_param_assigned r = !r <> unassigned_launch_value

let launch_param_kind { used_as_extent; used_as_slice; _ } =
  if used_as_extent then "symbolic extent"
  else if used_as_slice then "batch-slice index"
  else "static index"

let unassigned_message syms =
  Printf.sprintf
    "Indexing: launch parameter(s) never assigned: %s. Backend linking leaves every launch \
     parameter unassigned; write each one's value -- 0 included -- through [Indexing.find_exn \
     routine.bindings sym := v] before running"
    (String.concat ~sep:", "
       (List.map syms ~f:(fun s ->
            Printf.sprintf "%s (%s)" (symbol_ident s.static_symbol) (launch_param_kind s))))

let get_static_symbol ?static_range bindings =
  let s = make_static_symbol ?static_range (get_symbol ()) in
  (s, Bind (s, bindings))

(** Validates a launch-parameter value against its declared range (minimum 0 is implicit) and, when
    [width64] is false, against the int32 index width (docs/design/signed-index-precision.md:
    bind-time validation mirroring tinygrad's [bind] assert; one host compare per launch). The
    per-routine node-extent contract is NOT sound for launch parameters -- value-embedded parameters
    (step counters) take runtime values unrelated to any touched node's extent -- so narrowing an
    unbounded parameter requires declaring (and thereby bind-validating) a range. *)
let validate_bound_value ?(width64 = false)
    ({ static_symbol; static_range; used_as_extent; used_as_slice = _ } as s : static_symbol)
    (v : int) =
  let ident = symbol_ident static_symbol in
  if v = unassigned_launch_value then raise @@ Utils.User_error (unassigned_message [ s ]);
  if v < 0 then
    raise
    @@ Utils.User_error
         (Printf.sprintf "Indexing: bound value %d for static index %s is negative" v ident);
  (* The width check applies regardless of a declared range: a range wider than the emitted
     parameter width does not make an unrepresentable value representable. *)
  if (not width64) && v > 2147483647 then
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Indexing: bound value %d for static index %s exceeds the int32 index width; enable \
             large_models for 64-bit indices"
            v ident);
  match static_range with
  | Some range when used_as_extent && v > range ->
      (* An extent (gh-490 symbolic dimension) is a size: the full range is a legal value. *)
      raise
      @@ Utils.User_error
           (Printf.sprintf
              "Indexing: bound value %d for symbolic extent %s exceeds its declared maximum %d" v
              ident range)
  | Some range when (not used_as_extent) && v >= range ->
      raise
      @@ Utils.User_error
           (Printf.sprintf
              "Indexing: bound value %d for static index %s exceeds its declared range [0, %d)" v
              ident range)
  | Some _ | None -> ()

let validate_lowered_bindings ?width64 (bs : lowered_bindings) =
  (* Every unassigned parameter in one message, ahead of the value checks: a caller who forgot
     several learns of all of them at once. *)
  (match List.filter_map bs ~f:(fun (s, r) -> Option.some_if (not (launch_param_assigned r)) s) with
  | [] -> ()
  | unassigned -> raise @@ Utils.User_error (unassigned_message unassigned));
  List.iter bs ~f:(fun (s, r) -> validate_bound_value ?width64 s !r)

let launch_cell ~caller (bs : lowered_bindings) s =
  match List.Assoc.find bs ~equal:equal_static_symbol s with
  | None ->
      raise
      @@ Utils.User_error
           (Printf.sprintf "%s: %s is not a launch parameter of the bindings given" caller
              (symbol_ident s.static_symbol))
  | Some r -> r

let set_launch_value ?width64 ~caller (bs : lowered_bindings) s v =
  let r = launch_cell ~caller bs s in
  validate_bound_value ?width64 s v;
  r := v

(* gh-ocannl-1629: the launch values of a routine a library entry point runs on the caller's behalf.
   A ranged parameter -- a batch-slice index, a ranged static index, a symbolic extent -- has no
   neutral value: 0 is the first slice or the empty extent, which is the silent "forgot to assign"
   gh-ocannl-940 refuses. An unranged one (a step counter) keeps 0. [ranged] is the caller's (it
   names the kind of a ranged parameter): a batch-slice role is claimed during shape inference,
   ahead of the flag this module can see. *)
let resolve_launch_values ~caller ~hint ~ranged values symbols : lowered_bindings =
  let bs = List.map symbols ~f:(fun s -> (s, fresh_launch_param ())) in
  (* The values are written, not validated: what a value is validated against (an index's strict
     range or an extent's inclusive one) is a role shape inference commits only at lowering, after
     this runs. The run validates them, as it does any caller's. *)
  List.iter values ~f:(fun (s, v) ->
      let r = launch_cell ~caller bs s in
      if launch_param_assigned r then
        raise
        @@ Utils.User_error
             (Printf.sprintf "%s: launch parameter %s is given a value twice" caller
                (symbol_ident s.static_symbol));
      r := v);
  (match
     List.filter_map bs ~f:(fun (s, r) ->
         if launch_param_assigned r then None else Option.map (ranged s) ~f:(fun kind -> (s, kind)))
   with
  | [] -> ()
  | missing ->
      raise
      @@ Utils.User_error
           (Printf.sprintf
              "%s: ranged launch parameter(s) given no value: %s. Running at 0 would silently run \
               only the first slice (or the empty extent); %s"
              caller
              (String.concat ~sep:", "
                 (List.map missing ~f:(fun (s, kind) ->
                      Printf.sprintf "%s (%s, range %s)" (symbol_ident s.static_symbol) kind
                        (Option.value_map s.static_range ~default:"inferred" ~f:Int.to_string))))
              hint));
  List.iter bs ~f:(fun (_, r) -> if not (launch_param_assigned r) then r := 0);
  bs

let copy_launch_values ~from (bs : lowered_bindings) =
  List.iter bs ~f:(fun (s, r) -> r := !(find_exn from s))

(** Dimensions to string, ["x"]-separated, e.g. 1x2x3 for batch dims 1, input dims 3, output dims 2.
    Outputs ["-"] for empty dimensions. *)
let dims_to_string ?(with_axis_numbers = false) dims =
  if Array.is_empty dims then "-"
  else if with_axis_numbers then
    String.concat_array ~sep:" x "
    @@ Array.mapi dims ~f:(fun d s -> Int.to_string d ^ ":" ^ Int.to_string s)
  else String.concat_array ~sep:"x" @@ Array.map dims ~f:Int.to_string

module Dims = struct
  type t = int array [@@deriving sexp_of, equal]

  let of_array = Array.copy
  let equal_array = equal
  let to_array = Array.copy
  let to_list = Array.to_list
  let to_string dims = dims_to_string dims
  let length = Array.length
  let is_empty = Array.is_empty
  let get = Array.get
  let fold = Array.fold
  let exists = Array.exists
  let for_all = Array.for_all
  let for_alli = Array.for_alli
  let map = Array.map
  let map2_exn = Array.map2_exn
end

module Checked_internal = struct
  module Make (I : Int.S) = struct
    type t = I.t

    let in_range ?(lo = I.min_value) ?(hi = I.max_value) v =
      if I.(v >= lo && v <= hi) then Some v else None

    (* Operands outside the bounds refuse even when the exact result would fit: a tightened bound is
       a magnitude policy over every value the computation touches. *)
    let both ?lo ?hi a b =
      Option.is_some (in_range ?lo ?hi a) && Option.is_some (in_range ?lo ?hi b)

    let add_overflows a b r = I.((b > zero && r < a) || (b < zero && r > a))

    let add ?lo ?hi a b =
      if not (both ?lo ?hi a b) then None
      else
        let r = I.(a + b) in
        if add_overflows a b r then None else in_range ?lo ?hi r

    let sub ?lo ?hi a b =
      if not (both ?lo ?hi a b) then None
      else
        let r = I.(a - b) in
        if I.((b > zero && r > a) || (b < zero && r < a)) then None else in_range ?lo ?hi r

    let neg ?lo ?hi a =
      if Option.is_none (in_range ?lo ?hi a) || I.(a = min_value) then None
      else in_range ?lo ?hi (I.neg a)

    let mul ?lo ?hi a b =
      if not (both ?lo ?hi a b) then None
      else if I.(a = zero || b = zero) then in_range ?lo ?hi I.zero
      else if I.((a = minus_one && b = min_value) || (b = minus_one && a = min_value)) then None
      else
        let r = I.(a * b) in
        if I.(r / a = b) then in_range ?lo ?hi r else None

    let fold ~f ~init ?lo ?hi l =
      List.fold l ~init:(in_range ?lo ?hi init) ~f:(fun acc x -> Option.bind acc ~f:(f ?lo ?hi x))

    let sum ?lo ?hi l = fold ~f:add ~init:I.zero ?lo ?hi l
    let product ?lo ?hi l = fold ~f:mul ~init:I.one ?lo ?hi l
  end

  module Int = Make (Int)
end

module Checked = struct
  module type S = sig
    type t

    val in_range : ?lo:t -> ?hi:t -> t -> t option
    val add : ?lo:t -> ?hi:t -> t -> t -> t option
    val sub : ?lo:t -> ?hi:t -> t -> t -> t option
    val neg : ?lo:t -> ?hi:t -> t -> t option
    val mul : ?lo:t -> ?hi:t -> t -> t -> t option
    val sum : ?lo:t -> ?hi:t -> t list -> t option
    val product : ?lo:t -> ?hi:t -> t list -> t option
  end

  module Make (I : Int.S) : S with type t = I.t = Checked_internal.Make (I)
  module Int : S with type t = int = Checked_internal.Int
  module Int64 : S with type t = int64 = Make (Int64)
end

exception Coalesce_overflow
exception Coalesce_overflow_symbol of symbol

(* Single coalescing core shared by the refusing and option-returning entry points: uses
   [Checked_internal.Int.add_overflows] directly so duplicate-symbol additions allocate no option
   wrappers, and raises the constant [Coalesce_overflow] inside [Map.update]'s callback so that
   closure captures only [coeff] (the same single-field closure as unchecked coalescing), attaching
   [s] outside the callback on the rare overflow path. *)
let coalesce_affine_terms_raw symbols =
  List.fold symbols
    ~init:(Map.empty (module Symbol))
    ~f:(fun acc (coeff, s) ->
      match
        Map.update acc s ~f:(function
          | None -> coeff
          | Some c0 ->
              let sum = c0 + coeff in
              if Checked_internal.Int.add_overflows c0 coeff sum then
                Stdlib.raise_notrace Coalesce_overflow
              else sum)
      with
      | acc -> acc
      | exception Coalesce_overflow -> Stdlib.raise_notrace (Coalesce_overflow_symbol s))
  |> Map.to_alist
  |> List.filter_map ~f:(fun (s, c) -> if c = 0 then None else Some (c, s))

let coalesce_affine_terms_opt symbols =
  match coalesce_affine_terms_raw symbols with
  | terms -> Some terms
  | exception Coalesce_overflow_symbol _ -> None

(** Coalesce an affine [symbols] list into canonical [(coeff, symbol)] terms: repeated symbols are
    summed and zero-coefficient terms dropped. Order is unspecified. *)
let coalesce_affine_terms symbols =
  match coalesce_affine_terms_raw symbols with
  | terms -> terms
  | exception Coalesce_overflow_symbol s ->
      invalid_arg
        (Printf.sprintf "Indexing.coalesce_affine_terms: coefficient sum for %s overflows int"
           (symbol_ident s))

type affine_index = { symbols : (int * symbol) list; offset : int }
[@@deriving compare, equal, sexp]

type axis_index =
  | Fixed_idx of int  (** A fixed position along an axis *)
  | Iterator of symbol  (** A simple iterator symbol *)
  | Affine of affine_index
      (** An affine combination of symbols with coefficients and an offset. Represents:

          Σ(coeff_i * symbol_i) + offset

          For convolutions: [symbols = [(stride, i1); (dilation, i2)]] and [offset = ~-padding].
          Note: for readability, we use [Fixed_idx] and [Iterator] as separate variants and require
          [Affine] to not be ambiguous: [symbols] should be longer than 1 or have a coefficient
          different from 1 and 0, or a nonzero offset. Construction goes through [affine]. *)
  | Sub_axis
      (** This axis belongs to an adjacent multi-axis index. Rendering rule ([C_syntax]'s row-major
          Horner sum): the axis contributes no term but keeps its stride, so the accumulated offset
          is multiplied through by its dim. A [Sub_axis] run BEFORE a component makes that component
          a flattened index over the run's extent product — [[Sub_axis; Iterator f]] over dims
          [[H; E]] addresses [f] for [0 <= f < H*E]: the COMPOSED, always-affine direction, written
          by lowering's flat stores and by [Schedule.Coalesce] (gh-ocannl-1165), and read as one
          coordinate by [Affine.view]. A trailing [Sub_axis] (no component after it) adds zero:
          index 0 of its own axis, as in [Row]'s flat stores with a trailing unit axis. Decomposing
          a merged index ([f / E], [f mod E]) is never expressed — a pair is merged only when no
          access uses one component alone. Per-axis consumers must not read the flattened component
          against its own axis's dim ([Affine.axis_extents]). *)
  | Concat of symbol list
      (** This axis is formed by concatenating multiple axes, each represented by an iterator
          symbol. [Concat] indices are eliminated during lowering. *)
[@@deriving compare, equal, sexp]

let of_coalesced ~symbols ~offset =
  match symbols with
  | [] -> Fixed_idx offset
  | [ (1, s) ] when offset = 0 -> Iterator s
  | symbols -> Affine { symbols; offset }

let affine_opt ~symbols ~offset =
  match coalesce_affine_terms_raw symbols with
  | symbols -> Some (of_coalesced ~symbols ~offset)
  | exception Coalesce_overflow_symbol _ -> None

(** The only construction boundary for affine indices. *)
let affine ~symbols ~offset =
  match coalesce_affine_terms_raw symbols with
  | symbols -> of_coalesced ~symbols ~offset
  | exception Coalesce_overflow_symbol s ->
      invalid_arg
        (Printf.sprintf "Indexing.affine: coefficient sum for %s overflows int" (symbol_ident s))

let index_alike idx1 idx2 =
  equal_axis_index idx1 idx2
  ||
  match (idx1, idx2) with
  | Iterator s, Concat [ s' ] | Concat [ s' ], Iterator s -> equal_symbol s s'
  | _ -> false

(* Deserialization observes the same invariant as programmatic construction. *)
let sexp_of_axis_index idx =
  match sexp_of_axis_index idx with
  | Sexp.List [ Sexp.Atom "Affine"; Sexp.List fields ] -> Sexp.List (Sexp.Atom "Affine" :: fields)
  | sexp -> sexp

let axis_index_of_sexp sexp =
  (* Preserve the former inline-record wire format when sealing the payload. *)
  let sexp =
    match sexp with
    | Sexp.List (Sexp.Atom "Affine" :: fields) -> Sexp.List [ Sexp.Atom "Affine"; Sexp.List fields ]
    | sexp -> sexp
  in
  match axis_index_of_sexp sexp with
  | Affine { symbols; offset } -> affine ~symbols ~offset
  | idx -> idx

(** Whether the value of [idx] depends on [s]: [s] is the axis's own iterator, appears as a term of
    its affine combination, or is one of the iterators a [Concat] axis is formed from. A
    [Fixed_idx]ed or [Sub_axis] axis mentions nothing. *)
let axis_index_mentions_symbol (s : symbol) (idx : axis_index) : bool =
  match idx with
  | Iterator s' -> equal_symbol s s'
  | Affine { symbols; _ } -> List.exists symbols ~f:(fun (_, s') -> equal_symbol s s')
  | Concat syms -> List.exists syms ~f:(equal_symbol s)
  | Fixed_idx _ | Sub_axis -> false

(** {!axis_index_mentions_symbol} over a set of symbols: whether [idx] depends on any of [syms]. *)
let axis_index_mentions_any (syms : symbol list) (idx : axis_index) : bool =
  List.exists syms ~f:(fun s -> axis_index_mentions_symbol s idx)

let symbols_of_index (idx : axis_index) : symbol list =
  match idx with
  | Iterator s -> [ s ]
  | Affine { symbols; _ } -> List.map symbols ~f:snd
  | Concat syms -> syms
  | Fixed_idx _ | Sub_axis -> []

let mentions_nonstatic ~statics idx =
  List.exists (symbols_of_index idx) ~f:(fun s -> not (Set.mem statics s))

type index_terms = Terms of (int * symbol) list * int | Flattened | Concatenated

let terms_of_index (idx : axis_index) : index_terms =
  match idx with
  | Fixed_idx k -> Terms ([], k)
  | Iterator s -> Terms ([ (1, s) ], 0)
  | Affine { symbols; offset } -> Terms (symbols, offset)
  | Sub_axis -> Flattened
  | Concat _ -> Concatenated

let affine_terms idx = match terms_of_index idx with Terms (ts, o) -> Some (ts, o) | _ -> None

let rename_symbols ~f (idx : axis_index) : axis_index =
  match idx with
  | Fixed_idx _ | Sub_axis -> idx
  | Iterator s -> Iterator (f s)
  | Affine { symbols; offset } ->
      affine ~symbols:(List.map symbols ~f:(fun (c, s) -> (c, f s))) ~offset
  | Concat syms -> Concat (List.map syms ~f)

let subst_affine sub (idx : axis_index) : axis_index option =
  let ( let* ) x f = Option.bind x ~f in
  let* terms, offset = affine_terms idx in
  let images = List.map terms ~f:(fun (_, s) -> sub s) in
  (* An index no image touches comes back as it is, so a walker substituting into a whole program
     keeps every untouched index physically shared. *)
  if List.for_all images ~f:Option.is_none then Some idx
  else
    let* parts =
      List.map2_exn terms images ~f:(fun (c, s) image ->
          match image with
          | None -> Some ([ (c, s) ], 0)
          | Some i' ->
              let* ts, o = affine_terms i' in
              let* ts' =
                List.map ts ~f:(fun (c', s') ->
                    Option.map (Checked.Int.mul c c') ~f:(fun cc -> (cc, s')))
                |> Option.all
              in
              let* o' = Checked.Int.mul c o in
              Some (ts', o'))
      |> Option.all
    in
    let* offset' =
      List.fold parts ~init:(Some offset) ~f:(fun acc (_, o) ->
          Option.bind acc ~f:(fun a -> Checked.Int.add a o))
    in
    let* symbols = coalesce_affine_terms_opt (List.concat_map parts ~f:fst) in
    Some (of_coalesced ~symbols ~offset:offset')

let subst_symbol sym ~by (idx : axis_index) : axis_index =
  match idx with
  | Sub_axis | Concat _ -> idx
  | _ -> (
      match subst_affine (fun s -> Option.some_if (equal_symbol s sym) by) idx with
      | Some idx -> idx
      | None ->
          if Option.is_none (affine_terms by) then
            invalid_arg "Indexing.subst_symbol: the image has no affine decomposition"
          else invalid_arg "Indexing.subst_symbol: affine substitution overflows int")

type affine_range = Bounded of (int * int) | Unbounded | Overflow

let affine_range ?lo ?hi ~range (terms, offset) =
  let open Checked.Int in
  (* The known terms' subtotal is kept past an unknown range, and checked like any other: a detected
     overflow outranks [Unbounded], so where an unknown term sits cannot hide one. *)
  let step acc (c, s) =
    Option.bind acc ~f:(fun (l, h, known) ->
        match range s with
        | None -> Some (l, h, false)
        | Some (slo, shi) ->
            Option.bind
              (Option.both (mul ?lo ?hi c slo) (mul ?lo ?hi c shi))
              ~f:(fun (a, b) ->
                Option.map
                  (Option.both (add ?lo ?hi l (min a b)) (add ?lo ?hi h (max a b)))
                  ~f:(fun (l, h) -> (l, h, known))))
  in
  match
    List.fold terms ~init:(Option.map (in_range ?lo ?hi offset) ~f:(fun o -> (o, o, true))) ~f:step
  with
  | None -> Overflow
  | Some (l, h, true) -> Bounded (l, h)
  | Some (_, _, false) -> Unbounded

let statics_set (statics : static_symbol list) : Set.M(Symbol).t =
  Set.of_list (module Symbol) (List.map statics ~f:(fun s -> s.static_symbol))

type str_osym_map = (string, symbol option, Base.String.comparator_witness) Base.Map.t

type projections_debug = { spec : string; derived_for : Sexp.t; trace : (string * int) list }
[@@deriving sexp]

let unique_debug_id =
  let projections_uid = ref 0 in
  fun () ->
    Int.incr projections_uid;
    !projections_uid

type component = (int * symbol) list [@@deriving compare, equal, sexp]
(** One component of the product space: its [(dimension, iterator)] segments. Singleton except for
    concatenation components, which are a connected component of symbols participating in
    concatenated axes -- their segments are iterated SEQUENTIALLY, one loop each, in list order.
    Pairing the dimension with its iterator makes the same-index invariant structural: there is no
    way to hold a dimension whose iterator is elsewhere (gh-ocannl-775). *)

type projections = {
  components : component array;
      (** The product space that an operation should parallelize (map-reduce) over: one component
          per iterated axis (concatenation of the relevant batch, output, input axes), each carrying
          its segments' dimensions and iterator symbols. Iterators may be shared between operations;
          lowering creates fresh symbols for loop indices. *)
  lhs_dims : int array;  (** The dimensions of the LHS array. *)
  rhs_dims : int array array;
      (** The dimensions of the RHS arrays, needed for deriving projections from other projections.
      *)
  project_lhs : axis_index array;
      (** A projection that takes a [components]-bound index and produces an index into the result
          of an operation. *)
  project_rhs : axis_index array array;
      (** [project_rhs.(i)] Produces an index into the [i+1]th argument of an operation. *)
  extent_syms : (symbol option * static_symbol) list;
      (** gh-490 symbolic extents: associates the product iterator, when there is one, with the
          static symbol whose bound value is the axis's runtime extent. The corresponding segment's
          dimension is the maximum extent (the symbol's declared range); lowering guards the loop
          body with [iterator < value] when the symbol is among the routine's bindings. A
          maximum-one axis has no iterator and is retained as [None], so consumers that cannot honor
          dynamic extents can still reject it explicitly (gh-ocannl-817). *)
  debug_info : (projections_debug[@sexp.ignore] [@compare.ignore] [@equal.ignore]);
}
[@@deriving compare, equal, sexp]
(** All the information relevant for code generation. *)

let iterated dim = dim > 1

(** Every product iterator of [p], across all components and all their segments. *)
let all_iterators (p : projections) : symbol list =
  Array.to_list p.components |> List.concat_map ~f:(List.map ~f:snd)

(** The per-segment dimension of every product iterator of [p]. *)
let iterator_sizes (p : projections) : int Map.M(Symbol).t =
  Array.fold p.components
    ~init:(Map.empty (module Symbol))
    ~f:(fun acc comp ->
      List.fold comp ~init:acc ~f:(fun acc (d, iter) -> Map.set acc ~key:iter ~data:d))

let mixed_radix_injective (digits : (int * int) list) =
  let module C = Checked.Int in
  (not (List.exists digits ~f:(fun (c, _) -> c = Int.min_value)))
  &&
  let sorted =
    List.sort
      (List.map digits ~f:(fun (c, w) -> (abs c, w)))
      ~compare:(fun (c1, _) (c2, _) -> Int.compare c1 c2)
  in
  (* [acc] is the largest value the digits so far reach; a step it does not exceed — or a value the
     integer cannot hold — proves nothing. *)
  let rec check acc = function
    | [] -> true
    | (c, w) :: rest -> (
        match C.add 1 acc with
        | Some threshold when c >= threshold -> (
            match Option.bind (Option.bind (C.sub w 1) ~f:(C.mul c)) ~f:(C.add acc) with
            | Some acc -> check acc rest
            | None -> false)
        | _ -> false)
  in
  check 0 sorted

(* gh-133 Stage B: injectivity of an affine LHS map over its non-static symbols.

   [symbol_range s] is the loop width of [s] (>= 1); a width of 1 marks a static / range-1 symbol,
   which is pinned from the start and ignored for injectivity (it contributes a single value).

   A single position [Σ cᵢ·sᵢ + offset] is injective on its remaining (non-pinned, non-static)
   symbols when, sorting them by ascending [abs coeff], every term k >= 2 satisfies the mixed-radix
   criterion [abs c_k >= 1 + Σ_{i<k} abs c_i · (range_i − 1)]. The offset never affects injectivity.
   This is sufficient, not necessary (e.g. [3·a + 4·b] over ranges [(3, 2)] is rejected though
   distinct), matching the proposal's known-incomplete case.

   The whole-LHS criterion is a pinning fixpoint: pin static/range-1 symbols, then repeatedly pin
   the residual symbols of any position that passes the per-position criterion once already-pinned
   terms are removed. The map is injective iff every non-static symbol is eventually pinned. This
   accepts triangular maps such as [(s1, s1 + s2)] (position 1 pins s1, then position 2 pins s2).

   [Concat] axes partition their range across disjoint sub-ranges, so each concat symbol is pinned
   directly (preserving the pre-Stage-B treatment); [Fixed_idx]/[Sub_axis] carry no symbol. *)
let affine_injective ~symbol_range (project_lhs : axis_index array) : bool =
  let dyn s = symbol_range s > 1 in
  (* Every non-static symbol that must be pinned for the map to be injective. *)
  let add_dyn acc ss =
    List.fold ss ~init:acc ~f:(fun acc s -> if dyn s then Set.add acc s else acc)
  in
  let all_syms =
    Array.fold project_lhs
      ~init:(Set.empty (module Symbol))
      ~f:(fun acc idx ->
        match idx with
        | Iterator s -> add_dyn acc [ s ]
        | Affine { symbols; _ } -> add_dyn acc (List.map symbols ~f:snd)
        | Concat syms -> add_dyn acc syms
        | Fixed_idx _ | Sub_axis -> acc)
  in
  (* Symbols newly pinnable by [idx] given the currently [pinned] set; [None] if the position is not
     (yet) injective on its residual symbols. *)
  let position_pins pinned idx =
    match idx with
    | Fixed_idx _ | Sub_axis -> Some []
    | Iterator s -> Some (if dyn s then [ s ] else [])
    | Concat syms -> Some (List.filter syms ~f:dyn)
    | Affine { symbols; _ } ->
        let residual = List.filter symbols ~f:(fun (_, s) -> dyn s && not (Set.mem pinned s)) in
        if mixed_radix_injective (List.map residual ~f:(fun (c, s) -> (c, symbol_range s))) then
          Some (List.map residual ~f:snd)
        else None
  in
  let rec fixpoint pinned =
    let pinned' =
      Array.fold project_lhs ~init:pinned ~f:(fun pinned idx ->
          match position_pins pinned idx with
          | Some syms -> List.fold syms ~init:pinned ~f:Set.add
          | None -> pinned)
    in
    if Set.length pinned' > Set.length pinned then fixpoint pinned' else pinned'
  in
  Set.equal (fixpoint (Set.empty (module Symbol))) all_syms

module Index_vec = struct
  type t = axis_index array

  let sexp_of_t v = Array.sexp_of_t sexp_of_axis_index v
  let equal a b = Array.equal equal_axis_index a b
  let compare a b = Array.compare compare_axis_index a b
  let equal_by eq a b = Array.equal eq a b
  let empty = [||]
  let singleton x = [| x |]
  let of_array a = Array.copy a
  let to_array v = Array.copy v
  let of_list xs = Array.of_list xs
  let of_list_rev xs = Array.of_list_rev xs
  let of_list_map xs ~f = Array.of_list_map xs ~f
  let of_array_map a ~f = Array.map a ~f
  let init n ~f = Array.init n ~f
  let create ~len x = Array.create ~len x
  let get v i = v.(i)
  let length v = Array.length v
  let is_empty v = Array.is_empty v
  let last v = Array.last v

  let with_axis v i x =
    let n = Array.length v in
    if i < 0 || i >= n then
      invalid_arg
        (Printf.sprintf "Indexing.Index_vec.with_axis: index %d out of bounds for length %d" i n);
    let out = Array.copy v in
    out.(i) <- x;
    out

  let map v ~f = Array.map v ~f
  let mapi v ~f = Array.mapi v ~f
  let append a b = Array.append a b
  let concat xs = Array.concat xs
  let sub v ~pos ~len = Array.sub v ~pos ~len
  let to_list v = Array.to_list v
  let iter v ~f = Array.iter v ~f
  let iteri v ~f = Array.iteri v ~f
  let fold v ~init ~f = Array.fold v ~init ~f
  let foldi v ~init ~f = Array.foldi v ~init ~f
  let exists v ~f = Array.exists v ~f
  let existsi v ~f = Array.existsi v ~f
  let for_all v ~f = Array.for_all v ~f
  let for_alli v ~f = Array.for_alli v ~f
  let findi v ~f = Array.findi v ~f
  let find_mapi v ~f = Array.find_mapi v ~f
  let count v ~f = Array.count v ~f
  let affine_injective = affine_injective
end

(** The identity projection of a tensor laid out over the full product space of [p] (e.g. the
    (output x kernel) pair space of a windowed reduction): the tensor's axes are the product
    components, possibly interleaved with non-iterated (dimension-1) axes, which the product space
    omits. [dims] is the tensor's dimensions; each dimension-1 axis maps to [Fixed_idx 0] and every
    other axis consumes the first not-yet-consumed product component of equal extent. Matching by
    extent rather than strictly by position tolerates a proxy-shape layout whose axis order deviates
    from the product order (e.g. a reduced-over row variable placed in the result's output row while
    the result keeps input axes): any pairing is correct as long as it is consistent, and this is a
    pure function of [p] and [dims], so every access to the tensor uses the same pairing. A leftover
    on either side means the product-space proxy shape (gh-512) got out of sync with the derived
    projections, and raises rather than corrupting memory. *)
let prod_project_for (p : projections) ~(dims : int array) : axis_index array =
  let mismatch () =
    raise
    @@ Utils.User_error
         (Printf.sprintf
            "Indexing.prod_project_for: product-space tensor dimensions %s are inconsistent with \
             the operation's product space %s (proxy shape vs. projections mismatch)"
            (dims_to_string dims)
            (Sexp.to_string_hum ([%sexp_of: component array] p.components)))
  in
  (* One (extent, iterators) entry per product component, in [components] order. A concatenation
     component's extent is the sum of its segment extents; non-iterated (dimension-1) axes do not
     appear as components at all. *)
  let comps =
    ref
      (Array.to_list p.components
      |> List.map ~f:(fun segments ->
          (List.fold segments ~init:0 ~f:(fun acc (d, _) -> acc + d), List.map segments ~f:snd)))
  in
  let take_first_by_extent d =
    let rec go acc = function
      | [] -> mismatch ()
      | (cd, syms) :: rest when cd = d ->
          comps := List.rev_append acc rest;
          syms
      | c :: rest -> go (c :: acc) rest
    in
    go [] !comps
  in
  let project =
    Array.map dims ~f:(fun d ->
        if d = 1 then Fixed_idx 0
        else match take_first_by_extent d with [ s ] -> Iterator s | syms -> Concat syms)
  in
  if not (List.is_empty !comps) then mismatch ();
  project

(** The row-major flat offset of [projection] into an array of [dims], as one affine index.

    [Concat] is rejected rather than approximated. Its segments partition the axis into disjoint
    sub-ranges, so the axis's contribution is not a single stride times a single symbol and cannot
    be written as one term of an affine sum -- the arm this replaces gave every segment symbol the
    same stride, which is a different index map. The only caller is the [Range_over_offsets] fetch
    in {!Assignments}, whose indices come from [Low_level.loop_over_dims] and are therefore
    [Iterator]s and [Fixed_idx]es; [Concat] axes are in any case eliminated during lowering. *)
let reflect_projection ~(dims : int array) ~(projection : Index_vec.t) =
  let module C = Checked.Int in
  let fail what =
    invalid_arg
      (Printf.sprintf "Indexing.reflect_projection: %s for dims %s overflows int" what
         (dims_to_string dims))
  in
  let mul what a b = match C.mul a b with Some v -> v | None -> fail what in
  let add what a b = match C.add a b with Some v -> v | None -> fail what in
  Array.zip_exn dims projection
  |> Array.fold_right ~init:(1, [], 0) ~f:(fun (dim, idx) (stride, symbols, offset) ->
      let symbols, offset =
        match idx with
        | Fixed_idx fixed_offset ->
            let term = mul "fixed offset product" fixed_offset stride in
            (symbols, add "offset sum" offset term)
        | Iterator sym -> ((stride, sym) :: symbols, offset)
        | Affine { symbols = affine_symbols; offset = affine_offset } ->
            let new_symbols =
              List.map affine_symbols ~f:(fun (coeff, sym) ->
                  (mul "affine coefficient product" coeff stride, sym))
            in
            let term = mul "affine offset product" affine_offset stride in
            (new_symbols @ symbols, add "offset sum" offset term)
        | Sub_axis -> (symbols, offset)
        | Concat _ ->
            raise
            @@ Utils.User_error
                 "Indexing.reflect_projection: a concatenated axis has no single affine offset; \
                  Concat indices are eliminated during lowering and cannot reach this function"
      in
      (mul "stride product" stride dim, symbols, offset))
  |> fun (_, symbols, offset) -> affine ~symbols ~offset

type variable_ref = {
  ref_label : string;
  mutable solved_dim : int option;
  mutable solved_sym : static_symbol option;
      (** The dimension is a symbolic extent (gh-490) rather than a concrete integer; where a
          concrete value is required (e.g. [Embed_dim]), it materializes at the symbol's declared
          range (the maximum extent). At most one of [solved_dim], [solved_sym] is set. *)
}
[@@deriving sexp_of, equal]

let variable_ref ref_label = { ref_label; solved_dim = None; solved_sym = None }

let refuse_solution r ~held ~wanted =
  raise
  @@ Utils.User_error
       [%string
         "Indexing: the variable reference %{r.ref_label} is already solved to %{held}; it cannot \
          be solved to %{wanted}"]

(* The process's one shape writer (gh-ocannl-1624): the value carries nothing, its type is the
   capability, and [writer_claimed] makes it unique. *)
type shape_writer = Shape_writer

let writer_claimed = ref false

let claim_shape_writer () =
  if !writer_claimed then
    raise
    @@ Utils.User_error
         "Indexing.claim_shape_writer: the shape writer is already claimed -- in a program linking \
          the tensor frontend, by Shape as it initialized; only shape inference solves capture \
          references and commits static-symbol roles";
  writer_claimed := true;
  Shape_writer

let set_solved_dim Shape_writer r d =
  match (r.solved_dim, r.solved_sym) with
  | Some d0, _ when d0 = d -> ()
  | Some d0, _ -> refuse_solution r ~held:(Int.to_string d0) ~wanted:(Int.to_string d)
  | None, Some s ->
      refuse_solution r
        ~held:(Sexp.to_string_hum (sexp_of_static_symbol s))
        ~wanted:(Int.to_string d)
  | None, None -> r.solved_dim <- Some d

let set_solved_sym Shape_writer r s =
  match (r.solved_sym, r.solved_dim) with
  | Some s0, _ when equal_static_symbol s0 s -> ()
  | Some s0, _ ->
      refuse_solution r
        ~held:(Sexp.to_string_hum (sexp_of_static_symbol s0))
        ~wanted:(Sexp.to_string_hum (sexp_of_static_symbol s))
  | None, Some d0 ->
      refuse_solution r ~held:(Int.to_string d0)
        ~wanted:(Sexp.to_string_hum (sexp_of_static_symbol s))
  | None, None -> r.solved_sym <- Some s

(* A checkpoint's record of a reference's solution (gh-ocannl-903): the reference itself and its
   mutable fields, destructured exhaustively, so a new field of [variable_ref] is a compile error
   here until the snapshot accounts for it. *)
type variable_ref_snapshot = {
  snap_ref : variable_ref;
  snap_solved_dim : int option;
  snap_solved_sym : static_symbol option;
}

let snapshot_variable_ref ({ ref_label = _; solved_dim; solved_sym } as r) =
  { snap_ref = r; snap_solved_dim = solved_dim; snap_solved_sym = solved_sym }

let restore_variable_ref Shape_writer { snap_ref; snap_solved_dim; snap_solved_sym } =
  snap_ref.solved_dim <- snap_solved_dim;
  snap_ref.solved_sym <- snap_solved_sym

let variable_ref_snapshot_changed { snap_ref; snap_solved_dim; snap_solved_sym } =
  not
    ([%equal: int option] snap_ref.solved_dim snap_solved_dim
    && Option.equal phys_equal snap_ref.solved_sym snap_solved_sym)

let commit_role Shape_writer s role =
  let refuse ~held ~wanted =
    raise
    @@ Utils.User_error
         [%string
           "Indexing: static index %{symbol_ident s.static_symbol} is already used as a %{held}; \
            it cannot also be used as a %{wanted}"]
  in
  match role with
  | `Extent when s.used_as_slice -> refuse ~held:"batch-slice index" ~wanted:"symbolic extent"
  | `Slice when s.used_as_extent -> refuse ~held:"symbolic extent" ~wanted:"batch-slice index"
  | `Extent -> s.used_as_extent <- true
  | `Slice -> s.used_as_slice <- true

module Doc_helpers = struct
  let ( ^^ ) = PPrint.( ^^ )
  let ( !^ ) = PPrint.( !^ )
  let int = PPrint.OCaml.int
  let comma_sep = PPrint.(comma ^^ space)
  let pp_comma () = comma_sep

  (* The C compound statement every emitted block takes: [{], then [doc] indented by two on the
     following lines, then [}] on a line of its own. *)
  let brace_block doc = PPrint.(lbrace ^^ nest 2 (hardline ^^ doc) ^^ hardline ^^ rbrace)
  let pp_symbol sym = PPrint.string @@ symbol_ident sym

  let pp_static_symbol { static_symbol; static_range; used_as_extent = _; used_as_slice = _ } =
    match static_range with
    | None -> pp_symbol static_symbol
    | Some range ->
        PPrint.infix 4 1 PPrint.colon (pp_symbol static_symbol)
          (PPrint.brackets (PPrint.string "0.." ^^ int (range - 1)))

  let pp_axis_index idx =
    match idx with
    | Iterator sym -> pp_symbol sym
    | Fixed_idx i -> PPrint.OCaml.int i
    | Affine { symbols; offset } -> (
        let open PPrint in
        let terms =
          List.map symbols ~f:(fun (coeff, sym) ->
              if coeff = 1 then pp_symbol sym else int coeff ^^ string "*" ^^ pp_symbol sym)
        in
        let all_terms =
          if offset = 0 then terms
          else if offset > 0 then terms @ [ int offset ]
          else terms @ [ string "-" ^^ int (-offset) ]
        in
        match all_terms with
        | [] -> int 0
        | [ t ] -> t
        | t :: ts -> List.fold ts ~init:t ~f:(fun acc t -> acc ^^ string "+" ^^ t))
    | Sub_axis -> PPrint.empty
    | Concat syms ->
        let open PPrint in
        separate (string " ^ ") (List.map syms ~f:pp_symbol)

  let pp_indices idcs =
    PPrint.separate (pp_comma ()) (Array.to_list idcs |> List.map ~f:pp_axis_index)
end
