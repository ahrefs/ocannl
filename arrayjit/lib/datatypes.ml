open Base

module Set_O = struct
  let ( + ) = Set.union
  let ( - ) = Set.diff
  let ( & ) = Set.inter

  let ( -* ) s1 s2 =
    Set.of_sequence (Set.comparator_s s1)
    @@ Sequence.map ~f:Either.value @@ Set.symmetric_diff s1 s2
end

let no_ints = Set.empty (module Int)

let mref_add mref ~key ~data ~or_ =
  match Map.add !mref ~key ~data with
  | `Ok m -> mref := m
  | `Duplicate -> or_ (Map.find_exn !mref key)

let mref_add_missing mref key ~f =
  if Map.mem !mref key then () else mref := Map.add_exn !mref ~key ~data:(f ())

type 'a safe_lazy = {
  mutable value : [ `Callback of unit -> 'a | `Value of 'a ];
  unique_id : string;
}
[@@deriving sexp_of]
(** A lazy value that can be safely forced and compared by unique ID. *)

let safe_lazy unique_id f = { value = `Callback f; unique_id }

(** A value known at construction: [is_safe_val] holds from the start. *)
let safe_value unique_id v = { value = `Value v; unique_id }

let safe_force gated =
  match gated.value with
  | `Value v -> v
  | `Callback f ->
      let v = f () in
      gated.value <- `Value v;
      v

let is_safe_val = function { value = `Value _; _ } -> true | _ -> false

let equal_safe_lazy equal_elem g1 g2 =
  match (g1.value, g2.value) with
  | `Value v1, `Value v2 ->
      (* Both values are forced - assert uniqueness *)
      let id_equal = String.equal g1.unique_id g2.unique_id in
      if id_equal then assert (equal_elem v1 v2);
      id_equal
  | _ -> String.equal g1.unique_id g2.unique_id

let compare_safe_lazy compare_elem g1 g2 =
  match (g1.value, g2.value) with
  | `Value v1, `Value v2 ->
      (* Both values are forced - assert uniqueness *)
      let id_cmp = String.compare g1.unique_id g2.unique_id in
      if id_cmp = 0 then assert (compare_elem v1 v2 = 0);
      id_cmp
  | _ -> String.compare g1.unique_id g2.unique_id

let hash_fold_safe_lazy _hash_elem state gated = hash_fold_string state gated.unique_id

let sexp_of_safe_lazy sexp_of_elem gated =
  let status =
    match gated.value with `Callback _ -> Sexp.Atom "pending" | `Value v -> sexp_of_elem v
  in
  Sexp.List
    [
      Sexp.Atom "safe_lazy";
      Sexp.List [ Sexp.Atom "id"; Sexp.Atom gated.unique_id ];
      Sexp.List [ Sexp.Atom "value"; status ];
    ]

(** A persistent map implemented as a balanced binary tree. The sexp_of function preserves and
    displays the tree structure. The tree type is abstract (gh-ocannl-2814): a caller reads the
    tree's shape only through [sexp_of_t] and the test hook [preorder_keys]. *)
module Tree_map : sig
  type (!+'k, !+'v) t

  val empty : ('k, 'v) t
  val add : compare:('k -> 'k -> int) -> key:'k -> data:'v -> ('k, 'v) t -> ('k, 'v) t

  val find : compare:('p -> 'k -> int) -> key:'p -> ('k, 'v) t -> 'v option
  (** [compare] compares the probe [key] with a stored key, so the probe can have its own type. *)

  val mem : compare:('p -> 'k -> int) -> key:'p -> ('k, 'v) t -> bool
  val fold : ('k, 'v) t -> init:'a -> f:(key:'k -> data:'v -> 'a -> 'a) -> 'a
  val iter : ('k, 'v) t -> f:(key:'k -> data:'v -> unit) -> unit
  val map : ('k, 'v) t -> f:('v -> 'w) -> ('k, 'w) t
  val mapi : ('k, 'v) t -> f:(key:'k -> data:'v -> 'w) -> ('k, 'w) t

  val sparse_mapi :
    compare:('p -> 'k -> int) ->
    targets:'p list ->
    ('k, 'v) t ->
    f:(key:'k -> data:'v -> 'v) ->
    ('k, 'v) t
  (** [sparse_mapi ~compare ~targets t ~f] is [mapi t ~f] restricted to the keys in [targets]: every
      other entry keeps its value, and subtrees holding no target are shared, not copied. The tree's
      shape is unchanged, and [f] runs on the targets in the order [mapi] would run it on them.
      [targets] needs no order or uniqueness; keys absent from [t] are ignored. *)

  val to_alist : ('k, 'v) t -> ('k * 'v) list

  val equal_sharing :
    equal_key:('k -> 'k -> bool) ->
    equal_data:('v -> 'v -> bool) ->
    ('k, 'v) t ->
    ('k, 'v) t ->
    bool
  (** [equal_sharing ~equal_key ~equal_data a b] compares two trees node by node, skipping
      physically equal subtrees and values, so comparing a map with one derived from it costs only
      the paths the derivation rebuilt. [true] means the same bindings. [false] means the bindings
      differ or the trees' shapes do: it is exact for trees of one shape, which every pair with one
      key set related by [add], [map], [mapi] or [sparse_mapi] is, since [add] on a bound key
      replaces that node in place, the others keep the shape, and nothing removes a key. Trees built
      independently can hold the same bindings in different shapes; compare their [to_alist]s. *)

  val of_alist : compare:('k -> 'k -> int) -> ('k * 'v) list -> ('k, 'v) t

  val sexp_of_t : ('k -> Sexp.t) -> ('v -> Sexp.t) -> ('k, 'v) t -> Sexp.t
  (** Sexp conversion that preserves tree structure *)

  val preorder_keys : ('k, 'v) t -> 'k list
  (** Test hook: the keys in preorder, root first. For a search tree they determine its shape. *)
end = struct
  type ('k, 'v) t =
    | Empty
    | Node of { key : 'k; value : 'v; left : ('k, 'v) t; right : ('k, 'v) t; height : int }

  let empty = Empty
  let height = function Empty -> 0 | Node { height; _ } -> height

  let create key value left right =
    Node { key; value; left; right; height = 1 + max (height left) (height right) }

  let balance_factor = function Empty -> 0 | Node { left; right; _ } -> height left - height right

  let rotate_right = function
    | Node
        {
          key;
          value;
          left = Node { key = lkey; value = lvalue; left = ll; right = lr; _ };
          right;
          _;
        } ->
        create lkey lvalue ll (create key value lr right)
    | t -> t

  let rotate_left = function
    | Node
        {
          key;
          value;
          left;
          right = Node { key = rkey; value = rvalue; left = rl; right = rr; _ };
          _;
        } ->
        create rkey rvalue (create key value left rl) rr
    | t -> t

  let rebalance t =
    match balance_factor t with
    | bf when bf > 1 -> (
        match t with
        | Node { key; value; left; right; _ } when balance_factor left < 0 ->
            rotate_right (create key value (rotate_left left) right)
        | _ -> rotate_right t)
    | bf when bf < -1 -> (
        match t with
        | Node { key; value; left; right; _ } when balance_factor right > 0 ->
            rotate_left (create key value left (rotate_right right))
        | _ -> rotate_left t)
    | _ -> t

  let rec add ~compare ~key ~data t =
    match t with
    | Empty -> create key data Empty Empty
    | Node n ->
        let c = compare key n.key in
        if c = 0 then create key data n.left n.right
        else if c < 0 then rebalance (create n.key n.value (add ~compare ~key ~data n.left) n.right)
        else rebalance (create n.key n.value n.left (add ~compare ~key ~data n.right))

  let rec find ~compare ~key t =
    match t with
    | Empty -> None
    | Node n ->
        let c = compare key n.key in
        if c = 0 then Some n.value
        else if c < 0 then find ~compare ~key n.left
        else find ~compare ~key n.right

  let rec mem ~compare ~key t =
    match t with
    | Empty -> false
    | Node n ->
        let c = compare key n.key in
        if c = 0 then true
        else if c < 0 then mem ~compare ~key n.left
        else mem ~compare ~key n.right

  let rec fold t ~init ~f =
    match t with
    | Empty -> init
    | Node n ->
        let acc = fold n.left ~init ~f in
        let acc = f ~key:n.key ~data:n.value acc in
        fold n.right ~init:acc ~f

  let rec iter t ~f =
    match t with
    | Empty -> ()
    | Node n ->
        iter n.left ~f;
        f ~key:n.key ~data:n.value;
        iter n.right ~f

  let rec map t ~f =
    match t with
    | Empty -> Empty
    | Node n -> create n.key (f n.value) (map n.left ~f) (map n.right ~f)

  let rec mapi t ~f =
    match t with
    | Empty -> Empty
    | Node n -> create n.key (f ~key:n.key ~data:n.value) (mapi n.left ~f) (mapi n.right ~f)

  (* The expression below has [mapi]'s shape, so it inherits [mapi]'s evaluation order. *)
  let rec sparse_mapi ~compare ~targets t ~f =
    match (targets, t) with
    | [], _ | _, Empty -> t
    | _, Node n ->
        let lt, ge = List.partition_tf targets ~f:(fun k -> compare k n.key < 0) in
        let here, gt = List.partition_tf ge ~f:(fun k -> compare k n.key = 0) in
        create n.key
          (if List.is_empty here then n.value else f ~key:n.key ~data:n.value)
          (sparse_mapi ~compare ~targets:lt n.left ~f)
          (sparse_mapi ~compare ~targets:gt n.right ~f)

  let to_alist t = List.rev (fold t ~init:[] ~f:(fun ~key ~data acc -> (key, data) :: acc))

  let rec equal_sharing ~equal_key ~equal_data a b =
    phys_equal a b
    ||
    match (a, b) with
    | Node a, Node b ->
        equal_key a.key b.key
        && (phys_equal a.value b.value || equal_data a.value b.value)
        && equal_sharing ~equal_key ~equal_data a.left b.left
        && equal_sharing ~equal_key ~equal_data a.right b.right
    | _ -> false

  let of_alist ~compare lst =
    List.fold lst ~init:Empty ~f:(fun acc (key, data) -> add ~compare ~key ~data acc)

  let rec sexp_of_t sexp_of_k sexp_of_v = function
    | Empty -> Sexp.Atom "Empty"
    | Node { key; value; left; right; _ } ->
        Sexp.List
          [
            Sexp.Atom "Node";
            Sexp.List [ Sexp.Atom "key"; sexp_of_k key ];
            Sexp.List [ Sexp.Atom "value"; sexp_of_v value ];
            Sexp.List [ Sexp.Atom "left"; sexp_of_t sexp_of_k sexp_of_v left ];
            Sexp.List [ Sexp.Atom "right"; sexp_of_t sexp_of_k sexp_of_v right ];
          ]

  let rec preorder_keys = function
    | Empty -> []
    | Node { key; left; right; _ } -> (key :: preorder_keys left) @ preorder_keys right
end

(** The root of [key] in a parent-pointer map, with [rank] plus the number of steps taken. *)
let rec union_find ~equal map ~key ~rank =
  match Map.find map key with
  | None -> (key, rank)
  | Some data ->
      if equal key data then (key, rank) else union_find ~equal map ~key:data ~rank:(rank + 1)

(** Merges the classes of two elements in a parent-pointer map. *)
let union_add ~equal map k1 k2 =
  if equal k1 k2 then map
  else
    let root1, rank1 = union_find ~equal map ~key:k1 ~rank:0
    and root2, rank2 = union_find ~equal map ~key:k2 ~rank:0 in
    if rank1 < rank2 then Map.update map root1 ~f:(fun _ -> root2)
    else Map.update map root2 ~f:(fun _ -> root1)

(** Filters the list keeping the first occurrence of each element. *)
let unique_keep_first ~equal l =
  let rec loop acc = function
    | [] -> List.rev acc
    | hd :: tl -> if List.mem acc hd ~equal then loop acc tl else loop (hd :: acc) tl
  in
  loop [] l

(** Returns the multiset difference of [l1] and [l2], where [l1] and [l2] must be sorted in
    increasing order. *)
let sorted_diff ~compare l1 l2 =
  let rec loop acc l1 l2 =
    match (l1, l2) with
    | [], _ -> List.rev acc
    | l1, [] -> List.rev_append acc l1
    | h1 :: t1, h2 :: t2 -> (
        match compare h1 h2 with
        | c when c < 0 -> loop (h1 :: acc) t1 l2
        | 0 ->
            (* Depending on this line this can be either a set diff or a multiset: currently it's
               multiset diff. *)
            loop acc t1 t2
        | _ -> loop acc l1 t2)
  in
  (loop [] l1 l2 [@nontail])

(** Removes the first occurrence of an element from the list that is equal to the given element. *)
let remove_elem ~equal elem l =
  let rec loop acc = function
    | [] -> List.rev acc
    | hd :: tl -> if equal elem hd then List.rev_append acc tl else loop (hd :: acc) tl
  in
  loop [] l

type atomic_bool = bool Atomic.t
(** An atomic boolean. *)

(** The current value as a sexp. *)
let sexp_of_atomic_bool flag = sexp_of_bool @@ Atomic.get flag

type atomic_int = int Atomic.t
(** An atomic integer. *)

(** The current value as a sexp. *)
let sexp_of_atomic_int flag = sexp_of_int @@ Atomic.get flag

(** Prepends [elem] to a sexp list, or pairs it with an atom. *)
let sexp_append ~elem = function
  | Sexp.List l -> Sexp.List (elem :: l)
  | Sexp.Atom _ as e2 -> Sexp.List [ elem; e2 ]

(** Whether [elem] equals the atom, or is a member of the list. *)
let sexp_mem ~elem = function
  | Sexp.Atom _ as e2 -> Sexp.equal elem e2
  | Sexp.List l -> Sexp.(List.mem ~equal l elem)

(** {2 Rendering a double as text (gh-ocannl-623, gh-ocannl-713)} *)

(** [s] with any exponent's leading zeros removed, so that the rendering does not depend on which C
    runtime formatted it.

    OCaml's [%g] goes through the platform's [snprintf], and the Windows runtimes pad the exponent
    to three digits ([1e+020] where glibc writes [1e+20]) -- which would make generated kernels, IR
    dumps, and any golden quoting one, differ by platform. Both spellings denote the same number, so
    this is about the artifact being reproducible rather than about the value. Digits that are not
    padding are kept: [1e-300] stays itself. *)
let normalize_exponent s =
  match String.findi s ~f:(fun _ ch -> Char.(ch = 'e' || ch = 'E')) with
  | None -> s
  | Some (i, _) ->
      let mantissa = String.prefix s i and exp = String.drop_prefix s (i + 1) in
      let sign, digits =
        match String.chop_prefix exp ~prefix:"+" with
        | Some d -> ("+", d)
        | None -> (
            match String.chop_prefix exp ~prefix:"-" with Some d -> ("-", d) | None -> ("", exp))
      in
      if String.is_empty digits || not (String.for_all digits ~f:Char.is_digit) then s
      else
        let stripped = String.lstrip digits ~drop:(Char.equal '0') in
        let stripped = if String.is_empty stripped then "0" else stripped in
        mantissa ^ "e" ^ sign ^ stripped

(** The decimal spelling of the double [c]: a floating literal -- a radix point or an exponent is
    always present -- that parses back to exactly [c].

    Two properties [%.16g] alone gets wrong, and both of them matter wherever a constant is written
    down: in emitted kernel text ([C_syntax.c_float_literal], gh-ocannl-623) and in the IR dumps
    ({!Ir.Low_level.to_doc} and {!Ir.Low_level.to_doc_cstyle}, gh-ocannl-713).

    - {b It is a floating literal, not an integer one.} [%.16g] of a value with no fractional part
      has no radix point, so [2.] comes out as ["2"] and [-0.] as ["-0"] -- the integer zero, hence
      [+0.0] once read as C, and indistinguishable from [+0.] to a reader of a dump. That is the one
      distinction the gh-ocannl-615 chase was about: asking whether a [-0.0] in host data survives
      to the kernel, and being answered [:= 0] either way. Forcing the radix point closes the whole
      class at once.
    - {b It round-trips.} 16 significant digits do not recover every double: [0.1 +. 0.2] prints as
      ["0.3"], which is a {e different} double, and so a constant whose 17th digit matters displays
      identically to one whose does not. The rendering therefore retries at [%.17g] -- the width
      IEEE-754 guarantees -- whenever the 16-digit spelling does not parse back to [c]. Values that
      already round-trip keep their exact previous spelling, which is why goldens move only by the
      appended [.0].

    Non-finite values get [%.16g]'s words ([inf], [-inf], [nan]): they have no decimal spelling at
    all, and appending a radix point to one would produce a token that is neither. A caller whose
    dialect needs its own spelling handles them before calling -- [C_syntax.c_float_literal] spells
    C's [INFINITY] and [NAN], while an IR dump, which is not C, keeps the words. *)
let decimal_float_literal c =
  if not (Float.is_finite c) then Printf.sprintf "%.16g" c
  else
    let s =
      let s16 = Printf.sprintf "%.16g" c in
      if Float.equal (Float.of_string s16) c then s16 else Printf.sprintf "%.17g" c
    in
    (* [%g] emits a radix point or an exponent for everything else, and either one makes the token a
       floating literal. *)
    if String.exists s ~f:(function '.' | 'e' | 'E' -> true | _ -> false) then normalize_exponent s
    else s ^ ".0"
