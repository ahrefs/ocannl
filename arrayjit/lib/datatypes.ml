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
    displays the tree structure. *)
module Tree_map = struct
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

  (** [sparse_mapi ~compare ~targets t ~f] is [mapi t ~f] restricted to the keys in [targets]: every
      other entry keeps its value, and subtrees holding no target are shared, not copied. The tree's
      shape is unchanged, and [f] runs on the targets in the order [mapi] would run it on them: the
      expression below has [mapi]'s shape, so it inherits its evaluation order. [targets] needs no
      order or uniqueness; keys absent from [t] are ignored. *)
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

  (** [equal_sharing ~equal_key ~equal_data a b] compares two trees node by node, skipping
      physically equal subtrees and values, so comparing a map with one derived from it costs only
      the paths the derivation rebuilt. [true] means the same bindings. [false] means the bindings
      differ or the trees' shapes do: it is exact for trees of one shape, which every pair with one
      key set related by [add], [map], [mapi] or [sparse_mapi] is, since [add] on a bound key
      replaces that node in place, the others keep the shape, and nothing removes a key. Trees built
      independently can hold the same bindings in different shapes; compare their [to_alist]s. *)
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

  (** Sexp conversion that preserves tree structure *)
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
end
