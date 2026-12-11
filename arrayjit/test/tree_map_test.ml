open Base
open Stdio
open Utils

(* Demo of Tree_map with tree-preserving sexp output *)
let () =
  let open Tree_map in
  (* Create a tree by inserting values *)
  let tree =
    empty
    |> add ~compare:Int.compare ~key:5 ~data:"five"
    |> add ~compare:Int.compare ~key:3 ~data:"three"
    |> add ~compare:Int.compare ~key:7 ~data:"seven"
    |> add ~compare:Int.compare ~key:2 ~data:"two"
    |> add ~compare:Int.compare ~key:4 ~data:"four"
    |> add ~compare:Int.compare ~key:6 ~data:"six"
    |> add ~compare:Int.compare ~key:8 ~data:"eight"
  in

  (* Print the tree structure *)
  printf "Tree structure:\n";
  printf "%s\n\n" (Sexp.to_string_hum (sexp_of_t Int.sexp_of_t String.sexp_of_t tree));

  (* Test lookups *)
  printf "Finding key 4: %s\n"
    (Option.value ~default:"not found" (find ~compare:Int.compare ~key:4 tree));
  printf "Finding key 10: %s\n"
    (Option.value ~default:"not found" (find ~compare:Int.compare ~key:10 tree));

  (* Print as association list *)
  printf "\nAs alist (in-order): ";
  printf "%s\n" (Sexp.to_string_hum ([%sexp_of: (int * string) list] (to_alist tree)))

(* A tree's shape: its keys in preorder. *)
let rec shape = function
  | Tree_map.Empty -> []
  | Tree_map.Node n -> n.key :: (shape n.left @ shape n.right)

(* gh-ocannl-1904: [sparse_mapi] is [mapi] restricted to its targets -- the same calls in the same
   order, the same result on the same tree shape -- and shares what it does not visit. *)
let () =
  let open Tree_map in
  let open Verdict.Claims in
  let compare = Int.compare in
  let keys = List.init 300 ~f:(fun i -> i * 7919 % 1000) in
  let tree = List.fold keys ~init:empty ~f:(fun t k -> add ~compare ~key:k ~data:k t) in
  let targets = List.filter keys ~f:(fun k -> k % 3 = 0) @ [ 1001; 1002 ] in
  let is_target k = List.mem targets k ~equal:Int.equal in
  let calls f =
    let seen = ref [] in
    let result =
      f ~f:(fun ~key ~data ->
          seen := key :: !seen;
          data + 1)
    in
    (result, List.rev !seen)
  in
  let whole, whole_calls =
    calls (fun ~f -> mapi tree ~f:(fun ~key ~data -> if is_target key then f ~key ~data else data))
  in
  let sparse, sparse_calls = calls (fun ~f -> sparse_mapi ~compare ~targets tree ~f) in
  p "sparse_mapi calls f on the targets in mapi's order"
    (List.equal Int.equal whole_calls sparse_calls);
  p "sparse_mapi leaves the entries mapi restricted to the targets leaves"
    ([%equal: (int * int) list] (to_alist whole) (to_alist sparse));
  p "sparse_mapi keeps the tree's shape" (List.equal Int.equal (shape tree) (shape sparse));
  p "sparse_mapi without targets returns the tree itself"
    (phys_equal tree (sparse_mapi ~compare ~targets:[] tree ~f:(fun ~key:_ ~data -> data)))

(* gh-ocannl-2773: [equal_sharing] reads only what a derivation rebuilt, and is exact on the trees
   [add] and [map] relate. The data are boxed strings, so a rebound value is not physically equal to
   the one it replaces. *)
let () =
  let open Tree_map in
  let open Verdict.Claims in
  let compare = Int.compare in
  let build keys =
    List.fold keys ~init:empty ~f:(fun t k -> add ~compare ~key:k ~data:(Int.to_string k) t)
  in
  let calls = ref 0 in
  let key_calls = ref 0 in
  let equal_data x y =
    Int.incr calls;
    String.equal x y
  in
  let equal_key x y =
    Int.incr key_calls;
    Int.equal x y
  in
  let equal a b = equal_sharing ~equal_key ~equal_data a b in
  let keys = List.init 300 ~f:(fun i -> i * 7919 % 1000) in
  let tree = build keys in
  let k = List.nth_exn keys 150 in
  let rebound = add ~compare ~key:k ~data:(Int.to_string k) tree in
  p "add on a bound key keeps the tree's shape" (List.equal Int.equal (shape tree) (shape rebound));
  let rec search_path = function
    | Empty -> 0
    | Node n ->
        let c = compare k n.key in
        1 + if c = 0 then 0 else search_path (if c < 0 then n.left else n.right)
  in
  calls := 0;
  key_calls := 0;
  p "equal_sharing holds after an add rebinding equal data" (equal tree rebound);
  p "equal_sharing reads only the rebound key's data" (!calls = 1);
  p "equal_sharing reads only the keys on the rebound key's search path"
    (search_path tree > 1 && !key_calls = search_path tree);
  p "equal_sharing sees an add changing one key's data"
    (not (equal tree (add ~compare ~key:k ~data:"changed" tree)));
  p "equal_sharing sees an added key" (not (equal tree (add ~compare ~key:1001 ~data:"added" tree)));
  let copied = map tree ~f:(fun s -> s ^ "") in
  p "map keeps the tree's shape" (List.equal Int.equal (shape tree) (shape copied));
  calls := 0;
  p "equal_sharing holds after a map to equal data" (equal tree copied);
  p "equal_sharing compares every binding a map rebuilt" (!calls = List.length keys);
  let sorted = build (List.sort keys ~compare) in
  p "insertion order changes the tree's shape"
    (not (List.equal Int.equal (shape tree) (shape sorted)));
  p "equal_sharing reads differently shaped trees as different, whatever their bindings"
    ([%equal: (int * string) list] (to_alist tree) (to_alist sorted) && not (equal tree sorted))
