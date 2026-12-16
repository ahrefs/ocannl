open Base

(* The partial-schedule decision space (gh-ocannl-514 phases 1-2). See schedule_space.mli. *)

type ('l, 'p, 'a) child =
  | Child of ('l, 'p, 'a) tree Lazy.t
  | Unknown of string * ('l, 'p, 'a) tree Lazy.t
  | Excluded of { policy : 'p; witness : string; payload : ('l, 'p, 'a) child Lazy.t }
  | Refuted of string

and ('l, 'p, 'a) tree =
  | Leaf of 'a
  | Choice of { level : string; children : ('l * ('l, 'p, 'a) child) list }

let subtree = function Child sub | Unknown (_, sub) -> Some sub | Excluded _ | Refuted _ -> None
let lift_excluded = function Excluded { payload; _ } -> Lazy.force payload | c -> c

let lift_where ~f tree =
  let rec tree_f = function
    | Leaf _ as l -> l
    | Choice { level; children } ->
        Choice { level; children = List.map children ~f:(fun (lbl, c) -> (lbl, child_f c)) }
  and child_f = function
    | Excluded { policy; _ } as c when f policy -> child_f (lift_excluded c)
    | Child sub -> Child (lazy (tree_f (Lazy.force sub)))
    | Unknown (w, sub) -> Unknown (w, lazy (tree_f (Lazy.force sub)))
    | (Excluded _ | Refuted _) as c -> c
  in
  tree_f tree

let rec leaves = function
  | Leaf a -> [ a ]
  | Choice { children; _ } ->
      List.concat_map children ~f:(fun (_, c) ->
          match subtree c with Some sub -> leaves (Lazy.force sub) | None -> [])

let enumerate tree =
  let rec go rev_path = function
    | Leaf a -> [ (List.rev rev_path, a) ]
    | Choice { level; children } ->
        List.concat_map children ~f:(fun (label, c) ->
            match subtree c with
            | Some sub -> go ((level, label) :: rev_path) (Lazy.force sub)
            | None -> [])
  in
  go [] tree

(* One collector for the three witness-carrying verdicts; each report's path ends at the judged
   (level, label). [Unknown] children are also descended into — their subtrees can carry further
   verdicts. *)
let collect ~f tree =
  let rec go rev_path = function
    | Leaf _ -> []
    | Choice { level; children } ->
        List.concat_map children ~f:(fun (label, c) ->
            let path = List.rev ((level, label) :: rev_path) in
            let here = match f c with Some w -> [ (path, w) ] | None -> [] in
            here
            @
            match subtree c with
            | Some sub -> go ((level, label) :: rev_path) (Lazy.force sub)
            | None -> [])
  in
  go [] tree

let render_path ~label path =
  String.concat ~sep:" > " (List.map path ~f:(fun (level, l) -> level ^ "=" ^ label l))

let refutations tree = collect tree ~f:(function Refuted w -> Some w | _ -> None)

let exclusions tree =
  collect tree ~f:(function Excluded { witness; _ } -> Some witness | _ -> None)

let exclusions_with_policy tree =
  collect tree ~f:(function Excluded { policy; witness; _ } -> Some (policy, witness) | _ -> None)
  |> List.map ~f:(fun (path, (policy, witness)) -> (path, policy, witness))

let unknowns tree = collect tree ~f:(function Unknown (w, _) -> Some w | _ -> None)

type search_stats = {
  st_expanded : int;
  st_scored : int;
  st_unscored : int;
  st_fathomed : int;
  st_refuted : int;
  st_excluded : int;
  st_unknown : int;
}
[@@deriving sexp_of]

let no_search_stats =
  {
    st_expanded = 0;
    st_scored = 0;
    st_unscored = 0;
    st_fathomed = 0;
    st_refuted = 0;
    st_excluded = 0;
    st_unknown = 0;
  }

let search ?bound ?incumbent ?tie_break ~score tree =
  let stats = ref no_search_stats in
  let best = ref None in
  let best_key = ref None in
  let threshold = ref (Option.value incumbent ~default:Float.infinity) in
  (* The running best leaf's key, computed once per best leaf, when first needed. *)
  let best_key_of key b =
    match !best_key with
    | Some kb -> kb
    | None ->
        let kb = key b in
        best_key := Some kb;
        kb
  in
  let fathoms rev_path sub =
    (* An optimistic bound at or above the threshold refutes strict improvement for every completion
       below — equality fathoms because displacing the incumbent needs [<]. Once a leaf with a key
       holds the threshold under a tie-break, a completion AT it can still displace that leaf, so a
       bound equal to it does not fathom; a keyless best leaf, like the incumbent, is never
       displaced by a tie, and equality fathoms as before. *)
    match Option.bind bound ~f:(fun b -> b ~path:(List.rev rev_path) sub) with
    | Some b when Float.(b > !threshold) -> true
    | Some b when Float.(b = !threshold) -> (
        match (tie_break, !best) with
        | Some key, Some (lb, _) -> Option.is_none (best_key_of key lb)
        | _ -> true)
    | Some _ | None -> false
  in
  let rec leaf_or_choice rev_path t =
    match t with
    | Leaf a -> (
        match score a with
        | Some s ->
            stats := { !stats with st_scored = !stats.st_scored + 1 };
            if Float.(s < !threshold) then (
              best := Some (a, s);
              best_key := None;
              threshold := s)
            else
              Option.iter tie_break ~f:(fun key ->
                  match !best with
                  | Some (b, bs) when Float.(s = bs) -> (
                      let kb = best_key_of key b in
                      (* A leaf without a key is not comparable: it neither displaces nor is
                         displaced by a tie. *)
                      match (key a, kb) with
                      | Some ka, Some kb when ka < kb ->
                          best := Some (a, s);
                          best_key := Some (Some ka)
                      | _ -> ())
                  | Some _ | None -> ())
        | None -> stats := { !stats with st_unscored = !stats.st_unscored + 1 })
    | Choice { level; children } ->
        stats := { !stats with st_expanded = !stats.st_expanded + 1 };
        List.iter children ~f:(fun (label, c) ->
            let rev_path = (level, label) :: rev_path in
            match c with
            | Refuted _ -> stats := { !stats with st_refuted = !stats.st_refuted + 1 }
            | Excluded _ -> stats := { !stats with st_excluded = !stats.st_excluded + 1 }
            | Unknown (_, sub) ->
                (* Never fathomed: an unknown verdict must reach scoring (or, in a measured search,
                   compilation). *)
                stats := { !stats with st_unknown = !stats.st_unknown + 1 };
                leaf_or_choice rev_path (Lazy.force sub)
            | Child sub ->
                let sub = Lazy.force sub in
                if fathoms rev_path sub then
                  stats := { !stats with st_fathomed = !stats.st_fathomed + 1 }
                else leaf_or_choice rev_path sub)
  in
  if fathoms [] tree then stats := { !stats with st_fathomed = 1 } else leaf_or_choice [] tree;
  (!best, !stats)

let rec count_choices = function
  | Leaf _ -> 0
  | Choice { children; _ } ->
      1
      + List.sum
          (module Int)
          children
          ~f:(fun (_, c) ->
            match subtree c with Some sub -> count_choices (Lazy.force sub) | None -> 0)

let rec depth = function
  | Leaf _ -> 0
  | Choice { children; _ } ->
      1
      + List.fold children ~init:0 ~f:(fun acc (_, c) ->
          match subtree c with Some sub -> Int.max acc (depth (Lazy.force sub)) | None -> acc)
