(* gh-ocannl-1526: a structural fingerprint of a lowered routine, for comparing a search's reused
   lowering with a fresh lowering of the same routine.

   Two lowerings of one routine share the routine's tensor nodes but mint their own loop binders,
   local-scope ids and index symbols, so the fingerprint names nodes by [uid] and alpha-renames the
   rest ([Ir.Low_level.alpha_digest]). It covers every field of [Ir.Low_level.optimized] a compile
   consumes, each in its own named section so a mismatch says where: the code and its source, every
   traced-store record field, every placement (mode and provenance, nodes absent from the code
   included), the stored computations (keys, and each template's index tuple and code), the
   alias-candidate and preference sets, and the companion sets, maps and lists.

   Nodes a compile mints afresh -- schedule tiles, privatized partials, footprint scratch -- differ
   by [uid] between two compiles: given [~known], the nodes it does not hold are named by first
   occurrence instead ("m0", "m1", ... over the code first, then by creation order), so two compiles
   of one schedule agree. Without [~known] every node is named by [uid]. A node's own mutable fields
   (bounds, code names) are not part of the fingerprint. *)
open Base
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Idx = Ir.Indexing

(* The node names of one fingerprint: [uid] for a known node, first occurrence for the rest. *)
let namer ?known () =
  let minted = Hashtbl.create (module Int) in
  fun (tn : Tn.t) ->
    match known with
    | Some known when not (known tn) -> (
        match Hashtbl.find minted tn.Tn.uid with
        | Some tok -> tok
        | None ->
            let tok = "m" ^ Int.to_string (Hashtbl.length minted) in
            Hashtbl.set minted ~key:tn.Tn.uid ~data:tok;
            tok)
    | _ -> "t" ^ Int.to_string tn.Tn.uid

(* A setter's charge: its loads, each node read at several sites with its site count ([it] for an
   iterated site, which reads a cell per trip) (the sites themselves name index symbols, which each
   lowering mints afresh), then each select's arms in braces separated by bars, a speculable
   select's braces prefixed by a tilde. Destructured exhaustively, like [traced] below. *)
let rec read_charge ~uids ({ loads; sites; selects } : LL.read_charge) =
  uids (Set.to_list loads)
  ^ String.concat
      (List.filter_map (Map.to_alist sites) ~f:(fun (q, s) ->
           if Set.exists s ~f:(function LL.Read_site.Iterated _ -> true | _ -> false) then
             Some (Printf.sprintf "*%s:it" (uids [ q ]))
           else if Set.length s < 2 then None
           else Some (Printf.sprintf "*%s:%d" (uids [ q ]) (Set.length s))))
  ^ String.concat
      (List.map selects ~f:(fun ({ speculable; arms } : LL.select_charge) ->
           (if speculable then "~{" else "{")
           ^ String.concat ~sep:"|" (List.map arms ~f:(read_charge ~uids))
           ^ "}"))

(* Destructured exhaustively, so a field added to the record fails to compile here rather than
   silently escaping the comparison. *)
let traced ~uids
    ({
       tn = _;
       has_assignment;
       zero_initialized_by_code;
       zeroed_out;
       read_before_write;
       read_only;
       is_scalar_constexpr;
       is_accessing;
       is_complex;
       prefers_virtual_one_hot;
       has_non_one_hot_setter;
       is_range_producer;
       inline_reduction_extent;
       read_by_other;
       setter_groups;
       inline_fanin;
     } :
      LL.traced_array) =
  Printf.sprintf "%b%b%b%b%b%b%b%b%b%b%b%b/%d/%d/[%s]" has_assignment zero_initialized_by_code
    zeroed_out read_before_write read_only is_scalar_constexpr is_accessing is_complex
    prefers_virtual_one_hot has_non_one_hot_setter is_range_producer read_by_other
    inline_reduction_extent inline_fanin
    (String.concat ~sep:";"
       (List.map setter_groups ~f:(fun g ->
            String.concat ~sep:"+" (List.map g ~f:(read_charge ~uids)))))

(* A stored computation: its index tuple's symbols are free in its code, so they are registered
   first, in tuple order, and the tuple renders positionally. *)
let template ~name ((idcs : Idx.Index_vec.t option), (code : LL.t)) =
  let syms =
    Option.value_map idcs ~default:[] ~f:(fun idcs ->
        Idx.Index_vec.to_list idcs
        |> List.concat_map ~f:(function
          | Idx.Iterator s -> [ s ]
          | Idx.Affine { symbols; _ } -> List.map symbols ~f:snd
          | _ -> []))
  in
  let pos s =
    Option.value_map ~default:"?"
      (List.findi syms ~f:(fun _ s' -> Idx.equal_symbol s s'))
      ~f:(fun (i, _) -> "f" ^ Int.to_string i)
  in
  let axis = function
    | Idx.Fixed_idx k -> Int.to_string k
    | Idx.Iterator s -> pos s
    | Idx.Affine { symbols; offset } ->
        String.concat ~sep:"+" (List.map symbols ~f:(fun (c, s) -> Int.to_string c ^ "*" ^ pos s))
        ^ "+" ^ Int.to_string offset
    | other -> Sexp.to_string (Idx.sexp_of_axis_index other)
  in
  Option.value_map idcs ~default:"-" ~f:(fun idcs ->
      String.concat ~sep:"," (List.map (Idx.Index_vec.to_list idcs) ~f:axis))
  ^ ":"
  ^ LL.alpha_digest ~syms ~tn_token:name code

(* Destructured exhaustively, like [traced]. *)
let sections ?known
    ({
       traced_store;
       optimize_ctx =
         { computations; placements; alias_candidates; inline_preferences; footprint_preferences };
       llc;
       merge_node;
       workgroup_shared;
       simdgroup_fragments;
       masked_fragments;
       swizzled;
       pipelined;
       privatized_tiles;
       zero_fringe;
       flip_candidates;
       spliced_rbw;
       source;
     } :
      LL.optimized) : (string * string) list =
  let name = namer ?known () in
  (* The code first, so minted nodes are named by their first occurrence in it. *)
  let llc_digest = LL.alpha_digest ~tn_token:name llc in
  let source_digest = LL.alpha_digest ~tn_token:name source in
  (* Every other node in creation order, then each collection sorted by name. *)
  List.iter
    (List.sort ~compare:Tn.compare
       (Map.keys traced_store @ Set.to_list (Tn.Placements.nodes placements) @ Map.keys computations))
    ~f:(fun tn -> ignore (name tn : string));
  let uids tns =
    String.concat ~sep:"," (List.sort ~compare:String.compare (List.map tns ~f:name))
  in
  let entries alist f =
    String.concat ~sep:" "
      (List.sort ~compare:String.compare (List.map alist ~f:(fun (tn, v) -> name tn ^ "=" ^ f v)))
  in
  [
    ("llc", llc_digest);
    ("source", source_digest);
    ("traced_store", entries (Map.to_alist traced_store) (traced ~uids));
    ( "placements",
      entries
        (List.map
           (Set.to_list (Tn.Placements.nodes placements))
           ~f:(fun tn -> (tn, Tn.Placements.get placements tn)))
        (fun d -> Sexp.to_string ([%sexp_of: (Tn.memory_mode * Tn.provenance) option] d)) );
    ( "computations",
      entries (Map.to_alist computations) (fun ts ->
          "[" ^ String.concat ~sep:";" (List.map ts ~f:(template ~name)) ^ "]") );
    ("alias_candidates", uids (Set.to_list alias_candidates));
    ("inline_preferences", uids (Hash_set.to_list inline_preferences));
    ("footprint_preferences", uids (Hash_set.to_list footprint_preferences));
    ("merge_node", Option.value_map merge_node ~default:"-" ~f:name);
    ("workgroup_shared", uids (Set.to_list workgroup_shared));
    ("simdgroup_fragments", uids (Set.to_list simdgroup_fragments));
    ("masked_fragments", uids (Set.to_list masked_fragments));
    ("swizzled", uids (Map.keys swizzled));
    ("pipelined", uids (Map.keys pipelined));
    ( "privatized_tiles",
      String.concat ~sep:" "
        (List.map privatized_tiles ~f:(fun (target, tile) -> name target ^ "->" ^ name tile)) );
    ("zero_fringe", uids (Set.to_list zero_fringe));
    ( "flip_candidates",
      String.concat ~sep:" "
        (List.map flip_candidates ~f:(fun (fc : LL.flip_candidate) ->
             name fc.fc_tn ^ "="
             ^ Sexp.to_string
                 ([%sexp_of: LL.reading * LL.flip_alternative list]
                    (fc.fc_default, fc.fc_alternatives)))) );
    ("spliced_rbw", uids (Set.to_list spliced_rbw));
  ]

(* The names of the sections two fingerprints disagree on; empty when they are equal. *)
let differing a b =
  List.filter_map (List.zip_exn a b) ~f:(fun ((name, x), (_, y)) ->
      if String.equal x y then None else Some name)
