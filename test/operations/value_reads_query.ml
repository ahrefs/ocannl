(* gh-ocannl-2205: [Assignments.collect_value_reads] is the set of nodes whose values a program
   reads as operands -- a slice's parent included, whether the slice copies or aliases -- while
   [guess_materialized] keeps its private subtraction term; [collect_mentioned] names all nodes.
   Every lazy dimension and projection below fails when forced: the query is syntactic. *)

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Asgns = Ir.Assignments
module Tn = Ir.Tnode

let leaf name =
  NTDSL.init ~l:name ~prec:Ir.Ops.single ~b:[ 2 ] ~i:[] ~o:[ 4 ]
    ~f:(function [| b; j |] -> Float.of_int ((10 * b) + j + 1) | _ -> assert false)
    ()

let node name = (leaf name).Tensor.value
let unforced what = lazy (failwith (what ^ " forced"))
let set = Set.of_list (module Tn)

let accum lhs rhs =
  Asgns.Leaf
    (Asgns.Accum_op
       {
         initialize_neutral = false;
         accum = Ir.Ops.Add;
         lhs;
         rhs;
         projections = unforced "projections";
         projections_debug = "";
       })

let rec seq = function [] -> Asgns.Noop | [ c ] -> c | c :: cs -> Asgns.Seq (c, seq cs)

let () =
  let index, _bindings = Ir.Indexing.get_static_symbol ~static_range:2 Ir.Indexing.Empty in
  let const = node "vrq_const" and dst = node "vrq_dst" and merged = node "vrq_merged" in
  let rev_src = node "vrq_rev_src" and rev_dst = node "vrq_rev_dst" in
  let vec_src = node "vrq_vec_src" and vec_dst = node "vrq_vec_dst" in
  let parent = node "vrq_parent" and view = node "vrq_view" in
  let code =
    seq
      [
        Asgns.Leaf (Asgns.Fetch { array = const; fetch_op = Constant 1.; dims = unforced "dims" });
        accum dst (Binop { op = Add; rhs1 = Node const; rhs2 = Merge_buffer merged });
        (* Absent targets retain positions but contribute no read or materialization output. *)
        Block_comment
          ( "reversed",
            accum rev_src
              (Rev_sides { op = Identity; lhses = [| None; Some (Node rev_dst); None |] }) );
        Leaf
          (Set_vec_unop
             {
               op = Uint4x32_to_prec_uniform;
               lhs = vec_dst;
               rhs = Node vec_src;
               projections = unforced "projections";
               projections_debug = "";
             });
        Leaf
          (Fetch
             {
               array = view;
               fetch_op = Slice { batch_idx = index; sliced = parent };
               dims = unforced "dims";
             });
      ]
  in
  match Asgns.collect_value_reads code with
  | exception Failure msg -> fail ("collect_value_reads forced a lazy field: " ^ msg)
  | reads ->
      p "the operands, the reversed source and the slice parent are read; nothing else is"
        (Set.equal reads (set [ const; rev_src; vec_src; parent ]));
      p "a constant fetch's target, written then read, stays a read" (Set.mem reads const);
      p_none "no destination is a read" [ dst; rev_dst; vec_dst; view ] ~f:(Set.mem reads);
      p "a merge buffer is not a read of its node" (not (Set.mem reads merged));
      p "the mentions are all named nodes, merge buffer aside"
        (Set.equal (Asgns.collect_mentioned code)
           (set [ const; dst; rev_src; rev_dst; vec_src; vec_dst; parent; view ]))

(* The materialization guess is unchanged: a slice parent is an output to materialize, unless the
   sequence also reads it, which the guess's [Seq] subtracts. *)
let () =
  let index, _bindings = Ir.Indexing.get_static_symbol ~static_range:2 Ir.Indexing.Empty in
  let parent = node "vrq_m_parent" and view = node "vrq_m_view" and dst = node "vrq_m_dst" in
  let slice =
    Asgns.Leaf
      (Asgns.Fetch
         {
           array = view;
           fetch_op = Slice { batch_idx = index; sliced = parent };
           dims = unforced "dims";
         })
  in
  let outputs = Asgns.guess_materialized slice in
  p "an unread slice parent is materialized with its view"
    (Set.equal outputs (set [ parent; view ]));
  p "a slice mentions its parent and view"
    (Set.equal (Asgns.collect_mentioned slice) (set [ parent; view ]));
  let read_later = Asgns.Seq (slice, accum dst (Unop { op = Identity; rhs = Node parent })) in
  let outputs = Asgns.guess_materialized read_later in
  p "a slice parent read later in the sequence leaves the materialization set"
    (Set.equal outputs (set [ view; dst ]));
  p "the sequence mentions its slice, parent and destination"
    (Set.equal (Asgns.collect_mentioned read_later) (set [ parent; view; dst ]));
  p "while the value reads keep it"
    (Set.equal (Asgns.collect_value_reads read_later) (set [ parent ]))

(* Both lowerings of a slice -- an alias view and, under a precision mismatch, a copy -- read the
   parent's value. *)
let () =
  let index, _bindings = Ir.Indexing.get_static_symbol ~static_range:2 Ir.Indexing.Empty in
  let data = leaf "vrq_slice_data" in
  let alias = NTDSL.slice index data () and copy = NTDSL.slice index data () in
  Tn.update_prec copy.Tensor.value Ir.Ops.half;
  let eligible t = Asgns.slice_alias_eligible ~array:t.Tensor.value ~sliced:data.Tensor.value in
  p "one slice aliases its parent and the other copies it" (eligible alias && not (eligible copy));
  p_all "each slice's forward code reads the parent" [ alias; copy ] ~f:(fun t ->
      Set.mem (Asgns.collect_value_reads t.Tensor.forward.asgns) data.Tensor.value)

(* gh-ocannl-818: [find_map_leaves] answers the FIRST statement in execution order -- one nested
   under [Block_comment]s included -- and calls [f] on no statement after it; an eager fold over
   [Option.first_some], the finders' idiom it replaced, is the control: same answer, but it visits
   the later statement too. *)
let () =
  let skipped = node "vrq_find_skipped" and first = node "vrq_find_first" in
  let later = node "vrq_find_later" and src = node "vrq_find_src" in
  let fetch array = Asgns.Leaf (Fetch { array; fetch_op = Constant 0.; dims = unforced "dims" }) in
  let copy lhs = accum lhs (Unop { op = Ir.Ops.Identity; rhs = Node src }) in
  let code =
    Asgns.Seq
      (Block_comment ("outer", Seq (fetch skipped, Block_comment ("inner", copy first))), copy later)
  in
  let visited = ref [] in
  let target leaf =
    match leaf with
    | Asgns.Accum_op { lhs; _ } ->
        visited := lhs :: !visited;
        Some lhs
    | Set_vec_unop { lhs; _ } ->
        visited := lhs :: !visited;
        None
    | Fetch { array; _ } ->
        visited := array :: !visited;
        None
  in
  let found = Asgns.find_map_leaves code ~f:target in
  let visits = List.rev !visited in
  visited := [];
  let folded =
    Asgns.fold_leaves code ~init:None ~f:(fun acc leaf -> Option.first_some acc (target leaf))
  in
  let fold_visits = List.rev !visited in
  claim "find_map_leaves: the first statement found is the one nested under Block_comments"
    (Option.equal Tn.equal found (Some first));
  claim "find_map_leaves: f is called on the statements up to the first hit, and on none after it"
    (List.equal Tn.equal visits [ skipped; first ]);
  claim "the eager fold control: same answer, but it visits the later statement"
    (Option.equal Tn.equal folded (Some first)
    && List.equal Tn.equal fold_visits [ skipped; first; later ]);
  claim "find_map_leaves: a program with no statement answers None"
    (Option.is_none (Asgns.find_map_leaves (Block_comment ("empty", Noop)) ~f:(fun _ -> Some ())));
  claim "find_map_leaves: a program where every statement maps to None answers None"
    (Option.is_none (Asgns.find_map_leaves code ~f:(fun _ -> None)))

(* gh-ocannl-2688: [filter_leaves] drops non-matching statements to [Noop], visits statements in
   execution order without forcing lazy fields, and preserves the [Seq] / [Block_comment]
   scaffolding (including comment-derived routine names when every statement under a comment is
   dropped). *)
let () =
  let dropped_outer = node "vrq_filter_dropped_outer" in
  let kept_inner = node "vrq_filter_kept_inner" in
  let dropped_later = node "vrq_filter_dropped_later" in
  let src = node "vrq_filter_src" in
  let fetch array = Asgns.Leaf (Fetch { array; fetch_op = Constant 0.; dims = unforced "dims" }) in
  let copy lhs = accum lhs (Unop { op = Ir.Ops.Identity; rhs = Node src }) in
  let code =
    Asgns.Seq
      ( Block_comment ("outer", Seq (fetch dropped_outer, Block_comment ("inner", copy kept_inner))),
        fetch dropped_later )
  in
  let visited = ref [] in
  let filtered =
    Asgns.filter_leaves code ~f:(function
      | Asgns.Fetch { array; _ } ->
          visited := array :: !visited;
          false
      | Asgns.Accum_op { lhs; _ } | Asgns.Set_vec_unop { lhs; _ } ->
          visited := lhs :: !visited;
          true)
  in
  let visits = List.rev !visited in
  p "filter_leaves visits every statement in execution order"
    (List.equal Tn.equal visits [ dropped_outer; kept_inner; dropped_later ]);
  let shape_preserved =
    match filtered with
    | Asgns.Seq
        ( Block_comment ("outer", Seq (Noop, Block_comment ("inner", Leaf (Accum_op { lhs; _ })))),
          Noop ) ->
        Tn.equal lhs kept_inner
    | _ -> false
  in
  p "filter_leaves drops rejected leaves to Noop, keeps accepted ones, and preserves scaffolding"
    shape_preserved;
  let all_dropped = Asgns.filter_leaves code ~f:(fun _ -> false) in
  let remaining = Asgns.fold_leaves all_dropped ~init:0 ~f:(fun n _ -> n + 1) in
  p "filter_leaves dropping every leaf preserves comment-derived name and leaves zero statements"
    (remaining = 0 && Option.equal String.equal (Asgns.derived_name all_dropped) (Some "outer"));
  let empty_calls = ref 0 in
  let empty_tree = Asgns.Block_comment ("empty", Noop) in
  let filtered_empty =
    Asgns.filter_leaves empty_tree ~f:(fun _ ->
        Int.incr empty_calls;
        false)
  in
  let empty_preserved =
    match filtered_empty with Asgns.Block_comment ("empty", Noop) -> true | _ -> false
  in
  p "filter_leaves on scaffolding without leaves calls f zero times and preserves the scaffolding"
    (!empty_calls = 0 && empty_preserved)
