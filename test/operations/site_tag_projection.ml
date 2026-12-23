(* gh-ocannl-2630: the dimension solver tags the dimensions it mints at about two dozen sites with a
   site number (42..64), for reading its traces. The tags used to travel in [proj_id], the namespace
   [Proj_id.fresh] counts through from 1, and projection inference reads any present [proj_id] as a
   projection: [Row.populate_dim_proj_in_solved] fills only absent ids. A tag minted in the local
   solve of [Shape.derive_projections] would then have reached [Row_proj.get_proj_equations] as a
   projection id, merging the projection classes of two axes closed at one site, or of a size-1 axis
   with the genuine projection of that number (only the first 64 fresh ids of a process can be one).

   A census of the regular suites (test/einsum, test/operations, test/training, test/gpt2 and
   test/ppx [runtest], and the gpt2_dry_run, mnist_conv and cifar_conv slow runs, on cc), with the
   tags made distinguishable, watched every point where they could enter projection inference: each
   solved entry of the local environment [Row.populate_dim_proj_in_solved] receives, each dimension
   [Row_proj.get_proj_equations] reads before its first case split (so before a size-0 axis becomes
   [Fixed_idx 0]), and each result of its substitutions, concatenation components included. It saw
   no tag at any of them; its positive controls (a tagged concatenation component, a tagged size-0
   axis) were seen at each. Every route through [Shape] re-identifies the step's shapes
   ([Shape.fresh_proj_ids]), and the local environment its solve left held no tagged dimension. The
   tags now have a type of their own ([Row.site_tag], the [site] field), so a tag cannot reach
   projection inference by construction: a tagged dimension carries no projection id until
   projection inference gives it a fresh one.

   No route through [Shape] is known to put a tagged dimension in front of projection inference, so
   the local environment is built here by hand, as in [proj_var_cycle]: variables solved to tagged
   dimensions, then [Row.populate_dim_proj_in_solved], [Row_proj.get_proj_equations] and
   [Row_proj.solve_proj_equations] as [Shape.derive_projections] runs them. *)

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Idx = Ir.Indexing
module Row_proj = Ocannl.Row_proj

let eq d1 d2 : Row.constraint_ = Dim_eq { d1; d2; origin = [] }
let index_to_string i = Sexp.to_string_hum (Idx.sexp_of_axis_index i)
let row dims : Row.t = { beg_dims = []; dims; bcast = Broadcastable; prov = Row.empty_provenance }

(* Solve [vars] to [dims] as the local solve would, give the solved dimensions their projection ids,
   and derive the projections of one step iterating [terminals] and every variable, under the step's
   [constraints]. *)
let derive ?(constraints = []) ~terminals vars dims =
  let unsolved, env =
    Row.solve_inequalities ~stage:Row.Stage1
      (List.map2_exn vars dims ~f:(fun v d -> eq (Var v) d))
      Row.empty_env
  in
  let env = Row.populate_dim_proj_in_solved env in
  let constraints =
    List.map
      (terminals @ List.map vars ~f:(fun v -> Row.Var v))
      ~f:(fun d -> (Terminal_dim (false, d, []) : Row.Minted.t))
    @ constraints
  in
  let eqs = Row_proj.get_proj_equations constraints Row.dim_map_empty env in
  let solved = List.map vars ~f:(fun v -> Option.value_exn (Row.get_dim_from_env env v)) in
  (unsolved, solved, eqs, Row_proj.solve_proj_equations eqs ~resolved_padding:[])

let is_iterator = function Idx.Iterator _ -> true | _ -> false

let () =
  (* Two size-5 axes closed at one site: two projections, two iterators. *)
  case "two size-5 axes tagged with one site" (fun () ->
      let a = Row.get_var ~name:"a" () and b = Row.get_var ~name:"b" () in
      let site_dim () = Row.get_default_dim ~d:5 ~site:56 () in
      let unsolved, solved, _eqs, proj_env =
        derive ~terminals:[] [ a; b ] [ site_dim (); site_dim () ]
      in
      p_empty ~over:[ a; b ]
        "two size-5 axes tagged with one site: the local solve leaves nothing unsolved" unsolved;
      let indices = List.map solved ~f:(Row_proj.get_dim_index proj_env) in
      Stdio.eprintf "two size-5 axes tagged with one site: %s (not part of the golden)\n"
        (String.concat ~sep:", " (List.map indices ~f:index_to_string));
      p_all "two size-5 axes tagged with one site: each axis is iterated" indices ~f:is_iterator;
      (match indices with
      | [ ia; ib ] ->
          p "two size-5 axes tagged with one site: the axes have iterators of their own"
            (not (Idx.equal_axis_index ia ib))
      | _ -> p "two size-5 axes tagged with one site: two indices" false);
      p "two size-5 axes tagged with one site: the step has two product iterators"
        (List.length (Row_proj.product_dim_iterators proj_env) = 2);
      p_all "two size-5 axes tagged with one site: each solved axis still prints its site s56"
        solved ~f:(fun d ->
          String.is_suffix (Row.dim_to_string Row.Projection_and_size d) ~suffix:"s56"));
  (* A size-1 axis closed at site 54 broadcasting into a size-5 axis [e], beside an axis [x] whose
     projection id is 54, standing in for the 54th fresh projection id of a process. Broadcasting
     pins the size-1 axis's projection at 0; had the site been projection id 54, the pin would have
     reached [x] too. *)
  case "a size-1 axis tagged 54 beside projection id 54" (fun () ->
      let x = Row.For_testing.default_dim_with_proj_id ~d:5 ~proj_id:54 in
      let e = Row.get_var ~name:"e" () and c = Row.get_var ~name:"c" () in
      let unsolved, solved, eqs, proj_env =
        derive ~terminals:[ x ] [ e; c ]
          [ Row.get_default_dim ~d:5 (); Row.get_bcast_dim ~d:1 ~site:54 () ]
          ~constraints:[ Row_ineq { res = row [ Var e ]; opnd = row [ Var c ]; origin = [] } ]
      in
      p_empty ~over:[ e; c ]
        "a size-1 axis tagged 54 beside projection id 54: the local solve leaves nothing unsolved"
        unsolved;
      (* The pin itself: only the broadcast's equations equate [c]'s projection to [Fixed_idx 0]
         (its terminal constraint iterates it), so without the [Row_ineq] this claim fails. *)
      (match solved with
      | [ _; Dim { proj_id = Some pc; _ } ] ->
          p "a size-1 axis tagged 54 beside projection id 54: broadcasting pins c's projection at 0"
            (List.mem (Row_proj.For_testing.zero_pinned eqs) pc ~equal:Row.equal_proj_id)
      | _ -> p "a size-1 axis tagged 54 beside projection id 54: c has a projection id" false);
      let indices = List.map (x :: solved) ~f:(Row_proj.get_dim_index proj_env) in
      Stdio.eprintf
        "a size-1 axis tagged 54 beside projection id 54: x, e, c index as %s (not part of the \
         golden)\n"
        (String.concat ~sep:", " (List.map indices ~f:index_to_string));
      match indices with
      | [ ix; ie; ic ] ->
          p "a size-1 axis tagged 54 beside projection id 54: x is iterated" (is_iterator ix);
          p "a size-1 axis tagged 54 beside projection id 54: e is iterated" (is_iterator ie);
          p "a size-1 axis tagged 54 beside projection id 54: x and e have iterators of their own"
            (not (Idx.equal_axis_index ix ie));
          p "a size-1 axis tagged 54 beside projection id 54: the size-1 axis c indexes at 0"
            (Idx.equal_axis_index ic (Idx.Fixed_idx 0))
      | _ -> p "a size-1 axis tagged 54 beside projection id 54: three indices" false)
