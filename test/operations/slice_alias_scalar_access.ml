(* gh-ocannl-2768: scalar [get] and [set] through a slice-alias view conform the projection to the
   VIEW's rank before [Assignments.resolve_alias] prepends the view's batch index, as packed stores
   do since gh-ocannl-2731. Both scalar spellings of the one cell are covered: the empty projection
   on a [1] view of a [3; 1] parent (it used to raise the indexing mismatch against the parent's
   [batch; 0] rank), and [0] on a rank-0 view of a [3] parent.

   No front-end producer is known to emit these projections, so the records are built by hand and
   executed. Each parent has two views, one per batch symbol: a write view bound to row 2 and a read
   view bound to row 0. Each parent is seeded with a distinct value per row, the sources with values
   no parent row holds. After the run, row 2 holds the written source and the other rows their seed;
   reading through the write view returns the source (the read and the write resolve to the same
   cell) and through the read view returns row 0's seed (the batch index is the view's binding). *)

open Base
open Ll_builders
open Verdict.Claims
module Asgns = Ir.Assignments

let mk = node_factory ~first_id:27680 ~dims:[||] ()

let copy ~lhs ~rhs ~project_lhs ~project_rhs =
  let debug_info : Idx.projections_debug =
    { spec = "scalar_view_copy"; derived_for = Sexp.Atom "scalar_view_copy"; trace = [] }
  in
  let projections =
    lazy
      Idx.
        {
          components = [||];
          lhs_dims = Lazy.force lhs.Tn.dims;
          rhs_dims = [| Lazy.force rhs.Tn.dims |];
          project_lhs;
          project_rhs = [| project_rhs |];
          extent_syms = [];
          debug_info;
        }
  in
  Asgns.Leaf
    (Accum_op
       {
         initialize_neutral = false;
         accum = Ops.Arg2;
         lhs;
         rhs = Unop { op = Ops.Identity; rhs = Node rhs };
         projections;
         projections_debug = "scalar_view_copy";
       })

let write_row = 2
let read_row = 0

let () =
  let write_sym, bindings = Idx.get_static_symbol ~static_range:3 Idx.Empty in
  let read_sym, bindings = Idx.get_static_symbol ~static_range:3 bindings in
  let static_indices = Idx.bound_symbols bindings in
  let view parent label sym =
    let v = mk ~dims:(Array.subo (Lazy.force parent.Tn.dims) ~pos:1) label in
    Tn.set_alias_of v ~parent ~batch_idx:sym;
    v
  in
  (* The empty projection on [1] views of a [3; 1] parent. *)
  let parent = mk ~dims:[| 3; 1 |] "sasa_parent" in
  let src = mk "sasa_src" and through_write = mk "sasa_through_write" in
  let read_back = mk "sasa_read_back" in
  let w = view parent "sasa_w" write_sym and r = view parent "sasa_r" read_sym in
  (* [0] on rank-0 views of a [3] parent. *)
  let vparent = mk ~dims:[| 3 |] "sasa_vparent" in
  let vsrc = mk "sasa_vsrc" and vthrough_write = mk "sasa_vthrough_write" in
  let vread_back = mk "sasa_vread_back" in
  let vw = view vparent "sasa_vw" write_sym and vr = view vparent "sasa_vr" read_sym in
  let asgns =
    List.reduce_exn
      ~f:(fun a b -> Asgns.Seq (a, b))
      [
        copy ~lhs:w ~rhs:src ~project_lhs:[||] ~project_rhs:[||];
        copy ~lhs:through_write ~rhs:w ~project_lhs:[||] ~project_rhs:[||];
        copy ~lhs:read_back ~rhs:r ~project_lhs:[||] ~project_rhs:[||];
        copy ~lhs:vw ~rhs:vsrc ~project_lhs:[| fixed 0 |] ~project_rhs:[||];
        copy ~lhs:vthrough_write ~rhs:vw ~project_lhs:[||] ~project_rhs:[| fixed 0 |];
        copy ~lhs:vread_back ~rhs:vr ~project_lhs:[||] ~project_rhs:[| fixed 0 |];
      ]
  in
  let llc = Asgns.to_low_level ~static_indices asgns in
  p_none "no lowered access names a slice view itself" [ w; r; vw; vr ] ~f:(fun v ->
      LL.code_touches_tn v llc);
  let materialized =
    [ parent; src; through_write; read_back; vparent; vsrc; vthrough_write; vread_back ]
  in
  List.iter materialized ~f:Ll_test.materialize;
  let name = "sasa_scalar_views" in
  let ctx, routine =
    Ll_test.link ~bindings ~name (Ll_test.optimize ~materialized ~static_indices ~name llc)
  in
  Idx.find_exn routine.Context.bindings write_sym := write_row;
  Idx.find_exn routine.Context.bindings read_sym := read_row;
  let rows base = Array.init 3 ~f:(fun i -> base +. Float.of_int i) in
  let ctx =
    Ll_test.run_linked (ctx, routine)
      ~seed:[ (parent, rows 10.); (src, [| 7.5 |]); (vparent, rows 20.); (vsrc, [| 9.25 |]) ]
  in
  let got tn = Context.get_values ctx tn in
  let expect_parent base value =
    Array.mapi (rows base) ~f:(fun i seed -> if i = write_row then value else seed)
  in
  List.iter
    [
      ("[1] view, empty projection", parent, 10., 7.5, through_write, read_back);
      ("rank-0 view, [0] projection", vparent, 20., 9.25, vthrough_write, vread_back);
    ]
    ~f:(fun (label, parent, base, value, through_write, read_back) ->
      pf_all2 "%s: the write lands in the parent's bound row alone" label (got parent)
        (expect_parent base value) ~f:Float.equal;
      p
        (label ^ ": a read through the write view returns the written value")
        (Array.equal Float.equal (got through_write) [| value |]);
      p
        (label ^ ": a read through the read view returns its bound row's seed")
        (Array.equal Float.equal (got read_back) [| base +. Float.of_int read_row |]))
