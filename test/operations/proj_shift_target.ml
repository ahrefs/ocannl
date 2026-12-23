(* gh-ocannl-2803: [Row_proj.solve_proj_equations] gives a concatenated axis exactly one of whose
   components is named elsewhere a SHIFT index ([s + offset], the named component's index plus the
   extents before it) instead of a [Concat] (gh-ocannl-1656). When the axis already has an index,
   the shift pass checks it against the shift. It compared the two structurally, while the
   concat-target pass and the deferred-equation checks beside it compare by [Idx.index_alike], under
   which an [Iterator s] and the [Concat [s]] of that one iterator index alike. So a target already
   at [Concat [s]] whose shift was [Iterator s] (the named component first, offset 0) was refused,
   where the sibling passes accept the same pair. The shift pass now compares by [Idx.index_alike]
   too.

   An offset-0 shift needs no such allowance against an existing [Iterator s]: [Idx.affine]
   normalizes [1*s + 0] to [Iterator s], so structural comparison already accepts it, and that
   normalization is a claim here. The refusals are the controls: an index other than the shift,
   [Concat] or not, is still refused by the shift pass.

   The existing index comes from a [Solved] side (a projection-axis environment, as in
   [proj_window_verify]). No route through [Shape] solves an axis to a [Concat] index: the one
   projection-axis environment [Shape] builds maps a batch slice to [Iterator] of its static symbol,
   and [get_proj_equations] gives a concatenated axis a [Concat] projection, not a solved index. So
   the equations are built here by hand. *)

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Idx = Ir.Indexing
module Row_proj = Ocannl.Row_proj

(* [named] is the component another access names; [unnamed] only the concatenation reaches. *)
let named = Row.For_testing.default_dim_with_proj_id ~d:3 ~proj_id:2_803_001
let unnamed = Row.For_testing.default_dim_with_proj_id ~d:2 ~proj_id:2_803_002
let target = Row.For_testing.default_dim_with_proj_id ~d:5 ~proj_id:2_803_003
let eq d1 d2 : Row.Minted.t = Dim_eq { d1; d2; origin = [] }
let index_to_string i = Sexp.to_string_hum (Idx.sexp_of_axis_index i)

(* [target = components], with [named] solved to [Iterator s] and [target] to [existing]. *)
let solve ~components ~s ~existing =
  let vn = Row.get_var ~name:"n" () and vt = Row.get_var ~name:"t" () in
  let proj_axis_env =
    Map.add_exn ~key:vn ~data:(Idx.Iterator s) Row.dim_map_empty
    |> Map.add_exn ~key:vt ~data:existing
  in
  let constraints = [ eq target (Concat components); eq (Var vn) named; eq (Var vt) target ] in
  let eqs = Row_proj.get_proj_equations constraints proj_axis_env Row.empty_env in
  Row_proj.solve_proj_equations eqs ~resolved_padding:[]

let first = [ named; unnamed ]
let second = [ unnamed; named ]

(* [existing] is built from the named component's iterator. *)
let solves label ~components ~existing ~keeps =
  case label (fun () ->
      let s = Idx.get_symbol () in
      let existing = existing s in
      match solve ~components ~s ~existing with
      | env ->
          let got = Row_proj.get_dim_index env target in
          Stdio.eprintf "%s: the target indexes as %s (not part of the golden)\n" label
            (index_to_string got);
          pf "%s: solves, the target keeping its index" label (keeps ~s got)
      | exception Row.Shape_error (msg, _) ->
          Stdio.eprintf "%s: Shape_error: %s\n" label msg;
          pf "%s: solves" label false)

(* The concat-target pass raises the same message, but [target] here has exactly one named
   component, so it is a shift target and never reaches that pass. *)
let refuses label ~components ~existing =
  case label (fun () ->
      let s = Idx.get_symbol () in
      match solve ~components ~s ~existing:(existing s) with
      | _ -> pf "%s: refused" label false
      | exception Row.Shape_error (msg, _) ->
          Stdio.printf "%s: Shape_error: %s\n" label msg;
          pf "%s: the refusal is the shift pass's" label
            (String.is_prefix msg ~prefix:"Concat target projection"
            && String.is_suffix msg ~suffix:"conflicts with existing index"))

let () =
  case "an offset-0 affine form" (fun () ->
      let s = Idx.get_symbol () in
      pf "1*s + 0 normalizes to Iterator s"
        (Idx.equal_axis_index (Idx.affine ~symbols:[ (1, s) ] ~offset:0) (Iterator s)));
  solves "named first, the target at Iterator s" ~components:first
    ~existing:(fun s -> Iterator s)
    ~keeps:(fun ~s got -> Idx.equal_axis_index got (Iterator s));
  (* A solved [Concat [s]] enters [Row_proj.solve_proj_equations] as [Iterator s]. *)
  solves "named first, the target at Concat [s]" ~components:first
    ~existing:(fun s -> Concat [ s ])
    ~keeps:(fun ~s got -> Idx.equal_axis_index got (Iterator s));
  refuses "named first, the target at Concat [another]" ~components:first ~existing:(fun _ ->
      Concat [ Idx.get_symbol () ]);
  refuses "named first, the target at Fixed_idx 0" ~components:first ~existing:(fun _ ->
      Fixed_idx 0);
  solves "named second, the target at s + 2" ~components:second
    ~existing:(fun s -> Idx.affine ~symbols:[ (1, s) ] ~offset:2)
    ~keeps:(fun ~s got -> Idx.equal_axis_index got (Idx.affine ~symbols:[ (1, s) ] ~offset:2));
  refuses "named second, the target at Concat [s]" ~components:second ~existing:(fun s ->
      Concat [ s ]);
  refuses "named second, the target at Iterator s" ~components:second ~existing:(fun s ->
      Iterator s)
