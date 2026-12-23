(* [Row_proj.solve_proj_equations] has three more checks that compare two indices one projection
   meets, beside the concat-target, shift-target and deferred-equation passes [proj_shift_target]
   pins: two [Solved] sides equated directly ("Conflicting indices for the same axis/projection"),
   two solved indices merged on one projection class ("Multiple constraints on the same
   projection"), and a window's index merged onto its target's solved index ("Multiple constraints
   on the same Conv_input projection"). They compared structurally, while the passes beside them
   compare by [Idx.index_alike], under which an [Iterator s] and the [Concat [s]] of that one
   iterator index alike (gh-ocannl-2803). Each check met that pair here and refused it, where the
   sibling passes accept it; all three now compare by [Idx.index_alike]. The refusals are the
   controls: a [Concat] of another iterator is still refused, by the same check.

   Accepting the pair is not enough: a merge, or a variable's binding, keeps whichever solved index
   came first, and the passes after them read an index by its form -- the pass giving concat
   components their iterators replaces anything but an [Iterator] with a fresh one, and a shift
   shifts no [Concat]. So a solved [Concat [s]] enters the solver as [Iterator s], and every case
   reads the kept index back as [Iterator s]: each merge in both orders, on a plain projection and
   on a concat component, and the pair meeting through a variable's binding, in every order of the
   three equations, for a concatenation and for a shift.

   A window's own index never is a [Concat]: [Idx.affine] builds it, and a stride-1 window with no
   kernel and no offset normalizes to the [Iterator] of what it ranges over. So the window case
   pairs that [Iterator] with a [Concat] the target was solved to.

   As in [proj_shift_target], the [Concat] side comes from a projection-axis environment: no route
   through [Shape] solves an axis to a [Concat] index, so the equations are built here by hand. *)

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Idx = Ir.Indexing
module Row_proj = Ocannl.Row_proj

let x = Row.For_testing.default_dim_with_proj_id ~d:3 ~proj_id:2_840_001
let over = Row.For_testing.default_dim_with_proj_id ~d:3 ~proj_id:2_840_002
let target = Row.For_testing.default_dim_with_proj_id ~d:3 ~proj_id:2_840_003
let y = Row.For_testing.default_dim_with_proj_id ~d:2 ~proj_id:2_840_004
let joined = Row.For_testing.default_dim_with_proj_id ~d:5 ~proj_id:2_840_005
let eq d1 d2 : Row.Minted.t = Dim_eq { d1; d2; origin = [] }
let index_to_string i = Sexp.to_string_hum (Idx.sexp_of_axis_index i)

(* [over] solved to [Iterator s], and the stride-1 window over it equated to [target]. *)
let window = Row.Affine { stride = 1; over; conv = None; stride_offset = 0 }

(* Solves [constraints] over two variables [a] and [b], bound in the projection-axis environment to
   [first s] and [second s]. *)
let solve ~first ~second ~s constraints =
  let va = Row.get_var ~name:"a" () and vb = Row.get_var ~name:"b" () in
  let proj_axis_env =
    Map.add_exn ~key:va ~data:(first s) Row.dim_map_empty |> Map.add_exn ~key:vb ~data:(second s)
  in
  let eqs =
    Row_proj.get_proj_equations (constraints (Row.Var va) (Row.Var vb)) proj_axis_env Row.empty_env
  in
  Row_proj.solve_proj_equations eqs ~resolved_padding:[]

(* The three checks, each by the equations that reach it and the message it refuses with. [read] is
   the axis whose index the solution keeps, if any. *)
type check = {
  name : string;
  constraints : Row.dim -> Row.dim -> Row.Minted.t list;
  read : Row.dim option;
  refusal : string;
}

let solved_sides =
  {
    name = "two solved sides";
    constraints = (fun a b -> [ eq a b ]);
    read = None;
    refusal = "Conflicting indices for the same axis/projection";
  }

let solved_merge =
  {
    name = "two solved indices on one projection";
    constraints = (fun a b -> [ eq a x; eq b x ]);
    read = Some x;
    refusal = "Multiple constraints on the same projection";
  }

(* [x] merged as in [solved_merge], and also a component of the concatenation [joined = x^y], whose
   other component [y] is named on its own, so [joined] is a concatenation proper, not a shift. *)
let component_merge =
  {
    name = "two solved indices on a concat component";
    constraints =
      (fun a b -> [ eq a x; eq b x; eq joined (Concat [ x; y ]); Terminal_dim (false, y, []) ]);
    read = Some x;
    refusal = "Multiple constraints on the same projection";
  }

let window_merge =
  {
    name = "a window onto a solved target";
    constraints = (fun a b -> [ eq a over; eq b target; eq target window ]);
    read = Some target;
    refusal = "Multiple constraints on the same Conv_input projection";
  }

let iterator s = Idx.Iterator s
let concat s = Idx.Concat [ s ]

let solves check label ~first ~second =
  let label = check.name ^ ", " ^ label in
  case label (fun () ->
      let s = Idx.get_symbol () in
      match solve ~first ~second ~s check.constraints with
      | env -> (
          match check.read with
          | None -> pf "%s: solves" label true
          | Some axis ->
              let got = Row_proj.get_dim_index env axis in
              Stdio.eprintf "%s: the axis indexes as %s (not part of the golden)\n" label
                (index_to_string got);
              pf "%s: solves, the axis at Iterator s" label (Idx.equal_axis_index got (iterator s)))
      | exception Row.Shape_error (msg, _) ->
          Stdio.eprintf "%s: Shape_error: %s\n" label msg;
          pf "%s: solves" label false)

let refuses check label ~first ~second =
  let label = check.name ^ ", " ^ label in
  case label (fun () ->
      let s = Idx.get_symbol () in
      match solve ~first ~second ~s check.constraints with
      | _ -> pf "%s: refused" label false
      | exception Row.Shape_error (msg, _) ->
          Stdio.printf "%s: Shape_error: %s\n" label msg;
          pf "%s: the refusal is this check's" label (String.equal msg check.refusal))

let another _ = Idx.Concat [ Idx.get_symbol () ]

(* The pair meeting through a variable: a fresh [u] is equated to [a = Iterator s], to [b = Concat
   [s]] and to [x], in [order], so [u]'s binding is whichever solved index came first, and [x] can
   reach a merge from that binding alone. [x] is a component of [joined = x^y]: a concatenation
   proper when [y] is named on its own, else a shift whose named component is [x], at offset 0.
   Either way [x] and [joined] must be indexed by [s], whatever the order. *)
let through_var ~named_y order =
  let shape = if named_y then "x^y, y named" else "x^y, a shift" in
  let label = "through a variable (" ^ shape ^ "), u = " ^ String.concat ~sep:", u = " order in
  case label (fun () ->
      let s = Idx.get_symbol () in
      let constraints a b =
        let u = Row.Var (Row.get_var ~name:"u" ()) in
        List.map order ~f:(function "a" -> eq u a | "b" -> eq u b | _ -> eq u x)
        @ [ eq joined (Concat [ x; y ]) ]
        @ if named_y then [ Terminal_dim (false, y, []) ] else []
      in
      match solve ~first:iterator ~second:concat ~s constraints with
      | env ->
          let got_x = Row_proj.get_dim_index env x
          and got_joined = Row_proj.get_dim_index env joined in
          Stdio.eprintf "%s: x indexes as %s, joined as %s (not part of the golden)\n" label
            (index_to_string got_x) (index_to_string got_joined);
          pf "%s: x at Iterator s" label (Idx.equal_axis_index got_x (iterator s));
          pf "%s: joined indexed by s" label
            (match got_joined with
            | Idx.Concat (s' :: _) when named_y -> Idx.equal_symbol s s'
            | idx -> (not named_y) && Idx.equal_axis_index idx (iterator s))
      | exception Row.Shape_error (msg, _) ->
          Stdio.eprintf "%s: Shape_error: %s\n" label msg;
          pf "%s: solves" label false)

let () =
  solves solved_sides "Iterator s and Concat [s]" ~first:iterator ~second:concat;
  refuses solved_sides "Iterator s and Concat [another]" ~first:iterator ~second:another;
  solves solved_merge "Iterator s, then Concat [s]" ~first:iterator ~second:concat;
  solves solved_merge "Concat [s], then Iterator s" ~first:concat ~second:iterator;
  refuses solved_merge "Iterator s, then Concat [another]" ~first:iterator ~second:another;
  solves component_merge "Iterator s, then Concat [s]" ~first:iterator ~second:concat;
  solves component_merge "Concat [s], then Iterator s" ~first:concat ~second:iterator;
  case "a stride-1 window over Iterator s" (fun () ->
      let s = Idx.get_symbol () in
      pf "1*s + 0 normalizes to Iterator s"
        (Idx.equal_axis_index (Idx.affine ~symbols:[ (1, s) ] ~offset:0) (Iterator s)));
  solves window_merge "the target at Concat [s]" ~first:iterator ~second:concat;
  refuses window_merge "the target at Concat [another]" ~first:iterator ~second:another;
  List.iter [ true; false ] ~f:(fun named_y ->
      List.iter
        [ [ "a"; "b"; "x" ]; [ "b"; "a"; "x" ]; [ "b"; "x"; "a" ]; [ "a"; "x"; "b" ] ]
        ~f:(through_var ~named_y))
