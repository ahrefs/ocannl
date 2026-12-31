(* gh-ocannl-3244: an initializing accumulation clears its target once, before it starts, also when
   an operand reads that target: [x =:+ e] is [x =: 0; x =+ e], whatever the compiler proves about
   the projection. Lowering used to drop the clear wherever it proved that every cell is stored
   exactly once, and an operand that is the target then read the old contents: [x =:+ x * y] gave [x
   * y] on a static axis and zeros on a symbolic one.

   Every initializing operator of [%cd] (derived from [Ops], so a new one without a case fails) runs
   with an operand that reads the target directly, through a second slice view of the same row, and
   through a view of another row, on a static and on a symbolic axis, and with a target that is
   itself stored or inlined. Each statement runs beside its spelled-out twin: an assignment of the
   neutral element, then the same record without its initialization.

   The order in which a reduction reads and assigns its target is unspecified, so every value here
   is the same in any order: either each cell is read before anything assigns it (pointwise), or the
   operand keeps the neutral element at every step.

   Not covered: plain [=:], which does not clear (gh-ocannl-3246), and an operand that an earlier
   statement computed from the target and that is inlined, which is recomputed where it is read
   ("Recompute-at-read" in docs/lowering_and_inlining.md). *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module Asgns = Ir.Assignments
module Idx = Ir.Indexing
module Ops = Ir.Ops
module Tn = Ir.Tnode
open Verdict.Claims
open Initializing_ops

let () = Stdio.eprintf "backend: %s\n" (Context.backend_name (Context.auto ()))
let n = 4

(* Less than [n]: what a statement leaves past a bound extent is unspecified. *)
let extent_value = 3
let neutral = neutral Ops.single

(* [~open_axis] leaves the output axis to the statement, which gives it its symbolic extent. *)
let node ?(b = []) ?(open_axis = false) label o =
  if open_axis then NTDSL.term ~label:[ label ] ~batch_dims:b ~input_dims:[] ()
  else NTDSL.term ~label:[ label ] ~batch_dims:b ~input_dims:[] ~output_dims:o ()

let tn (t : Tensor.t) = t.value

let record (comp : Asgns.comp) =
  Asgns.find_map_leaves comp.asgns ~f:(function
    | Asgns.Accum_op ({ initialize_neutral = true; _ } as r) -> Some (Asgns.Accum_op r)
    | _ -> None)
  |> Option.value_exn ~here:[%here]

let accum_of comp =
  match record comp with Asgns.Accum_op { accum; _ } -> accum | _ -> assert false

let proven comp =
  match record comp with
  | Asgns.Accum_op { projections = (lazy proj); _ } ->
      Ir.Affine.is_surjective proj && Ir.Affine.is_injective proj
  | _ -> assert false

(* [x =: neutral; x =+ ...] for [x =:+ ...]: the statement, and the seed of the node it clears from.
   The clear is an assignment, as a constant fill of a view would be refused for writing what the
   view's own forward code fetches. *)
let spell_out ?open_axis x comp =
  match record comp with
  | Asgns.Accum_op r ->
      let e = node ?open_axis "neutral" [ n ] in
      ( Asgns.sequence
          [ [%cd x =: id e]; Asgns.to_comp (Leaf (Accum_op { r with initialize_neutral = false })) ],
        [ (tn e, Array.create ~len:n (neutral r.accum)) ] )
  | _ -> assert false

let statement ?open_axis ~twin x comp = if twin then spell_out ?open_axis x comp else (comp, [])

type case = {
  pointwise : Tensor.t -> Tensor.t -> Tensor.t -> Asgns.comp * Shape.delayed_var_ref;
      (** target, the operand that may read it, another operand; the axis *)
  operand : float -> float -> float;  (** what [pointwise] accumulates, from the two operands *)
  reduced : Tensor.t -> Tensor.t -> Asgns.comp;
      (** target times a second operand, reduced over the latter's first axis *)
  old : float array;  (** contents of the target that give another result than its clear *)
}

let sum pointwise reduced = { pointwise; reduced; operand = ( +. ); old = [| 2.; 3.; 5.; 7. |] }

let cases =
  [
    sum
      (fun x r y ->
        let%cd c = x =:+ r + y ~logic:"s; s => s" [ "s" ] in
        (c, s))
      (fun x w -> [%cd x =:+ x * w ~logic:"i; ji => i"]);
    sum
      (fun x r y ->
        let%cd c = x =:- r + y ~logic:"s; s => s" [ "s" ] in
        (c, s))
      (fun x w -> [%cd x =:- x * w ~logic:"i; ji => i"]);
    sum
      (fun x r y ->
        let%cd c = x =:* r + y ~logic:"s; s => s" [ "s" ] in
        (c, s))
      (fun x w -> [%cd x =:* x * w ~logic:"i; ji => i"]);
    (* Powers of two, so that a device's division is exact. *)
    {
      pointwise =
        (fun x r y ->
          let%cd c = x =:/ r * y ~logic:"s; s => s" [ "s" ] in
          (c, s));
      operand = ( *. );
      reduced = (fun x w -> [%cd x =:/ x * w ~logic:"i; ji => i"]);
      old = [| 2.; 4.; 8.; 16. |];
    };
    sum
      (fun x r y ->
        let%cd c = x =:** r + y ~logic:"s; s => s" [ "s" ] in
        (c, s))
      (fun x w -> [%cd x =:** x * w ~logic:"i; ji => i"]);
    sum
      (fun x r y ->
        let%cd c = x =:?/ r + y ~logic:"s; s => s" [ "s" ] in
        (c, s))
      (fun x w -> [%cd x =:?/ x * w ~logic:"i; ji => i"]);
    sum
      (fun x r y ->
        let%cd c = x =:?^ r + y ~logic:"s; s => s" [ "s" ] in
        (c, s))
      (fun x w -> [%cd x =:?^ x * w ~logic:"i; ji => i"]);
    {
      pointwise =
        (fun x r y ->
          let%cd c = x =:|| r * y ~logic:"s; s => s" [ "s" ] in
          (c, s));
      operand = ( *. );
      reduced = (fun x w -> [%cd x =:|| x * w ~logic:"i; ji => i"]);
      old = [| 2.; 3.; 5.; 7. |];
    };
    {
      pointwise =
        (fun x r y ->
          let%cd c = x =:&& r * y ~logic:"s; s => s" [ "s" ] in
          (c, s));
      operand = ( *. );
      reduced = (fun x w -> [%cd x =:&& x * w ~logic:"i; ji => i"]);
      old = [| 0.; 0.; 0.; 0. |];
    };
    sum
      (fun x r y ->
        let%cd c = x =:@^ r + y ~logic:"s; s => s" [ "s" ] in
        (c, s))
      (fun x w -> [%cd x =:@^ x * w ~logic:"i; ji => i"]);
    sum
      (fun x r y ->
        let%cd c = x =:@- r + y ~logic:"s; s => s" [ "s" ] in
        (c, s))
      (fun x w -> [%cd x =:@- x * w ~logic:"i; ji => i"]);
  ]

let ys = [| 1.; 4.; 0.5; 2. |]

(* The rows no target covers. *)
let other = [| 0.25; 0.5; 2.; 4. |]

let run ~name ?(bindings = Idx.Empty) ?(bind = []) ?(requests = []) ~seed ~read comp =
  let ctx =
    List.fold seed ~init:(Context.auto ()) ~f:(fun ctx (tn, v) -> Context.set_values ctx tn v)
  in
  let stored =
    List.concat_map
      (List.dedup_and_sort ~compare:Tn.compare (List.map seed ~f:fst @ read))
      ~f:(fun tn -> [ (tn, Tn.Materialize); (tn, Tn.Observe) ])
  in
  let ctx, routine = Context.compile ~name ~requests:(stored @ requests) ctx comp bindings in
  List.iter bind ~f:(fun (sym, v) -> Idx.find_exn routine.Context.bindings sym := v);
  let ctx = Context.run ctx routine in
  List.map read ~f:(Context.get_values ctx)

(* What a case comes to where its operand reads [read]. *)
let result case accum read =
  Array.map2_exn read ys ~f:(fun r y ->
      Ops.interpret_binop accum (neutral accum) (case.operand r y))

let check label ~want ~got ~twin =
  Stdio.eprintf "%s: got [%s], spelled out [%s] (not part of the golden)\n" label (show got)
    (show twin);
  Stdio.printf "%s: [%s]\n" label (show want);
  pf "%s: the value is the one after a clear" label (same got want);
  pf "%s: the spelled-out form agrees" label (same twin want)

type route = Direct | Same_row | Other_row

let route_name = function
  | Direct -> "directly"
  | Same_row -> "through a view of its row"
  | Other_row -> "through a view of another row"

(* {1 Pointwise, stored: each cell is read before anything assigns it.} *)
let pointwise ~symbolic route =
  let extent, bindings = Idx.get_static_symbol ~static_range:n Idx.Empty in
  let row, bindings = Idx.get_static_symbol ~static_range:2 bindings in
  let row', bindings = Idx.get_static_symbol ~static_range:2 bindings in
  let bindings, bind =
    match (route, symbolic) with
    | Direct, false -> (Idx.Empty, [])
    | _ ->
        ( bindings,
          [ (extent, extent_value); (row, 0); (row', match route with Other_row -> 1 | _ -> 0) ] )
  in
  let build case ~twin =
    let node ?b label = node ?b ~open_axis:symbolic label [ n ] in
    let y = node "y" in
    let stored, prepare, target, read =
      match route with
      | Direct ->
          let x = node "x" in
          ((x, case.old), [], x, x)
      | Same_row | Other_row ->
          let par = node ~b:[ 2 ] "par" in
          let%op va = par @| row in
          let%op wa = par @| row' in
          let forward_va = Train.forward va in
          let forward_wa = Train.forward wa in
          ((par, Array.append case.old other), [ forward_va; forward_wa ], va, wa)
    in
    let comp, axis = case.pointwise target read y in
    if symbolic then Shape.set_sym_dim axis extent else Shape.set_dim axis n;
    let accum = accum_of comp in
    let statement, neutral = statement ~open_axis:symbolic ~twin target comp in
    let parent, contents = stored in
    ( accum,
      comp,
      tn parent,
      (tn parent, contents) :: (tn y, ys) :: neutral,
      Asgns.sequence (prepare @ [ statement ]) )
  in
  let built =
    List.map cases ~f:(fun case -> (case, build case ~twin:false, build case ~twin:true))
  in
  let sides = List.concat_map built ~f:(fun (_, a, b) -> [ a; b ]) in
  let axis_name = if symbolic then "symbolic" else "static" in
  let values =
    run
      ~name:
        (Printf.sprintf "asr_%s_%s" axis_name
           (match route with Direct -> "direct" | Same_row -> "same" | Other_row -> "other"))
      ~bindings ~bind
      ~seed:(List.concat_map sides ~f:(fun (_, _, _, seed, _) -> seed))
      ~read:(List.map sides ~f:(fun (_, _, x, _, _) -> x))
      (Asgns.sequence (List.map sides ~f:(fun (_, _, _, _, comp) -> comp)))
  in
  let len = if symbolic then extent_value else n in
  let in_extent a = Array.sub a ~pos:0 ~len in
  List.iter2_exn built (List.chunks_of values ~length:2)
    ~f:(fun (case, (accum, comp, _, _, _), _) values ->
      let got, twin = match values with [ a; b ] -> (a, b) | _ -> assert false in
      let label =
        Printf.sprintf "%s reads its target %s, %s axis" (spelled accum) (route_name route)
          axis_name
      in
      let cleared = Array.create ~len:n (neutral accum) in
      let want = result case accum (match route with Other_row -> other | _ -> cleared) in
      pf "%s: the projection is proven one-to-one exactly on a static axis" label
        (Bool.equal (proven comp) (not symbolic));
      check label ~want:(in_extent want) ~got:(in_extent got) ~twin:(in_extent twin);
      match route with
      | Direct ->
          (* [1 ** e] is 1 whatever [e] reads. *)
          if not (Ops.equal_binop accum ToPowOf) then
            pf_all2 "%s: the old contents would give another value" label want
              (result case accum case.old) ~f:(fun a b -> not (Float.equal a b))
      | Same_row | Other_row ->
          pf "%s: the other row is kept" label (same (Array.subo got ~pos:n) other))

(* {1 Reduced over an axis of size 1 and 2: every step reads the neutral element, whichever order
   the reads and the assignments take.} *)
let reduced size =
  let build case ~twin =
    let x = node "x" [ n ] and w = node "w" [ size; n ] in
    let comp = case.reduced x w in
    let statement, neutral = statement ~twin x comp in
    (comp, tn x, (tn x, case.old) :: (tn w, Array.create ~len:(size * n) 1.) :: neutral, statement)
  in
  let built = List.map cases ~f:(fun case -> (build case ~twin:false, build case ~twin:true)) in
  let sides = List.concat_map built ~f:(fun (a, b) -> [ a; b ]) in
  let values =
    run
      ~name:(Printf.sprintf "asr_reduced_%d" size)
      ~seed:(List.concat_map sides ~f:(fun (_, _, seed, _) -> seed))
      ~read:(List.map sides ~f:(fun (_, x, _, _) -> x))
      (Asgns.sequence (List.map sides ~f:(fun (_, _, _, comp) -> comp)))
  in
  List.iter2_exn built (List.chunks_of values ~length:2) ~f:(fun ((comp, _, _, _), _) values ->
      let got, twin = match values with [ a; b ] -> (a, b) | _ -> assert false in
      let accum = accum_of comp in
      let label = Printf.sprintf "%s reads its target, reduced over %d" (spelled accum) size in
      check label ~want:(Array.create ~len:n (neutral accum)) ~got ~twin)

(* {1 A target that is an intermediate: stored, and inlined into its reader.} *)
let intermediate ~placement ~name =
  let stored = Tn.equal_request placement Materialize in
  let build case ~twin =
    let t = node "t" [ n ] and y = node "y" [ n ] and out = node "out" [ n ] in
    let comp, axis = case.pointwise t t y in
    Shape.set_dim axis n;
    let before = [%cd t =: id y] and after = [%cd out =: id t] in
    let statement, neutral = statement ~twin t comp in
    ( accum_of comp,
      tn t,
      (((tn y, ys) :: neutral) @ if stored then [ (tn t, case.old) ] else []),
      tn out,
      Asgns.sequence [ before; statement; after ] )
  in
  let built =
    List.map cases ~f:(fun case -> (case, build case ~twin:false, build case ~twin:true))
  in
  let sides = List.concat_map built ~f:(fun (_, a, b) -> [ a; b ]) in
  let values =
    run ~name:("asr_intermediate_" ^ name)
      ~requests:(if stored then [] else List.map sides ~f:(fun (_, t, _, _, _) -> (t, placement)))
      ~seed:(List.concat_map sides ~f:(fun (_, _, seed, _, _) -> seed))
      ~read:(List.map sides ~f:(fun (_, _, _, out, _) -> out))
      (Asgns.sequence (List.map sides ~f:(fun (_, _, _, _, comp) -> comp)))
  in
  List.iter2_exn built (List.chunks_of values ~length:2)
    ~f:(fun (case, (accum, _, _, _, _), _) values ->
      let got, twin = match values with [ a; b ] -> (a, b) | _ -> assert false in
      check
        (Printf.sprintf "%s reads its target, an intermediate that is %s" (spelled accum) name)
        ~want:(result case accum (Array.create ~len:n (neutral accum)))
        ~got ~twin)

(* {1 Other ways to reach the target.} *)
let single ~name ?bindings ?bind ~seed ~read ~want comp =
  let got = List.hd_exn (run ~name:("asr_" ^ name) ?bindings ?bind ~seed ~read:[ tn read ] comp) in
  let label = String.tr name ~target:'_' ~replacement:' ' in
  Stdio.eprintf "%s: got [%s] (not part of the golden)\n" label (show got);
  Stdio.printf "%s: [%s]\n" label (show want);
  pf "%s: the value is the documented one" label (same got want)

let others () =
  let xs = [| 2.; 3.; 5.; 7. |] in
  let zeros = Array.create ~len:n 0. in
  (* One clear, not one per step: both steps read a count below the thresholds, whichever comes
     first, and add one to it. *)
  let x = node "x" [ n ] and w = node "w" [ 2; n ] in
  single ~name:"two_contributions_after_one_clear"
    ~seed:
      [
        (tn x, Array.create ~len:n 9.); (tn w, Array.init (2 * n) ~f:(fun i -> 2. +. Float.of_int i));
      ]
    ~read:x ~want:(Array.create ~len:n 2.)
    [%cd x =:+ lt (x, w) ~logic:"i; ji => i"];
  let square = node "m" [ 2; 2 ] in
  single ~name:"a_transposed_target"
    ~seed:[ (tn square, xs) ]
    ~read:square ~want:zeros
    [%cd square =:+ id square ~logic:"ij => ji"];
  let x = node "x" [ n ] and y = node "y" [ n ] in
  let%cd concat = x =:+ x * y ~logic:"a^b; a^b => a^b" [ "a"; "b" ] in
  Shape.set_dim a 1;
  Shape.set_dim b 3;
  single ~name:"a_concatenation_in_segment_order"
    ~seed:[ (tn x, xs); (tn y, ys) ]
    ~read:x ~want:zeros concat;
  (* The parent and its view name one storage in either direction; the statement clears its own
     target, so a row the view does not cover still counts. *)
  let row, bindings = Idx.get_static_symbol ~static_range:2 Idx.Empty in
  let through_view name want code =
    let par = node ~b:[ 2 ] "par" [ n ] in
    let%op va = par @| row in
    let prepare = Train.forward va in
    single ~name ~bindings
      ~bind:[ (row, 0) ]
      ~seed:[ (tn par, Array.append xs other) ]
      ~read:par ~want
      (Asgns.sequence [ prepare; code par va ])
  in
  (* A maximum, as a sum would depend on whether the target's own row is read before the other row
     lands in it. *)
  through_view "a_view_reads_its_parent" (Array.append other other) (fun par va ->
      [%cd va =:@^ id par ~logic:"b | i => i"]);
  through_view "a_parent_reads_its_view" (Array.append zeros zeros) (fun par va ->
      [%cd par =:+ id va ~logic:"i => b | i"]);
  (* A definition whose code reads its own result: a fresh buffer holds nothing to read. *)
  let y = node "y" [ n ] in
  let%cd op_asn ~t ~t1 ~projections = v =:+ v + v1 in
  let grad_asn ~t:_ ~g:_ ~t1:_ ~projections:_ = Asgns.empty_comp in
  let t =
    Tensor.unop ~op_label:"self_reading" ~transpose_op:Shape.Pointwise_un ~op_asn ~grad_asn
      ~grad_spec:Prohibit_grad y ()
  in
  single ~name:"a_definition_reads_its_own_result"
    ~seed:[ (tn y, ys) ]
    ~read:t ~want:ys (Train.forward t);
  (* [%cd] cannot spell an initializing scatter; this is the pointwise record with its sides
     swapped, so that the scatter's source is its target. *)
  let x = node "x" [ n ] in
  let scatter =
    match record [%cd x =:+ id x] with
    | Asgns.Accum_op r ->
        Asgns.Accum_op
          { r with rhs = Rev_sides { op = Identity; lhses = [| Some (Node (tn x)) |] } }
    | _ -> assert false
  in
  single ~name:"a_reverse_scatter_of_its_source"
    ~seed:[ (tn x, xs) ]
    ~read:x ~want:zeros (Asgns.to_comp (Leaf scatter));
  (* What to write for a pointwise update from the old contents. *)
  let x = node "x" [ n ] and y = node "y" [ n ] in
  single ~name:"plain_assignment_updates_from_the_old_contents"
    ~seed:[ (tn x, xs); (tn y, [| 11.; 13.; 17.; 19. |]) ]
    ~read:x ~want:[| 22.; 39.; 85.; 133. |]
    [%cd x =: x * y ~logic:"."]

let () =
  Tensor.unsafe_reinitialize ();
  List.iter [ false; true ] ~f:(fun symbolic ->
      List.iter [ Direct; Same_row; Other_row ] ~f:(pointwise ~symbolic));
  List.iter [ 1; 2 ] ~f:reduced;
  intermediate ~placement:Tn.Materialize ~name:"stored";
  intermediate ~placement:Tn.Require_virtual ~name:"inlined";
  others ();
  let covered =
    List.map cases ~f:(fun case -> accum_of (case.reduced (node "x" [ n ]) (node "w" [ 1; n ])))
  in
  p_empty "every initializing operator of %cd has a case" ~over:Initializing_ops.all
    (List.filter Initializing_ops.all ~f:(fun op ->
         not (List.mem covered op ~equal:Ops.equal_binop)))
