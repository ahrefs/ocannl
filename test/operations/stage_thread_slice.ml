(* gh-ocannl-3220: a [Workgroup] loop that moves the slice a shared [Stage] copies must be a tile
   loop.

   A shared tile is one per workgroup. In [mc = ma * mb], with rows and columns split into Grid x
   Workgroup and [ma] staged at each k-block, the tile holds the rows of every thread when the row
   loop is among the tile loops. Left out of them, the row loop picks a row of [ma] by the thread's
   row coordinate, and one tile cannot hold them all: a single thread's row would reach every
   thread.

   No later check knows which slice a tile was meant to hold. The kernel is well-formed and no two
   threads store one cell, so [Schedule.Validated.check] accepts it, and only the values are wrong.
   So [Stage] itself refuses. Should it ever apply, stderr says what the later checks made of the
   kernel and how many cells came out wrong. *)

(* The operands are small multiples of 1/4 and integers: every sum is exact in f32. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Sched = Ir.Schedule
open Verdict.Claims

let n = 16
let side = 4
let block = 8
let dims = [| n; n |]
let mav = Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims ~modulus:13 ~offset:1. ~stride:0.25)
let mbv = Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims ~modulus:17 ~offset:(-8.) ~stride:1.)

let want =
  Array.init (n * n) ~f:(fun c ->
      List.sum
        (module Float)
        (List.range 0 n)
        ~f:(fun k -> mav.((c / n * n) + k) *. mbv.((k * n) + (c % n))))

type outcome = Refused of string | Applied of { later_checks : string option; wrong_cells : int }

(* [ma] staged with the row loop among the tile loops or not, everything else equal. *)
let outcome ~name ~row_in_tile =
  let ma = TDSL.ndarray mav ~label:[ name ^ "_a" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let mb = TDSL.ndarray mbv ~label:[ name ^ "_b" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let%op mc = ma * mb in
  let comp = Train.forward mc in
  let transform (opt : LL.optimized) =
    let i, j, k =
      match List.find_exn (Ll_test.nest_paths opt.LL.llc) ~f:(fun path -> List.length path = 3) with
      | [ i; j; k ] -> (i, j, k)
      | _ -> assert false
    in
    let ez, zsyms = Sched.expand_zero ~tn:mc.Tensor.value in
    let by_side axis = Sched.split ~axis ~factor:side ~outer:LL.Grid ~inner:LL.Workgroup in
    let zero_splits =
      List.map zsyms ~f:(fun axis ->
          let split, _, _ = by_side axis in
          split)
    in
    let split_i, _, i_w = by_side i in
    let split_j, _, _ = by_side j in
    let split_k, _, k_t = Sched.split ~axis:k ~factor:block ~outer:LL.Serial ~inner:LL.Serial in
    let tile_loops = if row_in_tile then [ i_w; k_t ] else [ k_t ] in
    Sched.apply
      ((ez :: zero_splits)
      @ [
          split_i; split_j; split_k; Sched.stage ~source:ma.Tensor.value ~tile_loops ~shared:true ();
        ])
      opt
  in
  match transform (Ll_test.captured_lowering ~name:(name ^ "_capture") comp) with
  | exception Invalid_argument why -> Refused why
  | post ->
      let later_checks =
        match Sched.Validated.check ~facts:(Ll_test.cuda_like_legality_facts ()) post with
        | Ok _ -> None
        | Error violation -> Some (Sched.legality_violation_message violation)
      in
      let ctx, routine =
        Context.compile ~name
          ~lowered_transform:(fun opt -> [ transform opt ])
          (Context.auto ()) comp Ir.Indexing.Empty
      in
      let prefill = Array.init (n * n) ~f:(fun c -> Float.of_int (1000 + c)) in
      let ctx = Context.run (Context.set_values ctx mc.Tensor.value prefill) routine in
      let got = Context.get_values ctx mc.Tensor.value in
      let wrong_cells = Array.counti got ~f:(fun c v -> Float.(v <> want.(c))) in
      Stdio.eprintf "%s: later checks: %s; %d of %d cells wrong (not part of the golden)\n" name
        (Option.value later_checks ~default:"accepted")
        wrong_cells (n * n);
      Applied { later_checks; wrong_cells }

let () =
  p_pairwise_distinct
    "premise: the row coordinates of a workgroup's threads select different rows of the product"
    (List.init side ~f:(fun i -> Array.sub want ~pos:(i * n) ~len:n))
    ~equal:(Array.equal Float.equal)
    ~to_string:(fun row -> String.concat_array ~sep:" " (Array.map row ~f:Float.to_string));
  p "with the row loop a tile loop, the staged product is exact and every later check accepts it"
    (match outcome ~name:"sts_row_in_tile" ~row_in_tile:true with
    | Applied { later_checks = None; wrong_cells = 0 } -> true
    | Applied _ | Refused _ -> false);
  p "with the row loop left out, Stage refuses: it moves the slice from one thread to another"
    (match outcome ~name:"sts_row_left_out" ~row_in_tile:false with
    | Refused why ->
        String.is_prefix why ~prefix:"Schedule.Stage: "
        && String.is_substring why ~substring:"moves the staged slice from one thread to another"
    | Applied _ -> false)
