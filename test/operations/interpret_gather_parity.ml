(* gh-ocannl-2721: [Ll_test.interpret]'s [Get_dynamic] against a compiled routine. The interpreter
   reads a gather the way [C_syntax] renders it: the [dyn_value] cast to the index type, so
   truncated, as the row of the [dyn_axis] slot alone. [schedule_condition_walkers] compares
   programs through the interpreter only; this pins the interpreter's reading to the configured
   backend and to the expected cells.

   A 2x3 table of distinct cells is gathered along axis 1, the second slot, at the runtime index
   1.75, for both rows: column 1, cells 2 and 5. Rounding the index would read column 2 (3, 6);
   replacing the first slot instead would read row 1 for both, or fault. *)

open Base
open Ll_test
open Verdict.Claims

let node = node_factory ~first_id:2721100 ~dims:[| 1 |] ()

let () =
  let table = node ~dims:[| 2; 3 |] "igp_table" and idx = node "igp_idx" in
  let out = node ~dims:[| 2 |] "igp_out" in
  List.iter [ table; idx; out ] ~f:materialize;
  let i = sym () in
  let llc =
    loop_n i 2
      (set out
         [| iter i |]
         (gather ~tn:table
            ~idcs:[| iter i; fixed 0 |]
            ~dyn_axis:1
            ~dyn_value:(get idx [| fixed 0 |], Ops.single)))
  in
  let o = optimize ~materialized:[ table; idx; out ] ~name:"igp_gather" llc in
  let seed = [ (table, [| 1.; 2.; 3.; 4.; 5.; 6. |]); (idx, [| 1.75 |]) ] in
  let want = [| 2.; 5. |] in
  let memory = interp_memory seed in
  interpret memory o.LL.llc;
  p_all2 "the interpreter gathers column 1 at index 1.75"
    (Array.copy (Hashtbl.find_exn memory out))
    want ~f:Float.equal;
  p_all2 "the compiled routine gathers column 1 at index 1.75"
    (Array.concat (execute ~name:"igp_gather" o ~seed ~read:[ out ]))
    want ~f:Float.equal
