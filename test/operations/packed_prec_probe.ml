(* gh-ocannl-2735: [C_syntax]'s [`Packed_struct] gate asks the dialect's [vec_typ_of_prec] whether a
   full-width pack type exists, through the dialect-probe refusal contract: [Invalid_argument] or
   [Utils.User_error] means "no such type" and declines the packed rendering, while any other
   exception is a bug in the hook and propagates out of the render, where a catch-all would turn it
   into a silently declined packed path.

   Each leg renders the same f32 [Vectorized] loop under [Pure_C_config] switched to
   [`Packed_struct] over 16-byte vectors, with only [vec_typ_of_prec]'s f32 x 4 answer varied. The
   control leg emits the pack type, which shows the gate does reach the query the other legs
   perturb. *)
open Base
open Verdict.Claims
module Cs = Ir.C_syntax
module LL = Ir.Low_level
module Ops = Ir.Ops

exception Injected_vec_typ_bug

let len = 8

(* Two ambient settings reach the render without bearing on the gate: routine logging declines
   vectorization before the gate is asked, and [ll_ident_style] respells the store [declined] looks
   for. *)
let () =
  Utils.settings.debug_log_from_routines <- false;
  Utils.state_config ~key:"ll_ident_style" ~data:"heuristic"

let lowered =
  let node = Ll_test.node_factory ~first_id:27_350 ~dims:[| len |] () in
  let a = node "ppp_a" and b = node "ppp_b" and out = node "ppp_out" in
  List.iter [ a; b; out ] ~f:Ll_test.materialize;
  let s = Ll_test.sym () in
  let at = [| Ll_test.iter s |] in
  let get tn = (Ll_test.get tn at, Ops.single) in
  Ll_test.optimize ~name:"ppp_mul"
    (Ll_test.loop_n ~axis:LL.Vectorized s len
       (Ll_test.set out at (LL.Binop (Ops.Mul, get a, get b))))

module Base_dialect = Cs.Pure_C_config (struct
  let procs = [| lowered.LL.llc |]
  let full_printf_support = true
end)

(* The f32 pack type [Ops.c_vec_typ_of_prec] names, which [Base_dialect] declares. *)
let pack_type = Ops.c_vec_typ_of_prec ~length:4 Ops.single

(* Renders [lowered] in [Base_dialect] made [`Packed_struct], its f32 x 4 pack type answered by
   [f32x4]: [Ok source] or the exception the render raised. *)
let render ~f32x4 =
  let module D = struct
    include Base_dialect

    let vector_file = { Ir.Vector_file.bytes = 16; registers = 0 }
    let vector_style = `Packed_struct

    let vec_typ_of_prec ~length prec =
      match (prec, length) with
      | Ops.Single_prec _, 4 -> f32x4 ()
      | _ -> Base_dialect.vec_typ_of_prec ~length prec
  end in
  let module S = Cs.C_syntax (D) in
  match S.compile_proc ~name:"ppp_mul" [] lowered with
  | _params, doc, _dims ->
      let buf = Buffer.create 1024 in
      PPrint.ToBuffer.pretty 1.0 100 buf doc;
      Ok (Buffer.contents buf)
  | exception exn -> Error exn

let packed = function Ok src -> String.is_substring src ~substring:pack_type | Error _ -> false

(* Declined: the loop still renders, its store intact, with no pack in it. *)
let declined = function
  | Ok src ->
      String.is_substring src ~substring:"ppp_out["
      && not (String.is_substring src ~substring:pack_type)
  | Error _ -> false

let () =
  p "control: a dialect naming the f32 pack type renders the loop packed"
    (packed (render ~f32x4:(fun () -> pack_type)));
  p "an Invalid_argument refusal declines the packed rendering and renders serially"
    (declined (render ~f32x4:(fun () -> invalid_arg "no f32 pack")));
  p "a Utils.User_error refusal declines the packed rendering and renders serially"
    (declined (render ~f32x4:(fun () -> raise (Utils.User_error "no f32 pack"))));
  p "an injected vec_typ_of_prec bug propagates out of the render instead of declining"
    (match render ~f32x4:(fun () -> raise Injected_vec_typ_bug) with
    | Error Injected_vec_typ_bug -> true
    | Ok _ | Error _ -> false);
  p "a Failure in vec_typ_of_prec propagates out of the render instead of declining"
    (match render ~f32x4:(fun () -> failwith "vec_typ_of_prec bug") with
    | Error (Failure msg) -> String.equal msg "vec_typ_of_prec bug"
    | Ok _ | Error _ -> false)
