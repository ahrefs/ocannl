(* gh-ocannl-2735: [C_syntax]'s [`Packed_struct] gate asks the dialect's [vec_typ_of_prec] whether a
   full-width pack type exists, through the dialect-probe refusal contract: [Invalid_argument] or
   [Utils.User_error] means "no such type" and declines the packed rendering, while any other
   exception is a bug in the hook and propagates out of the render, where a catch-all would turn it
   into a silently declined packed path.

   Each leg renders the same f32 [Vectorized] loop under [Pure_C_config] switched to
   [`Packed_struct] over 16-byte vectors, with only [vec_typ_of_prec]'s f32 x 4 answer varied, and
   reads which arm each loop level rendered as from {!Ir.C_syntax.with_render_census}. The control
   leg renders packed, which shows the gate does reach the query the other legs perturb. *)
open Base
open Verdict.Claims
module Cs = Ir.C_syntax
module LL = Ir.Low_level
module Ops = Ir.Ops

exception Injected_vec_typ_bug

let len = 8

(* Routine logging declines vectorization before the gate is asked; the gate's question does not
   depend on it. *)
let () = Utils.settings.debug_log_from_routines <- false

let lowered =
  let node = Ll_test.node_factory ~first_id:27_350 ~dims:[| len |] () in
  let a = node "ppp_a" and b = node "ppp_b" and out = node "ppp_out" in
  let s = Ll_test.sym () in
  let at = [| Ll_test.iter s |] in
  let get tn = (Ll_test.get tn at, Ops.single) in
  Ll_test.optimize
    ~requests:[ (a, Materialize); (b, Materialize); (out, Materialize); (out, Observe) ]
    ~name:"ppp_mul"
    (Ll_test.loop_n ~axis:LL.Vectorized s len
       (Ll_test.set out at (LL.Binop (Ops.Mul, get a, get b))))

module Base_dialect = Cs.Pure_C_config (struct
  let procs = [| lowered.LL.llc |]
  let full_printf_support = true
end)

(* Renders [lowered] in [Base_dialect] made [`Packed_struct], its f32 x 4 pack type answered by
   [f32x4]: [Ok renderings], each rendered loop level's arm from the rendering census, or the
   exception the render raised. *)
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
  match
    Cs.with_render_census (fun () ->
        S.compile_proc
          (Ir.Schedule.or_decline_kernel
             (S.check_kernel ~name:"ppp_mul" [] (Ll_test.sealed lowered))))
  with
  | _, { Cs.loops; _ } -> Ok (List.map loops ~f:(fun (e : Cs.loop_render_entry) -> e.rendering))
  | exception exn -> Error exn

let rendered_as arm = function
  | Ok renderings -> List.equal Cs.equal_loop_rendering renderings [ arm ]
  | Error _ -> false

(* The packed loop's arm: whole 4-lane f32 packs. *)
let packed = rendered_as (Cs.Render_simd_elementwise { lanes = 4 })

(* A declined loop falls back to the vectorize-pragma loop [Base_dialect] renders a [Vectorized]
   level as. *)
let declined = rendered_as Cs.Render_vectorize_pragma

let () =
  p "control: a dialect naming the f32 pack type renders the loop packed"
    (packed (render ~f32x4:(fun () -> Ops.c_vec_typ_of_prec ~length:4 Ops.single)));
  p "an Invalid_argument refusal declines the packed rendering for the vectorize-pragma loop"
    (declined (render ~f32x4:(fun () -> invalid_arg "no f32 pack")));
  p "a Utils.User_error refusal declines the packed rendering for the vectorize-pragma loop"
    (declined (render ~f32x4:(fun () -> raise (Utils.User_error "no f32 pack"))));
  p "an injected vec_typ_of_prec bug propagates out of the render instead of declining"
    (match render ~f32x4:(fun () -> raise Injected_vec_typ_bug) with
    | Error Injected_vec_typ_bug -> true
    | Ok _ | Error _ -> false);
  p "a Failure in vec_typ_of_prec propagates out of the render instead of declining"
    (match render ~f32x4:(fun () -> failwith "vec_typ_of_prec bug") with
    | Error (Failure msg) -> String.equal msg "vec_typ_of_prec bug"
    | Ok _ | Error _ -> false)
