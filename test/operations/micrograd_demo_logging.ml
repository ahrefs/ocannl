open Base
open Ocannl
module IDX = Train.IDX
open Nn_blocks.DSL_modules
module CDSL = Train.CDSL
module Asgns = Ir.Assignments
module Tn = Ir.Tnode

module type Backend = Ir.Backend_intf.Backend

let () =
  Tensor.unsafe_reinitialize ();
  Utils.set_log_level 2;
  Utils.settings.output_debug_files_in_build_directory <- true;
  Utils.settings.debug_log_from_routines <- true;
  let ctx = Context.auto () in
  let backend = Context.backend_name ctx in
  Utils.log_debug_routine_logs
    ~log_contents:[ "OCANNL backend: " ^ backend ]
    ~stream_name:(backend ^ "-0-0");
  (if Utils.get_global_flag ~default:false ~arg_name:"debug_log_to_stream_files" then
     match backend with
     | "cuda" ->
         Utils.log_debug_routine_logs
           ~log_contents:
             [
               "CUDA routine stream logging is skipped: CUDA logs inline expressions differently \
                from the CPU backend and can include unstable intermediate debug reads.";
             ]
           ~stream_name:"cuda-0-0";
         Utils.restore_settings ();
         Stdlib.exit 0
     | _ -> ());
  let%op c = { a = [ -4 ] } + { b = [ 2 ] } in
  let%op d = (a *. b) + (b **. 3) in
  let%op c = c + c + 1 in
  let%op c = c + 1 + c + ~-a in
  let%op d = d + (d *. 2) + relu (b + a) in
  let%op d = d + (3 *. d) + relu (b - a) in
  let%op e = c - d in
  let%op f = e **. 2 in
  let%op g = f /. 2 in
  let%op g = g + (10. /. f) in
  let requests =
    List.concat_map [ a.diff; b.diff ] ~f:(fun d ->
        let g = (Option.value_exn d).Tensor.grad in
        [ (g, Ir.Tnode.Materialize); (g, Ir.Tnode.Observe) ])
  in
  (* FIXME(#351): this is a good test for common subexpression elimination. *)
  let ctx =
    Utils.capture_stdout_logs @@ fun () ->
    let ctx = Train.update_once ~requests ctx g in
    (* CUDA and HIP routine logs use device-side [printf], which shares process stdout with the
       host. Keep host tensor rendering outside the capture window and wait for the device printf
       FIFO to drain before restoring stdout, otherwise a long log line can be interleaved with a
       tensor table at byte granularity. *)
    Context.sync ctx;
    ctx
  in
  Train.printf ~here:[%here] ~with_code:false ~with_grad:false ctx g;
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx a;
  Train.printf ~here:[%here] ~with_code:false ~with_grad:true ctx b;
  Utils.restore_settings ()
