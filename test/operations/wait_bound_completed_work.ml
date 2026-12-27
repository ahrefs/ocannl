(* Complete the routine before testing the zero-bound wait. The wait's own signal can finish before
   the host polls it, but the reap seam keeps its buffer pending. *)
open Base
open Verdict.Claims
module Wedge = Wait_wedge_fixture
module Metal = Context.Backends.Metal_b

let exercise root marked =
  Wedge.watchdog ();
  let device_name = Metal.get_name (Metal.get_device ~ordinal:(Context.ordinal root)) in
  let _, comp = Wedge.small () in
  let ctx, routine = Context.compile root comp Ir.Indexing.Empty in
  let current = ref ctx in
  Wedge.owning_until_wedged ~marked (fun () -> !current) @@ fun () ->
  current := Context.run ctx routine;
  Context.sync !current;
  let saw_signal = ref false in
  let before_reap ~what =
    if (not !saw_signal) && String.equal what "an all-work signal" then (
      saw_signal := true;
      (* Give the fresh signal time to finish for the real-status control. The pending override
         expires in either order. *)
      Unix.sleepf 0.1)
  in
  let expired =
    Wedge.with_pending_work ~before_reap !current ~f:(fun () ->
        not (Context.await_within !current ~seconds:0.))
  in
  marked := expired;
  let refused =
    match Context.await_within !current ~seconds:60. with
    | _ -> false
    | exception Ir.Backend_intf.Device_wedged { device; _ } -> String.equal device device_name
  in
  (!saw_signal && expired, refused)

let () =
  let root = Context.auto () in
  let marked = ref false in
  Wedge.owning_until_wedged ~marked (fun () -> root) @@ fun () ->
  let backend = Context.backend_name root in
  let leg = Verdict.leg ~when_:(String.equal backend "metal") ~on:backend () in
  let observed = lazy (exercise root marked) in
  Verdict.in_leg ~leg "the zero bound expires after the routine completes" (fun claim ->
      p claim (fst (Lazy.force observed)));
  Verdict.in_leg ~leg "the next wait raises Device_wedged naming the marked device" (fun claim ->
      p claim (snd (Lazy.force observed)))
