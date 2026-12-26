(* gh-ocannl-2642: the host calls are sequential. A rejected launch must leave the counter untouched
   even after the worker drains the queue on the next successful sync. *)
open Base
open Verdict.Claims

let spawned f = Stdlib.Domain.join (Stdlib.Domain.spawn f)

let refused label operation f =
  let result = spawned (fun () -> Result.try_with f) in
  let expected =
    "multidev_cc." ^ operation ^ ": use this context from the main domain or choose cc"
  in
  p label
    ~detail:(fun () -> match result with Ok _ -> "succeeded" | Error exn -> Exn.to_string exn)
    (match result with Error (Utils.User_error msg) -> String.equal msg expected | _ -> false)

let counter = Ll_test.node_factory ~first_id:26420 ~dims:[| 2 |] ()

let exercise ~name ~root ~submit =
  let ctr = counter name in
  let open Ll_test in
  let i = sym () in
  let idx = [| iter i |] in
  let bump = loop_n i 2 (set ctr idx (add (get ctr idx) (tick i))) in
  let ctx, routine =
    link ~ctx:root ~name (optimize ~requests:(Ll_test.stored ctr) ~name ~materialized:[ ctr ] bump)
  in
  let ctx = Context.set_values ctx ctr [| 5.; 8. |] in
  let run () = ignore (Context.run ctx routine : Context.t) in
  let sync () = Context.sync ctx in
  let release () = Context.release ctx in
  submit ~run ~sync ~release;
  p (name ^ " executes exactly one launch") (Poly.equal (Context.get_values ctx ctr) [| 6.; 10. |]);
  Context.release ctx;
  Context.release root

let () =
  let create () = Context.cpu ~threads:2 () in
  refused "multidev_cc device creation" "get_device" create;
  let root = create () in
  refused "multidev_cc cached device" "get_device" create;
  refused "multidev_cc bounded wait" "bounded_await" (fun () ->
      Context.await_within root ~seconds:1.);
  let (module B) = Context.Backends.backend_module Multidev_cc in
  let device = B.get_device ~ordinal:0 in
  refused "multidev_cc event recording" "all_work" (fun () -> B.all_work device);
  exercise ~name:"multidev_retry" ~root ~submit:(fun ~run ~sync ~release ->
      refused "multidev_cc run" "schedule_task" run;
      refused "multidev_cc sync" "await" sync;
      refused "multidev_cc first release" "await" release;
      run ();
      sync ());
  exercise ~name:"cc_spawned"
    ~root:(spawned (fun () -> Context.cpu ()))
    ~submit:(fun ~run ~sync ~release:_ ->
      spawned (fun () ->
          run ();
          sync ()))
