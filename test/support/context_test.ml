open Base

let release_quietly ctx =
  try Context.release ctx
  with exn when not (Ir.Schedule_outcome.must_propagate exn) ->
    Stdio.eprintf "Context_test: releasing a context failed: %s\n%!" (Exn.to_string exn)

let owning held f =
  match f () with
  | result ->
      Context.release (held ());
      result
  | exception exn ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      release_quietly (held ());
      Stdlib.Printexc.raise_with_backtrace exn backtrace

let release_on_raise held f =
  try f ()
  with exn ->
    let backtrace = Stdlib.Printexc.get_raw_backtrace () in
    release_quietly (held ());
    Stdlib.Printexc.raise_with_backtrace exn backtrace

let with_root ?ctx ~make f =
  match ctx with
  | Some ctx -> f ctx
  | None ->
      let root = make () in
      owning (fun () -> root) (fun () -> f root)

let default_cpu () = Context.cpu ()
let with_cpu_root ?ctx f = with_root ?ctx ~make:default_cpu f
let with_auto_root ?ctx f = with_root ?ctx ~make:Context.auto f

let with_linked ?ctx ?(make_root = default_cpu) ~compile f =
  with_root ?ctx ~make:make_root (fun root ->
      let child, routine = compile root in
      let current = ref child in
      owning (fun () -> !current) (fun () -> f current routine))

let with_linked_lowered ?ctx ?(make_root = default_cpu) ?(lowered_transform = fun o -> [ o ])
    lowering f =
  with_linked ?ctx ~make_root
    ~compile:(fun root ->
      let code = Context.compile_lowered ~lowered_transform root lowering in
      Context.link code)
    f

let run_lowered ?ctx ?make_root ?lowered_transform ~seed ~read lowering =
  with_linked_lowered ?ctx ?make_root ?lowered_transform lowering (fun current routine ->
      List.iter seed ~f:(fun (tn, vals) -> current := Context.set_values !current tn vals);
      current := Context.run !current routine;
      List.map read ~f:(Context.get_values !current))

type census_delta = { created : int; released : int }

let delta_between (before : Ir.Alloc_census.t) (after : Ir.Alloc_census.t) =
  {
    created = after.contexts_created - before.contexts_created;
    released = after.contexts_released - before.contexts_released;
  }

let census_delta f =
  let before = Ir.Alloc_census.snapshot () in
  let result = f () in
  let after = Ir.Alloc_census.snapshot () in
  (result, delta_between before after)

let census_delta_exn f =
  let before = Ir.Alloc_census.snapshot () in
  let outcome = try Ok (f ()) with exn -> Error exn in
  let after = Ir.Alloc_census.snapshot () in
  (outcome, delta_between before after)

let is_balanced d = d.created > 0 && d.created - d.released = 0
