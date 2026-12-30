(* gh-ocannl-2728: the CUDA and HIP slab-pool tables ([pools] of [Ir.Cuda_like_slab], one per
   backend) are shared by every device and context of the backend, and independent contexts on
   separate domains reach them at once. Every access must be one transaction under the table's
   mutex, as in [Backend_impl.Make_slab], and no driver call may run while it is held.

   The driver hook the probes install runs after the native call returns, inside the binding (before
   its status check); cudajit's and hipjit's [mem_free] mark the handle freed before that call.

   1. Mid-free: the main domain frees a slab, and the hook on the native free asks a second domain
   to read the table ([has_pool], [get_used_memory]), then waits for the answer for up to a second.
   The reader must answer from inside that hook (the mutex is not held across the driver call) and
   see the slab gone, its bytes uncounted. Unguarded, it sees the freed slab still present and
   counted; with the mutex held across the free, it answers only after the free.

   2. Raising hook: the hook raises after the native free, only once the driver reported it
   succeeded. [free_pool] must propagate it and leave no entry and no counted bytes behind, both
   before the retry and after it, and the retry must make no second native free: the handle is dead
   to the binding, so a restored entry would only report a freed slab as live.

   3. Stress: four domains each allocate, resolve and free their own slabs, growing the table past
   several resizes, while a fifth keeps resolving and counting a set of slabs allocated beforehand.
   Once every writer holds all its slabs, the writers wait for the reader to complete one full pass
   over them -- resolving every writer slab and counting every byte -- before any frees. No entry
   may be lost or spuriously missed, that pass must see the full count, and the count must return to
   its baseline.

   Pool ids are far above any a context mints, and no context links, so the test owns every entry it
   touches. Claims 1 and 2 run on cuda and hip; elsewhere they skip.

   gh-ocannl-2791: claim 3 runs on metal too, against Metal's own [Slab.pools]. Metal frees a slab
   by dropping its entry (ARC and a finalizer reclaim the buffer, so there is no native free for
   claims 1 and 2 to hook), and its byte count falls only at GC finalization, so its stress counts
   the table's entries where CUDA and HIP count bytes. Its slabs resolve through a host read, which
   submits nothing to the device's single runner, whose submission is not domain-safe (the boundary
   beside [Context.link]). *)

open Base
open Verdict.Claims

module type Probe = sig
  val free_message : string
  val alloc_pool : pool_id:int -> size_in_bytes:int -> unit
  val free_pool : pool_id:int -> unit
  val has_pool : pool_id:int -> bool
  val resolve : pool_id:int -> unit
  val used_memory : unit -> int
  val with_driver_hook : (string -> succeeded:bool -> unit) -> (unit -> 'a) -> 'a
end

(* What the stress needs: a table it fills and drains, and what the table counts per slab. *)
module type Table = sig
  val alloc_pool : pool_id:int -> size_in_bytes:int -> unit
  val free_pool : pool_id:int -> unit
  val has_pool : pool_id:int -> bool
  val resolve : pool_id:int -> unit
  val counted : unit -> int
  val per_slab : int
end

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let slab_bytes = 256
let domain_id () = (Stdlib.Domain.self () :> int)

let probe () : (module Probe) =
  match backend_name with
  | "cuda" when Slab_pools_probe_cuda.available -> (module Slab_pools_probe_cuda)
  | "hip" when Slab_pools_probe_hip.available -> (module Slab_pools_probe_hip)
  | _ -> failwith ("slab-pool probe library missing for backend: " ^ backend_name)

let table () : (module Table) =
  match backend_name with
  | "metal" when Slab_pools_probe_metal.available ->
      (module struct
        include Slab_pools_probe_metal

        let counted = live_pools
        let per_slab = 1
      end)
  | _ ->
      let (module P) = probe () in
      (module struct
        include P

        let counted = used_memory
        let per_slab = slab_bytes
      end)

let mid_free (module P : Probe) =
  let target = 1_000_000 in
  let baseline = P.used_memory () in
  P.alloc_pool ~pool_id:target ~size_in_bytes:slab_bytes;
  let freeing_domain = domain_id () in
  let armed = Atomic.make false and fired = Atomic.make false and asked = Atomic.make false in
  let answer : (bool * int) option Atomic.t = Atomic.make None in
  let answered_inside_free = Atomic.make false in
  let reader =
    Stdlib.Domain.spawn (fun () ->
        while not (Atomic.get asked) do
          Stdlib.Domain.cpu_relax ()
        done;
        let present = P.has_pool ~pool_id:target in
        Atomic.set answer (Some (present, P.used_memory ())))
  in
  Exn.protect
    ~f:(fun () ->
      P.with_driver_hook
        (fun message ~succeeded:_ ->
          if
            domain_id () = freeing_domain
            && String.equal message P.free_message
            && Atomic.compare_and_set armed true false
          then (
            Atomic.set fired true;
            Atomic.set asked true;
            let deadline = Unix.gettimeofday () +. 1.0 in
            while Option.is_none (Atomic.get answer) && Float.(Unix.gettimeofday () < deadline) do
              Unix.sleepf 0.001
            done;
            Atomic.set answered_inside_free (Option.is_some (Atomic.get answer))))
        (fun () ->
          Atomic.set armed true;
          P.free_pool ~pool_id:target;
          Atomic.set armed false))
    ~finally:(fun () ->
      Atomic.set asked true;
      Stdlib.Domain.join reader);
  let hook_fired = Atomic.get fired in
  let observed = Atomic.get answer in
  Stdio.eprintf
    "mid-free: hook fired=%b, reader answered inside the post-free hook=%b, reader saw present=%s \
     used=%s, baseline=%d (not part of the golden)\n\
     %!"
    hook_fired (Atomic.get answered_inside_free)
    (Option.value_map observed ~default:"-" ~f:(fun (p, _) -> Bool.to_string p))
    (Option.value_map observed ~default:"-" ~f:(fun (_, u) -> Int.to_string u))
    baseline;
  hook_fired && Atomic.get answered_inside_free
  && Option.equal
       (fun (p1, u1) (p2, u2) -> Bool.equal p1 p2 && Int.equal u1 u2)
       observed
       (Some (false, baseline))

exception Hook_raised

let raising_hook (module P : Probe) =
  let target = 1_000_001 in
  let baseline = P.used_memory () in
  P.alloc_pool ~pool_id:target ~size_in_bytes:slab_bytes;
  let counted = P.used_memory () in
  let freeing_domain = domain_id () in
  let raise_on_free = Atomic.make true and native_frees = Atomic.make 0 in
  let free_outcome, (present_between, used_between), retry_outcome =
    P.with_driver_hook
      (fun message ~succeeded ->
        if domain_id () = freeing_domain && String.equal message P.free_message then (
          Atomic.incr native_frees;
          (* Only after a free the driver reports done: a refused free reaches the binding's own
             status check, so its error, not [Hook_raised], fails the claim. *)
          if succeeded && Atomic.compare_and_set raise_on_free true false then raise Hook_raised))
      (fun () ->
        let first = Result.try_with (fun () -> P.free_pool ~pool_id:target) in
        (* What every other domain sees until the retry: the slab is already freed. *)
        let between = (P.has_pool ~pool_id:target, P.used_memory ()) in
        (first, between, Result.try_with (fun () -> P.free_pool ~pool_id:target)))
  in
  let present = P.has_pool ~pool_id:target and used = P.used_memory () in
  let frees = Atomic.get native_frees in
  let show = function Ok () -> "ok" | Error exn -> Exn.to_string exn in
  Stdio.eprintf
    "raising hook: free=%s, before the retry: present=%b used=%d, retry=%s native frees=%d, after: \
     present=%b used=%d, counted with the slab=%d baseline=%d (not part of the golden)\n\
     %!"
    (show free_outcome) present_between used_between (show retry_outcome) frees present used counted
    baseline;
  (match free_outcome with Error Hook_raised -> true | _ -> false)
  && (not present_between) && used_between = baseline && Result.is_ok retry_outcome && frees = 1
  && (not present)
  && counted = baseline + slab_bytes
  && used = baseline

let stress (module P : Table) =
  let writers = 4 and per_writer = 256 in
  let stable = List.init 32 ~f:(fun i -> 2_000_000 + i) in
  let baseline = P.counted () in
  List.iter stable ~f:(fun pool_id -> P.alloc_pool ~pool_id ~size_in_bytes:slab_bytes);
  let with_stable = P.counted () in
  let misses = Atomic.make 0 and first_error = Atomic.make None in
  let guarded f =
    try f ()
    with exn ->
      Atomic.incr misses;
      ignore (Atomic.compare_and_set first_error None (Some (Exn.to_string exn)) : bool)
  in
  let expect b = if not b then Atomic.incr misses in
  let ids_of w = List.init per_writer ~f:(fun i -> 3_000_000 + (w * per_writer) + i) in
  let writer_ids = List.concat_map (List.init writers ~f:Fn.id) ~f:ids_of in
  let expected_live = with_stable + (List.length writer_ids * P.per_slab) in
  let fully_allocated = Atomic.make 0 and live_pass = Atomic.make None in
  let writer w () =
    let ids = ids_of w in
    List.iter ids ~f:(fun pool_id ->
        guarded (fun () ->
            P.alloc_pool ~pool_id ~size_in_bytes:slab_bytes;
            P.resolve ~pool_id;
            expect (P.has_pool ~pool_id)));
    Atomic.incr fully_allocated;
    (* Bounded so a reader that never passes fails the claim rather than hanging the test. *)
    let deadline = Unix.gettimeofday () +. 10.0 in
    while Option.is_none (Atomic.get live_pass) && Float.(Unix.gettimeofday () < deadline) do
      Unix.sleepf 0.001
    done;
    List.iter ids ~f:(fun pool_id ->
        guarded (fun () ->
            P.free_pool ~pool_id;
            expect (not (P.has_pool ~pool_id))))
  in
  let stop = Atomic.make false and reads = Atomic.make 0 in
  let reader () =
    while not (Atomic.get stop) do
      (* Sampled before the pass: once every writer is fully allocated, none frees until [live_pass]
         is set, at this pass's end. *)
      let all_live =
        Atomic.get fully_allocated = writers && Option.is_none (Atomic.get live_pass)
      in
      guarded (fun () ->
          List.iter stable ~f:(fun pool_id ->
              P.resolve ~pool_id;
              expect (P.has_pool ~pool_id));
          if all_live then (
            List.iter writer_ids ~f:(fun pool_id ->
                P.resolve ~pool_id;
                expect (P.has_pool ~pool_id));
            Atomic.set live_pass (Some (P.counted ())))
          else ignore (P.counted () : int);
          Atomic.incr reads)
    done
  in
  let reader_domain = Stdlib.Domain.spawn reader in
  List.init writers ~f:(fun w -> Stdlib.Domain.spawn (writer w)) |> List.iter ~f:Stdlib.Domain.join;
  Atomic.set stop true;
  Stdlib.Domain.join reader_domain;
  let after_writers = P.counted () in
  List.iter stable ~f:(fun pool_id -> P.free_pool ~pool_id);
  let after_all = P.counted () in
  Stdio.eprintf
    "stress: misses=%d, first error=%s, reader passes=%d, count baseline=%d with stable=%d with \
     all writer slabs live=%s (expected %d) after writers=%d after all=%d (not part of the golden)\n\
     %!"
    (Atomic.get misses)
    (Option.value (Atomic.get first_error) ~default:"none")
    (Atomic.get reads) baseline with_stable
    (Option.value_map (Atomic.get live_pass) ~default:"none" ~f:Int.to_string)
    expected_live after_writers after_all;
  Atomic.get misses = 0
  && Option.equal Int.equal (Atomic.get live_pass) (Some expected_live)
  && with_stable = baseline + (List.length stable * P.per_slab)
  && after_writers = with_stable && after_all = baseline

let () =
  Stdio.eprintf "backend: %s (not part of the golden)\n%!" backend_name;
  let leg =
    Verdict.leg
      ~when_:(String.equal backend_name "cuda" || String.equal backend_name "hip")
      ~on:backend_name ()
  in
  in_leg ~leg
    "a domain reading the slab-pool table from inside the driver hook of another domain's native \
     free answers at once and sees the slab and its bytes gone" (fun label ->
      p label (mid_free (probe ())));
  in_leg ~leg
    "a free whose driver hook raises after the native free leaves no entry or counted bytes, \
     before and after its retry, which makes no second native free" (fun label ->
      p label (raising_hook (probe ())));
  let stress_leg =
    Verdict.leg
      ~when_:(List.mem [ "cuda"; "hip"; "metal" ] backend_name ~equal:String.equal)
      ~on:backend_name ()
  in
  in_leg ~leg:stress_leg
    "four domains allocating, resolving and freeing their own slabs while a fifth reads the table \
     lose no entry, the reader resolves and counts every slab while all are live, and the count \
     returns to its baseline" (fun label -> p label (stress (table ())))
