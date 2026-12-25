(* gh-ocannl-2977. One process per arm. Build the executable and run it from the repository root,
   outside the suite's debug configuration. Example arguments: product 64 32 16 32 5 31. Alternate
   fresh processes for the different arms and repeat the product control. *)
open Base
open Ocannl
open Ocannl.Nn_blocks.DSL_modules
module N = Ir.Tnode

let usage () =
  invalid_arg
    "gate_rounded_bench (product|compact|recompute) rows cols repeats taps warmups samples"

let product a b =
  if a > Stdlib.Sys.max_array_length / b then invalid_arg "fixture array too large";
  a * b

(* One peak of height one per row. In even columns this is the only winner. In odd columns 2^24 + 1
   rounds to 2^24 in binary32, so all taps win. Repeats have independently weighted cotangents.
   Compute the pullbacks without a gate array. *)
let fixture ~rows ~cols ~repeats ~taps =
  let x =
    Array.init (product rows taps) ~f:(fun n -> if n % taps = n / taps % taps then 1. else 0.)
  in
  let z = Array.init cols ~f:(fun j -> if j % 2 = 0 then 0. else 16777216.) in
  let dy =
    Array.init (product (product rows cols) repeats) ~f:(fun n -> Float.of_int (1 + (n % 3)))
  in
  let dx = Array.create ~len:(Array.length x) 0. and dz = Array.create ~len:cols 0. in
  for i = 0 to rows - 1 do
    for j = 0 to cols - 1 do
      let total = ref 0. in
      for r = 0 to repeats - 1 do
        total := !total +. dy.((((i * cols) + j) * repeats) + r)
      done;
      let ties = j % 2 = 1 in
      dz.(j) <- dz.(j) +. (!total *. Float.of_int (if ties then taps else 1));
      for k = 0 to taps - 1 do
        if ties || k = i % taps then
          let a = (i * taps) + k in
          dx.(a) <- dx.(a) +. !total
      done
    done
  done;
  (* Every partial sum is an integer between zero and the final value. *)
  if List.exists [ dx; dz ] ~f:(Array.exists ~f:(fun v -> Float.(v > 16777216.))) then
    invalid_arg "fixture gradients exceed the consecutive binary32 integer range";
  (x, z, dy, dx, dz)

let run arm ~rows ~cols ~repeats ~taps ~warmups ~samples =
  let route, recompute =
    match arm with
    | "product" -> (Tropical_routes.Product, false)
    | "compact" -> (Compact, false)
    | "recompute" -> (Compact, true)
    | _ -> usage ()
  in
  let x, z, dy, dx, dz = fixture ~rows ~cols ~repeats ~taps in
  Tensor.unsafe_reinitialize ();
  let r = Tropical_routes.build route ~name:("gb_" ^ arm) ~rows ~cols ~repeats ~taps ~x ~z ~dy in
  List.iter [ r.dx; r.dz; r.output ] ~f:(fun n ->
      N.set_observable n;
      Train.set_materialized n);
  if recompute then Train.set_virtual r.gate else Train.set_materialized r.gate;
  let compiled, routine = Context.compile (Context.cpu ()) r.update Ir.Indexing.Empty in
  let ctx = ref compiled in
  Exn.protect
    ~finally:(fun () -> Context.release !ctx)
    ~f:(fun () ->
      let plc = Context.placements compiled in
      if
        not
          (if recompute then N.Placements.known_virtual plc r.gate
           else N.equal_decision (N.Placements.seal_node plc r.gate) N.On_device)
      then failwith "unexpected gate placement";
      List.iter [ r.dx; r.dz; r.output; r.gate ] ~f:(fun n ->
          if not (Ir.Ops.equal_prec (Lazy.force n.storage_prec) Ir.Ops.single) then
            failwith "expected single precision");
      let step () =
        ctx := Context.run !ctx routine;
        Context.sync !ctx
      in
      let validate () =
        if Bool.equal (Context.mem !ctx r.gate) recompute then
          failwith "compiled gate buffer disagrees with requested storage";
        if not (Array.equal Float.equal dx (Context.get_values !ctx r.dx)) then
          failwith "left gradient mismatch";
        if not (Array.equal Float.equal dz (Context.get_values !ctx r.dz)) then
          failwith "right gradient mismatch"
      in
      step ();
      validate ();
      for _ = 1 to warmups do
        step ()
      done;
      Ir.Alloc_census.reset_peak ();
      let us =
        Array.init samples ~f:(fun _ ->
            let start = Mtime_clock.counter () in
            step ();
            Mtime.Span.to_float_ns (Mtime_clock.count start) /. 1000.)
      in
      let peak = (Ir.Alloc_census.snapshot ()).peak_pool_bytes in
      validate ();
      Array.sort us ~compare:Float.compare;
      let decile d = us.((samples - 1) * d / 10) in
      let dims =
        Ir.Tnode.dims_array r.gate |> Array.to_list |> List.map ~f:Int.to_string
        |> String.concat ~sep:"x"
      in
      Stdio.printf
        "backend=%s arm=%s rows=%d cols=%d repeats=%d taps=%d warmups=%d samples=%d gate_shape=%s \
         saved_gate_bytes=%d peak_pool_bytes=%d sync_us_p10=%.3f sync_us_p50=%.3f sync_us_p90=%.3f\n\
         %!"
        (Context.backend_name compiled) arm rows cols repeats taps warmups samples dims
        (if recompute then 0 else N.size_in_bytes_peek r.gate)
        peak (decile 1) (decile 5) (decile 9))

let () =
  match Sys.get_argv () with
  | [| _; arm; rows; cols; repeats; taps; warmups; samples |] ->
      let positive s =
        let n = Int.of_string s in
        if n <= 0 then usage ();
        n
      in
      run arm ~rows:(positive rows) ~cols:(positive cols) ~repeats:(positive repeats)
        ~taps:(positive taps) ~warmups:(positive warmups) ~samples:(positive samples)
  | _ -> usage ()
