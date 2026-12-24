(* gh-ocannl-2575: count the actual matmul matches before schedule validation, including
   re-detection on each distinct coalesced lowering. *)
open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims

let check name expected layouts d =
  Verdict.case name (fun () ->
      Train.set_materialized d.Tensor.value;
      let opt =
        Context.lowered_for_decisions ~name (Context.cpu ()) (Train.forward d) Ir.Indexing.Empty
      in
      let result, count =
        Autotune.count_matmul_detections (fun () ->
            Autotune.seeded_candidates_judged ~limits:Ir.Backend_intf.no_hardware_limits
              ~min_reduction:1 ~rank_coalesced:true opt)
      in
      let seeds = Result.ok_or_failwith result in
      Stdio.eprintf "%s matches=%d (not part of the golden)\n%!" name count;
      List.iter seeds ~f:(fun q ->
          Stdio.eprintf "%s candidate %s\n%!" name
            (Sexp.to_string (Autotune.sexp_of_sketch_params q)));
      (* Both column fixtures merge eight heads of 32. A 64-column tile fits only the prepared
         width, while smaller tiles would witness the layout even at width 32. *)
      let columns = Some Autotune.Coalesce_columns in
      let merged_tile =
        (not (List.mem layouts columns ~equal:Poly.equal))
        || List.exists seeds ~f:(fun q -> Poly.equal q.sk_coalesce columns && q.sk_bn = 64)
      in
      p (name ^ " matches each lowering once") (count = expected);
      p
        ?detail:
          (Option.some_if (not merged_tile) (fun () ->
               "no 64-column tile among merged-column seeds"))
        (name ^ " seeds the original and every available layout in order")
        (merged_tile
        && List.equal (Option.equal Poly.equal) layouts
             (List.remove_consecutive_duplicates ~equal:Poly.equal
                (List.map seeds ~f:(fun q -> q.Autotune.sk_coalesce)))))

let input l o =
  NTDSL.init ~l ~prec:Ir.Ops.single ~o
    ~f:(fun idx -> Float.of_int (1 + Array.sum (module Int) idx ~f:Fn.id))
    ()

let () =
  let x = input "sc_x" [ 128; 256 ] and w = input "sc_w" [ 128; 256 ] in
  let%op plain = x +* "ik;jk=>ij" w in
  check "plain" 1 [ None ] plain;
  let x = input "sc_xn" [ 2; 128; 256 ] and w = input "sc_wn" [ 8; 32; 256 ] in
  let%op columns = x +* "bik;hjk=>bihj" w in
  check "columns" 2 [ None; Some Autotune.Coalesce_columns ] columns;
  let x = input "sc_xnk" [ 2; 128; 8; 32 ] and w = input "sc_wnk" [ 8; 32; 8; 32 ] in
  let%op both = x +* "birk;hjrk=>bihj" w in
  check "both" 3 [ None; Some Autotune.Coalesce_columns; Some Autotune.Coalesce_contraction ] both
