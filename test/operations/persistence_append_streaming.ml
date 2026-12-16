open Base
module Tn = Ir.Tnode
module Nd = Ir.Ndarray
module Ops = Ir.Ops
module Tensor = Ocannl_tensor.Tensor
module Persistence = Ocannl.Persistence
open Verdict.Claims

(* gh-ocannl-2761: an appending [Persistence.save] copies the payloads it keeps from the existing
   checkpoint in bounded chunks while the new file streams. It used to read every kept payload into
   a buffer of its full size and hold them all until the staging write, so its heap grew with the
   whole checkpoint even when the save replaced one small tensor.

   Four kept payloads of a little over 4 MiB each (not a multiple of the 1 MiB chunk, so every copy
   ends in a partial chunk) total over 16 MiB; the append replaces one small tensor and adds
   another. The 3 MiB ceiling sits under a single kept payload, so holding even one payload whole --
   let alone all four -- breaks it, while one reused 1 MiB copy buffer stays near 1 MiB. Every kept
   value is distinct across tensors and positions, so a copy from the wrong offset or a dropped
   chunk shows in the reload. *)

let kept_elements = (1 lsl 20) + 3
let kept_ids = [ 0; 1; 3; 4 ]
let replaced_id = 2
let added_id = 5

(* Exact in single precision: every value stays below 2^24. *)
let kept_values id = Array.init kept_elements ~f:(fun i -> Float.of_int ((id * kept_elements) + i))

let make_tn ctx ~id values =
  let nd = Nd.create_array ~debug:"test" Ops.single ~dims:[| Array.length values |] ~padding:None in
  Nd.set_flat_values nd values;
  let tn, _init =
    Tn.create_from_padded ~id
      ~label:(Tn.Label.of_string ("t" ^ Int.to_string id))
      ~ndarray:nd ~padding:None ()
  in
  (Context.from_host ctx tn nd, tn)

let () =
  Tensor.unsafe_reinitialize ();
  let ctx = Context.cpu () in
  let ctx, kept =
    List.fold_map kept_ids ~init:ctx ~f:(fun ctx id -> make_tn ctx ~id (kept_values id))
  in
  let ctx, replaced_old = make_tn ctx ~id:replaced_id [| -1.0; -2.0 |] in
  let path = Stdlib.Filename.temp_file "ocannl_append_streaming" ".ckpt" in
  Exn.protect
    ~finally:(fun () -> if Stdlib.Sys.file_exists path then Stdlib.Sys.remove path)
    ~f:(fun () ->
      Persistence.save ~ctx ~appending:false (Set.of_list (module Tn) (replaced_old :: kept)) path;
      (* The appending save's own nodes, in a fresh registry: the replacement shares the old
         tensor's id with new values, so the file's copy of it must be dropped, not kept. *)
      Tensor.unsafe_reinitialize ();
      let ctx = Context.cpu () in
      let ctx, replaced_new = make_tn ctx ~id:replaced_id [| 7.0; 8.0 |] in
      let ctx, added = make_tn ctx ~id:added_id [| 9.0; 10.0; 11.0 |] in
      Verdict.claim "gc witness window observes a known allocation"
        (Gc_witness.window_sees_allocation ());
      let (), alloc =
        Gc_witness.drained_finalisers (fun () ->
            Persistence.save ~ctx ~appending:true
              (Set.of_list (module Tn) [ replaced_new; added ])
              path)
      in
      let allocated = alloc.words *. Float.of_int (Stdlib.Sys.word_size / 8) in
      let kept_bytes = List.length kept_ids * kept_elements * Ops.prec_in_bytes Ops.single in
      Stdio.eprintf
        "appending save allocated %.0f bytes (%.0f words, drained %.0f words) while keeping %d \
         bytes of payloads (not part of the golden)\n"
        allocated alloc.words alloc.drained kept_bytes;
      p "appending save allocation stays below a single kept payload"
        Float.(allocated > 0.0 && allocated < of_int (3 lsl 20));

      Tensor.unsafe_reinitialize ();
      let ctx = Context.cpu () in
      let ctx, loaded = Persistence.load ~ctx path in
      let loaded_by_id =
        Set.to_list loaded
        |> List.map ~f:(fun tn -> (tn.Tn.id, Context.get_values ctx tn))
        |> Map.of_alist_exn (module Int)
      in
      let has id expected =
        match Map.find loaded_by_id id with
        | None -> false
        | Some actual -> Array.equal Float.equal actual expected
      in
      p "the appended checkpoint holds exactly the kept, replaced and added tensors"
        (List.equal Int.equal (Map.keys loaded_by_id) [ 0; 1; 2; 3; 4; 5 ]);
      p_all ~min:(List.length kept_ids) "every kept payload reloads exactly" kept_ids ~f:(fun id ->
          has id (kept_values id));
      p "the replaced tensor reloads with its new values" (has replaced_id [| 7.0; 8.0 |]);
      p "the added tensor reloads" (has added_id [| 9.0; 10.0; 11.0 |]))
