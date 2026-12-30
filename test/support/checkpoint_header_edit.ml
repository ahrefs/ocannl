open Base

(* A damaged checkpoint made from a real one: its header's text edited, its payloads kept. Their
   offsets count from the end of the header, so an edit may change the header's length. *)

(** [edit ?into path edits] replaces each [(pattern, with_)] of [edits] in the header of the
    checkpoint [path] and writes the result to [into] (default: over [path]). A pattern that does
    not occur exactly once is a failure of the test: the edit would miss the field it means. *)
let edit ?into path edits =
  let header, payloads =
    Stdlib.In_channel.with_open_bin path (fun ic ->
        let len = Stdlib.input_binary_int ic in
        let header = Stdlib.really_input_string ic len in
        (header, Stdlib.In_channel.input_all ic))
  in
  let header =
    List.fold edits ~init:header ~f:(fun header (pattern, with_) ->
        (match String.substr_index_all header ~may_overlap:false ~pattern with
        | [ _ ] -> ()
        | sites ->
            Verdict.fail
              (Printf.sprintf "%d sites in the checkpoint header to edit for %s" (List.length sites)
                 pattern));
        String.substr_replace_first header ~pattern ~with_)
  in
  Stdlib.Out_channel.with_open_bin (Option.value into ~default:path) (fun oc ->
      Stdlib.output_binary_int oc (String.length header);
      Stdlib.output_string oc header;
      Stdlib.output_string oc payloads)
