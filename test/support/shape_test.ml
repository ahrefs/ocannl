open Base
open Ocannl

type outcome = Refused_at_construction of string | Refused_later of string | Ran

let exn_message = function Row.Shape_error (msg, _) -> msg | exn -> Stdlib.Printexc.to_string exn

(* A solver refusal can leave the open suffix tainted (gh-ocannl-1301). The prior closure is still
   usable, but the suffix has to be discarded before the next case can build shapes. *)
let with_rewind f =
  Exn.protect ~f ~finally:(fun () ->
      if Option.is_some (Shape.taint_provenance ()) then Tensor.rewind_to_last_closure ())

(* [build] constructs an operation and returns its compile-and-run thunk. A caller expecting refusal
   at one phase can distinguish it from failure at the other. *)
let expect_shape_error build =
  with_rewind (fun () ->
      match build () with
      | exception Row.Shape_error (msg, _) -> Refused_at_construction msg
      | run -> ( match run () with () -> Ran | exception exn -> Refused_later (exn_message exn)))

(* Direct solver tests: what the row variable [v] is left admitting, as sizes -- its stored [Exact],
   or the closed row it is solved to (gh-ocannl-2632, gh-ocannl-2633). *)
let admits_exactly env v sizes =
  let size_of = function Row.Dim { d; _ } -> Some d | _ -> None in
  let is_sizes ds =
    List.equal (Option.equal Int.equal) (List.map ds ~f:size_of) (List.map sizes ~f:Option.some)
  in
  match Row.find_row_entry env v with
  | Some (Bounds_row { constr = Exact ds; _ }) -> is_sizes ds
  | Some (Solved_row { beg_dims = []; dims; bcast = Broadcastable; _ }) -> is_sizes dims
  | _ -> false
