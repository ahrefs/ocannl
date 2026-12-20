(* gh-ocannl-2979. Compare whole client histories with lean/replay. Each definition closes over the
   same parameter and capture throughout its history. Tensor.checkpoint belongs to the caller,
   independently of any temporary rewind used inside a scheme check. *)

open Base
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims

type mode = Off | Check | Instance

let modes = [ Off; Check; Instance ]
let label = function Off -> "off" | Check -> "check" | Instance -> "instance"

let reset mode =
  Tensor.unsafe_reinitialize ();
  Tensor.For_testing.set_op_shape_schemes
    (Some (match mode with Check -> `Check | Off | Instance -> `Off))

let leaf dims =
  Tensor.term ~grad_spec:Prohibit_grad ~label:[ "input" ] ~batch_dims:[] ~input_dims:[]
    ~output_dims:dims ()

let dims s = Array.to_list (Shape.to_dims s)
let%op wrapped body () x = [%oc body x]

(* Use precisely the same function for all three routes. A shape-only instance needs its own result
   variable, fresh on every application. *)
let define mode body =
  match mode with
  | Off | Check ->
      let f = wrapped body () in
      fun x -> (f x).Tensor.shape
  | Instance ->
      let scheme =
        Tensor.Scheme.trace ~label:"wrapped" 1 (function [ x ] -> [ body x ] | _ -> assert false)
      in
      fun x ->
        let y = Shape.make ~debug_name:"result" ~id:(-1) () in
        Tensor.Scheme.instantiate scheme ~args:[ x.Tensor.shape ] ~results:[ y ];
        y

let bind r x = NTDSL.einsum1 ~capture_dims:[ r ] "ab => ab" x ()

let contract ~weight ~capture x =
  let first = bind capture x in
  let second = bind capture first in
  NTDSL.einsum "ab; b => a" second weight ()

let show = function None -> "_" | Some n -> Int.to_string n

let history mode =
  reset mode;
  let capture = Shape.get_variable_ref "a" in
  let weight = TDSL.param "weight" ~value:0. ~input_dims:[] ~output_dims:[ 5 ] () in
  let calls = ref 0 in
  let body x =
    Int.incr calls;
    contract ~weight ~capture x
  in
  let apply = define mode body in
  Stdio.printf "%s at definition: body runs %d\n" (label mode) !calls;
  let attempt a b =
    let ck = Tensor.checkpoint () in
    let before = !calls in
    let log result =
      Stdio.printf "  [%d,%d] %s, body runs %d, capture %s\n" a b result (!calls - before)
        (show capture.var_ref.solved_dim)
    in
    let x = leaf [ a; b ] in
    match apply x with
    | y ->
        log "ok";
        Some y
    | exception Ocannl.Row.Shape_error (msg, _) ->
        Stdio.eprintf "(not part of the golden) %s\n%!" msg;
        let origin =
          if String.is_substring msg ~substring:"applying the shape scheme" then "scheme"
          else "body"
        in
        let state =
          match Tensor.checkpoint () with
          | _ -> "open"
          | exception (Ocannl.Row.Shape_error (s, _) | Tensor.Session_error (s, _))
            when String.is_substring s ~substring:"session is inconsistent" ->
              "tainted"
        in
        log ("refused by " ^ origin ^ ", " ^ state);
        Tensor.rewind ck;
        Stdio.printf "  rewind, capture %s\n" (show capture.var_ref.solved_dim);
        None
  in
  let bad_width = attempt 3 4 in
  let first = attempt 7 5 in
  let bad_capture = attempt 3 5 in
  let second = attempt 7 5 in
  let results =
    List.filter_map [ bad_width; first; bad_capture; second ] ~f:Fn.id |> List.map ~f:dims
  in
  p "only the two matching calls succeed"
    (Option.is_none bad_width && Option.is_some first && Option.is_none bad_capture
   && Option.is_some second);
  p "both results close to the recovered capture"
    (List.equal (List.equal Int.equal) results [ [ 7 ]; [ 7 ] ]
    && Option.equal Int.equal capture.var_ref.solved_dim (Some 7));
  p "the shared weight retains width five" (List.equal Int.equal (dims weight.shape) [ 5 ])

let () =
  Verdict.case "recover a failed call and keep the successful binding" (fun () ->
      List.iter modes ~f:history)
