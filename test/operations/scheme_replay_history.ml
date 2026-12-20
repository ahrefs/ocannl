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

(* A wrapper can fall back to its body when tracing is unavailable. Equal shapes alone would not
   show whether the intended path actually ran. *)
let traces = ref []
let checks = ref []
let refusals = ref []
let scheme_error msg = String.is_substring msg ~substring:"applying the shape scheme"

let observe event records f =
  let seen = ref false in
  let result =
    Tensor.For_testing.observe_schemes f ~on_event:(fun e -> if event e then seen := true)
  in
  records := !seen :: !records;
  result

let traced = function
  | Tensor.Scheme.Traced s -> String.equal (Tensor.Scheme.label s) "wrapped"
  | _ -> false

let checked = function
  | Tensor.Scheme.Checked s -> String.equal (Tensor.Scheme.label s) "wrapped"
  | _ -> false

(* Use precisely the same function for all three routes. A shape-only instance needs its own result
   variable, fresh on every application. *)
let define mode body =
  match mode with
  | Off ->
      let f = wrapped body () in
      fun x -> (f x).Tensor.shape
  | Check -> (
      let f = observe traced traces (fun () -> wrapped body ()) in
      fun x ->
        match observe checked checks (fun () -> f x) with
        | y -> y.Tensor.shape
        | exception (Ocannl.Row.Shape_error (msg, _) as e) ->
            refusals := scheme_error msg :: !refusals;
            raise e)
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
        let origin = if scheme_error msg then "scheme" else "body" in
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

(* Same layer shape as above, except that the parameter has no declared width, and the capture is
   created *inside* the function. Two closures may or may not share that parameter. *)
let sharing mode ~share =
  reset mode;
  let weight name = TDSL.param name ~value:0. ~input_dims:[] () in
  let w = weight "first" in
  let v = if share then w else weight "second" in
  let layer weight =
    define mode (fun x -> contract ~weight ~capture:(Shape.get_variable_ref "a") x)
  in
  let f = layer w in
  let g = layer v in
  let y = f (leaf [ 7; 5 ]) in
  let z = f (leaf [ 3; 5 ]) in
  let ck = Tensor.checkpoint () in
  let width, out =
    match g (leaf [ 2; 6 ]) with
    | r -> (6, r)
    | exception Ocannl.Row.Shape_error _ ->
        Tensor.rewind ck;
        (5, g (leaf [ 2; 5 ]))
  in
  let results = List.map [ y; z; out ] ~f:dims in
  p "local captures vary within and between closures"
    (List.equal (List.equal Int.equal) results [ [ 7 ]; [ 3 ]; [ 2 ] ]);
  p "only a shared weight requires the earlier width"
    ((width = if share then 5 else 6)
    && List.equal Int.equal (dims w.shape) [ 5 ]
    && List.equal Int.equal (dims v.shape) [ width ]);
  (* Apply the original closure again after the commit. The pre-commit checkpoint is spent. *)
  p "committing the first results prevents rewind"
    (match Tensor.rewind ck with
    | () -> false
    | exception Tensor.Session_error (s, _) -> String.is_substring s ~substring:"inference closed");
  let after = Tensor.checkpoint () in
  p "the next inference still refuses a different weight width"
    (match f (leaf [ 4; 6 ]) with _ -> false | exception Ocannl.Row.Shape_error _ -> true);
  Tensor.rewind after;
  p "the committed weight survives a new application"
    (List.equal Int.equal (dims (f (leaf [ 4; 5 ]))) [ 4 ])

let () =
  List.iter modes ~f:(fun mode ->
      List.iter [ true; false ] ~f:(fun share ->
          let name = label mode ^ if share then " shared weight" else " separate weights" in
          Verdict.case name (fun () ->
              Stdio.printf "%s\n" name;
              sharing mode ~share)))

(* Unlike binding the same axis twice in [contract], using one capture for each of the two different
   axes distinguishes a dropped second binding. *)
let square mode =
  reset mode;
  let r = Shape.get_variable_ref "a" in
  let f = define mode (fun x -> NTDSL.einsum1 ~capture_dims:[ r ] "ba => ba" (bind r x) ()) in
  let ck = Tensor.checkpoint () in
  let refused =
    match f (leaf [ 2; 3 ]) with _ -> false | exception Ocannl.Row.Shape_error _ -> true
  in
  Tensor.rewind ck;
  p "rebinding one capture rules out a nonsquare argument" refused;
  p "the next square argument fixes both axes anew"
    (List.equal Int.equal (dims (f (leaf [ 4; 4 ]))) [ 4; 4 ])

let () =
  List.iter modes ~f:(fun mode ->
      Verdict.case
        (label mode ^ " repeated capture")
        (fun () ->
          Stdio.printf "%s repeated capture\n" (label mode);
          square mode))

(* The invalid closure is unused in the first row. Check that using it would fail. In the last row,
   a split a+b=5 leaves the required output b underdetermined until closing. *)
let phase mode ~use make_body =
  reset mode;
  let body = make_body () in
  match define mode body with
  | exception Ocannl.Row.Shape_error _ -> "definition error"
  | apply -> (
      if not use then "unused"
      else
        match apply (leaf [ 5 ]) with
        | exception Ocannl.Row.Shape_error _ -> "application error"
        | y -> (
            match dims y with
            | exception Ocannl.Row.Shape_error _ -> "closing error"
            | _ -> "closed"))

let incompatible () =
  let w = TDSL.param "three" ~value:0. ~input_dims:[] ~output_dims:[ 3 ] () in
  let v = TDSL.param "four" ~value:0. ~input_dims:[] ~output_dims:[ 4 ] () in
  fun x ->
    let bad = NTDSL.einsum "a; a => a" w v () in
    NTDSL.einsum "b; a => b" x bad ()

(* A capture already at three and a parameter fixed at five must agree on use. The parameter is
   visible at definition, the external reference's current value is not. *)
let prebound () =
  let a = Shape.get_variable_ref "a" in
  let bind_axis x = NTDSL.einsum1 ~capture_dims:[ a ] "a => a" x () in
  ignore (bind_axis (leaf [ 3 ]) : Tensor.t);
  let five = TDSL.param "five" ~value:0. ~input_dims:[] ~output_dims:[ 5 ] () in
  fun x -> NTDSL.einsum "a; a => a" (bind_axis x) five ()

let () =
  let row name ~use make_body =
    let cells = List.map modes ~f:(fun mode -> phase mode ~use make_body) in
    Stdio.printf "%s | %s\n" name (String.concat ~sep:" | " cells)
  in
  Stdio.printf "program | %s\n" (String.concat ~sep:" | " (List.map modes ~f:label));
  row "incompatible parameters" ~use:false incompatible;
  row "same closure applied" ~use:true incompatible;
  row "pre-bound capture" ~use:false prebound;
  row "same capture applied" ~use:true prebound;
  row "undetermined split" ~use:true (fun () x -> NTDSL.einsum1 "a^b => b" x ());
  Tensor.For_testing.set_op_shape_schemes None;
  p_all "automatic definitions produce a wrapped scheme" !traces ~f:Fn.id;
  p_all "automatic successes check the wrapped scheme" !checks ~f:Fn.id;
  p_all "automatic refusals come from the scheme before running the body" !refusals ~f:Fn.id
