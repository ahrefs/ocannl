(* gh-ocannl-2802: the tensors the attention and max-pool blocks build, with their labels and in
   creation order, pinned so that the blocks can share a private [%op] core without changing them.
   Each case's graph is listed from its result through [children]: each node by its creation index
   within the case, its label, and its children's indices, which tells a block reading keys and
   values from [x] from one reading them from [enc_output]. The schemes traced along the way are
   listed too. No context is built and nothing runs. *)

open Base
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module Nn = Ocannl.Nn_blocks

let reachable (t : Tensor.t) =
  let seen = Hashtbl.create (module Int) in
  let rec visit (t : Tensor.t) =
    if not (Hashtbl.mem seen t.value.id) then (
      Hashtbl.set seen ~key:t.value.id ~data:t;
      List.iter t.children ~f:(fun { Tensor.subtensor; _ } -> visit subtensor))
  in
  visit t;
  List.sort (Hashtbl.data seen) ~compare:(fun (a : Tensor.t) b -> Int.compare a.value.id b.value.id)

let print_graph what (t : Tensor.t) =
  let nodes = reachable t in
  let index = Hashtbl.create (module Int) in
  List.iteri nodes ~f:(fun i (n : Tensor.t) -> Hashtbl.set index ~key:n.value.id ~data:i);
  Stdio.printf "%s:\n" what;
  List.iteri nodes ~f:(fun i (n : Tensor.t) ->
      let children =
        List.map n.children ~f:(fun { Tensor.subtensor; _ } ->
            Int.to_string (Hashtbl.find_exn index subtensor.value.id))
      in
      Stdio.printf "  %d: [%s] <- (%s)\n" i
        (Test_utils.Node_lookup.raw_label ~sep:"; " n.value)
        (String.concat ~sep:", " children));
  Stdio.printf "\n"

(* The schemes traced while [f] runs, by label. *)
let traced f =
  let log = ref [] in
  let result =
    Tensor.For_testing.observe_schemes f ~on_event:(function
      | Tensor.Scheme.Traced s -> log := Tensor.Scheme.label s :: !log
      | _ -> ())
  in
  (result, List.rev !log)

let input ~label ~seq =
  TDSL.range_of_shape ~label:[ label ] ~batch_dims:[ 2; seq ] ~input_dims:[] ~output_dims:[ 8 ] ()

let mask ~seq =
  NTDSL.init ~batch_alignment:`Suffix ~l:"mask" ~prec:Ir.Ops.single ~b:[ seq ] ~i:[ seq ] ~o:[]
    ~f:(function [| s; t |] -> if s >= t then 1. else 0. | _ -> assert false)
    ()

(* The schemes traced while a block is built and applied, in order: the block's own and those of the
   blocks it applies, and no private core's. *)
let print_traced what traced = Stdio.printf "%s traces: %s\n" what (String.concat ~sep:"; " traced)

let check_user_error label expected f =
  match f () with
  | _ -> p label false
  | exception Utils.User_error msg -> p label ~detail:(fun () -> msg) (String.equal msg expected)
  | exception exn -> p label ~detail:(fun () -> Exn.to_string exn) false

(* Reading the host array forces shape inference, so do it before building the open graphs. *)
let () =
  let encode = Nn.dense_one_hot_of_int_list ~num_classes:3 in
  check_user_error "class id equal to num_classes"
    "dense_one_hot_of_int_list: class id 3 at index 1 is out of range for num_classes=3" (fun () ->
      encode [ 0; 3 ]);
  check_user_error "negative class id"
    "dense_one_hot_of_int_list: class id -1 at index 2 is out of range for num_classes=3" (fun () ->
      encode [ 2; 0; -1 ]);
  let encoded = encode [ 0; 2 ] in
  let host = Ir.Host_inits.find encoded.value |> Option.value_exn |> Lazy.force in
  p "first and last class ids encode"
    (Array.equal Float.equal (Ir.Ndarray.retrieve_flat_values host) [| 1.; 0.; 0.; 0.; 0.; 1. |])

let () =
  (* Self-attention, masked, with rotary embeddings and an active dropout. *)
  let mha, schemes =
    traced (fun () ->
        Nn.multi_head_attention ~label:[ "t"; "u" ] ~num_heads:2 ~d_k:4 ~d_v:4 ~dropout_rate:0.5
          ~pos_embed:
            (RoPE
               {
                 freqs = Nn.rope_frequencies ~half_d:2 ();
                 positions = Nn.position_indices ~seq_len:3 ();
               })
          ())
  in
  let x = input ~label:"x" ~seq:3 in
  let step = TDSL.number ~label:[ "step" ] 1.0 in
  let y, schemes' = traced (fun () -> mha ~train_step:(Some step) ~mask:(mask ~seq:3) x) in
  print_traced "multi_head_attention" (schemes @ schemes');
  print_graph "multi_head_attention, masked, RoPE, dropout" y;
  let y' = mha ~train_step:None x in
  p "multi_head_attention: two applications share the parameters"
    (Set.equal y.params y'.params && not (Set.is_empty y.params));
  (* Self-attention without mask or position embedding. *)
  let mha = Nn.multi_head_attention ~label:[ "t" ] ~num_heads:2 ~d_k:4 ~d_v:4 () in
  print_graph "multi_head_attention, plain" (mha ~train_step:None (input ~label:"x" ~seq:3));
  (* Cross-attention, with encoder and decoder sequences of different lengths. *)
  let cross, schemes =
    traced (fun () ->
        Nn.cross_attention ~label:[ "c" ] ~num_heads:2 ~d_k:4 ~d_v:4 ~dropout_rate:0.5 ())
  in
  let y, schemes' =
    traced (fun () ->
        cross ~train_step:(Some step) (input ~label:"dec" ~seq:3)
          ~enc_output:(input ~label:"enc" ~seq:5))
  in
  print_traced "cross_attention" (schemes @ schemes');
  print_graph "cross_attention" y;
  let y' =
    cross ~train_step:None (input ~label:"dec" ~seq:3) ~enc_output:(input ~label:"enc" ~seq:5)
  in
  p "cross_attention: two applications share the parameters"
    (Set.equal y.params y'.params && not (Set.is_empty y.params));
  (* Pooling, both strides against the window (the two gradient gates), with and without padding. *)
  let image () =
    TDSL.range_of_shape ~label:[ "img" ] ~batch_dims:[ 1 ] ~input_dims:[] ~output_dims:[ 6; 6; 2 ]
      ()
  in
  List.iter [ false; true ] ~f:(fun use_padding ->
      List.iter
        [ (2, 2); (1, 3) ]
        ~f:(fun (stride, window_size) ->
          List.iter
            [ ("max_pool2d", Nn.max_pool2d); ("max_pool2d_copy", Nn.max_pool2d_copy) ]
            ~f:(fun (name, pool) ->
              let pool, schemes = traced (fun () -> pool ~stride ~window_size ~use_padding ()) in
              let y, schemes' = traced (fun () -> pool (image ())) in
              print_traced name (schemes @ schemes');
              print_graph
                (Printf.sprintf "%s, stride %d, window %d, use_padding %b" name stride window_size
                   use_padding)
                y)))

let () =
  let odd_head pos_embed =
    Nn.multi_head_attention ~label:[ "odd" ] ~num_heads:2 ~d_k:3 ~d_v:4 ~pos_embed ()
  in
  let x = input ~label:"x" ~seq:3 in
  let plain = odd_head No_pos_embed ~train_step:None x in
  p "odd d_k builds without RoPE" (not (Set.is_empty plain.params));
  let rope =
    Nn.RoPE
      { freqs = Nn.rope_frequencies ~half_d:1 (); positions = Nn.position_indices ~seq_len:3 () }
  in
  check_user_error "RoPE explains odd d_k"
    "multi_head_attention: RoPE pairs dimensions for rotary embedding, so d_k must be even (got \
     d_k=3)" (fun () -> odd_head rope)
