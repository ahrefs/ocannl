(* gh-ocannl-1751: the definition-check convention, applied to the library. A [%op] block definition
   is checked early by [Tensor.Scheme.check_definition], which runs a trial application at a default
   configuration in a window that is always rewound: the [()] traces run there, and with them any
   shape error that holds for every argument. [lib/nn_blocks.ml] does not do this at load time
   (module initialization is no place for a trace); this test does it for every schemed block.

   The schemes a check returns are those its trial's closures traced at [()] (gh-ocannl-1801), so
   the golden ends with each block's own, printed by [Tensor.Scheme.to_string]: a readable inventory
   of the library's block signatures at the trial configurations below. *)

open Base
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module Nn = Ocannl.Nn_blocks
module Row = Ocannl.Row

let ignore_ f () = ignore (f () : _)

(* The variant labels of a block whose returned function takes [~(train_step : Tensor.t option)]
   (gh-ocannl-1792): one scheme per presence pattern. *)
let train_eval name = [ name ^ " [train_step]"; name ^ " [no train_step]" ]

(* Each schemed block, by the name its scheme is traced under, with a trial configuration and the
   labels its schemes are traced under: every presence pattern of its option-valued parameters. *)
let blocks =
  let plain name trial = (name, trial, [ name ]) in
  let variants name trial = (name, trial, train_eval name) in
  let mha = Nn.multi_head_attention ~label:[ "t" ] ~num_heads:2 ~d_k:4 ~d_v:4 in
  [
    plain "mlp_layer" (ignore_ (fun () -> Nn.mlp_layer ~label:[ "t" ] ~hid_dim:8 ()));
    plain "mlp" (ignore_ (fun () -> Nn.mlp ~label:[ "t" ] ~hid_dims:[ 8; 8 ] ()));
    plain "softmax" (ignore_ (fun () -> Nn.softmax ~spec:"... | v" ()));
    plain "cross_entropy_loss" (ignore_ (fun () -> Nn.cross_entropy_loss ~spec:"... | v" ()));
    plain "layer_norm" (ignore_ (fun () -> Nn.layer_norm ~label:[ "t" ] ()));
    plain "conv2d" (ignore_ (fun () -> Nn.conv2d ~label:[ "t" ] ~out_channels:4 ()));
    plain "depthwise_separable_conv2d"
      (ignore_ (fun () -> Nn.depthwise_separable_conv2d ~label:[ "t" ] ~out_channels:4 ()));
    plain "max_pool2d" (ignore_ (fun () -> Nn.max_pool2d ()));
    plain "max_pool2d_copy" (ignore_ (fun () -> Nn.max_pool2d_copy ()));
    plain "avg_pool2d" (ignore_ (fun () -> Nn.avg_pool2d ()));
    variants "dropout" (ignore_ (fun () -> Nn.dropout ~rate:0.0 ()));
    ( "multi_head_attention",
      ignore_ (fun () -> mha ()),
      [
        "multi_head_attention [train_step, mask]";
        "multi_head_attention [train_step, no mask]";
        "multi_head_attention [no train_step, mask]";
        "multi_head_attention [no train_step, no mask]";
      ] );
    variants "cross_attention"
      (ignore_ (fun () -> Nn.cross_attention ~label:[ "t" ] ~num_heads:2 ~d_k:4 ~d_v:4 ()));
    variants "transformer_encoder_block"
      (ignore_ (fun () ->
           Nn.transformer_encoder_block ~label:[ "t" ] ~num_heads:2 ~d_k:4 ~d_v:4 ~d_ff:16 ()));
    variants "decoder_only_block"
      (ignore_ (fun () ->
           Nn.decoder_only_block ~label:[ "t" ] ~num_heads:2 ~d_k:4 ~d_v:4 ~d_ff:16 ()));
    variants "transformer_decoder_block"
      (ignore_ (fun () ->
           Nn.transformer_decoder_block ~label:[ "t" ] ~num_heads:2 ~d_k:4 ~d_v:4 ~d_ff:16 ()));
    variants "transformer_encoder"
      (ignore_ (fun () ->
           Nn.transformer_encoder ~label:[ "t" ] ~num_layers:2 ~num_heads:2 ~d_k:4 ~d_v:4 ~d_ff:16
             ()));
    variants "decoder_only"
      (ignore_ (fun () ->
           Nn.decoder_only ~label:[ "t" ] ~num_layers:2 ~num_heads:2 ~d_k:4 ~d_v:4 ~d_ff:16 ()));
    variants "transformer_decoder"
      (ignore_ (fun () ->
           Nn.transformer_decoder ~label:[ "t" ] ~num_layers:2 ~num_heads:2 ~d_k:4 ~d_v:4 ~d_ff:16
             ()));
    variants "batch_norm1d" (ignore_ (fun () -> Nn.batch_norm1d ~label:[ "t" ] ()));
    variants "batch_norm2d" (ignore_ (fun () -> Nn.batch_norm2d ~label:[ "t" ] ()));
    variants "conv_bn_relu" (ignore_ (fun () -> Nn.conv_bn_relu ~label:[ "t" ] ~out_channels:4 ()));
    variants "resnet_block"
      (ignore_ (fun () -> Nn.resnet_block ~label:[ "t" ] ~stride:2 ~out_channels:4 ()));
    variants "vgg_block" (ignore_ (fun () -> Nn.vgg_block ~label:[ "t" ] ~num_convs:2 ()));
  ]

(* A block whose body contradicts itself whatever its argument. *)
let%op inconsistent () x = x + ({ c3 = 0.; o = [ 3 ] } + { c4 = 0.; o = [ 4 ] })

(* The blocks the [%op] expansion of [lib/nn_blocks.ml] schemes at a [()] stage, derived from the
   expansion itself: the list above is held to it, so a new schemed block needs its trial. *)
let schemed_at_unit =
  let text = Stdio.In_channel.read_all "../../lib/nn_blocks.ml" in
  Ppx_ocannl.schemed_definitions (Test_scan.Ocaml_source.parse ~file:"lib/nn_blocks.ml" text)
  |> List.filter_map ~f:(fun (name, at_unit) -> if at_unit then Some name else None)
  |> List.dedup_and_sort ~compare:String.compare

let () =
  Verdict.case "the trials cover exactly the blocks the expansion schemes at ()" (fun () ->
      let trials =
        List.dedup_and_sort ~compare:String.compare (List.map blocks ~f:(fun (n, _, _) -> n))
      in
      Stdio.eprintf "(not part of the golden) schemed at (): %s\n%!"
        (String.concat ~sep:" " schemed_at_unit);
      p_exists "the expansion schemes some block at its () stage" schemed_at_unit ~f:(fun _ -> true);
      p "the trial list is the expansion's list" (List.equal String.equal trials schemed_at_unit));
  Verdict.case "every schemed nn_blocks block passes its definition check" (fun () ->
      Tensor.unsafe_reinitialize ();
      let ck = Tensor.checkpoint ~label:"before the checks" () in
      let next_id = Tensor.get_next_id () in
      let inventory =
        List.map blocks ~f:(fun (name, trial, labels) ->
            let claim = name ^ ": every presence pattern's scheme was traced" in
            match Tensor.Scheme.check_definition ~name trial with
            | traced ->
                (* The block's own schemes, in the order of [labels]; its sub-blocks' are theirs. *)
                let own =
                  List.filter_map labels ~f:(fun l ->
                      List.find traced ~f:(fun s -> String.equal (Tensor.Scheme.label s) l))
                in
                p claim (List.length own = List.length labels);
                (name, own)
            | exception (Row.Shape_error (msg, _) | Tensor.Session_error (msg, _)) ->
                Stdio.eprintf "(not part of the golden) %s refused: %s\n%!" name msg;
                p claim false;
                (name, []))
      in
      p "the checks allocated no session id" (Tensor.get_next_id () = next_id);
      p_empty "the checks left the session as it was" ~over:Tensor.For_testing.restore_categories
        (Tensor.For_testing.checkpoint_differences ck);
      let schemes = List.concat_map inventory ~f:snd in
      p_all "every block's scheme has one result: the tensor the block returns" schemes ~f:(fun s ->
          Tensor.Scheme.num_results s = 1);
      Stdio.printf "\nThe library's block signatures, at the trial configurations:\n";
      List.iter inventory ~f:(fun (_, own) ->
          List.iter own ~f:(fun s -> Stdio.printf "\n%s\n" (Tensor.Scheme.to_string s))));
  Verdict.case "a transformer stack is checked once, for its layers (gh-ocannl-1814)" (fun () ->
      let num_layers = 3 in
      (* This test needs the last axis to remain the sequence axis even under rank growth. A prefix
         could admit more axes after [len] and fails to force a clash with a suffix mask at scheme
         instantiation. *)
      let input len =
        Tensor.term_with_batch_alignment ~batch_alignment:`Suffix ~grad_spec:Prohibit_grad
          ~label:[ "x" ] ~batch_dims:[ 2; len ] ~output_dims:[ 8 ] ()
      in
      let mask len =
        Tensor.term_with_batch_alignment ~grad_spec:Prohibit_grad ~label:[ "mask" ]
          ~batch_alignment:`Suffix ~batch_dims:[ len ] ~input_dims:[ len ] ~output_dims:[] ()
      in
      (* A fresh session and its own model. *)
      let model () =
        Tensor.unsafe_reinitialize ();
        Nn.decoder_only ~label:[ "t" ] ~num_layers ~num_heads:2 ~d_k:4 ~d_v:4 ~d_ff:16 ()
      in
      let checked = ref [] in
      let observed f =
        checked := [];
        Tensor.For_testing.observe_schemes f ~on_event:(function
          | Tensor.Scheme.Checked s -> checked := Tensor.Scheme.label s :: !checked
          | _ -> ())
      in
      let m = model () in
      let (_ : Tensor.t) = observed (fun () -> m ~train_step:None (input 6) ~mask:(mask 6)) in
      p "the stack's scheme is the one checked"
        (List.equal String.equal !checked [ "decoder_only [no train_step]" ]);
      let x = input 6 and bad_mask = mask 5 in
      let next_id = Tensor.get_next_id () in
      (match observed (fun () -> m ~train_step:None x ~mask:bad_mask) with
      | (_ : Tensor.t) -> p "a mask of the wrong size is refused" false
      | exception Row.Shape_error (msg, _) ->
          p "a mask of the wrong size is refused, naming the stack"
            (String.is_prefix msg ~prefix:"applying the shape scheme decoder_only [no train_step]"));
      p "before any layer's body ran" (Tensor.get_next_id () = next_id);
      Tensor.For_testing.with_nested_rechecks (fun () ->
          let m = model () in
          let (_ : Tensor.t) = observed (fun () -> m ~train_step:None (input 6) ~mask:(mask 6)) in
          p "the control checks the layers too"
            (List.count !checked ~f:(String.equal "decoder_only_block [no train_step]") = num_layers)));
  Verdict.case "live dropout: both patterns are schemed" (fun () ->
      (* With [rate > 0] the training pattern draws random numbers, which a scheme carries
         (gh-ocannl-1890). *)
      Tensor.unsafe_reinitialize ();
      let events = ref [] in
      let traced =
        Tensor.For_testing.observe_schemes
          (fun () ->
            Tensor.Scheme.check_definition ~name:"dropout"
              (ignore_ (fun () -> Nn.dropout ~rate:0.5 ())))
          ~on_event:(fun e -> events := e :: !events)
        |> List.map ~f:Tensor.Scheme.label
      in
      let is_unschemed = function Tensor.Scheme.Unschemed _ -> true | _ -> false in
      List.iter !events ~f:(function
        | Tensor.Scheme.Unschemed (l, reason) ->
            Stdio.eprintf "(not part of the golden) %s unschemed: %s\n%!" l reason
        | _ -> ());
      p "the evaluation pattern was traced"
        (List.mem traced "dropout [no train_step]" ~equal:String.equal);
      p "the training pattern, which draws random numbers, was traced"
        (List.mem traced "dropout [train_step]" ~equal:String.equal);
      p_none "of the trial's scheme events, none leaves a pattern unschemed" !events ~f:is_unschemed);
  Verdict.case "a step counter nothing reads stays a forward root of its own" (fun () ->
      (* At dropout rate 0 (attention's default) the training pattern draws nothing: the caller's
         [Some counter] is a tensor no graph consumes. It must not get in the way of the graph. *)
      Tensor.unsafe_reinitialize ();
      let step_n, _ = Ocannl.Train.IDX.get_static_symbol Ocannl.Train.IDX.empty in
      let counter = NTDSL.embed_symbol step_n in
      let mha = Nn.multi_head_attention ~label:[ "c" ] ~num_heads:2 ~d_k:4 ~d_v:4 () in
      let x =
        Tensor.term ~grad_spec:Prohibit_grad ~label:[ "x" ] ~batch_dims:[ 2; 3 ] ~output_dims:[ 8 ]
          ()
      in
      let y = mha ~train_step:(Some counter) x in
      p "the result's forward code is consumed, the counter beside it"
        (match Tensor.consume_forward_code y with (_ : Ir.Assignments.comp) -> true);
      p "the result is no longer a forward root" (not (Tensor.is_fwd_root y));
      p "the counter stays a forward root, unconsumed" (Tensor.is_fwd_root counter));
  Verdict.case "control: an inconsistent definition is reported, naming it" (fun () ->
      Tensor.unsafe_reinitialize ();
      let ck = Tensor.checkpoint ~label:"before the check" () in
      (match Tensor.Scheme.check_definition ~name:"inconsistent" (ignore_ inconsistent) with
      | _ -> p "the inconsistent definition is refused" false
      | exception Row.Shape_error (msg, _) ->
          Stdio.eprintf "(not part of the golden) refused: %s\n%!" msg;
          p "the inconsistent definition is refused, naming the definition and its scheme"
            (String.is_substring msg
               ~substring:
                 "checking the definition inconsistent: tracing the shape scheme inconsistent"));
      p_empty "the failed check left the session as it was"
        ~over:Tensor.For_testing.restore_categories
        (Tensor.For_testing.checkpoint_differences ck);
      p "the session is usable after the failed check"
        (match Ocannl.Nn_blocks.mlp_layer ~label:[ "after" ] ~hid_dim:2 () with
        | (_ : Tensor.t -> Tensor.t) -> true
        | exception _ -> false))
