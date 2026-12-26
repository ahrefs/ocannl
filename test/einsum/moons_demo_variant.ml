open Base
open Ocannl
module IDX = Train.IDX
open Nn_blocks.DSL_modules
module CDSL = Train.CDSL
module Asgns = Ir.Assignments
module Tn = Ir.Tnode

module type Backend = Ir.Backend_intf.Backend

let () =
  (* Very similar to micrograd_demo.ml, but with an einsum shape inference corner case. *)
  Tensor.unsafe_reinitialize ();
  let ctx = Context.auto () in
  let len = 200 in
  let batch_size = 10 in
  let n_batches = 2 * len / batch_size in
  let moons_config = Dataprep.Half_moons.Config.{ noise_range = 0.1; seed = Some 5 } in
  let moons_coordinates, moons_labels =
    Dataprep.Half_moons.generate_single_prec ~config:moons_config ~len ()
  in
  let moons_flat_ndarray = Ir.Ndarray.as_array Ir.Ops.Single moons_coordinates in
  let moons_classes_ndarray = Ir.Ndarray.as_array Ir.Ops.Single moons_labels in
  let batch_n, bindings = IDX.get_static_symbol ~static_range:n_batches IDX.empty in
  let step_n, bindings = IDX.get_static_symbol bindings in
  let moons_flat = TDSL.rebatch ~l:"moons_flat" moons_flat_ndarray () in
  let moons_classes = TDSL.rebatch ~l:"moons_classes" moons_classes_ndarray () in
  (* let%op mlp x = 0.5 + ("w3" * relu ("b2" 16 + ("w2" * relu ("b1" 16 + ("w1" * x))))) in *)
  let%op mlp x = { w2 } * relu ({ b1; o = [ 16 ] } + ({ w1 } * x)) in
  (* Don't decay the learning rate too quickly, it behaves better than in the original. *)
  let%op moons_input = moons_flat @| batch_n in
  (* THIS IS THE SPECIFIC SHAPE INFERENCE ASPECT OF THE TEST. *)
  let%cd _ = moons_input =: 0 ++ "i=>2|i" in
  let%op moons_class = moons_classes @| batch_n in
  let%cd _ = moons_class =: 0 ++ "i=>2|i" in
  let%op margin_loss = relu (1 - (moons_class *. mlp moons_input)) in
  (* We don't need a regression loss formula thanks to weight_decay built into the sgd_update
     computation. *)
  let weight_decay = 0.0001 in
  let%op scalar_loss = (margin_loss ++ "...|... => |->0") /. !..batch_size in
  let update = Train.grad_update scalar_loss in
  let%op learning_rate = 0.1 *. ((2 *. !..len) - !@step_n) /. !..len in
  let sgd = Train.sgd_update ~learning_rate ~weight_decay scalar_loss in
  (* The printed tree includes the inputs to both Threefry rounds in each parameter initializer.
     Request those inputs without forcing the round outputs out of scratch. *)
  let init = Tensor.init_params scalar_loss in
  let requests =
    Asgns.fold_leaves init.asgns ~init:[] ~f:(fun acc -> function
      | Asgns.Accum_op
          {
            rhs =
              Binop
                {
                  op = Threefry4x32_light | Threefry4x32_crypto;
                  rhs1 = Node key;
                  rhs2 = Node counter;
                };
            _;
          } ->
          (key, Tn.Observe) :: (counter, Tn.Observe) :: acc
      | _ -> acc)
  in
  let ctx, initialize = Train.to_routine ~requests ctx IDX.empty init in
  let ctx = Context.run ctx initialize in
  let _, sgd_routine =
    Train.to_routine
      ~requests:[ (learning_rate.value, Materialize) ]
      ctx bindings
      (Asgns.sequence [ update; sgd ])
  in
  (* Skipping over the training loop, not needed for the test: one step, at the first batch and step
     0. *)
  IDX.find_exn sgd_routine.Context.bindings batch_n := 0;
  IDX.find_exn sgd_routine.Context.bindings step_n := 0;
  Train.run ctx sgd_routine;

  Tn.print_accessible_headers ();
  (* This should force liveness of more tensor nodes for accessible headers. *)
  Train.printf_tree ctx scalar_loss
