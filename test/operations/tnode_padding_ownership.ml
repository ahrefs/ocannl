open Base
module Tn = Ir.Tnode
module Nd = Ir.Ndarray
module Ops = Ir.Ops
open Verdict.Claims

let original = Ops.{ left = 1; right = 2 }
let replacement = Ops.{ left = 0; right = 0 }

let make_node ~id margins =
  let ndarray = Nd.create_array ~debug:"padding ownership" Ops.single ~dims:[| 7 |] ~padding:None in
  fst (Tn.Create.from_padded ~id ~label:Tn.Label.empty ~ndarray ~padding:(Some (margins, 0.)) ())

let check_layout source tn =
  p
    (source ^ " preserves the logical extent")
    (Array.equal Int.equal (Tn.dims_without_padding tn) [| 4 |]);
  p (source ^ " preserves the physical extent") (Array.equal Int.equal (Tn.dims_array tn) [| 7 |]);
  p
    (source ^ " preserves the committed padding")
    (match Tn.get_padding tn with
    | Some ([| { left = 1; right = 2 } |], neutral) -> Float.equal neutral 0.
    | _ -> false)

let () =
  let margins = [| original |] in
  let tn = make_node ~id:1 margins in
  margins.(0) <- replacement;
  check_layout "Writing the constructor input" tn;
  let tn = make_node ~id:2 [| original |] in
  let returned, _ = Option.value_exn (Tn.get_padding tn) in
  returned.(0) <- replacement;
  check_layout "Writing the accessor result" tn;
  let margins = [| original |] in
  let padding = Lazy.from_fun (fun () -> Some (margins, 0.)) in
  let tn =
    Tn.Create.node (Tn.Specified Ops.single) ~id:3 ~label:Tn.Label.empty
      ~unpadded_dims:(lazy [| 4 |])
      ~padding ()
  in
  ignore (Tn.dims_array tn : int array);
  margins.(0) <- replacement;
  check_layout "Writing the lazy input after forcing physical extents" tn;
  let margins = [| original |] in
  let base_ndarray =
    Nd.create_array ~debug:"reshape padding ownership" Ops.single ~dims:[| 4 |] ~padding:None
  in
  Nd.set_flat_values base_ndarray [| 1.; 2.; 3.; 4. |];
  let tn, init =
    Tn.Create.with_reshape ~id:4 ~label:Tn.Label.empty ~base_ndarray
      ~unpadded_dims:(lazy [| 4 |])
      ~padding:(Lazy.from_val (Some (margins, 0.)))
      ~from_padded:false ()
  in
  margins.(0) <- replacement;
  check_layout "Writing already-forced reshape input" tn;
  p "Reshape initializes cells using the committed margins"
    (Array.equal Float.equal
       (Nd.retrieve_flat_values (Lazy.force init))
       [| 0.; 1.; 2.; 3.; 4.; 0.; 0. |])
