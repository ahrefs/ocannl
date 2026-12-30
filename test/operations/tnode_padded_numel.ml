(* Overflow-checked padded dimensions, element counts, and byte sizes in [Tnode.padded_dims],
   [Tnode.validate_padded_numel_contract], [Tnode.num_elems], [Tnode.size_in_bytes_peek],
   [Tnode.header], and [Tnode.Create.with_reshape] (ahrefs/ocannl#2867, ahrefs/ocannl#2931).

   Plain [Array.fold dims ~init:1 ~f:( * )] wraps silently in 63-bit OCaml [int]: for instance, [[|
   4; 4; Int.max_value; 2; 2; 2 |]] wraps to [-128], [[| 1 lsl 21; 1 lsl 21; 1 lsl 21 |]] wraps to
   [0], and [[| 2097152; 2095105; 2099201 |]] wraps to [+2097152] -- all [<= 2147483647], so all
   three silently bypassed the int32 index-range guard. Similarly, unchecked [d + left + right] in
   [padded_dims] wraps past [Int.max_value] to negative extents, and under [large_models = true] a
   validated node with [num_elems > Int.max_value / prec_in_bytes] wraps [num_elems * prec_in_bytes]
   in plain [int].

   This test pins: - wrapping products (negative, zero, and small-positive wraps) refused under both
   [large_models = false] and [large_models = true], - padding-induced overflows (both [d + left +
   right] overflow and padding pushing a valid product past [Int.max_value] or [int32_max]), -
   standard [int32_max] boundary controls and rank-0 scalars, - zero-extent axes (order-independent
   acceptance when peer axes are in range, refusal when a peer axis exceeds [int32_max] under
   [large_models = false]), - negative extents and negative padding refused, -
   [Tnode.size_in_bytes_peek] refusing byte-count overflow under [large_models = true] (and
   [Tnode.header] rendering [<overflow>] without raising), - [Tnode.Create.with_reshape] inheriting
   the dims guard and using exact checked counts in [init_buffer]. *)

open Base
open Verdict.Claims
module Ops = Ir.Ops
module Nd = Ir.Ndarray
module Tn = Ir.Tnode

let next_id = ref 286_700

let with_large_models value f =
  let prev = Utils.settings.large_models in
  Utils.settings.large_models <- value;
  Exn.protect ~f ~finally:(fun () -> Utils.settings.large_models <- prev)

let make_node ?(prec = Ops.single) ?padding ~name dims =
  let id = !next_id in
  Int.incr next_id;
  let padding = Option.map padding ~f:(fun ps -> (ps, 0.0)) in
  Tn.Create.node (Tn.Default prec) ~id ~label:(Tn.Label.of_string name)
    ~unpadded_dims:(lazy dims)
    ~padding:(lazy padding)
    ()

let force_result tn =
  match Lazy.force tn.Tn.dims with
  | _ -> Ok (Tn.num_elems tn)
  | exception Utils.User_error msg -> Error msg

let expect_accepted ~what ~large_models ?padding ~expected_numel dims =
  with_large_models large_models (fun () ->
      let tn = make_node ?padding ~name:"ok_node" dims in
      match force_result tn with
      | Ok n -> p (what ^ ": accepted with expected num_elems") (n = expected_numel)
      | Error msg ->
          Stdio.eprintf "UNEXPECTED REFUSAL (%s): %s\n" what msg;
          p (what ^ ": accepted with expected num_elems") false)

let expect_refused ~what ~large_models ?padding ~substrings ?forbidden dims =
  with_large_models large_models (fun () ->
      let node_name = "bad_node" in
      let tn = make_node ?padding ~name:node_name dims in
      match force_result tn with
      | Ok n ->
          Stdio.eprintf "UNEXPECTED ACCEPT (%s): num_elems=%d\n" what n;
          p (what ^ ": refused with User_error") false
      | Error msg ->
          let has_node = String.is_substring msg ~substring:node_name in
          let has_no_forbidden =
            match forbidden with
            | None -> true
            | Some sub -> not (String.is_substring msg ~substring:sub)
          in
          let reported = ref false in
          let report () =
            if not !reported then (
              reported := true;
              Stdio.eprintf "UNEXPECTED MESSAGE (%s): %s\n" what msg)
          in
          if not (has_node && has_no_forbidden) then (
            report ();
            p (what ^ ": refused with User_error") false)
          else
            p_all (what ^ ": refused with User_error") substrings ~f:(fun sub ->
                let ok = String.is_substring msg ~substring:sub in
                if not ok then report ();
                ok))

let pad l r = Ops.{ left = l; right = r }

let () =
  Stdio.printf "=== wrapping products ===\n";
  let int32_max = 2147483647 in
  let m = Int.max_value in

  (* Exact Winograd shape from lukstafi/ocannl-staging#2836: plain product wraps to -128. *)
  let wino_dims = [| 4; 4; m; 2; 2; 2 |] in
  p "precondition: plain fold of Winograd dims wraps to -128 (<= int32_max)"
    (let raw = Array.fold wino_dims ~init:1 ~f:( * ) in
     raw = -128 && raw <= int32_max);
  expect_refused ~what:"Winograd wrapping dims (large_models=false)" ~large_models:false
    ~substrings:[ "padded element count"; "overflows int"; "int32 index range" ]
    ~forbidden:"set large_models=true" wino_dims;
  expect_refused ~what:"Winograd wrapping dims (large_models=true)" ~large_models:true
    ~substrings:[ "padded element count"; "overflows int" ]
    wino_dims;

  (* 2^63 wraps to 0 in 63-bit int while every individual dim is <= int32_max. *)
  let wrap_zero = [| 1 lsl 21; 1 lsl 21; 1 lsl 21 |] in
  p "precondition: plain fold of [2^21; 2^21; 2^21] wraps to 0"
    (Array.fold wrap_zero ~init:1 ~f:( * ) = 0);
  expect_refused ~what:"product wrapping to 0 (large_models=false)" ~large_models:false
    ~substrings:[ "padded element count"; "overflows int"; "int32 index range" ]
    ~forbidden:"set large_models=true" wrap_zero;
  expect_refused ~what:"product wrapping to 0 (large_models=true)" ~large_models:true
    ~substrings:[ "padded element count"; "overflows int" ]
    wrap_zero;

  (* 2^21 * (2^21 - 2^11 + 1) * (2^21 + 2^11 + 1) = 2^63 + 2^21 wraps to +2^21 (small positive). *)
  let wrap_pos = [| 1 lsl 21; (1 lsl 21) - (1 lsl 11) + 1; (1 lsl 21) + (1 lsl 11) + 1 |] in
  p "precondition: plain fold wraps to small positive +2097152 (<= int32_max)"
    (let raw = Array.fold wrap_pos ~init:1 ~f:( * ) in
     raw = 1 lsl 21 && raw > 0 && raw <= int32_max);
  expect_refused ~what:"product wrapping to small positive (large_models=false)" ~large_models:false
    ~substrings:[ "padded element count"; "overflows int"; "int32 index range" ]
    ~forbidden:"set large_models=true" wrap_pos;
  expect_refused ~what:"product wrapping to small positive (large_models=true)" ~large_models:true
    ~substrings:[ "padded element count"; "overflows int" ]
    wrap_pos;

  (* 2^31 * 2^31 = 2^62 wraps to min_int (fits in int64, overflows 63-bit OCaml int). *)
  let wrap_min = [| 1 lsl 31; 1 lsl 31 |] in
  p "precondition: plain fold of [2^31; 2^31] wraps to min_int"
    (Array.fold wrap_min ~init:1 ~f:( * ) = Int.min_value);
  expect_refused ~what:"2^62 product wrapping to min_int (large_models=false)" ~large_models:false
    ~substrings:[ "padded element count"; "overflows int"; "int32 index range" ]
    ~forbidden:"set large_models=true" wrap_min;
  expect_refused ~what:"2^62 product wrapping to min_int (large_models=true)" ~large_models:true
    ~substrings:[ "padded element count"; "overflows int" ]
    wrap_min;

  Stdio.printf "\n=== padding-induced overflows ===\n";
  (* Padding sum d + left + right overflows int on first or second addition. *)
  expect_refused ~what:"padding d + left overflows int (large_models=false)" ~large_models:false
    ~padding:[| pad 1 0 |]
    ~substrings:[ "padded dimension"; "overflows int" ]
    [| m |];
  expect_refused ~what:"padding d + left overflows int (large_models=true)" ~large_models:true
    ~padding:[| pad 1 0 |]
    ~substrings:[ "padded dimension"; "overflows int" ]
    [| m |];
  expect_refused ~what:"padding left + right overflows int (large_models=false)" ~large_models:false
    ~padding:[| pad m 1 |]
    ~substrings:[ "padded dimension"; "overflows int" ]
    [| 0 |];
  expect_refused ~what:"padding left + right overflows int (large_models=true)" ~large_models:true
    ~padding:[| pad m 1 |]
    ~substrings:[ "padded dimension"; "overflows int" ]
    [| 0 |];
  expect_refused ~what:"padding axis sum overflow not hidden by peer 0 axis (large_models=true)"
    ~large_models:true
    ~padding:[| pad 1 0; pad 0 0 |]
    ~substrings:[ "padded dimension"; "overflows int" ]
    [| m; 0 |];

  (* Unpadded product fits in int (2^62 - 2^31); padding of 1 pushes product to 2^62 (wraps). *)
  let near_max_pair = [| 1 lsl 31; (1 lsl 31) - 1 |] in
  expect_accepted ~what:"control: unpadded [2^31; 2^31 - 1] (large_models=true)" ~large_models:true
    ~expected_numel:((1 lsl 31) * ((1 lsl 31) - 1))
    near_max_pair;
  expect_refused ~what:"padding pushes product across max_int (large_models=false)"
    ~large_models:false
    ~padding:[| pad 0 0; pad 1 0 |]
    ~substrings:[ "padded element count"; "overflows int"; "int32 index range" ]
    ~forbidden:"set large_models=true" near_max_pair;
  expect_refused ~what:"padding pushes product across max_int (large_models=true)"
    ~large_models:true
    ~padding:[| pad 0 0; pad 1 0 |]
    ~substrings:[ "padded element count"; "overflows int" ]
    near_max_pair;

  (* Unpadded fits int32; padding pushes element count across int32_max. *)
  expect_accepted ~what:"control: unpadded [int32_max - 1] (large_models=false)" ~large_models:false
    ~expected_numel:(int32_max - 1)
    [| int32_max - 1 |];
  expect_refused ~what:"padding pushes element count past int32_max (large_models=false)"
    ~large_models:false
    ~padding:[| pad 1 1 |]
    ~substrings:
      [ "padded element count 2147483648 exceeds the int32 index range; set large_models=true" ]
    [| int32_max - 1 |];
  expect_accepted ~what:"padding pushing past int32_max allowed (large_models=true)"
    ~large_models:true
    ~padding:[| pad 1 1 |]
    ~expected_numel:(int32_max + 1)
    [| int32_max - 1 |];

  Stdio.printf "\n=== int32 boundary and scalar controls ===\n";
  expect_accepted ~what:"rank-0 scalar (large_models=false)" ~large_models:false ~expected_numel:1
    [||];
  expect_accepted ~what:"exact int32_max (large_models=false)" ~large_models:false
    ~expected_numel:int32_max [| int32_max |];
  expect_refused ~what:"int32_max + 1 (large_models=false)" ~large_models:false
    ~substrings:
      [ "padded element count 2147483648 exceeds the int32 index range; set large_models=true" ]
    [| int32_max + 1 |];
  expect_refused ~what:"65536 x 65536 (large_models=false)" ~large_models:false
    ~substrings:
      [ "padded element count 4294967296 exceeds the int32 index range; set large_models=true" ]
    [| 65536; 65536 |];
  expect_accepted ~what:"65536 x 65536 (large_models=true)" ~large_models:true
    ~expected_numel:(65536 * 65536) [| 65536; 65536 |];

  Stdio.printf "\n=== zero-extent axes ===\n";
  expect_accepted ~what:"single zero dim (large_models=false)" ~large_models:false ~expected_numel:0
    [| 0 |];
  (* Order-independent when all peer axes are within int32_max. *)
  expect_accepted ~what:"trailing zero with in-range peers (large_models=false)" ~large_models:false
    ~expected_numel:0 [| 1_000_000; 1_000_000; 0 |];
  expect_accepted ~what:"leading zero with in-range peers (large_models=false)" ~large_models:false
    ~expected_numel:0 [| 0; 1_000_000; 1_000_000 |];
  (* A zero axis never hides a peer axis exceeding int32_max under large_models=false. *)
  expect_refused ~what:"leading zero with peer > int32_max (large_models=false)" ~large_models:false
    ~substrings:[ "padded dimensions"; "exceed the int32 index range; set large_models=true" ]
    [| 0; int32_max + 1 |];
  expect_refused ~what:"trailing zero with peer > int32_max (large_models=false)"
    ~large_models:false
    ~substrings:[ "padded dimensions"; "exceed the int32 index range; set large_models=true" ]
    [| int32_max + 1; 0 |];
  (* Under large_models=true, peers within int are accepted symmetrically and num_elems = 0. *)
  expect_accepted ~what:"trailing zero with max_int peer (large_models=true)" ~large_models:true
    ~expected_numel:0 [| m; 2; 0 |];
  expect_accepted ~what:"leading zero with max_int peer (large_models=true)" ~large_models:true
    ~expected_numel:0 [| 0; m; 2 |];

  Stdio.printf "\n=== negative extents and padding ===\n";
  expect_refused ~what:"negative dim [-1] (large_models=false)" ~large_models:false
    ~substrings:[ "negative extent" ] [| -1 |];
  expect_refused ~what:"negative dims [-2; -2] with positive product (large_models=true)"
    ~large_models:true ~substrings:[ "negative extent" ] [| -2; -2 |];
  expect_refused ~what:"negative dim with zero peer [-1; 0] (large_models=true)" ~large_models:true
    ~substrings:[ "negative extent" ] [| -1; 0 |];
  expect_refused ~what:"negative left padding (large_models=false)" ~large_models:false
    ~padding:[| pad (-1) 0 |]
    ~substrings:[ "negative extent or padding" ] [| 4 |];
  expect_refused ~what:"negative right padding (large_models=true)" ~large_models:true
    ~padding:[| pad 0 (-1) |]
    ~substrings:[ "negative extent or padding" ] [| 4 |];

  Stdio.printf "\n=== size_in_bytes_peek and header overflow ===\n";
  let expect_bytes_refused ~what ~prec ~name dims =
    with_large_models true (fun () ->
        let tn = make_node ~prec ~name dims in
        let header_before = Tn.header tn in
        let dims_still_lazy = not (Lazy.is_val tn.Tn.dims) in
        let header_not_in_yet =
          String.is_substring header_before ~substring:"mem in bytes: <not-in-yet>"
        in
        let dims_ok =
          match Lazy.force tn.Tn.dims with _ -> true | exception Utils.User_error _ -> false
        in
        let bytes_refused =
          match Tn.size_in_bytes_peek tn with
          | n ->
              Stdio.eprintf "UNEXPECTED BYTE ACCEPT (%s): size_in_bytes_peek=%d\n" what n;
              false
          | exception Utils.User_error msg ->
              let ok =
                String.is_substring msg ~substring:name
                && String.is_substring msg ~substring:"byte size"
                && String.is_substring msg ~substring:"overflows int"
              in
              if not ok then Stdio.eprintf "UNEXPECTED BYTE MESSAGE (%s): %s\n" what msg;
              ok
        in
        let header_overflow =
          match Tn.header tn with
          | h ->
              let ok = String.is_substring h ~substring:"mem in bytes: <overflow>" in
              if not ok then Stdio.eprintf "UNEXPECTED HEADER (%s): %s\n" what h;
              ok
          | exception exn ->
              Stdio.eprintf "UNEXPECTED HEADER EXN (%s): %s\n" what (Exn.to_string exn);
              false
        in
        p
          (what ^ ": header reports <not-in-yet> without forcing dims")
          (dims_still_lazy && header_not_in_yet);
        p (what ^ ": dims pass large_models numel contract") dims_ok;
        p (what ^ ": size_in_bytes_peek refused with User_error naming node") bytes_refused;
        p (what ^ ": header renders <overflow> without raising") header_overflow)
  in
  let expect_bytes_accepted ~what ~prec ~expected_bytes dims =
    with_large_models true (fun () ->
        let tn = make_node ~prec ~name:"bytes_ok" dims in
        ignore (Lazy.force tn.Tn.dims);
        let bytes_ok =
          match Tn.size_in_bytes_peek tn with
          | n -> n = expected_bytes
          | exception Utils.User_error msg ->
              Stdio.eprintf "UNEXPECTED BYTE REFUSAL (%s): %s\n" what msg;
              false
        in
        let header_ok =
          String.is_substring (Tn.header tn)
            ~substring:("mem in bytes: " ^ Int.to_string_hum expected_bytes)
        in
        p (what ^ ": size_in_bytes_peek and header report exact bytes") (bytes_ok && header_ok))
  in
  let half_m = m / 2 in
  let quarter_m = m / 4 in
  p "precondition: (Int.max_value / 2) * 4 wraps negative (-4)" (half_m * 4 = -4);
  expect_bytes_refused ~what:"single [Int.max_value / 2] wrapping to -4" ~prec:Ops.single
    ~name:"huge_neg_bytes" [| half_m |];
  p "precondition: ((Int.max_value / 4) + 1) * 4 wraps to min_int"
    ((quarter_m + 1) * 4 = Int.min_value);
  expect_bytes_refused ~what:"single [(Int.max_value / 4) + 1] wrapping to min_int" ~prec:Ops.single
    ~name:"huge_min_bytes"
    [| quarter_m + 1 |];
  p "precondition: ((Int.max_value / 2) + 1) * 4 wraps to 0" ((half_m + 1) * 4 = 0);
  expect_bytes_refused ~what:"single [(Int.max_value / 2) + 1] wrapping to 0" ~prec:Ops.single
    ~name:"huge_zero_bytes"
    [| half_m + 1 |];
  p "precondition: ((Int.max_value / 2) + 2) * 4 wraps to +4" ((half_m + 2) * 4 = 4);
  expect_bytes_refused ~what:"single [(Int.max_value / 2) + 2] wrapping to +4" ~prec:Ops.single
    ~name:"huge_pos_bytes"
    [| half_m + 2 |];
  expect_bytes_accepted ~what:"control: exact single boundary [Int.max_value / 4]" ~prec:Ops.single
    ~expected_bytes:(quarter_m * 4) [| quarter_m |];
  expect_bytes_accepted ~what:"control: byte [Int.max_value] fits in int bytes" ~prec:Ops.byte
    ~expected_bytes:m [| m |];
  expect_bytes_accepted ~what:"control: void [Int.max_value] has 0 bytes" ~prec:Ops.Void_prec
    ~expected_bytes:0 [| m |];
  expect_bytes_accepted ~what:"control: double [Int.max_value; 0] has 0 bytes" ~prec:Ops.double
    ~expected_bytes:0 [| m; 0 |];

  Stdio.printf "\n=== Create.with_reshape dims guard ===\n";
  let base_ndarray = Nd.create_array ~debug:"reshape_src" Ops.single ~dims:[| 1 |] ~padding:None in
  List.iter [ false; true ] ~f:(fun large_models ->
      with_large_models large_models (fun () ->
          let id = !next_id in
          Int.incr next_id;
          let tn, init_buffer =
            Tn.Create.with_reshape ~id
              ~label:(Tn.Label.of_string "reshape_bad")
              ~base_ndarray
              ~unpadded_dims:(lazy wino_dims)
              ~padding:(lazy None)
              ~from_padded:false ()
          in
          let dims_refused =
            match Lazy.force tn.Tn.dims with
            | _ -> false
            | exception Utils.User_error msg ->
                String.is_substring msg ~substring:"reshape_bad"
                && String.is_substring msg ~substring:"overflows int"
          in
          let buf_refused =
            match Lazy.force init_buffer with
            | _ -> false
            | exception Utils.User_error msg ->
                String.is_substring msg ~substring:"reshape_bad"
                && String.is_substring msg ~substring:"overflows int"
          in
          pf "Create.with_reshape refuses wrapping dims (large_models=%b)" large_models dims_refused;
          pf "Create.with_reshape init_buffer refuses wrapping dims (large_models=%b)" large_models
            buf_refused));
  with_large_models true (fun () ->
      let id1 = !next_id in
      Int.incr next_id;
      let tn_unpadded, buf_unpadded =
        Tn.Create.with_reshape ~id:id1
          ~label:(Tn.Label.of_string "reshape_huge_unpadded")
          ~base_ndarray
          ~unpadded_dims:(lazy [| half_m |])
          ~padding:(lazy None)
          ~from_padded:false ()
      in
      let unpadded_bytes_refused =
        match Tn.size_in_bytes_peek tn_unpadded with
        | _ -> false
        | exception Utils.User_error msg ->
            String.is_substring msg ~substring:"reshape_huge_unpadded"
            && String.is_substring msg ~substring:"overflows int"
      in
      let unpadded_mismatch_refused =
        match Lazy.force buf_unpadded with
        | _ -> false
        | exception Utils.User_error msg ->
            String.is_substring msg ~substring:(Int.to_string half_m)
            && String.is_substring msg ~substring:"source has 1 elements"
      in
      p "Create.with_reshape (unpadded): size_in_bytes_peek refuses byte overflow"
        unpadded_bytes_refused;
      p "Create.with_reshape (unpadded): init_buffer reports exact mismatch without allocating"
        unpadded_mismatch_refused;
      let id2 = !next_id in
      Int.incr next_id;
      let tn_padded, buf_padded =
        Tn.Create.with_reshape ~id:id2
          ~label:(Tn.Label.of_string "reshape_huge_padded")
          ~base_ndarray
          ~unpadded_dims:(lazy [| half_m |])
          ~padding:(lazy (Some ([| pad 1 1 |], 0.0)))
          ~from_padded:false ()
      in
      let padded_bytes_refused =
        match Tn.size_in_bytes_peek tn_padded with
        | _ -> false
        | exception Utils.User_error msg ->
            String.is_substring msg ~substring:"reshape_huge_padded"
            && String.is_substring msg ~substring:"overflows int"
      in
      let padded_mismatch_refused =
        match Lazy.force buf_padded with
        | _ -> false
        | exception Invalid_argument msg ->
            String.is_substring msg ~substring:"source has 1 elements"
            && String.is_substring msg ~substring:(Int.to_string half_m)
      in
      p "Create.with_reshape (padded): size_in_bytes_peek refuses byte overflow"
        padded_bytes_refused;
      p "Create.with_reshape (padded): init_buffer reports exact mismatch without allocating"
        padded_mismatch_refused;
      let id3 = !next_id in
      Int.incr next_id;
      let _, buf_scalar =
        Tn.Create.with_reshape ~id:id3
          ~label:(Tn.Label.of_string "reshape_scalar")
          ~base_ndarray
          ~unpadded_dims:(lazy [||])
          ~padding:(lazy None)
          ~from_padded:false ()
      in
      p "Create.with_reshape (rank-0 scalar): init_buffer accepts 1-element source"
        (Array.equal Int.equal (Nd.dims (Lazy.force buf_scalar)) [||]))

(* The shape owns the input until the first force. From then on no array a caller can write may
   change the physical extents used in validation (gh-ocannl-3026). *)
let () =
  let shape = [| 2; 3 |] in
  let tn = make_node ~name:"shape" shape in
  shape.(0) <- 4;
  let semantic = Tn.dims_without_padding tn in
  shape.(0) <- 5;
  p "unpadded dimensions snapshot the shape at first force" (Tn.num_elems tn = 12);
  semantic.(1) <- 7;
  p "writing returned semantic dimensions leaves the node unchanged" (Tn.num_elems tn = 12);
  let dims = [| 2; 3 |] in
  let ndarray = Nd.create_array ~debug:"dims" Ops.single ~dims ~padding:None in
  let host, _ =
    Tn.Create.from_padded ~id:!next_id ~label:Tn.Label.empty ~ndarray ~padding:None ()
  in
  dims.(0) <- 5;
  (Nd.dims ndarray).(1) <- 7;
  p "host dimensions are independent of the node" (Tn.num_elems host = 6);
  (Tn.dims_without_padding host).(0) <- 9;
  p "writing returned host dimensions leaves the node unchanged" (Tn.num_elems host = 6)
