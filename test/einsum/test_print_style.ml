let test_print_styles () =
  let open Ocannl.Row in
  Stdio.printf "Testing print_style functionality:\n\n";

  (* Create a solved dimension with all possible attributes *)
  let solved_dim_full = { d = 28; basis = "height"; proj_id = None; site = None } in

  (* Create a dimension with projection by using fresh_row_proj *)
  let row_with_dim =
    {
      beg_dims = [];
      dims = [ get_dim ~d:32 ~basis:"width" () ];
      bcast = Broadcastable;
      prov = provenance ~sh_id:1 ~kind:`Output;
    }
  in
  let row_with_proj = fresh_row_proj row_with_dim in
  let solved_dim_with_proj =
    match row_with_proj.dims with [ Dim sd ] -> sd | _ -> failwith "Expected single dimension"
  in

  (* Create a solved dimension with minimal attributes (the unannotated [default] tag, the totality
     analog of the old [None]). *)
  let solved_dim_minimal = { d = 64; basis = default_basis; proj_id = None; site = None } in

  (* The reserved broadcast-top tag is visible in Only_bases but prints bare (no prefix) in
     size-oriented styles, like the unannotated [default]. *)
  let solved_dim_bcast = { d = 1; basis = bcast_if_1; proj_id = None; site = None } in

  (* Create a variable dimension *)
  let var_dim_named = get_var ~name:"channels" () in
  let var_dim_unnamed = get_var () in

  Stdio.printf "=== Testing solved_dim_to_string ===\n";
  Stdio.printf "Full attributes (d=28, padding=2, basis=height, proj_id):\n";
  Stdio.printf "  Only_bases: %s\n" (solved_dim_to_string Only_bases solved_dim_full);
  Stdio.printf "  Axis_size: %s\n" (solved_dim_to_string Axis_size solved_dim_full);
  Stdio.printf "  Axis_number_and_size: %s\n"
    (solved_dim_to_string Axis_number_and_size solved_dim_full);
  Stdio.printf "  Projection_and_size: %s\n"
    (solved_dim_to_string Projection_and_size solved_dim_full);

  Stdio.printf "\nMinimal attributes (d=64, no padding, no basis, no proj_id):\n";
  Stdio.printf "  Only_bases: %s\n" (solved_dim_to_string Only_bases solved_dim_minimal);
  Stdio.printf "  Axis_size: %s\n" (solved_dim_to_string Axis_size solved_dim_minimal);
  Stdio.printf "  Projection_and_size: %s\n"
    (solved_dim_to_string Projection_and_size solved_dim_minimal);

  Stdio.printf "\nBroadcast top (d=1, basis=bcast_if_1):\n";
  Stdio.printf "  Only_bases: %s\n" (solved_dim_to_string Only_bases solved_dim_bcast);
  Stdio.printf "  Axis_size: %s\n" (solved_dim_to_string Axis_size solved_dim_bcast);

  Stdio.printf "\nWith projection (d=32, basis=width, proj_id):\n";
  Stdio.printf "  Axis_size: %s\n" (solved_dim_to_string Axis_size solved_dim_with_proj);
  Stdio.printf "  Projection_and_size: %s\n"
    (solved_dim_to_string Projection_and_size solved_dim_with_proj);

  Stdio.printf "\n=== Testing dim_to_string ===\n";
  Stdio.printf "Solved dimensions:\n";
  Stdio.printf "  Only_bases (full): %s\n" (dim_to_string Only_bases (Dim solved_dim_full));
  Stdio.printf "  Axis_size (full): %s\n" (dim_to_string Axis_size (Dim solved_dim_full));
  Stdio.printf "  Projection_and_size (full): %s\n"
    (dim_to_string Projection_and_size (Dim solved_dim_full));
  Stdio.printf "  Only_bases (minimal): %s\n" (dim_to_string Only_bases (Dim solved_dim_minimal));
  Stdio.printf "  Axis_size (minimal): %s\n" (dim_to_string Axis_size (Dim solved_dim_minimal));

  Stdio.printf "\nVariable dimensions:\n";
  Stdio.printf "  Only_bases (named var): %s\n" (dim_to_string Only_bases (Var var_dim_named));
  Stdio.printf "  Axis_size (named var): %s\n" (dim_to_string Axis_size (Var var_dim_named));
  Stdio.printf "  Projection_and_size (named var): %s\n"
    (dim_to_string Projection_and_size (Var var_dim_named));
  Stdio.printf "  Only_bases (unnamed var): %s\n" (dim_to_string Only_bases (Var var_dim_unnamed));
  Stdio.printf "  Axis_size (unnamed var): %s\n" (dim_to_string Axis_size (Var var_dim_unnamed))

let test_shape_to_string () =
  let open Ocannl in
  Stdio.printf "\n=== Testing Shape.to_string_hum ===\n";

  (* Create a simple shape *)
  let shape =
    Shape.make ~batch_dims:[ 1 ] ~input_dims:[ 784 ] ~output_dims:[ 10; 5 ] ~debug_name:"test_shape"
      ~id:42 ()
  in

  Stdio.printf "Shape with batch=[1], input=[784], output=[10,5]:\n";
  Stdio.printf "  Only_bases: %s\n" (Shape.to_string_hum ~style:Row.Only_bases shape);
  Stdio.printf "  Axis_size: %s\n" (Shape.to_string_hum ~style:Row.Axis_size shape);
  Stdio.printf "  Axis_number_and_size: %s\n"
    (Shape.to_string_hum ~style:Row.Axis_number_and_size shape);
  Stdio.printf "  Projection_and_size: %s\n"
    (Shape.to_string_hum ~style:Row.Projection_and_size shape);

  (* Test default style *)
  Stdio.printf "  Default style: %s\n" (Shape.to_string_hum shape)

let () =
  test_print_styles ();
  test_shape_to_string ()
