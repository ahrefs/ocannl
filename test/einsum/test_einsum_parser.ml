open Base
open Stdio

let test_single_char () =
  printf "Testing single-char mode:\n";

  (* Test 1: Simple single-char *)
  let spec1 = "abc" in
  let labels1 = Einsum_parser.axis_labels_of_spec spec1 in
  printf "  'abc' -> %d output axes\n" (List.length labels1.given_output);

  (* Test 2: With batch and input *)
  let spec2 = "b|i->o" in
  let labels2 = Einsum_parser.axis_labels_of_spec spec2 in
  printf "  'b|i->o' -> batch:%d input:%d output:%d\n"
    (List.length labels2.given_beg_batch)
    (List.length labels2.given_input)
    (List.length labels2.given_output);

  (* Test 3: Einsum spec *)
  let spec3 = "ij;jk=>ik" in
  let rhs_list, l3 = Einsum_parser.einsum_of_spec spec3 in
  (match rhs_list with
  | [ l1; l2 ] ->
      printf "  'ij;jk=>ik' -> (%d,%d);(%d,%d)=>(%d,%d)\n" (List.length l1.given_input)
        (List.length l1.given_output) (List.length l2.given_input) (List.length l2.given_output)
        (List.length l3.given_input) (List.length l3.given_output)
  | _ -> printf "  'ij;jk=>ik' -> unexpected number of RHSes: %d\n" (List.length rhs_list));

  printf "\n"

let test_multichar () =
  printf "Testing multichar mode:\n";

  (* Test 1: Comma-separated *)
  let spec1 = "a, b, c" in
  let labels1 = Einsum_parser.axis_labels_of_spec spec1 in
  printf "  'a, b, c' -> %d output axes\n" (List.length labels1.given_output);

  (* Test 2: Trailing comma *)
  let spec2 = "a, b," in
  let labels2 = Einsum_parser.axis_labels_of_spec spec2 in
  printf "  'a, b,' -> %d output axes\n" (List.length labels2.given_output);

  (* Test 3: Conv expression *)
  let spec3 = "2*o+k" in
  let labels3 = Einsum_parser.axis_labels_of_spec spec3 in
  printf "  '2*o+k' -> %d output axes\n" (List.length labels3.given_output);

  (* Test 4: Mixed conv with regular *)
  let spec4 = "2*o+3*k, x" in
  let labels4 = Einsum_parser.axis_labels_of_spec spec4 in
  printf "  '2*o+3*k, x' -> %d output axes\n" (List.length labels4.given_output);

  printf "\n"

let test_mode_detection () =
  printf "Testing mode detection:\n";

  let test_spec spec expected_mode =
    let is_multi = Einsum_parser.is_multichar spec in
    let mode_str = if is_multi then "multichar" else "single-char" in
    let expected_str = if expected_mode then "multichar" else "single-char" in
    let status = if Bool.equal is_multi expected_mode then "✓" else "✗" in
    printf "  %s '%s' -> %s (expected %s)\n" status spec mode_str expected_str
  in

  test_spec "abc" false;
  test_spec "a,b,c" true;
  test_spec "2*a+b" true;
  test_spec "a+b" true;
  test_spec "a*b" true;
  test_spec "a^b" true;
  test_spec "a&b" true;
  test_spec "o<+k" true;
  test_spec "o=+k" true;
  test_spec "a=>b" false;
  test_spec "a|b->c" false;
  test_spec "...a..b" false;

  printf "\n"

let test_row_variable_spellings () =
  printf "Testing row variable spellings:\n";
  let row_var = Option.value ~default:"<none>" in
  let show_labels spec =
    match Einsum_parser.axis_labels_of_spec spec with
    | labels ->
        printf "  '%s' -> batch row: %s, output row: %s\n" spec (row_var labels.bcast_batch)
          (row_var labels.bcast_output)
    | exception Einsum_parser.Parse_error msg -> printf "  '%s' -> %s\n" spec msg
  in
  let show_einsum spec =
    match Einsum_parser.einsum_of_spec spec with
    | rhses, result ->
        printf "  '%s' -> %d RHSes, result batch row: %s\n" spec (List.length rhses)
          (row_var result.bcast_batch)
    | exception Einsum_parser.Parse_error msg -> printf "  '%s' -> %s\n" spec msg
  in
  (* The named row variable, and its misspelling with the context ellipsis' three dots. *)
  show_labels "..batch.., seq | heads";
  show_labels "...batch.., seq | heads";
  show_labels "..b..|x";
  show_labels "...b..|x";
  show_labels "... batch , .., x";
  (* Without a multichar trigger, the fix for a multi-letter name also needs one. *)
  show_labels "...batch..|x";
  show_labels "..batch..|x";
  show_labels "..batch,..|x";
  (* The attention spec of the shapes slides, both ways (lukstafi/ocannl-staging#1061). *)
  show_einsum
    "..batch.., seq | heads, ..dims..; ..batch.., time | heads, ..dims.. => ..batch.., seq | time \
     -> heads";
  show_einsum
    "...batch.., seq | heads, ..dims..; ...batch.., time | heads, ..dims.. => ...batch.., seq | \
     time -> heads";
  (* The context ellipsis itself, and an unrelated error, carry no hint. *)
  show_labels "...|...->x";
  show_labels "a|b|c";
  printf "\n"

let test_whitespace_between_axes () =
  printf "Testing whitespace between axes in multichar mode:\n";
  let show spec =
    match Einsum_parser.einsum_of_spec spec with
    | rhses, result ->
        printf "  '%s' -> %d RHSes, result output axes: %d\n" spec (List.length rhses)
          (List.length result.given_output)
    | exception Einsum_parser.Parse_error msg -> (
        printf "  '%s' -> %s\n" spec msg;
        (* The hint's suggested spelling must itself parse (gh-ocannl-1454). *)
        match String.substr_index msg ~pattern:"write `" with
        | None -> ()
        | Some i -> (
            let rest = String.drop_prefix msg (i + String.length "write `") in
            let fixed = String.prefix rest (Option.value_exn (String.index rest '`')) in
            match Einsum_parser.einsum_of_spec fixed with
            | rhses, result ->
                printf "    suggested '%s' -> %d RHSes, result output axes: %d\n" fixed
                  (List.length rhses) (List.length result.given_output)
            | exception Einsum_parser.Parse_error msg ->
                printf "    suggested '%s' -> STILL FAILS: %s\n" fixed msg))
  in
  (* [^] switches to multichar mode, where [s a] is not two axes. *)
  show "s a; s b => s a^b";
  show "s, a; s, b => s, a^b";
  (* A comma trigger, a fixed index and a placeholder take the same hint. *)
  show "x y, z => x";
  show "x 2, _ z => x";
  (* Whitespace next to an ellipsis, a row variable or an operator separates nothing and is fine. *)
  show "..b.. a, c; d ... => a^d";
  (* A gap where a comma is no fix either takes no suggestion: inside a row variable's name. *)
  show "..batch shard.., x; y => x^y";
  (* In single-char mode whitespace is ignored, so [s a] is the two axes [sa]. *)
  show "s a; s b => s a b";
  printf "\n"

(* What a spec's axes READ as (gh-ocannl-1656): the docs' old single-char stride example
   ["is*a+d*bc;b=>iac"] parses, as one affine axis with stride identifier [is] and kernel [bc] --
   [*] and [+] select multichar mode -- while its comma-separated form is the three axes it meant; a
   comma-free multichar spec is legitimate on its own ([sa; sb => sa^b]); and concatenation
   components are labels or integer sizes. *)
let test_axis_readings () =
  printf "Testing what axes read as:\n";
  let show spec =
    match Einsum_parser.einsum_of_spec spec with
    | rhses, result ->
        let axes (l : Einsum_parser.parsed_axis_labels) =
          Sexp.to_string_mach
            (Sexp.List (List.map l.given_output ~f:Einsum_parser.sexp_of_axis_spec))
        in
        printf "  '%s' -> %s => %s\n" spec
          (String.concat ~sep:"; " (List.map rhses ~f:axes))
          (axes result)
    | exception Einsum_parser.Parse_error msg -> printf "  '%s' -> %s\n" spec msg
  in
  show "is*a+d*bc;b=>iac";
  show "i, s*a+d*b, c; b => i, a, c";
  show "sa; sb => sa^b";
  show "3^a^5 => a";
  show "a => a^3";
  show "p^o^1 => o";
  printf "\n"

let () =
  test_mode_detection ();
  test_single_char ();
  test_multichar ();
  test_row_variable_spellings ();
  test_whitespace_between_axes ();
  test_axis_readings ();
  printf "All tests passed!\n"
