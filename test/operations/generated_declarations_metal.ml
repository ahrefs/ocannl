open Base
open Verdict.Claims
module Generated = Test_utils.Generated
module Idx = Ir.Indexing

let kernel ~params ~prologue ~body =
  String.concat ~sep:"\n"
    ([ "kernel void fixture("; String.concat ~sep:",\n" params; ") {" ]
    @ prologue @ [ Ir.C_syntax.main_logic_marker ] @ body @ [ "}" ])

let report_unrecognized entries =
  List.iter entries ~f:(fun (line, text) -> Stdio.eprintf "line %d: %s\n" line text)

let () =
  let source =
    kernel
      ~params:
        [
          "device char* __pool0 [[buffer(0)]]";
          "device const uint* __pool_slots [[buffer(1)]]";
          "const int32_t& extent [[buffer(2)]]";
          "uint3 gid [[threadgroup_position_in_grid]]";
          "uint3 lid [[thread_position_in_threadgroup]]";
          "uint group [[simdgroup_index_in_threadgroup]]";
          "uint lane [[thread_index_in_simdgroup]]";
        ]
      ~prologue:
        [
          "device char* __pools[1] = { __pool0 };";
          "const device half* input = (device half*) __pools[0];";
          "threadgroup bfloat tile[64];";
        ]
      ~body:[ "thread half value = input[0];"; "const bfloat bias = 0.0bf;" ]
  in
  let { Generated.declared; unrecognized } = Generated.declarations ~metal:true source in
  report_unrecognized unrecognized;
  p_empty "fixed Metal kernel has no unrecognized declarations" ~over:declared unrecognized;
  let expected =
    let open Generated in
    [
      (2, "__pool0", Parameter);
      (3, "__pool_slots", Parameter);
      (4, "extent", Parameter);
      (5, "gid", Parameter);
      (6, "lid", Parameter);
      (7, "group", Parameter);
      (8, "lane", Parameter);
      (10, "__pools", Variable);
      (11, "input", Variable);
      (12, "tile", Variable);
      (14, "value", Variable);
      (15, "bias", Variable);
    ]
  in
  let found = List.map declared ~f:(fun d -> (d.decl_line, d.ident, d.site)) in
  p "fixed Metal declarations have exactly the expected names, lines and sites"
    (Poly.equal expected found)

let () =
  let refuses ~params ~body line label =
    let source = kernel ~params ~prologue:[] ~body in
    let { Generated.declared; unrecognized } = Generated.declarations ~metal:true source in
    p label (match (declared, unrecognized) with [], [ (at, _) ] -> at = line | _ -> false)
  in
  refuses ~params:[ "uint tid [[position]]" ] ~body:[] 2 "unlisted Metal attribute is refused";
  refuses ~params:[ "void" ]
    ~body:[ "device float* ptr [[buffer(3)]], *other;" ]
    5 "second declarator after a Metal attribute is refused";
  refuses
    ~params:[ "device float* ptr [[buffer(x)]]" ]
    ~body:[] 2 "non-numeric Metal buffer index is refused";
  refuses
    ~params:[ "device float* ptr [[buffer(3.5)]]" ]
    ~body:[] 2 "non-integer Metal buffer index is refused";
  refuses
    ~params:[ "[[buffer(3)]] device float* ptr" ]
    ~body:[] 2 "Metal attribute before a declarator is refused";
  refuses ~params:[ "void" ]
    ~body:[ "[[buffer(3)]] device float* ptr;" ]
    5 "leading Metal attribute in a kernel body is refused"

let () =
  let source =
    String.concat ~sep:"\n"
      [ "void fixture(void) {"; Ir.C_syntax.main_logic_marker; "int half = 0;"; "half++;"; "}" ]
  in
  let { Generated.declared; unrecognized } = Generated.declarations source in
  p "C identifiers can use Metal type names"
    (match (declared, unrecognized) with
    | [ { ident = "half"; site = Variable; _ } ], [] -> true
    | _ -> false)

let () =
  let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"") in
  let leg = Verdict.leg ~when_:(String.equal backend_name "metal") ~on:backend_name () in
  let rendered =
    lazy
      (let open Ll_test in
       Utils.settings.output_debug_files_in_build_directory <- true;
       Generated.init ~backend_name;
       let name = "metal_declarations_narrow" in
       let mk = node_factory ~prec:Ir.Ops.bfloat16 ~first_id:302100 ~dims:[| 4 |] () in
       let input = mk "narrow_input" and output = mk ~dims:[| 1 |] "narrow_output" in
       let idx, bindings = Idx.get_static_symbol ~static_range:4 Idx.Empty in
       let code = set_at output (fixed 0) (get input [| iter idx.static_symbol |]) in
       let lowered =
         optimize ~name
           ~requests:(stored input @ stored output)
           ~static_indices:(Idx.bound_symbols bindings) code
       in
       let _, routine = link ~name ~bindings lowered in
       (routine, Generated.declarations ~metal:true (Generated.read routine.name)))
  in
  in_leg ~leg "emitted Metal narrow-float kernel has no unrecognized declarations" (fun label ->
      let _, { Generated.declared; unrecognized } = Lazy.force rendered in
      report_unrecognized unrecognized;
      p_empty label ~over:declared unrecognized);
  in_leg ~leg "emitted Metal parameters match the pooled ABI and routine bindings" (fun label ->
      let routine, { Generated.declared; _ } = Lazy.force rendered in
      let found =
        List.filter_map declared ~f:(fun d ->
            match d.site with Parameter -> Some d.ident | Typedef | Variable -> None)
      in
      let static_params =
        List.map routine.bindings ~f:(fun (s, _) -> Idx.symbol_ident s.static_symbol)
      in
      let max_pools = Option.value_exn (Context.hardware_limits routine.context).max_bound_pools in
      let expected =
        static_params
        @ List.init max_pools ~f:(fun i -> "__pool" ^ Int.to_string i)
        @ [ "__pool_slots" ]
        @ [ "gid"; "lid"; "ocannl_simdgroup"; "ocannl_simd_lane" ]
      in
      if not (List.equal String.equal expected found) then
        Stdio.eprintf "expected [%s], found [%s]\n"
          (String.concat ~sep:", " expected)
          (String.concat ~sep:", " found);
      p label (List.equal String.equal expected found))
