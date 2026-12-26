(* gh-ocannl-1973: the compile gate that every scope local a routine reads or writes has a binder.

   A local nothing binds renders as an identifier nothing declares, and before the gate the first to
   say so was the backend's compiler, about a kernel the user never wrote. Each refused row here is
   such a routine, hand-built in the post-optimize form and compiled through the as-written seam, so
   the refusal is [C_syntax.compile_proc]'s own; beside it runs the same routine with its binder,
   executed, since the gate is only worth having if it leaves valid code alone.

   The gate checks lexical visibility for explicit declarations and scan state, and that an explicit
   declaration precedes its accesses (gh-ocannl-2100) in the order the backend emits hoisted
   definitions in (gh-ocannl-2213), but does not order hoisted Local_scope definitions' own locals:
   the rows of [local_scope_sibling_reads] are the routines such an ordering rule would refuse, and
   they compile under it. *)

open Base
open Ll_test
open Verdict.Claims

let mk = node_factory ~first_id:1_973_000 ~dims:[| 1 |] ()
let cell = [| fixed 0 |]

(* [out = a + 1] over a virtual [a = 5]: the twin whose optimization supplies the traced store and
   the placements of every row's hand-scoped routine. *)
let program name =
  let a = mk (name ^ "_a") and b = mk (name ^ "_b") and out = mk (name ^ "_out") in
  let raw =
    LL.unflat_lines
      [
        set a cell (c 5.);
        set b cell (add (get a cell) (c 1.));
        set out cell (add (get a cell) (get b cell));
      ]
  in
  (a, b, out, (inlined a @ inlined b @ stored out, raw))

(* The gate's spelling of a local over the node labelled [label]. *)
let local (id : LL.scope_id) label = "v" ^ Int.to_string id.scope_id ^ "_" ^ label

(* Compiles [scoped] and claims the gate refused it, naming each of [naming]. The text goes to
   stderr: it spells scope ids, which are minted from a process-wide counter. *)
let refused ?validate_scans name ~raw:(requests, raw) ~naming scoped =
  let o = optimize_scoped ~requests ?validate_scans ~name ~raw scoped in
  let msg = match link ~name o with _ -> "compiled" | exception Invalid_argument msg -> msg in
  Stdio.eprintf "%s (not part of the golden): %s\n%!" name msg;
  p
    (name ^ ": the compile gate refuses it")
    (String.is_substring msg ~substring:"C_syntax.compile_proc: a ");
  p_all ~min:1 (name ^ ": the refusal names the access, the local and where it sits") naming
    ~f:(fun substring -> String.is_substring msg ~substring)

(* Compiles and runs [scoped], claiming the gate let it through and [out] holds [want]. *)
let accepted name ~raw:(requests, raw) ~out ~want scoped =
  let o = optimize_scoped ~requests ~name ~raw scoped in
  let got = execute ~name o ~seed:[ (out, blank 1) ] ~read:[ out ] in
  p (name ^ ": the gate leaves it alone, and it runs") (same got [ [| want |] ])

(* A read at statement level: the hole the cross-statement hoist left (gh-ocannl-1895), where a
   remap missed a reader of the scope it had lifted and renamed. *)
let row_statement () =
  let name = "lbg_statement" in
  let a, _, out, raw = program name in
  let ia = LL.get_scope a in
  let read = set out cell (add (LL.Get_local ia) (c 1.)) in
  refused name ~raw read ~naming:[ "Get_local of " ^ local ia (name ^ "_a"); "at statement level" ];
  accepted (name ^ "_bound") ~raw ~out ~want:6.
    (LL.unflat_lines [ declare_local ia; LL.Set_local (ia, c 5.); read ])

(* A read inside a scope body: the refusal names the body and the pass that minted its scope. *)
let row_body () =
  let name = "lbg_body" in
  let a, b, out, raw = program name in
  let ia = LL.get_scope a and ib = LL.get_scope b in
  let reader = scope ~orig_indices:cell ~id:ib b (add (LL.Get_local ia) (c 1.)) in
  refused name ~raw
    (set out cell (add (c 5.) reader))
    ~naming:
      [
        "Get_local of " ^ local ia (name ^ "_a");
        "inside the body of local scope " ^ local ib (name ^ "_b");
        "(Inlined_computation)";
      ];
  accepted (name ^ "_bound") ~raw ~out ~want:11.
    (set out cell (add (scope ~orig_indices:cell ~id:ia a (c 5.)) reader))

(* A binder that shares the read's integer but names another node declares a different C variable:
   codegen spells a local from both. *)
let row_other_node () =
  let name = "lbg_other_node" in
  let a, b, out, raw = program name in
  let ia = LL.get_scope a in
  let stray = { ia with LL.tn = b } in
  refused name ~raw
    (set out cell (add (scope ~orig_indices:cell ~id:ia a (c 5.)) (LL.Get_local stray)))
    ~naming:
      [
        "Get_local of " ^ local stray (name ^ "_b"); local ia (name ^ "_a") ^ " shares its integer";
      ]

(* A write strands the same way as a read. *)
let row_write () =
  let name = "lbg_write" in
  let a, _, out, raw = program name in
  let ia = LL.get_scope a in
  let body = [ LL.Set_local (ia, c 5.); set out cell (LL.Get_local ia) ] in
  refused name ~raw (LL.unflat_lines body)
    ~naming:[ "Set_local of " ^ local ia (name ^ "_a"); "at statement level" ];
  accepted (name ^ "_bound") ~raw ~out ~want:5. (LL.unflat_lines (declare_local ia :: body))

(* A projection's discarded operand is never rendered. A read there strands nothing, so the gate
   leaves it alone; a binder there declares nothing, so a read of it elsewhere is stranded. *)
let row_discarded () =
  let name = "lbg_discarded" in
  let a, _, out, raw = program name in
  let ia = LL.get_scope a in
  let arg1 x y = LL.Binop (Ops.Arg1, (x, single), (y, single)) in
  accepted (name ^ "_read") ~raw ~out ~want:7. (set out cell (arg1 (c 7.) (LL.Get_local ia)));
  refused name ~raw
    (set out cell (add (arg1 (c 7.) (scope ~orig_indices:cell ~id:ia a (c 5.))) (LL.Get_local ia)))
    ~naming:[ "Get_local of " ^ local ia (name ^ "_a"); "at statement level" ]

(* gh-ocannl-2050: explicit declarations and scan state cannot escape their blocks. *)
let row_lexical name ~binder_context block =
  let a, _, out, raw = program name in
  let ia = LL.get_scope a in
  let define = LL.unflat_lines [ declare_local ia; LL.Set_local (ia, c 5.) ] in
  let read = set out cell (LL.Get_local ia) in
  refused name ~raw
    (seq (block define) read)
    ~naming:
      [ "Get_local of " ^ local ia (name ^ "_a"); "outside its lexical scope"; binder_context ];
  refused (name ^ "_write") ~raw
    (seq (block define) (LL.Set_local (ia, c 9.)))
    ~naming:
      [ "Set_local of " ^ local ia (name ^ "_a"); "outside its lexical scope"; binder_context ];
  refused (name ^ "_sibling") ~raw
    (seq (block define) (block read))
    ~naming:
      [ "Get_local of " ^ local ia (name ^ "_a"); "outside its lexical scope"; binder_context ];
  accepted (name ^ "_inside") ~raw ~out ~want:5. (block (seq define read));
  accepted (name ^ "_outer") ~raw ~out ~want:5. (seq define (block read))

let row_guard_condition () =
  let name = "lbg_guard_condition" in
  let a, _, out, raw = program name in
  let ia = LL.get_scope a in
  refused name ~raw
    (if_ (LL.Get_local ia)
       (LL.unflat_lines
          [ declare_local ia; LL.Set_local (ia, c 5.); set out cell (LL.Get_local ia) ]))
    ~naming:[ "Get_local of " ^ local ia (name ^ "_a"); "outside its lexical scope" ]

let row_scan_escape () =
  let name = "lbg_scan_escape" in
  let a, _, out, raw = program name in
  let cr = carry ~init:(c 5.) a in
  let body = set_next cr (add (prev cr) (c 1.)) in
  let block body = scan ~upto:1 (sym ()) ~carried:[ cr ] body in
  (* Intentionally passes a scan whose carried local escapes its block through the as-written seam
     to pin [C_syntax.compile_proc]'s local-binder gate rather than [validate_scan_loops]. *)
  refused ~validate_scans:false name ~raw
    (seq (block body) (set out cell (prev cr)))
    ~naming:
      [
        "Get_local of " ^ local cr.prev (name ^ "_a");
        "outside its lexical scope";
        "Scan_loop carried pair";
      ];
  accepted (name ^ "_inside") ~raw ~out ~want:7. (block (seq body (set out cell (next cr))))

let row_scan_init () =
  let name = "lbg_scan_init" in
  let a, b, _, raw = program name in
  let ib = LL.get_scope b in
  let cr = carry ~init:(LL.Get_local ib) a in
  let body = LL.unflat_lines [ declare_local ib; LL.Set_local (ib, c 5.); set_next cr (prev cr) ] in
  refused name ~raw
    (scan ~upto:1 (sym ()) ~carried:[ cr ] body)
    ~naming:[ "Get_local of " ^ local ib (name ^ "_b"); "outside its lexical scope" ]

let row_scan_init_local () =
  let name = "lbg_scan_init_local" in
  let a, b, out, raw = program name in
  let ib = LL.get_scope b and init_id = LL.get_scope b in
  let init =
    scope_of init_id
      (LL.unflat_lines
         [ declare_local ib; LL.Set_local (ib, c 5.); LL.Set_local (init_id, LL.Get_local ib) ])
  in
  let cr = carry ~init a in
  let block body = scan ~upto:1 (sym ()) ~carried:[ cr ] body in
  refused name ~raw
    (block (set_next cr (LL.Get_local ib)))
    ~naming:[ "Get_local of " ^ local ib (name ^ "_b"); "outside its lexical scope" ];
  accepted (name ^ "_inside") ~raw ~out ~want:7.
    (block (seq (set_next cr (add (prev cr) (c 1.))) (set out cell (next cr))))

(* Equal nesting depth is not lexical ancestry: these readers execute before the body declaration,
   inside unrelated loops/guards of their own. *)
let row_nested_header name ~scan_header nest =
  let a, b, out, raw = program name in
  let ib = LL.get_scope b and reader = LL.get_scope b in
  let header = scope_of reader (nest (LL.Set_local (reader, LL.Get_local ib))) in
  let define = LL.unflat_lines [ declare_local ib; LL.Set_local (ib, c 5.) ] in
  let scoped =
    if scan_header then
      let cr = carry ~init:header a in
      scan ~upto:1 (sym ()) ~carried:[ cr ] (seq define (set_next cr (prev cr)))
    else if_ header (seq define (set out cell (LL.Get_local ib)))
  in
  refused name ~raw scoped
    ~naming:[ "Get_local of " ^ local ib (name ^ "_b"); "outside its lexical scope" ]

(* gh-ocannl-2100: a declaration in scope of an access but after it, in the same block. C declares a
   [Declare_local] where it stands, so the access names an identifier not yet declared. The controls
   are a declaration ahead of a read the walk meets first: it sits in a hoisted definition's body,
   which renders ahead of the statement's own operands. *)
let row_order name ~binder_context block =
  let a, b, out, raw = program name in
  let ia = LL.get_scope a in
  let declare = declare_local ia and write = LL.Set_local (ia, c 5.) in
  let read = set out cell (LL.Get_local ia) in
  let naming what =
    [ what ^ " of " ^ local ia (name ^ "_a"); "ahead of its declaration"; binder_context ]
  in
  refused name ~raw (block (LL.unflat_lines [ read; declare; write ])) ~naming:(naming "Get_local");
  refused (name ^ "_write") ~raw
    (block (LL.unflat_lines [ write; declare; read ]))
    ~naming:(naming "Set_local");
  refused (name ^ "_outer") ~raw
    (block (seq (loop ~upto:1 (sym ()) read) (LL.unflat_lines [ declare; write ])))
    ~naming:(naming "Get_local");
  accepted (name ^ "_declared") ~raw ~out ~want:5.
    (block (LL.unflat_lines [ declare; write; read ]));
  let ib = LL.get_scope b in
  let definition = LL.unflat_lines [ declare; write; LL.Set_local (ib, LL.Get_local ia) ] in
  accepted (name ^ "_hoisted") ~raw ~out ~want:10.
    (block (set out cell (add (LL.Get_local ia) (scope_of ~orig_indices:cell ib definition))))

(* gh-ocannl-2213: under the backend's emission order, a declaration in one hoisted definition
   precedes an access in a sibling only where the renderer emits it first. [r] reads [ia], which
   [w]'s body declares; the scopes render by ascending id, neither reading the other's local, so
   minted reader first, [r]'s body names [ia] ahead of its declaration -- which the operand-order
   rule, counting a hoisted declaration as preceding everything outside it, let through to the C
   compiler. Minted writer first, it runs. [r]'s body takes two assignments, so the renderer's exact
   collapse keeps it a definition. *)
let row_hoisted_order () =
  let name = "lbg_hoisted_order" in
  let a, b, out, raw = program name in
  let ia = LL.get_scope a in
  let statement ~reader_first =
    let first = LL.get_scope b in
    let second = LL.get_scope b in
    let r, w = if reader_first then (first, second) else (second, first) in
    let reader =
      scope_of ~orig_indices:cell r
        (seq (LL.Set_local (r, LL.Get_local ia)) (LL.Set_local (r, add (LL.Get_local r) (c 1.))))
    in
    let writer =
      scope_of ~orig_indices:cell w
        (LL.unflat_lines
           [ declare_local ia; LL.Set_local (ia, c 5.); LL.Set_local (w, LL.Get_local ia) ])
    in
    set out cell (add reader writer)
  in
  refused name ~raw (statement ~reader_first:true)
    ~naming:[ "Get_local of " ^ local ia (name ^ "_a"); "ahead of its declaration" ];
  accepted (name ^ "_writer_first") ~raw ~out ~want:11. (statement ~reader_first:false)

(* gh-ocannl-2213: a definition under a short-circuiting select's condition renders inside that
   condition's [if] block, so a declaration in its body is not seen by the statement's expression.
   The condition tests an index, so no backend blends the select. *)
let row_conditional_decl () =
  let name = "lbg_conditional_decl" in
  let a, b, out, raw = program name in
  let ia = LL.get_scope a and w = LL.get_scope b in
  let i = sym () in
  let writer =
    scope_of ~orig_indices:cell w
      (LL.unflat_lines
         [ declare_local ia; LL.Set_local (ia, c 5.); LL.Set_local (w, LL.Get_local ia) ])
  in
  let statement value = loop ~upto:0 i (set out cell value) in
  refused name ~raw
    (statement (add (where_ (lt (embed i) (ic 1)) writer (c 0.)) (LL.Get_local ia)))
    ~naming:[ "Get_local of " ^ local ia (name ^ "_a"); "outside its lexical scope" ];
  accepted (name ^ "_inside") ~raw ~out ~want:5.
    (statement (where_ (lt (embed i) (ic 1)) writer (c 0.)))

(* gh-ocannl-2213: a [Set_local]'s target is named after the definitions hoisted from its value, in
   the same block, so a declaration in one of them precedes the assignment (local review of the
   gh-ocannl-2213 PR). *)
let row_set_local_target () =
  let name = "lbg_set_local_target" in
  let a, b, out, raw = program name in
  let ia = LL.get_scope a and ib = LL.get_scope b in
  let definition =
    scope_of ~orig_indices:cell ib
      (LL.unflat_lines
         [
           declare_local ia; LL.Set_local (ia, c 5.); LL.Set_local (ib, add (LL.Get_local ia) (c 1.));
         ])
  in
  accepted name ~raw ~out ~want:7. (seq (LL.Set_local (ia, definition)) (set out cell (c 7.)))

(* gh-ocannl-2100: the binder's diagnostic names every enclosure, innermost first. *)
let row_nested_binder name ~binder_context nest =
  let a, _, out, raw = program name in
  let ia = LL.get_scope a in
  refused name ~raw
    (seq
       (nest (LL.unflat_lines [ declare_local ia; LL.Set_local (ia, c 5.) ]))
       (set out cell (LL.Get_local ia)))
    ~naming:
      [ "Get_local of " ^ local ia (name ^ "_a"); "outside its lexical scope"; binder_context ]

(* A scope over [id] whose body takes two steps, so [C_syntax.collapse_exact_scopes] keeps it: a
   single-assignment scope renders as an expression where it stands, its definitions with it. *)
let two_step id v =
  scope_of ~orig_indices:cell id
    (seq (LL.Set_local (id, v)) (LL.Set_local (id, add (LL.Get_local id) (c 0.))))

(* gh-ocannl-2258: a scope's local read outside the body that defines it. [a]'s scope sits only
   inside [b]'s body; the renderer declares it inside that body's C block, so a read from statement
   level, or from a sibling body, is an undeclared identifier. Inside its owner it runs, as does
   [row_body]'s twin, an outer definition read inside a later body. Every body is {!two_step}. *)
let row_nested_only () =
  let name = "lbg_nested_only" in
  let a, b, out, raw = program name in
  let ia = LL.get_scope a and ib = LL.get_scope b in
  let owner = two_step ib (add (two_step ia (c 5.)) (c 1.)) in
  refused name ~raw
    (set out cell (add owner (LL.Get_local ia)))
    ~naming:
      [
        "Get_local of " ^ local ia (name ^ "_a") ^ " at statement level";
        "defined only inside the body of local scope " ^ local ib (name ^ "_b");
        "(gh-ocannl-2258)";
      ];
  let ib' = LL.get_scope b in
  refused (name ^ "_sibling") ~raw
    (set out cell (add owner (two_step ib' (add (LL.Get_local ia) (c 1.)))))
    ~naming:
      [
        "Get_local of "
        ^ local ia (name ^ "_a")
        ^ " inside the body of local scope "
        ^ local ib' (name ^ "_b");
        "defined only inside the body of local scope " ^ local ib (name ^ "_b");
      ];
  accepted (name ^ "_owner") ~raw ~out ~want:10.
    (set out cell (two_step (LL.get_scope b) (add (two_step ia (c 5.)) (LL.Get_local ia))))

(* gh-ocannl-2743: a scope's local read by a later statement at the same level. The renderer
   declares a statement's definitions inside that statement's own C block, so a sibling statement --
   a [Set], an [If]'s condition, the same pair inside a loop as [privatize_rekey_scope]'s
   [prs_sib_ser_if] built it -- names an undeclared identifier. The [If] rows read the local in
   their condition only, as that reproducer did, so the refusal is the condition's. An [If] whose
   own condition defines the scope encloses its body in that block, so the body's read runs. *)
let row_sibling_statement () =
  let name = "lbg_sibling_statement" in
  let a, _, out, raw = program name in
  let ia = LL.get_scope a in
  let define = set out cell (two_step ia (c 5.)) in
  let read = set out cell (add (LL.Get_local ia) (c 1.)) in
  let guarded = if_ (LL.Get_local ia) (set out cell (c 7.)) in
  let naming =
    [
      "Get_local of " ^ local ia (name ^ "_a") ^ " at statement level";
      "defined only in another statement";
      "(gh-ocannl-2743)";
    ]
  in
  refused name ~raw (seq define read) ~naming;
  refused (name ^ "_if") ~raw (seq define guarded) ~naming;
  refused (name ^ "_loop") ~raw (loop ~upto:1 (sym ()) (seq define guarded)) ~naming;
  accepted (name ^ "_condition") ~raw ~out ~want:6. (if_ (two_step ia (c 5.)) read)

let () =
  case "order" (fun () ->
      row_order "lbg_order" ~binder_context:"Declare_local at statement level" Fn.id);
  case "order_loop" (fun () ->
      row_order "lbg_order_loop" ~binder_context:"Declare_local in a loop body"
        (loop ~upto:1 (sym ())));
  case "guard_in_loop" (fun () ->
      row_nested_binder "lbg_guard_in_loop"
        ~binder_context:"Declare_local in a guard body inside a loop body" (fun body ->
          loop ~upto:1 (sym ()) (if_ (c 1.) body)));
  case "loop_in_guard" (fun () ->
      row_nested_binder "lbg_loop_in_guard"
        ~binder_context:"Declare_local in a loop body inside a guard body" (fun body ->
          if_ (c 1.) (loop ~upto:1 (sym ()) body)));
  case "loop_escape" (fun () ->
      row_lexical "lbg_loop_escape" ~binder_context:"Declare_local in a loop body"
        (loop ~upto:1 (sym ())));
  case "guard_escape" (fun () ->
      row_lexical "lbg_guard_escape" ~binder_context:"Declare_local in a guard body" (if_ (c 1.)));
  case "guard_condition" row_guard_condition;
  case "scan_escape" row_scan_escape;
  case "scan_init" row_scan_init;
  case "scan_init_local" row_scan_init_local;
  case "guard_condition_loop" (fun () ->
      row_nested_header "lbg_guard_condition_loop" ~scan_header:false (loop ~upto:1 (sym ())));
  case "scan_init_loop" (fun () ->
      row_nested_header "lbg_scan_init_loop" ~scan_header:true (loop ~upto:1 (sym ())));
  case "guard_condition_guard" (fun () ->
      row_nested_header "lbg_guard_condition_guard" ~scan_header:false (if_ (c 1.)));
  case "scan_init_guard" (fun () ->
      row_nested_header "lbg_scan_init_guard" ~scan_header:true (if_ (c 1.)));
  case "statement" row_statement;
  case "body" row_body;
  case "other_node" row_other_node;
  case "write" row_write;
  case "discarded" row_discarded;
  case "hoisted_order" row_hoisted_order;
  case "conditional_decl" row_conditional_decl;
  case "set_local_target" row_set_local_target;
  case "nested_only" row_nested_only;
  case "sibling_statement" row_sibling_statement;
  Stdio.printf "%!"
