open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* General slicing contracts on [@|] ([Operation.slice] / [Shape.Batch_slice]), the sole frontend
   producer of [Assignments.Fetch (Slice _)] (ahrefs/ocannl#2853).

   Every [@|] slice records [Tnode.slice_of] eagerly at construction and relates shapes through
   [Shape.Batch_slice]: - A 0-D source (or any source with an empty batch row) is refused without
   forcing lazy dims. - An open-ranked source is constrained at construction to have a leading batch
   axis. - Unstated and partially stated rows inherit the source's rows (leading batch axis
   dropped), matching executed values at both indices of a discriminating source. - [Tnode.is_slice]
   is a superset of [Context.slice_alias]: true at construction before lowering (refusing direct
   host access), true alongside [is_alias] for eligible slices after lowering, and still true when
   [is_alias] stays false for ineligible slices (precision-converting or virtual-parent copies). *)

let batch_idx ?static_range () = fst (Ir.Indexing.get_static_symbol ?static_range Ir.Indexing.Empty)

let slice_of ?static_range ?batch_dims ?input_dims ?output_dims ?input_axes ?output_axes source =
  NTDSL.slice (batch_idx ?static_range ()) ?batch_dims ?input_dims ?output_dims ?input_axes
    ?output_axes source ()

let dims_lazy t = not (Lazy.is_val t.Tensor.value.Ir.Tnode.dims)
let refused case msg = Stdio.printf "%s: Shape_error: %s\n%!" case msg
let fmt_dims dims = String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string))

let same_slice_target a b =
  Option.equal
    (fun (p1, s1) (p2, s2) -> Ir.Tnode.equal p1 p2 && Ir.Indexing.equal_static_symbol s1 s2)
    a b

let output_is_sym slice sym =
  let out = slice.Tensor.shape.Shape.output in
  match out.Row.beg_dims @ out.Row.dims with
  | [ Row.Sym { sym = got; _ } ] -> Ir.Indexing.equal_static_symbol got sym
  | _ -> false

let () =
  let forced =
    Tensor.term ~label:[ "forced_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  ignore (Lazy.force forced.Tensor.value.Ir.Tnode.dims);
  match slice_of ~static_range:1 forced with
  | _ -> Verdict.fail "slicing a forced 0-D source unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      refused "forced" msg;
      Tensor.rewind_to_last_closure ()

(* The source's rows are closed at construction while its dims stay lazy: refused when the slice is
   built, without forcing its dims. *)
let () =
  let source =
    Tensor.term ~label:[ "lazy_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  match slice_of ~static_range:1 source with
  | _ -> Verdict.fail "slicing a lazy 0-D source unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      p "lazy: the source's dims were still unforced at the slice" (dims_lazy source);
      refused "lazy" msg;
      Tensor.rewind_to_last_closure ()

(* A closure commits the source's shape without forcing its node's dims: the committed rows
   decide. *)
let () =
  let source =
    Tensor.term ~label:[ "closed_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  ignore (Shape.to_dims source.Tensor.shape : int array);
  match slice_of ~static_range:1 source with
  | _ -> Verdict.fail "slicing a closed 0-D source with lazy dims unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      p "closed: the source's dims were still unforced at the slice" (dims_lazy source);
      refused "closed" msg;
      Tensor.rewind_to_last_closure ()

(* [@|] slices the leading batch axis: a source with an empty batch row is refused even when its
   output and input rows are non-empty. *)
let () =
  let source =
    Tensor.term ~label:[ "no_batch_source" ] ~batch_dims:[] ~output_dims:[ 2 ] ~input_dims:[ 3 ]
      ~grad_spec:Prohibit_grad ()
  in
  match slice_of ~static_range:2 source with
  | _ -> Verdict.fail "slicing a source with an empty batch row unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      p "no_batch: the source's dims were still unforced at the slice" (dims_lazy source);
      refused "no_batch" msg;
      Tensor.rewind_to_last_closure ()

(* Slicing an open-ranked source immediately constrains its batch row to hold the slice axis; a
   subsequent constraint forcing that source to 0-D is refused. *)
let () =
  let open_source = Tensor.term ~label:[ "open_source" ] ~grad_spec:Prohibit_grad () in
  let slice = slice_of ~static_range:2 open_source in
  p "open_source: the source's dims were still unforced at the slice" (dims_lazy open_source);
  let source_dims = Ir.Tnode.dims_array open_source.Tensor.value in
  let slice_dims = Ir.Tnode.dims_array slice.Tensor.value in
  Stdio.printf "open_source: source dims [%s], slice dims [%s]\n" (fmt_dims source_dims)
    (fmt_dims slice_dims);
  let open_then_0d = Tensor.term ~label:[ "open_then_0d" ] ~grad_spec:Prohibit_grad () in
  ignore (slice_of ~static_range:2 open_then_0d : Tensor.t);
  let scalar =
    Tensor.term ~label:[ "zero_d_partner" ] ~batch_dims:[] ~output_dims:[] ~input_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  match NTDSL.O.einsum "...|...->...; ...|...->... => ...|...->..." open_then_0d scalar with
  | _ -> Verdict.fail "equating a sliced open source with a 0-D tensor unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      refused "open_then_0d" msg;
      Tensor.rewind_to_last_closure ()

(* A lazy source with a leading batch axis slices without forcing its dims, and [@|] enforces the
   index's static_range against that batch axis. *)
let () =
  let source =
    Tensor.term ~label:[ "ranked_source" ] ~batch_dims:[ 2 ] ~input_dims:[] ~output_dims:[ 3 ]
      ~grad_spec:Prohibit_grad ()
  in
  let slice = slice_of ~static_range:2 ~batch_dims:[] ~input_dims:[] ~output_dims:[ 3 ] source in
  p "ranked: the source's dims were still unforced at the slice" (dims_lazy source);
  let dims = Ir.Tnode.dims_array slice.Tensor.value in
  Stdio.printf "ranked: slice dims [%s]\n" (fmt_dims dims);
  match slice_of ~static_range:5 source with
  | _ -> Verdict.fail "slicing with a mismatched static_range unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      refused "range_mismatch" msg;
      Tensor.rewind_to_last_closure ()

(* Unstated or partially stated rows inherit the source's rows (leading batch axis dropped). Checked
   by value on a discriminating source whose two blocks differ, and pinning the [is_slice] /
   [is_alias] superset invariant before and after lowering. *)
let unspecified ?stated_batch_dims ?stated_output_dims ?stated_input_dims case ~batch_dims
    ~output_dims ~input_dims =
  let source =
    Ocannl.Operation.range_of_shape
      ~label:[ case ^ "_source" ]
      ~batch_dims ~output_dims ~input_dims ()
  in
  let idx, bindings = Ir.Indexing.get_static_symbol ~static_range:2 Ir.Indexing.Empty in
  let slice =
    NTDSL.slice idx
      ~label:[ case ^ "_slice" ]
      ?batch_dims:stated_batch_dims ?output_dims:stated_output_dims ?input_dims:stated_input_dims
      source ()
  in
  p (case ^ ": the source's dims were still unforced at the slice") (dims_lazy source);
  p (case ^ ": is_slice holds eagerly at construction") (Ir.Tnode.is_slice slice.Tensor.value);
  let ctx = Context.auto () in
  p
    (case ^ ": is_alias is false before lowering")
    (not (Option.is_some (Context.slice_alias ctx slice.Tensor.value)));
  p
    (case ^ ": slice_of points to the source and batch index")
    (same_slice_target (Ir.Tnode.slice_of slice.Tensor.value) (Some (source.Tensor.value, idx)));
  let dims = Ir.Tnode.dims_array slice.Tensor.value in
  Stdio.printf "%s: slice dims [%s], shape %s\n" case (fmt_dims dims)
    (Shape.to_string_hum slice.Tensor.shape);
  let pre_lowering_slice_view =
    match Context.observability ctx slice.Tensor.value with
    | Context.Slice_view parent -> Ir.Tnode.equal parent source.Tensor.value
    | _ -> false
  in
  p (case ^ ": pre-lowering observability is Slice_view of the source") pre_lowering_slice_view;
  let host_get_refused =
    match Context.get_values ctx slice.Tensor.value with
    | _ -> false
    | exception Utils.User_error msg -> String.is_substring msg ~substring:"slice view"
  in
  let host_set_refused =
    match
      Context.set_values ctx slice.Tensor.value
        (Array.create ~len:(Array.fold dims ~init:1 ~f:( * )) 0.)
    with
    | _ -> false
    | exception Utils.User_error msg -> String.is_substring msg ~substring:"slice view"
  in
  p (case ^ ": pre-lowering host get_values on slice is refused as a slice view") host_get_refused;
  p (case ^ ": pre-lowering host set_values on slice is refused as a slice view") host_set_refused;
  let copy = NTDSL.cast ~label:[ case ^ "_copy" ] slice () in
  let ctx, routine = Ocannl.Train.to_routine ctx bindings (Ocannl.Train.forward copy) in
  p
    (case ^ ": eligible slice is aliased after lowering")
    (Option.is_some (Context.slice_alias ctx slice.Tensor.value));
  p (case ^ ": is_slice remains true when is_alias holds") (Ir.Tnode.is_slice slice.Tensor.value);
  p
    (case ^ ": alias_of agrees with slice_of")
    (same_slice_target
       (Context.slice_alias ctx slice.Tensor.value)
       (Ir.Tnode.slice_of slice.Tensor.value));
  let bound = Ir.Indexing.find_exn routine.Context.bindings idx in
  bound := 0;
  let ctx = Context.run ctx routine in
  let got0 = Context.get_values ctx copy.Tensor.value in
  let materialized = Context.get_values ctx source.Tensor.value in
  let len = Array.length materialized / 2 in
  let block k = Array.sub materialized ~pos:(k * len) ~len in
  p (case ^ ": the source's blocks differ") (not (Array.equal Float.equal (block 0) (block 1)));
  p (case ^ ": the slice at 0 is the source's block 0") (Array.equal Float.equal got0 (block 0));
  bound := 1;
  let ctx = Context.run ctx routine in
  let got1 = Context.get_values ctx copy.Tensor.value in
  p (case ^ ": the slice at 1 is the source's block 1") (Array.equal Float.equal got1 (block 1))

let () =
  unspecified "unspecified" ~batch_dims:[ 2 ] ~output_dims:[ 3 ] ~input_dims:[];
  unspecified "rank3" ~batch_dims:[ 2 ] ~output_dims:[ 3; 4 ] ~input_dims:[];
  unspecified "rank3_input_stated" ~stated_input_dims:[] ~batch_dims:[ 2 ] ~output_dims:[ 3; 4 ]
    ~input_dims:[]

(* [is_slice] is a strict superset of [is_alias]: ineligible [@|] slices (precision-converting or
   virtual-parent) keep [is_slice = true] while [is_alias] remains [false] after lowering. *)
let () =
  let idx_prec, _ = Ir.Indexing.get_static_symbol ~static_range:2 Ir.Indexing.Empty in
  let src_prec =
    Ocannl.Operation.range_of_shape ~label:[ "prec_slice_src" ] ~batch_dims:[ 2 ] ~output_dims:[ 3 ]
      ~input_dims:[] ()
  in
  Ir.Tnode.update_prec src_prec.Tensor.value Ir.Ops.single;
  let slice_prec = NTDSL.slice idx_prec ~label:[ "prec_slice" ] src_prec () in
  Ir.Tnode.update_prec slice_prec.Tensor.value Ir.Ops.half;
  p "ineligible precision slice: is_slice before lowering"
    (Ir.Tnode.is_slice slice_prec.Tensor.value);
  let fwd_prec = Ocannl.Train.forward slice_prec in
  let plc =
    Ir.Assignments.resolved_placements
      (Ir.Assignments.resolve_slices
         (Ir.Low_level.empty_optimize_ctx ())
         fwd_prec.Ir.Assignments.asgns)
  in
  p "ineligible precision slice: is_slice holds while is_alias stays false"
    (Ir.Tnode.is_slice slice_prec.Tensor.value
    && Option.is_none (Ir.Tnode.Placements.alias_of_open plc slice_prec.Tensor.value));
  let idx_virt, _ = Ir.Indexing.get_static_symbol ~static_range:2 Ir.Indexing.Empty in
  let vbase =
    Ocannl.Operation.range_of_shape ~label:[ "virt_slice_base" ] ~batch_dims:[ 2 ]
      ~output_dims:[ 3 ] ~input_dims:[] ()
  in
  let vparent = NTDSL.O.( + ) ~label:[ "virt_slice_parent" ] vbase vbase in
  Ocannl.Train.set_virtual vparent.Tensor.value;
  let vslice = NTDSL.slice idx_virt ~label:[ "virt_slice" ] vparent () in
  p "ineligible virtual-parent slice: is_slice before lowering"
    (Ir.Tnode.is_slice vslice.Tensor.value);
  let fwd_virt = Ocannl.Train.forward vslice in
  let plc =
    Ir.Assignments.resolved_placements
      (Ir.Assignments.resolve_slices
         (Ir.Low_level.empty_optimize_ctx ())
         fwd_virt.Ir.Assignments.asgns)
  in
  p "ineligible virtual-parent slice: is_slice holds while is_alias stays false"
    (Ir.Tnode.is_slice vslice.Tensor.value
    && Option.is_none (Ir.Tnode.Placements.alias_of_open plc vslice.Tensor.value))

(* [@|] preserves dimension bases: an unstated slice inherits a named basis, a matching named basis
   succeeds (lazy or forced source), and a conflicting default-basis claim is refused. *)
let () =
  List.iter
    [ ("unstated", None, None); ("rgb", None, Some [ ("rgb", 3) ]) ]
    ~f:(fun (slice_kind, output_dims, output_axes) ->
      List.iter
        [ ("lazy", false); ("forced", true) ]
        ~f:(fun (state, force) ->
          let source =
            Tensor.term ~label:[ "named_source" ] ~batch_dims:[ 2 ] ~input_dims:[]
              ~output_axes:[ ("rgb", 3) ]
              ~grad_spec:Prohibit_grad ()
          in
          if force then ignore (Lazy.force source.Tensor.value.Ir.Tnode.dims);
          let slice =
            slice_of ~static_range:2 ~batch_dims:[] ~input_dims:[] ?output_dims ?output_axes source
          in
          let dims = Ir.Tnode.dims_array slice.Tensor.value in
          Stdio.printf "named, %s slice, %s source: slice dims [%s], shape %s\n" slice_kind state
            (fmt_dims dims)
            (Shape.to_string_hum slice.Tensor.shape)));
  let source =
    Tensor.term ~label:[ "named_source_conflict" ] ~batch_dims:[ 2 ] ~input_dims:[]
      ~output_axes:[ ("rgb", 3) ]
      ~grad_spec:Prohibit_grad ()
  in
  match slice_of ~static_range:2 ~batch_dims:[] ~input_dims:[] ~output_dims:[ 3 ] source with
  | _ -> Verdict.fail "default-basis slice of rgb-basis source unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      refused "named, default conflict" msg;
      Tensor.rewind_to_last_closure ()

(* A source whose output axis is a symbolic extent of maximum 6: an unstated [@|] slice inherits
   that symbolic axis and materializes at [6]. *)
let () =
  let t_ref = Shape.get_variable_ref "t" and s_ref = Shape.get_variable_ref "s" in
  let operand =
    Tensor.term ~label:[ "sym_operand" ] ~batch_dims:[] ~input_dims:[] ~grad_spec:Prohibit_grad ()
  in
  let source =
    NTDSL.O.einsum1 ~label:[ "sym_source" ] ~capture_dims:[ t_ref; s_ref ] "ts => t|->s" operand
  in
  let sym, _ = Ir.Indexing.get_static_symbol ~static_range:6 Ir.Indexing.Empty in
  Shape.set_dim t_ref 2;
  Shape.set_sym_dim s_ref sym;
  let source_dims = Ir.Tnode.dims_array source.Tensor.value in
  let slice = slice_of ~static_range:2 source in
  let dims = Ir.Tnode.dims_array slice.Tensor.value in
  p "symbolic: slice output row carries the supplied symbolic extent" (output_is_sym slice sym);
  Stdio.printf "symbolic: source dims [%s], slice dims [%s]\n" (fmt_dims source_dims)
    (fmt_dims dims)

(* A zero extent on the source's output row survives [@|], both default and named basis. *)
let () =
  List.iter
    [ ("default", Some [ 0 ], None); ("rgb", None, Some [ ("rgb", 0) ]) ]
    ~f:(fun (case, output_dims, output_axes) ->
      let source =
        Tensor.term ~label:[ "zero_source" ] ~batch_dims:[ 2 ] ?output_dims ?output_axes
          ~input_dims:[] ~grad_spec:Prohibit_grad ()
      in
      ignore (Lazy.force source.Tensor.value.Ir.Tnode.dims);
      let slice = slice_of ~static_range:2 source in
      let dims = Ir.Tnode.dims_array slice.Tensor.value in
      Stdio.printf "zero extent, %s: slice dims [%s], shape %s\n" case (fmt_dims dims)
        (Shape.to_string_hum slice.Tensor.shape))

(* A stated axis disagreeing with the source's rows is refused at construction. *)
let () =
  let mismatch ?batch_dims ?input_dims case ~output_dims =
    let source =
      Ocannl.Operation.range_of_shape ~label:[ "mismatch_source" ] ~batch_dims:[ 2 ]
        ~output_dims:[ 3; 4 ] ()
    in
    match slice_of ~static_range:2 ?batch_dims ?input_dims ~output_dims source with
    | _ -> Verdict.fail (case ^ ": a mismatched slice was unexpectedly built")
    | exception Row.Shape_error (msg, _) ->
        refused (case ^ ", at construction") msg;
        Tensor.rewind_to_last_closure ()
  in
  mismatch "split differently" ~batch_dims:[] ~output_dims:[ 9 ] ~input_dims:[ 4 ];
  mismatch "split as the source's" ~batch_dims:[] ~output_dims:[ 9; 4 ] ~input_dims:[];
  mismatch "two rows open" ~output_dims:[ 9 ]

(* A source tail axis still unresolved when the [@|] slice is built: [Batch_slice] equates the rows
   directly, so a later concrete size, a size stated on the slice, or a later symbolic extent all
   propagate cleanly. *)
let () =
  let late_source () =
    let t_ref = Shape.get_variable_ref "t" and s_ref = Shape.get_variable_ref "s" in
    let operand =
      Tensor.term ~label:[ "late_extent_operand" ] ~batch_dims:[] ~input_dims:[]
        ~grad_spec:Prohibit_grad ()
    in
    let source =
      NTDSL.O.einsum1 ~label:[ "late_extent_source" ] ~capture_dims:[ t_ref; s_ref ] "ts => t|->s"
        operand
    in
    Shape.set_dim t_ref 2;
    (source, s_ref)
  in
  let source1, s_ref1 = late_source () in
  let slice1 = slice_of ~static_range:2 source1 in
  Shape.set_dim s_ref1 4;
  Stdio.printf "late extent, source sized after the slice: slice dims [%s]\n"
    (fmt_dims (Ir.Tnode.dims_array slice1.Tensor.value));
  let source2, _ = late_source () in
  let slice2 = slice_of ~static_range:2 ~output_dims:[ 3 ] source2 in
  Stdio.printf "late extent, slice sizing source axis: source dims [%s], slice dims [%s]\n"
    (fmt_dims (Ir.Tnode.dims_array source2.Tensor.value))
    (fmt_dims (Ir.Tnode.dims_array slice2.Tensor.value));
  let source3, s_ref3 = late_source () in
  let slice3 = slice_of ~static_range:2 source3 in
  let sym, _ = Ir.Indexing.get_static_symbol ~static_range:6 Ir.Indexing.Empty in
  Shape.set_sym_dim s_ref3 sym;
  let dims3 = Ir.Tnode.dims_array slice3.Tensor.value in
  p
    "late extent, symbol supplied after the slice: slice output row carries the supplied symbolic \
     extent"
    (output_is_sym slice3 sym);
  Stdio.printf "late extent, symbol supplied after the slice: slice dims [%s]\n" (fmt_dims dims3)

(* A source output axis that is an expression over an unresolved extent -- affine, or a
   concatenation -- takes a stated [@|] slice size, settling the operand to [2; 3]. *)
let () =
  List.iter
    [ ("affine", "s, i => s|->2*i"); ("concatenated", "s, i => s|->2^i^1") ]
    ~f:(fun (case, spec) ->
      let s_ref = Shape.get_variable_ref "s" in
      let operand =
        Tensor.term ~label:[ "composite_operand" ] ~batch_dims:[] ~input_dims:[]
          ~grad_spec:Prohibit_grad ()
      in
      let source =
        NTDSL.O.einsum1 ~label:[ "composite_source" ] ~capture_dims:[ s_ref ] spec operand
      in
      Shape.set_dim s_ref 2;
      let slice =
        slice_of ~static_range:2 ~batch_dims:[] ~input_dims:[] ~output_dims:[ 6 ] source
      in
      let dims = Ir.Tnode.dims_array slice.Tensor.value in
      let operand_dims = Ir.Tnode.dims_array operand.Tensor.value in
      Stdio.printf "composite tail, %s: operand dims [%s], slice dims [%s]\n" case
        (fmt_dims operand_dims) (fmt_dims dims))
