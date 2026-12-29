(* The online-softmax attention rewrite (gh-ocannl-483); the contract is in the interface. *)

open Base
module LL = Low_level
module Tn = Tnode
module Idx = Indexing
open Lowered_nests
open Rewrite_kit
open Online_softmax_core

let gate = Gate.make (fun () -> Utils.get_global_flag ~default:false ~arg_name:"online_softmax")
let set_enabled b = Gate.set gate b
let enabled () = Gate.enabled gate

(* {1 Emitting the online normalizer} *)

let emit_normalizer (nz : normalizer) : LL.t =
  let open LL in
  let m_st = scalar_node ~label:"online_max" ~like:nz.m (state_prec nz.m) in
  let l_st = scalar_node ~label:"online_sum" ~like:nz.l (state_prec nz.l) in
  let x_st = scalar_node ~label:"online_score" ~like:nz.x (state_prec nz.x) in
  let m = carried m_st (Constant Float.neg_infinity) in
  let l = carried l_st (Constant 0.) in
  let x = get_scope x_st in
  let binop op a b = apply_op (Ops.Binop op) [| a; b |] in
  let exp_ a = apply_op (Ops.Unop Ops.Exp) [| a |] in
  let m_prev = Get_local m.prev and m_next = Get_local m.next and l_prev = Get_local l.prev in
  (* No comparison in the update: a masked score is [-inf], and the arithmetic is arranged so that
     [-inf] never meets itself. The rescaling reads both maxima FLOORED at the format's lowest
     finite value. While a row's prefix is entirely masked the floored max is that value on both
     sides, so the rescale factor is [exp 0 = 1] against a zero normalizer and each masked score
     contributes [exp (-inf - lowest) = 0]; the first live score [x] rescales the empty prefix by
     [exp (lowest - x) = 0] and contributes [exp 0 = 1]; a score exactly at the lowest finite value
     is what the composed form makes of it, a finite maximum contributing [exp 0] per occurrence. A
     NaN score reaches [exp (nan - m')] and poisons the normalizer, and the poison rides every later
     step ([nan * alpha + p]), as in the composed form. Having no [-inf] comparison in the update
     leaves a C compiler's finite-math licence ([cc_backend_fast_math], on in the same [approximate]
     profile) nothing to fold that a finite result depends on. *)
  let m_prec = state_prec nz.m in
  let m_floor_prev = floor_at m_prec m_prev and m_floor_next = floor_at m_prec m_next in
  let l_next =
    binop Ops.Add
      (binop Ops.Mul l_prev (exp_ (binop Ops.Sub m_floor_prev m_floor_next)))
      (exp_ (binop Ops.Sub (Get_local x) m_floor_next))
  in
  (* The stored trajectory: the composed form's normalizer for a row whose max is still [-inf] is
     NaN (a sum of [exp (-inf - -inf)]). This is the recurrence's one comparison against [-inf], and
     it decides only what a row with no live score yet stores; a row's final write has a finite max
     and takes [l'] whatever a finite-math licence makes of the test. (Not the exact [l' + (m' -
     m')]: the simplifier reassociates it into [(l' + m') - m'], which cancels catastrophically --
     gh-ocannl-998.) *)
  let l_stored =
    apply_op (Ops.Ternop Ops.Where)
      [|
        Binop (Ops.Cmpeq, (m_next, m_prec), (Constant Float.neg_infinity, m_prec));
        Constant Float.nan;
        Get_local l.next;
      |]
  in
  let body =
    unflat_lines
      [
        Declare_local { id = x; needs_init = false };
        Set_local (x, Get (nz.x, nz.x_idcs));
        Set_local (m.next, binop Ops.Max m_prev (Get_local x));
        Set_local (l.next, l_next);
        Set { tn = nz.m; idcs = nz.m_idcs; llsc = m_next; debug = "" };
        Set { tn = nz.l; idcs = nz.l_idcs; llsc = l_stored; debug = "" };
      ]
  in
  wrap nz.rows
    (Scan_loop
       {
         index = nz.t.index;
         from_ = nz.t.from_;
         to_ = nz.t.to_;
         direction = Forward;
         carried = [ m; l ];
         body;
       })

(* {1 Hoisting the probabilities}

   A reduction [o[.., e] += w[rows, t] * v[..]] consuming the normalized probabilities reads each
   cell of [w] once per iteration of the loops [w] does not index -- the value width of the
   attention -- which is exactly the multiplicity that materializes [w] as a [seq^2] buffer. Moving
   those loops innermost and reading [w] once into a local ahead of them leaves the per-cell
   summation orders untouched (every hoisted-over loop indexes the target, so it reduces nothing)
   while [w] is read once per cell: the whole probability chain then inlines into that one read. *)

(* Whether [tn] is defined elementwise from one of the [ls], through elementwise nests only. *)
let normalized r ~ls tn =
  let visited = Hash_set.create (module Tn) in
  let rec go tn =
    (not (Hash_set.mem visited tn))
    &&
    (Hash_set.add visited tn;
     match definition r tn with
     | None -> false
     | Some (pos, _) ->
         let reads = reads_at r pos in
         List.exists ls ~f:(Set.mem reads) || Set.exists reads ~f:go)
  in
  go tn

let hoist r ~ls (n : nest) : LL.t option =
  let* w, wi, v, vi, w_first =
    match reduction n with
    | Some (Ops.Add, LL.Binop (Ops.Mul, (LL.Get (w, wi), _), (LL.Get (v, vi), _))) ->
        if normalized r ~ls w then Some (w, wi, v, vi, true)
        else if normalized r ~ls v then Some (v, vi, w, wi, false)
        else None
    | _ -> None
  in
  let outer, inner = List.partition_tf n.loops ~f:(fun lp -> mentions lp.index wi) in
  let plain_loops idcs =
    Idx.Index_vec.for_all idcs ~f:(function
      | Idx.Iterator s -> is_loop n s
      | Idx.Fixed_idx _ -> true
      | _ -> false)
  in
  (* Sound when the moved loops address distinct cells: every inner loop occurs in the target's
     indices as a PLAIN iterator ([mentions] never looks inside an affine index), so for fixed outer
     values two inner-loop tuples that differ in any symbol differ in that symbol's plain entry, and
     no two contributions moved past each other land in one cell. A loop that reaches the target
     only through an affine index, [o[i + j]], counts as inner and fails this test -- it would fold
     distinct pairs onto one cell and reorder their sum. The moved loops must not be reduction loops
     either, which the same test says: a loop absent from the target reduces. *)
  let sound =
    (not (List.is_empty inner))
    && plain_loops wi && plain_loops vi
    && List.for_all inner ~f:(fun lp -> lp.from_ <= lp.to_ && mentions lp.index n.idcs)
  in
  let* () = Option.some_if sound () in
  let p_st = scalar_node ~label:"probability" ~like:w (Lazy.force w.Tn.storage_prec) in
  let p = LL.get_scope p_st in
  let product =
    let w' = LL.Get_local p and v' = LL.Get (v, vi) in
    LL.apply_op (Ops.Binop Ops.Mul) (if w_first then [| w'; v' |] else [| v'; w' |])
  in
  let accumulate =
    LL.Set
      {
        tn = n.tn;
        idcs = n.idcs;
        llsc = LL.apply_op (Ops.Binop Ops.Add) [| LL.Get (n.tn, n.idcs); product |];
        debug = "";
      }
  in
  Some
    (wrap outer
       (LL.unflat_lines
          [
            LL.Declare_local { id = p; needs_init = false };
            LL.Set_local (p, LL.Get (w, wi));
            wrap inner accumulate;
          ]))

(* {1 The gates of the other two shapes, and their markers} *)

let backward_gate =
  Gate.make (fun () -> Utils.get_global_flag ~default:false ~arg_name:"online_softmax_backward")

let set_backward_enabled b = Gate.set backward_gate b
let backward_enabled () = Gate.enabled backward_gate

(* Minting the marker IS the license, so the only public way to it runs under the gate: the rewrite
   below mints it only there too. *)
let dprob_local ~like prec =
  if not (backward_enabled ()) then
    invalid_arg
      "Online_softmax.dprob_local: the fused backward's dp local is minted only under \
       online_softmax_backward, the gate that licenses reassociating its reduction";
  Online_softmax_backward.mint_dprob ~like prec

let reassociable_local = Online_softmax_backward.reassociable_local
let block_override : int option ref = ref None
let set_block b = block_override := b

let block ?(auto_block = 0) () =
  let size =
    match !block_override with
    | Some b -> b
    | None -> (
        let raw =
          String.strip (Utils.get_global_arg ~default:"0" ~arg_name:"online_softmax_block")
        in
        if String.equal (String.lowercase raw) "auto" then auto_block
        else
          match Int.of_string_opt raw with
          | Some b -> b
          | None ->
              raise
                (Utils.Invalid_config_value
                   {
                     key = "online_softmax_block";
                     value = raw;
                     expected = "auto or a nonnegative integer";
                   }))
  in
  if size < 0 then invalid_arg "online_softmax_block: expected auto or a nonnegative integer";
  size

let fold_tile_role = Online_softmax_fold.fold_tile_role

let retained () =
  Minted.retained ()
  + Online_softmax_backward.retained_markers ()
  + Online_softmax_fold.retained_markers ()

(* {1 The pass} *)

type intent_root = Online_softmax_core.root =
  | Declared of Tnode.provenance
  | Slice_parent
  | Observable
  | Reader of int

type intent_root_fn = Online_softmax_core.intent_root_fn

let intent_root_of_placements = intent_root_of_placements

let rewrite ?(intent_root = intent_root_of_placements Tnode.Placements.empty) ?(auto_block = 0)
    (llc : LL.t) : LL.t =
  let r = routine_of llc in
  let normalizers = List.filter_map (List.range 0 (Array.length r.stmts)) ~f:(find_normalizer r) in
  if List.is_empty normalizers then llc
  else
    let stmts = Array.copy r.stmts in
    let block = block ~auto_block () in
    let can_apply ~consumed ~protected ~edits ~keeps =
      (not (List.exists edits ~f:(fun pos -> Set.mem consumed pos || Set.mem protected pos)))
      && not (List.exists keeps ~f:(Set.mem consumed))
    in
    (* A shape miss can still use the two-pass form. An observation refusal keeps the composed
       region and withholds its anchor from the backward fusion and hoist. *)
    let folded, protected, active =
      List.fold normalizers
        ~init:(Set.empty (module Int), Set.empty (module Int), [])
        ~f:(fun (consumed, protected, active) nz ->
          let fold =
            let* () = Option.some_if (block > 0) () in
            let* m = Online_softmax_fold.find_fold r nz ~block in
            Online_softmax_fold.build_fold ~intent_root r m
          in
          match fold with
          | Some (Error root) ->
              report_refusal ~rewrite:"block fold" root;
              (consumed, protected, active)
          | Some (Ok f) when can_apply ~consumed ~protected ~edits:f.f_consumed ~keeps:f.f_kept ->
              List.iter f.f_consumed ~f:(fun pos -> stmts.(pos) <- LL.Noop);
              stmts.(f.f_at) <- f.f_code;
              ( Set.union consumed (Set.of_list (module Int) f.f_consumed),
                Set.union protected (Set.of_list (module Int) f.f_kept),
                nz :: active )
          | _ ->
              let two_pass_edits = [ nz.a_init; nz.a; nz.c_init; nz.c ] in
              if can_apply ~consumed ~protected ~edits:two_pass_edits ~keeps:[] then (
                stmts.(nz.a_init) <- LL.Noop;
                stmts.(nz.c_init) <- LL.Noop;
                stmts.(nz.c) <- LL.Noop;
                stmts.(nz.a) <- emit_normalizer nz;
                ( Set.union consumed (Set.of_list (module Int) two_pass_edits),
                  protected,
                  nz :: active ))
              else (consumed, protected, active))
    in
    let normalizers = List.rev active in
    (* The fused backward consumes its nests before the hoist sees them: B reads the probabilities
       and would otherwise be hoisted in place. Two attention blocks never share a nest, but a match
       overlapping an earlier one's edits or retained producers is dropped rather than trusted. *)
    let consumed, protected =
      if not (backward_enabled ()) then (folded, protected)
      else
        List.fold normalizers ~init:(folded, protected) ~f:(fun (consumed, protected) nz ->
            let fused =
              let* b = Online_softmax_backward.find_backward ~intent_root r nz in
              let* code = Online_softmax_backward.emit_backward r b in
              Some (b, code)
            in
            match fused with
            | Some (b, code) when can_apply ~consumed ~protected ~edits:b.consumed ~keeps:b.kept ->
                List.iter b.consumed ~f:(fun pos -> stmts.(pos) <- LL.Noop);
                stmts.(b.emit) <- code;
                ( Set.union consumed (Set.of_list (module Int) b.consumed),
                  Set.union protected (Set.of_list (module Int) b.kept) )
            | _ -> (consumed, protected))
    in
    let ls = List.map normalizers ~f:(fun nz -> nz.l) in
    Array.iteri r.nests ~f:(fun pos -> function
      | Some n
        when (not (Set.mem consumed pos))
             && (not (Set.mem protected pos))
             && not (List.exists normalizers ~f:(fun nz -> pos = nz.a || pos = nz.c)) -> (
          match hoist r ~ls n with Some replacement -> stmts.(pos) <- replacement | None -> ())
      | _ -> ());
    LL.unflat_lines (Array.to_list stmts)
