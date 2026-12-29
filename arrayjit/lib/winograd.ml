(* The Winograd F(2x2, 3x3) convolution rewrite (gh-ocannl-505); the contract is in the
   interface. *)

open Base
module LL = Low_level
module Tn = Tnode
module Idx = Indexing
open Lowered_nests
open Rewrite_kit

let gate = Gate.make (fun () -> Utils.get_global_flag ~default:false ~arg_name:"winograd_conv")
let set_enabled b = Gate.set gate b
let enabled () = Gate.enabled gate

(* {1 The transform matrices}

   Lavin and Gray's F(2, 3), in the correlation orientation OCANNL's convolutions lower to ([y.(o) =
   sum_k x.(o + k) * w.(k)]): [y = a_t ((g w) * (b_t x))] elementwise in the middle. Every
   coefficient is dyadic, so the kernel transform scales exactly. *)

let b_t =
  [| [| 1.; 0.; -1.; 0. |]; [| 0.; 1.; 1.; 0. |]; [| 0.; -1.; 1.; 0. |]; [| 0.; 1.; 0.; -1. |] |]

let g = [| [| 1.; 0.; 0. |]; [| 0.5; 0.5; 0.5 |]; [| 0.5; -0.5; 0.5 |]; [| 0.; 0.; 1. |] |]
let a_t = [| [| 1.; 1.; 1.; 0. |]; [| 0.; 1.; -1.; -1. |] |]

(* {1 Minted nodes}

   The transformed kernel [U], and one tile's transformed input [V] and per-position products [M],
   are private to the rewrite and live in a namespace of their own. [U] is [Never_virtual]: whether
   it is routine scratch or a buffer is the placements' call. The tile nodes are never buffers
   ([order]). *)

type order = Tile_scratch | Registers [@@deriving sexp_of, equal]

let provenance = Tn.Site "505:winograd-transform"

(* The key is the whole site -- the matched statement's nodes and index maps, its loop domains --
   plus the role, so two statements that differ in any of those never share a buffer; the nest's
   loop symbols, which every lowering mints afresh, enter it by their position in the nest
   (alpha-normalized). The storage enters it as well: the two orders shape one site's tile nodes
   differently. *)
module Minted = Minted.Make (struct
  let own_namespace = "winograd"

  module Key = String
end)

let reset = Minted.reset

(* The identities this module minted, by role: the membership is the marker, which no public field
   of a node can forge. Keyed by the node, so it lasts as long as the node. *)
let roles : [ `Kernel | `Input | `Product ] Tn.Weak_table.t = Tn.Weak_table.create 16
let minted_role (tn : Tn.t) = Tn.Weak_table.find_opt roles tn
let retained () = Minted.retained () + Tn.live_entries roles

let mint ~site_key ~role ~storage ~(like : Tn.t) prec dims =
  let role_label =
    match role with `Kernel -> "wino_u" | `Input -> "wino_v" | `Product -> "wino_m"
  in
  let tn =
    Minted.mint
      ~kind:(Minted { role = storage; by = provenance })
      ~like
      ~key:
        (String.concat ~sep:"|"
           [ role_label; Sexp.to_string (Tn.sexp_of_minted_role storage); site_key ])
      ~label:role_label
      ~dims:(lazy dims)
      prec
  in
  Tn.Weak_table.replace roles tn role;
  tn

(* {1 Recognition}

   Every [Accum_op] lowers to one top-level nest: serial loops from the outside in and a single
   [Set] at the bottom. The conv's nest is [d[..] := d[..] + a[..] * b[..]] (either operand order,
   or the [FMA] form), where [a] reads the input at two axes [o + k] -- an output iterator plus a
   window iterator -- and [b] reads the kernel at the window iterators. *)

(* Every loop of a site starts at 0 with a positive, representable extent [to_ + 1]; an unchecked
   [to_ + 1] at [to_ = max_int] wraps to [min_int] and would mint negative-dimension buffers. *)
let loop_extent (l : loop) = if l.from_ <> 0 then None else Idx.Checked.Int.add ~lo:0 l.to_ 1

(* One spatial axis of the conv: the output iterator [o] (extent [n_o]), the window iterator [k]
   (which the kernel reads plainly), and the axis of [a] reading [o + k]. *)
type conv_axis = { o : Idx.symbol; n_o : int; k : Idx.symbol; a_axis : int }

type site = {
  loops : loop list;
  extents : (Idx.symbol * int) list;  (** Each loop's {!loop_extent}, in the order of [loops]. *)
  d : Tn.t;
  di : Idx.Index_vec.t;
  a : Tn.t;
  ai : Idx.Index_vec.t;
  b : Tn.t;
  bi : Idx.Index_vec.t;
  prec : Ops.prec;
  h : conv_axis;
  w : conv_axis;
  batch : Idx.symbol list;  (** The loops of [d] and [a] alone, outermost first. *)
  oc : Idx.symbol;
  ic : Idx.symbol;
  rebuild : (Idx.Index_vec.t -> Idx.Index_vec.t option) -> LL.scalar_t option;
      (** The statement's right-hand side with every index map passed through the substitution: the
          direct form, for the remainder strips. *)
  key : string;
}

(* The product's reads, with how to rebuild the whole right-hand side under an index substitution.
   [rhs] must be [d + x * y] (either order of the addition) or [fma(x, y, d)]. *)
let match_rhs ~d ~di (llsc : LL.scalar_t) =
  let is_d = function
    | LL.Get (tn, idcs), _ -> Tn.equal tn d && Idx.Index_vec.equal idcs di
    | _ -> false
  in
  let get = function LL.Get (tn, idcs), _ -> Some (tn, idcs) | _ -> None in
  let regen (sc, prec) f =
    match sc with
    | LL.Get (tn, idcs) -> Option.map (f idcs) ~f:(fun idcs -> (LL.Get (tn, idcs), prec))
    | _ -> assert false
  in
  match llsc with
  | LL.Binop (Ops.Add, dd, (LL.Binop (Ops.Mul, x, y), pm)) when is_d dd ->
      let* x' = get x in
      let* y' = get y in
      Some
        ( x',
          y',
          fun f ->
            let* dd = regen dd f in
            let* x = regen x f in
            let* y = regen y f in
            Some (LL.Binop (Ops.Add, dd, (LL.Binop (Ops.Mul, x, y), pm))) )
  | LL.Binop (Ops.Add, (LL.Binop (Ops.Mul, x, y), pm), dd) when is_d dd ->
      let* x' = get x in
      let* y' = get y in
      Some
        ( x',
          y',
          fun f ->
            let* x = regen x f in
            let* y = regen y f in
            let* dd = regen dd f in
            Some (LL.Binop (Ops.Add, (LL.Binop (Ops.Mul, x, y), pm), dd)) )
  | LL.Ternop (Ops.FMA, x, y, dd) when is_d dd ->
      let* x' = get x in
      let* y' = get y in
      Some
        ( x',
          y',
          fun f ->
            let* x = regen x f in
            let* y = regen y f in
            let* dd = regen dd f in
            Some (LL.Ternop (Ops.FMA, x, y, dd)) )
  | _ -> None

(* How many axes read [s], affinely or plainly. *)
let occurrences s (idcs : Idx.Index_vec.t) =
  Idx.Index_vec.count idcs ~f:(Idx.axis_index_mentions_symbol s)

let plain_at s (idcs : Idx.Index_vec.t) =
  Idx.Index_vec.find_mapi idcs ~f:(fun i -> function
    | Idx.Iterator s' when Idx.equal_symbol s s' -> Some i
    | _ -> None)

let find_site (stmt : LL.t) : site option =
  let* (n : nest) = nest_of stmt in
  let loops = n.loops and d = n.tn and di = n.idcs in
  let* extents =
    List.map loops ~f:(fun l -> Option.map (loop_extent l) ~f:(fun n -> (l.index, n))) |> Option.all
  in
  let* (a0, ai0), (b0, bi0), rebuild = match_rhs ~d ~di n.llsc in
  let loop_syms = List.map loops ~f:(fun l -> l.index) in
  let extent s = List.Assoc.find extents s ~equal:Idx.equal_symbol in
  (* The conv components of an index map: axes [o + k] with unit coefficients and offset 0. *)
  let conv_components idcs =
    Idx.Index_vec.to_list idcs
    |> List.filter_mapi ~f:(fun i -> function
      | Idx.Affine { symbols = [ (1, s1); (1, s2) ]; offset = 0 } -> Some (i, s1, s2)
      | _ -> None)
  in
  (* [a] is the operand with the two conv components; [b] has none. *)
  let* (a, ai), (b, bi) =
    match (conv_components ai0, conv_components bi0) with
    | [ _; _ ], [] -> Some ((a0, ai0), (b0, bi0))
    | [], [ _; _ ] -> Some ((b0, bi0), (a0, ai0))
    | _ -> None
  in
  let all_plain idcs ~except =
    Idx.Index_vec.for_alli idcs ~f:(fun i -> function
      | Idx.Iterator _ | Idx.Fixed_idx _ -> true
      | _ -> List.mem except i ~equal:Int.equal)
  in
  let d_iters =
    Idx.Index_vec.to_list di |> List.filter_map ~f:(function Idx.Iterator s -> Some s | _ -> None)
  in
  let is_out s = List.mem d_iters s ~equal:Idx.equal_symbol in
  let axis_of (i, s1, s2) =
    (* Which of the pair is the output iterator: the one [d] reads. *)
    let* o, k =
      match (is_out s1, is_out s2) with
      | true, false -> Some (s1, s2)
      | false, true -> Some (s2, s1)
      | _ -> None
    in
    let* _ = plain_at k bi in
    let* n_o = extent o in
    let* n_k = extent k in
    if n_k = 3 && n_o >= 2 then Some { o; n_o; k; a_axis = i } else None
  in
  let* h, w =
    match conv_components ai with
    | [ c1; c2 ] ->
        let* h = axis_of c1 in
        let* w = axis_of c2 in
        Some (h, w)
    | _ -> None
  in
  let specials = [ h.o; h.k; w.o; w.k ] in
  let is_special s = List.mem specials s ~equal:Idx.equal_symbol in
  (* Separability: each special symbol occurs exactly where the transform assumes and nowhere else
     -- an output iterator once in [d] (plainly) and once in [a] (its conv axis), a window iterator
     once in [a] (its conv axis) and once in [b] (plainly). *)
  let separable =
    List.for_all [ h; w ] ~f:(fun cx ->
        occurrences cx.o di = 1
        && Option.is_some (plain_at cx.o di)
        && occurrences cx.o ai = 1
        && occurrences cx.o bi = 0
        && occurrences cx.k di = 0
        && occurrences cx.k ai = 1
        && occurrences cx.k bi = 1)
    && (not (Idx.equal_symbol h.o w.o))
    && not (Idx.equal_symbol h.k w.k)
  in
  (* The non-special symbols the three maps read, with the role their occurrences give them. *)
  let others idcs =
    Idx.Index_vec.to_list idcs
    |> List.filter_map ~f:(function Idx.Iterator s when not (is_special s) -> Some s | _ -> None)
  in
  let d_o = others di and a_o = others ai and b_o = others bi in
  let mem l s = List.mem l s ~equal:Idx.equal_symbol in
  let roles_ok () =
    (* Every nest loop other than the specials is the output channel (in [d] and [b]), the reduction
       channel (in [a] and [b]) or a batch axis (in [d] and [a]); every symbol occurs at most once
       per map; and a symbol not bound by the nest (a static index) never enters [b]. *)
    let no_dups l = not (List.contains_dup l ~compare:Idx.compare_symbol) in
    no_dups d_o && no_dups a_o && no_dups b_o
    && List.for_all b_o ~f:(is_loop n)
    && List.for_all loop_syms ~f:(fun s ->
        is_special s
        || (mem d_o s && mem b_o s && not (mem a_o s))
        || (mem a_o s && mem b_o s && not (mem d_o s))
        || (mem d_o s && mem a_o s && not (mem b_o s)))
  in
  let channel ~in1 ~in2 ~out =
    List.filter loop_syms ~f:(fun s -> mem in1 s && mem in2 s && not (mem out s))
  in
  let* ic = match channel ~in1:a_o ~in2:b_o ~out:d_o with [ ic ] -> Some ic | _ -> None in
  let* oc = match channel ~in1:d_o ~in2:b_o ~out:a_o with [ oc ] -> Some oc | _ -> None in
  let batch = channel ~in1:d_o ~in2:a_o ~out:b_o in
  let all_mentioned = List.for_all loop_syms ~f:(fun s -> is_special s || mem d_o s || mem a_o s) in
  let f32 (tn : Tn.t) = Ops.equal_prec (Lazy.force tn.Tn.storage_prec) Ops.single in
  if
    (not (Tn.equal a d))
    && (not (Tn.equal b d))
    && (not (Tn.equal a b))
    && separable && all_plain di ~except:[] && all_plain bi ~except:[]
    && all_plain ai ~except:[ h.a_axis; w.a_axis ]
    && roles_ok () && all_mentioned && f32 d && f32 a && f32 b
  then
    let prec = Ops.single in
    let key =
      (* Loop symbol [i] of the nest becomes [Symbol (-1 - i)], which no lowering mints; a symbol
         the nest does not bind (a static index) stays itself, as it is stable across lowerings. *)
      let canon sym =
        match List.findi loop_syms ~f:(fun _ s -> Idx.equal_symbol s sym) with
        | Some (i, _) -> Idx.Symbol (-1 - i)
        | None -> sym
      in
      let canon_idx = Idx.Index_vec.map ~f:(Idx.rename_symbols ~f:canon) in
      Sexp.to_string
        ([%sexp_of:
           int * Idx.Index_vec.t * int * Idx.Index_vec.t * int * Idx.Index_vec.t * int list]
           ( d.Tn.uid,
             canon_idx di,
             a.Tn.uid,
             canon_idx ai,
             b.Tn.uid,
             canon_idx bi,
             List.map loops ~f:(fun l -> l.to_) ))
    in
    Some { loops; extents; d; di; a; ai; b; bi; prec; h; w; batch; oc; ic; rebuild; key }
  else None

(* {1 Emission} *)

let subst_idx (m : (Idx.symbol * Idx.axis_index) list) (idcs : Idx.Index_vec.t) :
    Idx.Index_vec.t option =
  let sub = List.Assoc.find m ~equal:Idx.equal_symbol in
  Idx.Index_vec.to_list idcs
  |> List.map ~f:(Idx.subst_affine sub)
  |> Option.all
  |> Option.map ~f:Idx.Index_vec.of_list

module For_testing = struct
  let subst_idx = subst_idx

  let subst_idx_hook :
      ((Idx.symbol * Idx.axis_index) list -> Idx.Index_vec.t -> Idx.Index_vec.t option) option
      Stdlib.Domain.DLS.key =
    Stdlib.Domain.DLS.new_key (fun () -> None)

  let with_subst_idx_hook hook ~f =
    let prior = Stdlib.Domain.DLS.get subst_idx_hook in
    Stdlib.Domain.DLS.set subst_idx_hook (Some hook);
    Exn.protect ~f ~finally:(fun () -> Stdlib.Domain.DLS.set subst_idx_hook prior)
end

(* A linear combination of reads with constant coefficients, zero terms dropped, as a left-nested
   chain of additions and subtractions at the site's precision. *)
let lin_comb prec (terms : (float * LL.scalar_t) list) : LL.scalar_t =
  let terms = List.filter terms ~f:(fun (c, _) -> not (Float.equal c 0.)) in
  let scaled c x =
    if Float.equal c 1. then x else LL.Binop (Ops.Mul, (LL.Constant c, prec), (x, prec))
  in
  (* Lead with a positive term where there is one, so no negation is emitted. *)
  let terms =
    match List.partition_tf terms ~f:(fun (c, _) -> Float.(c > 0.)) with
    | p :: ps, ns -> (p :: ps) @ ns
    | [], ns -> ns
  in
  match terms with
  | [] -> LL.Constant 0.
  | (c, x) :: rest ->
      List.fold rest ~init:(scaled c x) ~f:(fun acc (c, x) ->
          if Float.(c < 0.) then LL.Binop (Ops.Sub, (acc, prec), (scaled (Float.neg c) x, prec))
          else LL.Binop (Ops.Add, (acc, prec), (scaled c x, prec)))

let seq_of = LL.unflat_lines
let loop_over index n : loop = { index; from_ = 0; to_ = n - 1 }

let rewrite_site ~order (s : site) : LL.t option =
  let subst_idx =
    Option.value (Stdlib.Domain.DLS.get For_testing.subst_idx_hook) ~default:subst_idx
  in
  let p = s.prec in
  let ext sym = List.Assoc.find_exn s.extents sym ~equal:Idx.equal_symbol in
  let nth = s.h.n_o / 2 and ntw = s.w.n_o / 2 in
  let n_ic = ext s.ic and n_oc = ext s.oc in
  let points = List.cartesian_product (List.range 0 4) (List.range 0 4) in
  let n_points = List.length points in
  (* Every nest binds fresh symbols: a symbol bound by two sibling loops makes the routine
     uncacheable. [fresh axes] maps each original symbol of [axes] to a new one. *)
  let fresh axes = List.map axes ~f:(fun sym -> (sym, Idx.get_symbol ())) in
  let iterators = List.map ~f:(fun (o, n) -> (o, Idx.Iterator n)) in
  let fix i = Idx.Fixed_idx i in
  let idx = Idx.Index_vec.of_list in
  let set tn idcs llsc = LL.Set { tn; idcs; llsc; debug = "" } in
  let get tn idcs = LL.Get (tn, idcs) in
  let add x y = LL.Binop (Ops.Add, (x, p), (y, p)) in
  let mul x y = LL.Binop (Ops.Mul, (x, p), (y, p)) in
  (* 1. The kernel transform [U = G w G^T], per reduction and output channel. The output channel is
     the minor axis: the innermost contraction loop of one order and the lanes of the other. *)
  let u_idx ~ic ~point ~oc = idx [ ic; point; oc ] in
  let* mk_kernel =
    let ic = Idx.get_symbol () and oc = Idx.get_symbol () in
    let sub = iterators [ (s.ic, ic); (s.oc, oc) ] in
    let* entries =
      List.mapi points ~f:(fun point (xi, nu) ->
          let* terms =
            List.cartesian_product (List.range 0 3) (List.range 0 3)
            |> List.map ~f:(fun (i, j) ->
                let* idcs = subst_idx ((s.h.k, fix i) :: (s.w.k, fix j) :: sub) s.bi in
                Some (g.(xi).(i) *. g.(nu).(j), get s.b idcs))
            |> Option.all
          in
          Some
            (u_idx ~ic:(Idx.Iterator ic) ~point:(fix point) ~oc:(Idx.Iterator oc), lin_comb p terms))
      |> Option.all
    in
    Some
      (fun u ->
        wrap
          [ loop_over ic n_ic; loop_over oc n_oc ]
          (seq_of (List.map entries ~f:(fun (uidx, rhs) -> set u uidx rhs))))
  in
  (* 2. The tile nest: each 2x2 output tile start to finish, so nothing transformed outlives its
     tile. [at cx off] is the coordinate [2 t + off] of a tile's axis. *)
  let batch = fresh s.batch in
  let th = Idx.get_symbol () and tw = Idx.get_symbol () in
  let at_h off = Idx.affine ~symbols:[ (2, th) ] ~offset:off in
  let at_w off = Idx.affine ~symbols:[ (2, tw) ] ~offset:off in
  let batch_loops = List.map batch ~f:(fun (sym, n) -> loop_over n (ext sym)) in
  let tile_loops = [ loop_over th nth; loop_over tw ntw ] in
  (* The input transform [V = B^T x B] of the 4x4 input tile at [(2 th, 2 tw)], per position. *)
  let input_transform ic =
    let sub = iterators ((s.ic, ic) :: batch) in
    List.map points ~f:(fun (xi, nu) ->
        let* terms =
          List.map points ~f:(fun (i, j) ->
              let* idcs = subst_idx sub s.ai in
              let idcs =
                Idx.Index_vec.mapi idcs ~f:(fun ax idx ->
                    if ax = s.h.a_axis then at_h i else if ax = s.w.a_axis then at_w j else idx)
              in
              Some (b_t.(xi).(i) *. b_t.(nu).(j), get s.a idcs))
          |> Option.all
        in
        Some (lin_comb p terms))
    |> Option.all
  in
  (* The inverse transform [Y = A^T M A] into the 2x2 output tile, accumulated into [d] so its prior
     contents (the zeroing ahead of the nest, or anything else) keep their meaning. *)
  let output_transform oc =
    let sub = iterators ((s.oc, oc) :: batch) in
    let* cells =
      List.cartesian_product (List.range 0 2) (List.range 0 2)
      |> List.map ~f:(fun (al, be) ->
          let* di = subst_idx ((s.h.o, at_h al) :: (s.w.o, at_w be) :: sub) s.di in
          Some (di, List.map points ~f:(fun (xi, nu) -> a_t.(al).(xi) *. a_t.(be).(nu))))
      |> Option.all
    in
    Some
      (fun products ->
        seq_of
          (List.map cells ~f:(fun (di, coeffs) ->
               set s.d di (add (get s.d di) (lin_comb p (List.zip_exn coeffs products))))))
  in
  let mint = mint ~site_key:s.key in
  let* mk_tiles =
    match order with
    | Tile_scratch ->
        (* Every loop inside a tile runs over channels, which a C compiler vectorizes without
           reassociating; [ic] outside the positions keeps successive updates of a cell apart. *)
        let v_ic = Idx.get_symbol () and ic = Idx.get_symbol () in
        let point = Idx.get_symbol () and oc = Idx.get_symbol () and y_oc = Idx.get_symbol () in
        let* inputs = input_transform v_ic in
        let* output = output_transform y_oc in
        Some
          (fun u ->
            let scratch ~role ~like n =
              mint ~role ~storage:Minted_local ~like p [| n_points; n |]
            in
            let v = scratch ~role:`Input ~like:s.a n_ic in
            let m = scratch ~role:`Product ~like:s.d n_oc in
            let mi = idx [ Idx.Iterator point; Idx.Iterator oc ] in
            wrap (batch_loops @ tile_loops)
              (seq_of
                 [
                   (* Redundant for the values, but the per-position writes cover [V] only together,
                      and cc gives a pool chunk its own copy only behind a single covering write. *)
                   LL.Zero_out v;
                   wrap
                     [ loop_over v_ic n_ic ]
                     (seq_of
                        (List.mapi inputs ~f:(fun point rhs ->
                             set v (idx [ fix point; Idx.Iterator v_ic ]) rhs)));
                   LL.Zero_out m;
                   wrap
                     [ loop_over ic n_ic; loop_over point n_points; loop_over oc n_oc ]
                     (set m mi
                        (add (get m mi)
                           (mul
                              (get v (idx [ Idx.Iterator point; Idx.Iterator ic ]))
                              (get u
                                 (u_idx ~ic:(Idx.Iterator ic) ~point:(Idx.Iterator point)
                                    ~oc:(Idx.Iterator oc))))));
                   wrap
                     [ loop_over y_oc n_oc ]
                     (output
                        (List.init n_points ~f:(fun point ->
                             get m (idx [ fix point; Idx.Iterator y_oc ]))));
                 ]))
    | Registers ->
        (* The output channel goes outside the tile loops: beside the batch it is the only loop [d]
           is written at plainly, hence the only one the GPU annotators spread over threads. *)
        let ic = Idx.get_symbol () and oc = Idx.get_symbol () in
        let* inputs = input_transform ic in
        let* output = output_transform oc in
        Some
          (fun u ->
            let locals ~role ~like =
              let tn = mint ~role ~storage:Minted_virtual ~like p [| 1 |] in
              List.map points ~f:(fun _ -> LL.get_scope tn)
            in
            let v = locals ~role:`Input ~like:s.a in
            let m = locals ~role:`Product ~like:s.d in
            let bind id value =
              [ LL.Declare_local { id; needs_init = false }; LL.Set_local (id, value) ]
            in
            let accumulate point (m, v) =
              let u =
                get u (u_idx ~ic:(Idx.Iterator ic) ~point:(fix point) ~oc:(Idx.Iterator oc))
              in
              LL.Set_local (m, add (LL.Get_local m) (mul (LL.Get_local v) u))
            in
            wrap
              (batch_loops @ (loop_over oc n_oc :: tile_loops))
              (seq_of
                 (List.concat_map m ~f:(fun m -> bind m (LL.Constant 0.))
                 @ [
                     wrap
                       [ loop_over ic n_ic ]
                       (seq_of
                          (List.concat (List.map2_exn v inputs ~f:bind)
                          @ List.mapi (List.zip_exn m v) ~f:accumulate));
                     output (List.map m ~f:(fun m -> LL.Get_local m));
                   ])))
  in
  (* 3. Odd output extents: the last row, then the last column of the rows above it, in the direct
     form -- the original statement over fresh symbols and restricted ranges, disjoint strips. *)
  let strip ~h_range ~w_range =
    let fm = fresh (List.map s.loops ~f:(fun l -> l.index)) in
    let sub = List.map fm ~f:(fun (o, n) -> (o, Idx.Iterator n)) in
    let f = subst_idx sub in
    let* di = f s.di in
    let* rhs = s.rebuild f in
    let body = set s.d di rhs in
    let strip_loop (l : loop) : loop =
      let index = List.Assoc.find_exn fm l.index ~equal:Idx.equal_symbol in
      let from_, to_ =
        if Idx.equal_symbol l.index s.h.o then h_range
        else if Idx.equal_symbol l.index s.w.o then w_range
        else (0, l.to_)
      in
      { index; from_; to_ }
    in
    Some (wrap (List.map s.loops ~f:strip_loop) body)
  in
  let* strips =
    Option.all
      ((if s.h.n_o % 2 = 1 then
          [ strip ~h_range:(s.h.n_o - 1, s.h.n_o - 1) ~w_range:(0, s.w.n_o - 1) ]
        else [])
      @
      if s.w.n_o % 2 = 1 then
        [ strip ~h_range:(0, (2 * nth) - 1) ~w_range:(s.w.n_o - 1, s.w.n_o - 1) ]
      else [])
  in
  (* Mint transformed buffers only after every substitution has succeeded, so a declined site leaves
     no entries in the memo or [roles]. *)
  let u = mint ~role:`Kernel ~storage:Minted_scratch ~like:s.b p [| n_ic; n_points; n_oc |] in
  let tiles = mk_tiles u in
  Some (seq_of ([ mk_kernel u; tiles ] @ strips))

(* Only the forward accumulation is rewritten. A data-gradient rewrite (the scatter as its
   flipped-kernel gather) was implemented and measured in lukstafi/ocannl-staging#1639 and reverted:
   cc step 1.20x slower, Metal 0.93x step but 1.59x compile, +57% peak memory on both (numbers:
   ahrefs/ocannl#1548). Retry only with a fused input transform that drops the stored [V]/[M] and
   measures a win on both cc and Metal. *)
let rewrite ~order (llc : LL.t) : LL.t =
  let stmts = LL.flat_lines [ llc ] in
  let changed = ref false in
  let stmts =
    List.map stmts ~f:(fun stmt ->
        match Option.bind (find_site stmt) ~f:(rewrite_site ~order) with
        | Some rewritten ->
            changed := true;
            rewritten
        | None -> stmt)
  in
  if !changed then LL.unflat_lines stmts else llc
