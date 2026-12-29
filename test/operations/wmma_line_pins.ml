(* The tensor-core lines CUDA and HIP emit, rendered with no device and no toolkit
   (ahrefs/ocannl#2666, row H1).

   [Ir.Cuda_mma] and [Ir.Hip_mma] build every line of a cooperative matmul statement and of a
   fragment scope but the pointer declarations; the gated backends only wrap them. The text itself
   is the golden: one statement and one scope of each shape a destination boundary takes -- wmma's
   own load and store, the element-wise conversion, the inline-PTX registers -- at extents and
   leading dimensions that are all different, so a swapped one shows. What holds of every arm is
   claimed over all of them. That a GPU compiles this text and computes the right values is the GPU
   suites' to show ([schedule_mma_matmul] and the text goldens on their boxes). *)

open Base
open Verdict.Claims
module Cuda = Ir.Cuda_mma
module Hip = Ir.Hip_mma
module N = Ir.Numerics
module Ops = Ir.Ops

module Cuda_config =
  Ir.Cuda_like_config.Make
    (struct
      include Ir.Cuda_like_config.Cuda

      let builtins = []
    end)
    (struct
      let procs = [||]
    end)

let typ_of_prec = Cuda_config.typ_of_prec
let m = 32
let n = 64
let k = 48
let lda = 80
let ldb = 96
let ldd = 112

let show label (title, lines) =
  Stdio.printf "--- %s\n%s\n" label title;
  List.iter lines ~f:(Stdio.printf "  %s\n")

let cuda_statement ?resident kind =
  Cuda.wmma_statement_lines kind ~typ_of_prec ~resident ~ta:false ~tb:true ~lda ~ldb ~ldd ~m ~n ~k

let cuda_scope arm = Cuda.fragment_scope_lines arm ~typ_of_prec ~fragment:"frag" ~ldd ~m ~n

let show_scope label ~title ~before ~after =
  show label (title, before @ [ "<reduction body>" ] @ after)

let show_cuda_scope label arm =
  let s = cuda_scope arm in
  show_scope label ~title:s.title ~before:s.lines_before ~after:s.lines_after

let () =
  show "CUDA f16 x f16 -> f32 statement" (cuda_statement Wmma_f16_f32);
  show "CUDA tf32 update of a resident fragment" (cuda_statement ~resident:"frag" Wmma_tf32);
  show_cuda_scope "CUDA tf32 scope" (Wmma Wmma_tf32);
  show_cuda_scope "CUDA wide f16 scope" (Wmma Wmma_f16_wide);
  show_cuda_scope "CUDA uniform bf16 scope" (Inline_ptx (M16n8k16 M16n8k16_bf16));
  show_cuda_scope "CUDA fp8 scope" (Inline_ptx Fp8_m16n8k32)

let hip_statement ?resident types =
  Hip.statement_lines types ~resident ~ta:false ~tb:true ~lda ~ldb ~ldd ~m ~n ~k

let hip_scope types = Hip.fragment_scope_lines types ~fragment:"frag" ~ldd ~m ~n

(* Every triple with a rocWMMA accumulator under any numerics policy -- what the capability and the
   backend's acceptance read -- with the types it renders at, which the backend needs of each. *)
let hip_triples =
  List.concat_map N.all ~f:(fun policy ->
      N.set_policy policy;
      List.concat_map Ops.all_precs ~f:(fun a_prec ->
          List.concat_map Ops.all_precs ~f:(fun b_prec ->
              List.filter_map Ops.all_precs ~f:(fun d_prec ->
                  Option.map (Hip.mma_accumulator ~a_prec ~b_prec ~d_prec) ~f:(fun _ ->
                      Hip.element_types ~a_prec ~b_prec ~d_prec)))))

let hip_arms = List.filter_opt hip_triples

let () =
  let types = { Hip.et_ab = "rocwmma::float16_t"; et_acc = "float"; et_d = "float" } in
  let wide = { types with et_d = "rocwmma::float16_t" } in
  p_all "every HIP triple with an accumulator has the element types its lines are rendered at"
    hip_triples ~f:Option.is_some;
  p "the two HIP shapes shown below are arms: f16 x f16 -> f32, and uniform f16 held at f32"
    (List.mem hip_arms types ~equal:Poly.equal && List.mem hip_arms wide ~equal:Poly.equal);
  show "HIP f16 x f16 -> f32 statement" (hip_statement types);
  show "HIP wide f16 statement" (hip_statement wide);
  show "HIP update of a resident fragment" (hip_statement ~resident:"frag" types);
  let show_hip_scope label types =
    let s = hip_scope types in
    show_scope label ~title:s.title ~before:s.lines_before ~after:s.lines_after
  in
  show_hip_scope "HIP f16 x f16 -> f32 scope" types;
  show_hip_scope "HIP wide f16 scope" wide

let bracketed ~before ~after =
  String.equal (List.hd_exn before) "__syncthreads();"
  && String.equal (List.last_exn after) "__syncthreads();"

let mentions lines substring = List.exists lines ~f:(String.is_substring ~substring)

(* An update leaves [d] to the scope that holds it. *)
let update_only (_, lines) =
  (not (mentions lines "__mma_dp"))
  && mentions lines "mma_sync(frag"
  && String.equal (List.last_exn lines) "__syncthreads();"

(* Which way a statement moves an element or a block between the fragment and [d]'s storage
   ([__mma_dp], or the inline-PTX arms' row pointers [__mma_dr0]/[__mma_dr1] into it): the
   intrinsic's name with its destination first, or an assignment's two sides. *)
let transfers lines =
  List.concat_map lines ~f:(String.split ~on:';')
  |> List.filter_map ~f:(fun statement ->
      let statement = String.strip statement in
      let has = String.is_substring statement in
      if has ~substring:"load_matrix_sync(frag[" && has ~substring:", __mma_dp" then Some `Load
      else if has ~substring:"store_matrix_sync(__mma_dp" && has ~substring:", frag[" then
        Some `Store
      else
        match String.substr_index statement ~pattern:" = " with
        | None -> None
        | Some i ->
            let into = String.prefix statement i and from = String.drop_prefix statement (i + 3) in
            let d_cell s = List.exists [ "__mma_dp["; "__mma_dr0["; "__mma_dr1[" ] ~f:s in
            if
              String.is_prefix into ~prefix:"frag["
              && d_cell (fun substring -> String.is_substring from ~substring)
            then Some `Load
            else if
              d_cell (fun prefix -> String.is_prefix into ~prefix)
              && String.is_substring from ~substring:"frag["
            then Some `Store
            else None)

(* The scope's opening only loads [d], its closing only stores it, in as many statements. *)
let moves_d_both_ways ~before ~after =
  let loads = transfers before and stores = transfers after in
  (not (List.is_empty loads))
  && List.length loads = List.length stores
  && List.for_all loads ~f:(function `Load -> true | `Store -> false)
  && List.for_all stores ~f:(function `Store -> true | `Load -> false)

let () =
  p_all "every CUDA arm's scope loads d after a barrier, stores it back and ends on a barrier"
    Cuda.all_of_arm ~f:(fun arm ->
      let { Cuda.lines_before = before; lines_after = after; _ } = cuda_scope arm in
      bracketed ~before ~after && moves_d_both_ways ~before ~after);
  p_all "every CUDA wmma arm's update against a resident fragment touches no d storage"
    Cuda.all_of_wmma_kind ~f:(fun kind -> update_only (cuda_statement ~resident:"frag" kind));
  p_all "every HIP arm's scope loads d after a barrier, stores it back and ends on a barrier"
    hip_arms ~f:(fun types ->
      let { Hip.lines_before = before; lines_after = after; _ } = hip_scope types in
      bracketed ~before ~after && moves_d_both_ways ~before ~after);
  p_all "every HIP arm's update against a resident fragment touches no d storage" hip_arms
    ~f:(fun types -> update_only (hip_statement ~resident:"frag" types))
