open Base
module Lazy = Utils.Lazy

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_NDARRAY=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_NDARRAY"]

module A = Bigarray.Genarray

(** {2 *** Handling of precisions ***} *)

type ('ocaml, 'elt_t) bigarray = ('ocaml, 'elt_t, Bigarray.c_layout) A.t

let bigarray_start_not_managed (arr : ('ocaml, 'elt_t) bigarray) =
  Ctypes_bigarray.unsafe_address arr

let big_ptr_to_string arr = "@" ^ Nativeint.Hex.to_string (bigarray_start_not_managed arr)

type byte_nd = (char, Ops.uint8_elt) bigarray
type uint16_nd = (int, Ops.uint16_elt) bigarray
type int32_nd = (int32, Ops.int32_elt) bigarray
type uint32_nd = (int32, Ops.int32_elt) bigarray (* Using int32 representation *)
type int64_nd = (int64, Ops.int64_elt) bigarray
type uint64_nd = (int64, Ops.int64_elt) bigarray (* Using int64 representation *)
type uint4x32_nd = (Stdlib.Complex.t, Bigarray.complex64_elt) bigarray
type half_nd = (float, Ops.float16_elt) bigarray
type bfloat16_nd = (int, Ops.uint16_elt) bigarray (* Using uint16 representation *)
type fp8_nd = (char, Ops.uint8_elt) bigarray (* Using uint8 representation *)
type single_nd = (float, Ops.float32_elt) bigarray
type double_nd = (float, Ops.float64_elt) bigarray

let sexp_of_byte_nd (arr : byte_nd) = Sexp.Atom (big_ptr_to_string arr)
let sexp_of_uint16_nd (arr : uint16_nd) = Sexp.Atom (big_ptr_to_string arr)
let sexp_of_int32_nd (arr : int32_nd) = Sexp.Atom (big_ptr_to_string arr)
let sexp_of_uint32_nd (arr : uint32_nd) = Sexp.Atom (big_ptr_to_string arr)
let sexp_of_int64_nd (arr : int64_nd) = Sexp.Atom (big_ptr_to_string arr)
let sexp_of_uint64_nd (arr : uint64_nd) = Sexp.Atom (big_ptr_to_string arr)
let sexp_of_uint4x32_nd (arr : uint4x32_nd) = Sexp.Atom (big_ptr_to_string arr)
let sexp_of_half_nd (arr : half_nd) = Sexp.Atom (big_ptr_to_string arr)
let sexp_of_bfloat16_nd (arr : bfloat16_nd) = Sexp.Atom (big_ptr_to_string arr)
let sexp_of_fp8_nd (arr : fp8_nd) = Sexp.Atom (big_ptr_to_string arr)
let sexp_of_single_nd (arr : single_nd) = Sexp.Atom (big_ptr_to_string arr)
let sexp_of_double_nd (arr : double_nd) = Sexp.Atom (big_ptr_to_string arr)

type t =
  | Byte_nd of byte_nd
  | Uint16_nd of uint16_nd
  | Int32_nd of int32_nd
  | Uint32_nd of uint32_nd
  | Int64_nd of int64_nd
  | Uint64_nd of uint64_nd
  | Uint4x32_nd of uint4x32_nd
  | Half_nd of half_nd
  | Bfloat16_nd of bfloat16_nd
  | Fp8_nd of fp8_nd
  | Single_nd of single_nd
  | Double_nd of double_nd
[@@deriving sexp_of]

let as_array (type ocaml elt_t) (prec : (ocaml, elt_t) Ops.precision)
    (arr : (ocaml, elt_t) bigarray) =
  match prec with
  | Ops.Byte -> Byte_nd arr
  | Ops.Uint16 -> Uint16_nd arr
  | Ops.Int32 -> Int32_nd arr
  | Ops.Uint32 -> Uint32_nd arr
  | Ops.Int64 -> Int64_nd arr
  | Ops.Uint64 -> Uint64_nd arr
  | Ops.Uint4x32 -> Uint4x32_nd arr
  | Ops.Half -> Half_nd arr
  | Ops.Bfloat16 -> Bfloat16_nd arr
  | Ops.Fp8 -> Fp8_nd arr
  | Ops.Single -> Single_nd arr
  | Ops.Double -> Double_nd arr

let precision_to_bigarray_kind (type ocaml elt_t) (prec : (ocaml, elt_t) Ops.precision) :
    (ocaml, elt_t) Bigarray.kind =
  match prec with
  | Ops.Byte -> Bigarray.Char
  | Ops.Uint16 -> Bigarray.Int16_unsigned
  | Ops.Int32 -> Bigarray.Int32
  | Ops.Uint32 -> Bigarray.Int32 (* Using int32 representation *)
  | Ops.Int64 -> Bigarray.Int64
  | Ops.Uint64 -> Bigarray.Int64 (* Using int64 representation *)
  | Ops.Uint4x32 -> Bigarray.Complex64
  | Ops.Half -> Bigarray.Float16
  | Ops.Bfloat16 -> Bigarray.Int16_unsigned (* Using uint16 representation *)
  | Ops.Fp8 -> Bigarray.Char (* Using uint8 representation *)
  | Ops.Single -> Bigarray.Float32
  | Ops.Double -> Bigarray.Float64

let precision_string = function
  | Byte_nd _ -> "byte"
  | Uint16_nd _ -> "uint16"
  | Int32_nd _ -> "int32"
  | Uint32_nd _ -> "uint32"
  | Int64_nd _ -> "int64"
  | Uint64_nd _ -> "uint64"
  | Uint4x32_nd _ -> "uint4x32"
  | Half_nd _ -> "half"
  | Bfloat16_nd _ -> "bfloat16"
  | Fp8_nd _ -> "fp8"
  | Single_nd _ -> "single"
  | Double_nd _ -> "double"

let get_prec = function
  | Byte_nd _ -> Ops.byte
  | Uint16_nd _ -> Ops.uint16
  | Int32_nd _ -> Ops.int32
  | Uint32_nd _ -> Ops.uint32
  | Int64_nd _ -> Ops.int64
  | Uint64_nd _ -> Ops.uint64
  | Uint4x32_nd _ -> Ops.uint4x32
  | Half_nd _ -> Ops.half
  | Bfloat16_nd _ -> Ops.bfloat16
  | Fp8_nd _ -> Ops.fp8
  | Single_nd _ -> Ops.single
  | Double_nd _ -> Ops.double

type 'r apply_with_prec = {
  f : 'ocaml 'elt_t. ('ocaml, 'elt_t) Ops.precision -> ('ocaml, 'elt_t) bigarray -> 'r;
}

let apply_with_prec { f } = function
  | Byte_nd arr -> f Ops.Byte arr
  | Uint16_nd arr -> f Ops.Uint16 arr
  | Int32_nd arr -> f Ops.Int32 arr
  | Uint32_nd arr -> f Ops.Uint32 arr
  | Int64_nd arr -> f Ops.Int64 arr
  | Uint64_nd arr -> f Ops.Uint64 arr
  | Uint4x32_nd arr -> f Ops.Uint4x32 arr
  | Half_nd arr -> f Ops.Half arr
  | Bfloat16_nd arr -> f Ops.Bfloat16 arr
  | Fp8_nd arr -> f Ops.Fp8 arr
  | Single_nd arr -> f Ops.Single arr
  | Double_nd arr -> f Ops.Double arr

let create_bigarray_of_prec (type ocaml elt_t) (prec : (ocaml, elt_t) Ops.precision) dims :
    (ocaml, elt_t) bigarray =
  A.create (precision_to_bigarray_kind prec) Bigarray.C_layout dims

(** {2 *** Initialization ***} *)

(* [uint32] and [uint64] are stored in {e signed} int32/int64 bigarrays (see {!Ops.precision}), so
   the host's own conversions read and write them wrong at the top of their range: [Int32.to_float]
   turns the u32 0xffffffff into -1., and [Int32.of_float] cannot take 4294967295. back. Every
   float-facing conversion below goes through these four instead. Callers must validate floating
   inputs before converting. *)
let[@inline] uint32_to_float (x : int32) =
  Stdlib.Int64.to_float (Stdlib.Int64.logand (Stdlib.Int64.of_int32 x) 0xFFFFFFFFL)

let[@inline] float_to_uint32 v = Stdlib.Int64.to_int32 (Stdlib.Int64.of_float v)
let two_pow_63 = 9_223_372_036_854_775_808.0

let[@inline] uint64_to_float (x : int64) =
  if Stdlib.Int64.compare x 0L >= 0 then Stdlib.Int64.to_float x
  else
    (* [Int64.to_float] would read a value with the top bit set as negative, so halve it first and
       double the result. The halving must not round separately, or the doubling rounds a second
       time and the two together can land an ulp low (u64 [2^63 + 1025] converting to [2^63] rather
       than [2^63 + 2048]). OR-ing the discarded bit back in makes the halved value odd whenever
       anything was dropped, which keeps it off the tie the single rounding would then resolve the
       wrong way -- the standard round-to-odd step. *)
    Stdlib.Int64.to_float
      (Stdlib.Int64.logor (Stdlib.Int64.shift_right_logical x 1) (Stdlib.Int64.logand x 1L))
    *. 2.0

let[@inline] float_to_uint64 v =
  if Float.(v < two_pow_63) then Stdlib.Int64.of_float v
  else Stdlib.Int64.add (Stdlib.Int64.of_float (v -. two_pow_63)) Stdlib.Int64.min_int

exception Unrepresentable_integer_value of { prec : Ops.prec; value : float }

let () =
  Stdlib.Printexc.register_printer (function
    | Unrepresentable_integer_value { prec; value } ->
        Some
          (Printf.sprintf
             "Ndarray: cannot write %h to %s: supply a finite value whose truncation toward zero \
              fits the integer range"
             value (Ops.prec_string prec))
    | _ -> None)

(* The half-open interval is a cheap, allocation-free sufficient check. At its boundaries (including
   fractions truncating onto an endpoint), use the same rule as device constants. *)
let[@inline] check_integer_value prec lo hi value =
  if not Float.(value >= lo && value < hi) then
    if not (Ops.integer_constant_converts prec value) then
      raise (Unrepresentable_integer_value { prec; value })

let[@inline] checked_byte v =
  check_integer_value Ops.byte 0. 256. v;
  Char.unsafe_of_int (Int.of_float_unchecked v)

let[@inline] checked_uint16 v =
  check_integer_value Ops.uint16 0. 65536. v;
  Int.of_float_unchecked v

let[@inline] checked_int32 v =
  check_integer_value Ops.int32 (-2147483648.) 2147483648. v;
  Int32.of_float_unchecked v

let[@inline] checked_uint32 v =
  check_integer_value Ops.uint32 0. 4294967296. v;
  float_to_uint32 v

let[@inline] checked_int64 v =
  check_integer_value Ops.int64 (-9223372036854775808.) 9223372036854775808. v;
  Int64.of_float_unchecked v

let[@inline] checked_uint64 v =
  check_integer_value Ops.uint64 0. 18446744073709551616. v;
  float_to_uint64 v

let create_bigarray (type ocaml elt_t) (prec : (ocaml, elt_t) Ops.precision) ~dims ~padding :
    (ocaml, elt_t) bigarray =
  let arr = create_bigarray_of_prec prec dims in
  (* Fill with the committed padding/neutral value if padding is specified. *)
  (match padding with
  | None -> ()
  | Some (_, pad_value) -> (
      (* Fill the entire array with padding value using precision-specific fill *)
      match prec with
      | Ops.Byte -> A.fill arr (checked_byte pad_value)
      | Ops.Uint16 -> A.fill arr (checked_uint16 pad_value)
      | Ops.Int32 -> A.fill arr (checked_int32 pad_value)
      | Ops.Uint32 -> A.fill arr (checked_uint32 pad_value)
      | Ops.Int64 -> A.fill arr (checked_int64 pad_value)
      | Ops.Uint64 -> A.fill arr (checked_uint64 pad_value)
      | Ops.Uint4x32 -> A.fill arr Stdlib.Complex.{ re = pad_value; im = 0.0 }
      | Ops.Half -> A.fill arr (Ops.round_to_half pad_value)
      | Ops.Bfloat16 -> A.fill arr (Ops.double_to_bfloat16 pad_value)
      | Ops.Fp8 -> A.fill arr (Char.of_int_exn @@ Ops.double_to_fp8 pad_value)
      | Ops.Single -> A.fill arr pad_value
      | Ops.Double -> A.fill arr pad_value));
  arr

(** {2 *** Accessing ***} *)

type 'r apply_as_bigarray = { f : 'ocaml 'elt_t. ('ocaml, 'elt_t) bigarray -> 'r }

let apply { f } = function
  | Byte_nd arr -> f arr
  | Uint16_nd arr -> f arr
  | Int32_nd arr -> f arr
  | Uint32_nd arr -> f arr
  | Int64_nd arr -> f arr
  | Uint64_nd arr -> f arr
  | Uint4x32_nd arr -> f arr
  | Half_nd arr -> f arr
  | Bfloat16_nd arr -> f arr
  | Fp8_nd arr -> f arr
  | Single_nd arr -> f arr
  | Double_nd arr -> f arr

type 'r apply2_as_bigarray = {
  f2 : 'ocaml 'elt_t. ('ocaml, 'elt_t) bigarray -> ('ocaml, 'elt_t) bigarray -> 'r;
}

let apply2 { f2 } x1 x2 =
  match (x1, x2) with
  | Byte_nd arr1, Byte_nd arr2 -> f2 arr1 arr2
  | Uint16_nd arr1, Uint16_nd arr2 -> f2 arr1 arr2
  | Int32_nd arr1, Int32_nd arr2 -> f2 arr1 arr2
  | Uint32_nd arr1, Uint32_nd arr2 -> f2 arr1 arr2
  | Int64_nd arr1, Int64_nd arr2 -> f2 arr1 arr2
  | Uint64_nd arr1, Uint64_nd arr2 -> f2 arr1 arr2
  | Uint4x32_nd arr1, Uint4x32_nd arr2 -> f2 arr1 arr2
  | Half_nd arr1, Half_nd arr2 -> f2 arr1 arr2
  | Bfloat16_nd arr1, Bfloat16_nd arr2 -> f2 arr1 arr2
  | Fp8_nd arr1, Fp8_nd arr2 -> f2 arr1 arr2
  | Single_nd arr1, Single_nd arr2 -> f2 arr1 arr2
  | Double_nd arr1, Double_nd arr2 -> f2 arr1 arr2
  | _ -> invalid_arg "Ndarray.apply2: precision mismatch"

let dims = apply { f = A.dims }

let get_fatptr_not_managed nd =
  (* Ctypes.bigarray_start doesn't support half precision, so build the unmanaged fat pointer from
     [Ctypes_bigarray.unsafe_address]. *)
  let f arr =
    Ctypes_memory.make_unmanaged ~reftyp:Ctypes_static.void @@ bigarray_start_not_managed arr
  in
  apply { f } nd

(** Helper function to adjust indices by adding left padding when padding is specified *)
let adjust_idx_for_padding ?padding idx =
  match padding with
  | None -> idx
  | Some padding_arr ->
      Array.mapi idx ~f:(fun i dim_idx ->
          if i < Array.length padding_arr then dim_idx + padding_arr.(i).Ops.left else dim_idx)

(** Helper function to compute end index for iteration, respecting padding margins *)
let compute_end_idx ?padding dims axis =
  match padding with
  | None -> dims.(axis) - 1
  | Some padding_arr when axis < Array.length padding_arr ->
      dims.(axis) - padding_arr.(axis).Ops.left - padding_arr.(axis).Ops.right - 1
  | Some _ -> dims.(axis) - 1

let set_from_float ?padding arr idx v =
  (* NOTE: Bigarray requires the length of indices to be the same as the number of dimensions. *)
  let idx = if Array.is_empty (dims arr) then [||] else idx in
  let adjusted_idx = adjust_idx_for_padding ?padding idx in
  match arr with
  | Byte_nd arr -> A.set arr adjusted_idx @@ checked_byte v
  | Uint16_nd arr -> A.set arr adjusted_idx @@ checked_uint16 v
  | Int32_nd arr -> A.set arr adjusted_idx @@ checked_int32 v
  | Uint32_nd arr -> A.set arr adjusted_idx @@ checked_uint32 v
  | Int64_nd arr -> A.set arr adjusted_idx @@ checked_int64 v
  | Uint64_nd arr -> A.set arr adjusted_idx @@ checked_uint64 v
  | Uint4x32_nd arr -> A.set arr adjusted_idx @@ Stdlib.Complex.{ re = v; im = 0.0 }
  | Half_nd arr -> A.set arr adjusted_idx @@ Ops.round_to_half v
  | Bfloat16_nd arr -> A.set arr adjusted_idx @@ Ops.double_to_bfloat16 v
  | Fp8_nd arr -> A.set arr adjusted_idx @@ Char.of_int_exn @@ Ops.double_to_fp8 v
  | Single_nd arr -> A.set arr adjusted_idx v
  | Double_nd arr -> A.set arr adjusted_idx v

let iter_interior_runs ?padding dims ~f =
  (* Reads the margins in place: a fresh pair per run would allocate. *)
  let pad axis =
    match padding with
    | Some padding when axis < Array.length padding -> padding.(axis)
    | _ -> Ops.{ left = 0; right = 0 }
  in
  let lo axis = (pad axis).left and hi axis = dims.(axis) - (pad axis).right in
  let last_padded =
    Array.foldi dims ~init:(-1) ~f:(fun axis acc d ->
        if lo axis > 0 || hi axis < d then axis else acc)
  in
  if last_padded < 0 then f 0 (Array.fold dims ~init:1 ~f:( * ))
  else
    let run_unit =
      Array.foldi dims ~init:1 ~f:(fun axis acc d -> if axis > last_padded then acc * d else acc)
    in
    (* [base] is the linear index, over the axes before [axis], of the current prefix, scaled by
       [dims.(axis)]: the linear index over axes up to [axis] of position 0 along [axis]. *)
    let rec go axis base =
      if axis = last_padded then (
        if lo axis < hi axis then f ((base + lo axis) * run_unit) ((base + hi axis) * run_unit))
      else
        for i = lo axis to hi axis - 1 do
          go (axis + 1) ((base + i) * dims.(axis + 1))
        done
    in
    go 0 0

let fill_from_float ?padding arr v =
  let fill (type ocaml elt_t) (arr : (ocaml, elt_t) bigarray) (x : ocaml) =
    let dims = A.dims arr in
    let numel = Array.fold dims ~init:1 ~f:( * ) in
    let flat = Bigarray.reshape_1 arr numel in
    iter_interior_runs ?padding dims ~f:(fun lo hi ->
        if hi - lo = numel then A.fill arr x
        else
          for j = lo to hi - 1 do
            Bigarray.Array1.set flat j x
          done)
  in
  match arr with
  | Byte_nd arr -> fill arr @@ checked_byte v
  | Uint16_nd arr -> fill arr @@ checked_uint16 v
  | Int32_nd arr -> fill arr @@ checked_int32 v
  | Uint32_nd arr -> fill arr @@ checked_uint32 v
  | Int64_nd arr -> fill arr @@ checked_int64 v
  | Uint64_nd arr -> fill arr @@ checked_uint64 v
  | Uint4x32_nd arr -> fill arr @@ Stdlib.Complex.{ re = v; im = 0.0 }
  | Half_nd arr -> fill arr @@ Ops.round_to_half v
  | Bfloat16_nd arr -> fill arr @@ Ops.double_to_bfloat16 v
  | Fp8_nd arr -> fill arr @@ Char.of_int_exn @@ Ops.double_to_fp8 v
  | Single_nd arr -> fill arr v
  | Double_nd arr -> fill arr v

let fold_bigarray ?padding arr ~init ~f =
  let dims = A.dims arr in
  let len = Array.length dims in
  let left axis =
    match padding with
    | Some padding when axis < Array.length padding -> padding.(axis).Ops.left
    | _ -> 0
  in
  let idx = Array.create ~len 0 in
  let adjusted_idx = Array.init len ~f:left in
  let accu = ref init in
  let rec cloop col =
    if col = len then accu := f !accu idx @@ A.get arr adjusted_idx
    else
      let end_idx = compute_end_idx ?padding dims col in
      let offset = left col in
      for j = 0 to end_idx do
        idx.(col) <- j;
        adjusted_idx.(col) <- j + offset;
        cloop (Int.succ col)
      done
  in
  cloop 0;
  !accu

let fold_as_float ?padding ~init ~f arr =
  match arr with
  | Byte_nd arr ->
      fold_bigarray ?padding ~init
        ~f:(fun accu idx c -> f accu idx @@ Float.of_int @@ Char.to_int c)
        arr
  | Uint16_nd arr ->
      fold_bigarray ?padding ~init ~f:(fun accu idx v -> f accu idx @@ Float.of_int v) arr
  | Int32_nd arr ->
      fold_bigarray ?padding ~init ~f:(fun accu idx v -> f accu idx @@ Int32.to_float v) arr
  | Uint32_nd arr ->
      fold_bigarray ?padding ~init ~f:(fun accu idx v -> f accu idx @@ uint32_to_float v) arr
  | Int64_nd arr ->
      fold_bigarray ?padding ~init ~f:(fun accu idx v -> f accu idx @@ Int64.to_float v) arr
  | Uint64_nd arr ->
      fold_bigarray ?padding ~init ~f:(fun accu idx v -> f accu idx @@ uint64_to_float v) arr
  | Uint4x32_nd arr ->
      fold_bigarray ?padding ~init ~f:(fun accu idx c -> f accu idx c.Stdlib.Complex.re) arr
  | Half_nd arr -> fold_bigarray ?padding ~init ~f arr
  | Bfloat16_nd arr ->
      fold_bigarray ?padding ~init ~f:(fun accu idx v -> f accu idx @@ Ops.bfloat16_to_single v) arr
  | Fp8_nd arr ->
      fold_bigarray ?padding ~init
        ~f:(fun accu idx c -> f accu idx @@ Ops.fp8_to_single @@ Char.to_int c)
        arr
  | Single_nd arr -> fold_bigarray ?padding ~init ~f arr
  | Double_nd arr -> fold_bigarray ?padding ~init ~f arr

let size_in_bytes v =
  (* Use Bigarray's natural behavior: empty dimensions have the same size as 1-element arrays *)
  let f arr = A.size_in_bytes arr in
  apply { f } v

let get_as_float ?padding arr idx =
  let adjusted_idx = adjust_idx_for_padding ?padding idx in
  match arr with
  | Byte_nd arr -> Float.of_int @@ Char.to_int @@ A.get arr adjusted_idx
  | Uint16_nd arr -> Float.of_int @@ A.get arr adjusted_idx
  | Int32_nd arr -> Int32.to_float @@ A.get arr adjusted_idx
  | Uint32_nd arr -> uint32_to_float @@ A.get arr adjusted_idx
  | Int64_nd arr -> Int64.to_float @@ A.get arr adjusted_idx
  | Uint64_nd arr -> uint64_to_float @@ A.get arr adjusted_idx
  | Uint4x32_nd arr -> (A.get arr adjusted_idx).Stdlib.Complex.re
  | Half_nd arr -> A.get arr adjusted_idx
  | Bfloat16_nd arr -> Ops.bfloat16_to_single @@ A.get arr adjusted_idx
  | Fp8_nd arr -> Ops.fp8_to_single @@ Char.to_int @@ A.get arr adjusted_idx
  | Single_nd arr -> A.get arr adjusted_idx
  | Double_nd arr -> A.get arr adjusted_idx

let retrieve_2d_points ?from_axis ?padding ~xdim ~ydim arr =
  let dims = dims arr in
  if Array.is_empty dims then [||]
  else
    let n_axes = Array.length dims in
    let from_axis = Option.value from_axis ~default:(n_axes - 1) in
    let result = ref [] in
    let idx = Array.create ~len:n_axes 0 in
    let rec iter axis =
      if axis = n_axes then
        let x =
          idx.(from_axis) <- xdim;
          get_as_float ?padding arr idx
        in
        let y =
          idx.(from_axis) <- ydim;
          get_as_float ?padding arr idx
        in
        result := (x, y) :: !result
      else if axis = from_axis then iter (axis + 1)
      else
        let end_idx = compute_end_idx ?padding dims axis in
        for p = 0 to end_idx do
          idx.(axis) <- p;
          iter (axis + 1)
        done
    in
    iter 0;
    Array.of_list_rev !result

let retrieve_1d_points ?from_axis ?padding ~xdim arr =
  let dims = dims arr in
  if Array.is_empty dims then [| get_as_float ?padding arr [||] |]
  else
    let n_axes = Array.length dims in
    let from_axis = Option.value from_axis ~default:(n_axes - 1) in
    let result = ref [] in
    let idx = Array.create ~len:n_axes 0 in
    let rec iter axis =
      if axis = n_axes then
        let x =
          idx.(from_axis) <- xdim;
          get_as_float ?padding arr idx
        in
        result := x :: !result
      else if axis = from_axis then iter (axis + 1)
      else
        let end_idx = compute_end_idx ?padding dims axis in
        for p = 0 to end_idx do
          idx.(axis) <- p;
          iter (axis + 1)
        done
    in
    iter 0;
    Array.of_list_rev !result

(** [flat_reader arr buf] is [read src dst len]: converts the [len] cells of [arr] at row-major
    linear indices [src], [src + 1], ... into [buf.(dst)], [buf.(dst + 1)], ..., through the same
    conversions as {!get_as_float}. Its one flat view ({!Bigarray.reshape_1}) is made here, and the
    precision is matched here, so each read happens where the bigarray kind is known: a call boxes
    nothing (gh-ocannl-1333), except that a [uint4x32] cell is a [Complex.t] record the compiler
    does not elide. *)
let flat_reader arr (buf : float array) : int -> int -> int -> unit =
  let numel = Array.fold (dims arr) ~init:1 ~f:( * ) in
  let module A1 = Bigarray.Array1 in
  match arr with
  | Byte_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun src dst len ->
        for i = 0 to len - 1 do
          buf.(dst + i) <- Float.of_int @@ Char.to_int @@ A1.get flat (src + i)
        done
  | Uint16_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun src dst len ->
        for i = 0 to len - 1 do
          buf.(dst + i) <- Float.of_int @@ A1.get flat (src + i)
        done
  | Int32_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun src dst len ->
        for i = 0 to len - 1 do
          buf.(dst + i) <- Int32.to_float @@ A1.get flat (src + i)
        done
  | Uint32_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun src dst len ->
        for i = 0 to len - 1 do
          buf.(dst + i) <- uint32_to_float @@ A1.get flat (src + i)
        done
  | Int64_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun src dst len ->
        for i = 0 to len - 1 do
          buf.(dst + i) <- Int64.to_float @@ A1.get flat (src + i)
        done
  | Uint64_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun src dst len ->
        for i = 0 to len - 1 do
          buf.(dst + i) <- uint64_to_float @@ A1.get flat (src + i)
        done
  | Uint4x32_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun src dst len ->
        for i = 0 to len - 1 do
          buf.(dst + i) <- (A1.get flat (src + i)).Stdlib.Complex.re
        done
  | Half_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun src dst len ->
        for i = 0 to len - 1 do
          buf.(dst + i) <- A1.get flat (src + i)
        done
  | Bfloat16_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun src dst len ->
        for i = 0 to len - 1 do
          buf.(dst + i) <- Ops.bfloat16_to_single @@ A1.get flat (src + i)
        done
  | Fp8_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun src dst len ->
        for i = 0 to len - 1 do
          buf.(dst + i) <- Ops.fp8_to_single @@ Char.to_int @@ A1.get flat (src + i)
        done
  | Single_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun src dst len ->
        for i = 0 to len - 1 do
          buf.(dst + i) <- A1.get flat (src + i)
        done
  | Double_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun src dst len ->
        for i = 0 to len - 1 do
          buf.(dst + i) <- A1.get flat (src + i)
        done

(** [flat_writer arr buf] is [write dst src len]: stores [buf.(src)], [buf.(src + 1)], ... at the
    row-major linear indices [dst], [dst + 1], ... of [arr], through the same conversions as
    {!set_from_float} -- raising where it raises. The writer twin of {!flat_reader}: a call boxes
    nothing (gh-ocannl-1258), except for a [uint4x32] cell's [Complex.t] record. *)
let flat_writer arr (buf : float array) : int -> int -> int -> unit =
  let numel = Array.fold (dims arr) ~init:1 ~f:( * ) in
  let module A1 = Bigarray.Array1 in
  match arr with
  | Byte_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun dst src len ->
        for i = 0 to len - 1 do
          A1.set flat (dst + i) @@ checked_byte buf.(src + i)
        done
  | Uint16_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun dst src len ->
        for i = 0 to len - 1 do
          A1.set flat (dst + i) @@ checked_uint16 buf.(src + i)
        done
  | Int32_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun dst src len ->
        for i = 0 to len - 1 do
          A1.set flat (dst + i) @@ checked_int32 buf.(src + i)
        done
  | Uint32_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun dst src len ->
        for i = 0 to len - 1 do
          A1.set flat (dst + i) @@ checked_uint32 buf.(src + i)
        done
  | Int64_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun dst src len ->
        for i = 0 to len - 1 do
          A1.set flat (dst + i) @@ checked_int64 buf.(src + i)
        done
  | Uint64_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun dst src len ->
        for i = 0 to len - 1 do
          A1.set flat (dst + i) @@ checked_uint64 buf.(src + i)
        done
  | Uint4x32_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun dst src len ->
        for i = 0 to len - 1 do
          (* Not [Complex.{ re = buf.(src + i); ... }]: the local open shadows [i]. *)
          let re = buf.(src + i) in
          A1.set flat (dst + i) Stdlib.Complex.{ re; im = 0.0 }
        done
  | Half_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun dst src len ->
        for i = 0 to len - 1 do
          A1.set flat (dst + i) @@ Ops.round_to_half buf.(src + i)
        done
  | Bfloat16_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun dst src len ->
        for i = 0 to len - 1 do
          A1.set flat (dst + i) @@ Ops.double_to_bfloat16 buf.(src + i)
        done
  | Fp8_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun dst src len ->
        for i = 0 to len - 1 do
          A1.set flat (dst + i) @@ Char.of_int_exn @@ Ops.double_to_fp8 buf.(src + i)
        done
  | Single_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun dst src len ->
        for i = 0 to len - 1 do
          A1.set flat (dst + i) buf.(src + i)
        done
  | Double_nd arr ->
      let flat = Bigarray.reshape_1 arr numel in
      fun dst src len ->
        for i = 0 to len - 1 do
          A1.set flat (dst + i) buf.(src + i)
        done

let retrieve_flat_values ?padding arr =
  let dims = dims arr in
  if Array.is_empty dims then [| get_as_float ?padding arr [||] |]
  else
    let count = ref 0 in
    iter_interior_runs ?padding dims ~f:(fun lo hi -> count := !count + (hi - lo));
    let result = Stdlib.Array.create_float !count in
    let read = flat_reader arr result in
    let k = ref 0 in
    iter_interior_runs ?padding dims ~f:(fun lo hi ->
        read lo !k (hi - lo);
        k := !k + (hi - lo));
    result

let set_flat_values ?padding ?(cycle = false) arr values =
  let dims = dims arr in
  if Array.is_empty dims then set_from_float ?padding arr [||] values.(0)
  else
    let count = Array.length values in
    if count > 0 then
      let write = flat_writer arr values in
      let k = ref 0 in
      iter_interior_runs ?padding dims ~f:(fun lo hi ->
          if cycle then
            (* Segments end where the run or the values do, so the values wrap mid-run. *)
            let j = ref lo in
            while !j < hi do
              let len = Int.min (hi - !j) (count - !k) in
              write !j !k len;
              j := !j + len;
              k := if !k + len = count then 0 else !k + len
            done
          else if !k < count then (
            let len = Int.min (hi - lo) (count - !k) in
            write lo !k len;
            k := !k + len))

let to_native = apply { f = bigarray_start_not_managed }
let equal a1 a2 = equal_nativeint (to_native a1) (to_native a2)

let copy_with_padding ~source ~target ~padding =
  let copy_impl source_arr target_arr = Ops.copy_with_padding_c source_arr target_arr padding in
  apply2 { f2 = copy_impl } source target

(** {2 *** Creating ***} *)

let used_memory = Atomic.make 0

let%track7_sexp create_array ~debug:(_debug : string) (prec : Ops.prec) ~(dims : int array) ~padding
    =
  (* dims already includes padding if padding is specified *)
  let size_in_bytes : int = Array.fold dims ~init:1 ~f:( * ) * Ops.prec_in_bytes prec in
  (* [used_memory] is a live gauge, so collecting the array must give the bytes back. *)
  let%track7_sexp finalizer (_result : t) =
    let _ : int = Atomic.fetch_and_add used_memory ~-size_in_bytes in
    ()
  in
  let f prec = as_array prec @@ create_bigarray prec ~dims ~padding in
  let result = Ops.apply_prec { f } prec in
  Stdlib.Gc.finalise finalizer result;
  let _ : int = Atomic.fetch_and_add used_memory size_in_bytes in
  result

(** Whether a [prec]-typed region of [nbytes] bytes at [byte_offset] of a file may be wrapped by
    {!map_file_array} rather than decoded (gh-ocannl-588). Three conditions, none of them about the
    caller's format: a mapping is read in the {e host's} byte order while the payload formats here
    are little-endian; {!Unix.map_file} has no empty mapping; and the data pointer it hands back
    sits at [byte_offset] exactly, so an offset that is not a multiple of the element size would
    make a misaligned typed pointer -- undefined behaviour, and a trap on strict targets. That last
    one is easy to assume away: a format may align its payloads by construction and still put a wide
    one at an odd offset once a narrow payload precedes it. Whether the file's bytes {e are} the
    buffer's bytes (no padding, no re-layout) is the caller's half of the question. *)
let mappable_file_region ~(prec : Ops.prec) ~(byte_offset : int) ~(nbytes : int) =
  (not Stdlib.Sys.big_endian) && nbytes > 0 && byte_offset % Ops.prec_in_bytes prec = 0

let map_file_array ?(shared = false) (prec : Ops.prec) ~(dims : int array) ~(byte_offset : int) fd =
  let f (type ocaml elt_t) (prec : (ocaml, elt_t) Ops.precision) : t =
    let kind = precision_to_bigarray_kind prec in
    as_array prec
    @@ Unix.map_file fd ~pos:(Int64.of_int byte_offset) kind Bigarray.c_layout shared dims
  in
  Ops.apply_prec { f } prec

let reshape nd dims =
  let f prec arr = as_array prec @@ Bigarray.reshape arr dims in
  let result = apply_with_prec { f } nd in
  (* The GC's finalizer table holds the closure for as long as [result] lives, and the closure holds
     [nd] -- a keep-alive, not a deallocation hook. *)
  let keep = ref (Some nd) in
  Stdlib.Gc.finalise (fun _ -> keep := None) result;
  result

let host_chunk_cells = 1024

let%track7_sexp init_array ~debug:(_debug : string) (prec : Ops.prec) ~(dims : int array) ~padding
    ~(f : int array -> float) =
  (* No [used_memory] bookkeeping here: [create_array] already accounts for the allocation and
     registers the finalizer that gives the bytes back. *)
  let result = create_array ~debug:_debug prec ~dims ~padding in
  let padding_arr = match padding with None -> None | Some (padding_arr, _) -> Some padding_arr in
  let rank = Array.length dims in
  let inner = Array.init rank ~f:(fun axis -> compute_end_idx ?padding:padding_arr dims axis + 1) in
  let buf =
    Stdlib.Array.create_float (Int.min host_chunk_cells (Array.fold dims ~init:1 ~f:( * )))
  in
  let write = flat_writer result buf in
  let idx = Array.create ~len:rank 0 in
  (* Steps [idx] to the next interior index in row-major order. *)
  let rec advance axis =
    if axis >= 0 then (
      idx.(axis) <- idx.(axis) + 1;
      if idx.(axis) = inner.(axis) then (
        idx.(axis) <- 0;
        advance (axis - 1)))
  in
  (* The runs enumerate the interior in the same row-major order as [advance]. *)
  iter_interior_runs ?padding:padding_arr dims ~f:(fun lo hi ->
      let j = ref lo in
      while !j < hi do
        let len = Int.min (hi - !j) (Array.length buf) in
        for i = 0 to len - 1 do
          buf.(i) <- f idx;
          advance (rank - 1)
        done;
        write !j 0 len;
        j := !j + len
      done);
  result

let convert prec src =
  if Ops.equal_prec prec (get_prec src) then src
  else
    let dims = dims src in
    let result = create_array ~debug:"convert" prec ~dims ~padding:None in
    let numel = Array.fold dims ~init:1 ~f:( * ) in
    let buf = Stdlib.Array.create_float (Int.min host_chunk_cells numel) in
    let read = flat_reader src buf and write = flat_writer result buf in
    let pos = ref 0 in
    while !pos < numel do
      let len = Int.min host_chunk_cells (numel - !pos) in
      read !pos 0 len;
      write !pos 0 len;
      pos := !pos + len
    done;
    result

let get_used_memory () = Atomic.get used_memory

(** {2 *** Printing ***} *)

let int_dims_to_string ?(with_axis_numbers = false) ?padding dims =
  if Array.is_empty dims then "-"
  else if with_axis_numbers then
    String.concat_array ~sep:" x "
    @@ Array.mapi dims ~f:(fun d s -> Int.to_string d ^ ":" ^ Int.to_string s)
  else
    let dim_strings =
      Array.mapi dims ~f:(fun i dim ->
          match padding with
          | None -> Int.to_string dim
          | Some padding_arr when i < Array.length padding_arr ->
              let unpadded_dim = dim - padding_arr.(i).Ops.left - padding_arr.(i).right in
              let total_padding = padding_arr.(i).left + padding_arr.(i).right in
              if total_padding > 0 then
                Int.to_string unpadded_dim ^ "+" ^ Int.to_string total_padding
              else Int.to_string dim
          | Some _ -> Int.to_string dim)
    in
    String.concat_array ~sep:"x" dim_strings

let concise_float ~prec v =
  (* The C99 standard requires at least two digits for the exponent, but the leading zero is a waste
     of space. Also handles e+0. String-based approach to avoid rounding issues I noticed on
     Windows. *)
  let s = Printf.sprintf "%.*e" (prec + 3) v in
  let s = Str.global_replace (Str.regexp "[0-9][0-9][0-9]e") "e" s in
  let s = Str.global_replace (Str.regexp "e[+-]0+$") "" s in
  let s = Str.global_replace (Str.regexp "e\\([+-]\\)0+\\([1-9]\\)") "e\\1\\2" s in
  s

let render_array ?(brief = false) ?(prefix = "") ?(entries_per_axis = 4) ?(labels = [||]) ~indices
    arr =
  let module B = PrintBox in
  let dims = dims arr in
  let has_nan = fold_as_float ~init:false ~f:(fun has_nan _ v -> has_nan || Float.is_nan v) arr in
  let has_inf =
    fold_as_float ~init:false ~f:(fun has_inf _ v -> has_inf || Float.(v = infinity)) arr
  in
  let has_neg_inf =
    fold_as_float ~init:false
      ~f:(fun has_neg_inf _ v -> has_neg_inf || Float.(v = neg_infinity))
      arr
  in
  let header =
    prefix
    ^ (if has_nan || has_inf || has_neg_inf then " includes" else "")
    ^ (if has_nan then " NaN" else "")
    ^ (if has_inf then " pos. inf." else "")
    ^ if has_neg_inf then " neg. inf." else ""
  in
  if Array.is_empty dims then
    B.vlist ~bars:false
      [
        B.text header;
        B.line
          ("scalar "
          ^ concise_float ~prec:Utils.settings.print_decimals_precision (get_as_float arr [||]));
      ]
  else
    let indices = Array.copy indices in
    let entries_per_axis =
      if entries_per_axis % 2 = 0 then entries_per_axis + 1 else entries_per_axis
    in
    let var_indices =
      Array.filter_mapi indices ~f:(fun i d -> if d <= -1 then Some (5 + d, i) else None)
    in
    let extra_indices =
      [| (0, -1); (1, -1); (2, -1); (3, -1); (4, -1) |]
      |> Array.filter
           ~f:(Fn.non @@ Array.mem var_indices ~equal:(fun (a, _) (b, _) -> Int.equal a b))
    in
    let var_indices = Array.append extra_indices var_indices in
    Array.sort ~compare:(fun (a, _) (b, _) -> Int.compare a b) var_indices;
    let var_indices = Array.map ~f:snd @@ var_indices in
    let ind0, ind1, ind2, ind3, ind4 =
      match var_indices with
      | [| ind0; ind1; ind2; ind3; ind4 |] -> (ind0, ind1, ind2, ind3, ind4)
      | _ -> raise @@ Utils.User_error "render: indices should contain at most 5 negative numbers"
    in
    let labels = Array.map labels ~f:(fun l -> if String.is_empty l then "" else l ^ "=") in
    let entries_per_axis = (entries_per_axis / 2 * 2) + 1 in
    let size0 = if ind0 = -1 then 1 else min dims.(ind0) entries_per_axis in
    let size1 = if ind1 = -1 then 1 else min dims.(ind1) entries_per_axis in
    let size2 = if ind2 = -1 then 1 else min dims.(ind2) entries_per_axis in
    let size3 = if ind3 = -1 then 1 else min dims.(ind3) entries_per_axis in
    let size4 = if ind4 = -1 then 1 else min dims.(ind4) entries_per_axis in
    let no_label ind = Array.length labels <= ind in
    let label0 = if ind0 = -1 || no_label ind0 then "" else labels.(ind0) in
    let label1 = if ind1 = -1 || no_label ind1 then "" else labels.(ind1) in
    let label2 = if ind2 = -1 || no_label ind2 then "" else labels.(ind2) in
    let label3 = if ind3 = -1 || no_label ind3 then "" else labels.(ind3) in
    let label4 = if ind4 = -1 || no_label ind4 then "" else labels.(ind4) in
    (* FIXME: handle ellipsis. *)
    let halfpoint = (entries_per_axis / 2) + 1 in
    let expand i ~ind =
      if dims.(ind) <= entries_per_axis then i
      else if i < halfpoint then i
      else dims.(ind) - entries_per_axis + i
    in
    let update_indices v i j k l =
      if ind0 <> -1 then indices.(ind0) <- expand v ~ind:ind0;
      if ind1 <> -1 then indices.(ind1) <- expand i ~ind:ind1;
      if ind2 <> -1 then indices.(ind2) <- expand j ~ind:ind2;
      if ind3 <> -1 then indices.(ind3) <- expand k ~ind:ind3;
      if ind4 <> -1 then indices.(ind4) <- expand l ~ind:ind4
    in
    let elide_for i ~ind = ind >= 0 && dims.(ind) > entries_per_axis && i + 1 = halfpoint in
    let is_ellipsis () = Array.existsi indices ~f:(fun ind i -> elide_for i ~ind) in
    let inner_grid v i j =
      B.init_grid ~bars:false ~line:size3 ~col:size4 (fun ~line ~col ->
          update_indices v i j line col;
          try
            B.hpad 1 @@ B.line
            @@
            if is_ellipsis () then "..."
            else
              concise_float ~prec:Utils.settings.print_decimals_precision (get_as_float arr indices)
          with Invalid_argument _ ->
            failwith
              [%string
                "Invalid indices: %{int_dims_to_string indices} into array: %{(int_dims_to_string \
                 dims)}"])
    in
    let tag ?pos label ind =
      if ind = -1 then ""
      else
        match pos with
        | Some pos when elide_for pos ~ind -> "~~~~~"
        | Some pos when pos >= 0 ->
            Int.to_string (expand pos ~ind) ^ " @ " ^ label ^ Int.to_string ind
        | _ -> "axis " ^ label ^ Int.to_string ind
    in
    let nlines = if brief then size1 else size1 + 1 in
    let ncols = if brief then size2 else size2 + 1 in
    let outer_grid v =
      (if brief then Fn.id else B.frame ~stretch:false)
      @@ B.init_grid ~bars:true ~line:nlines ~col:ncols (fun ~line ~col ->
          if (not brief) && line = 0 && col = 0 then
            B.lines @@ List.filter ~f:(Fn.non String.is_empty) @@ [ tag ~pos:v label0 ind0 ]
          else if (not brief) && line = 0 then
            B.lines
            @@ List.filter ~f:(Fn.non String.is_empty)
            @@ [ tag ~pos:(col - 1) label2 ind2; tag label4 ind4 ]
          else if (not brief) && col = 0 then
            B.lines
            @@ List.filter ~f:(Fn.non String.is_empty)
            @@ [ tag ~pos:(line - 1) label1 ind1; tag label3 ind3 ]
          else
            let nline = if brief then line else line - 1 in
            let ncol = if brief then col else col - 1 in
            if elide_for ncol ~ind:ind2 || elide_for nline ~ind:ind1 then B.hpad 1 @@ B.line "..."
            else inner_grid v nline ncol)
    in
    let screens =
      B.init_grid ~bars:true ~line:size0 ~col:1 (fun ~line ~col:_ ->
          if elide_for line ~ind:ind0 then B.hpad 1 @@ B.line "..." else outer_grid line)
    in
    (if brief then Fn.id else B.frame ~stretch:false)
    @@ B.vlist ~bars:false [ B.text header; screens ]

let to_doc ?prefix ?entries_per_axis ?labels ~indices arr =
  let box = render_array ?prefix ?entries_per_axis ?labels ~indices arr in
  PPrint.(separate hardline @@ lines (PrintBox_text.to_string box))

let to_doc_inline ~num_batch_axes ~num_output_axes ~num_input_axes ?axes_spec arr =
  let dims = dims arr in
  let num_all_axes = num_batch_axes + num_output_axes + num_input_axes in
  let open PPrint in
  let ind = Array.copy dims in
  let spec_doc =
    match axes_spec with None -> empty | Some spec -> dquotes (string spec) ^^ space
  in
  let rec loop axis =
    let sep =
      if axis < num_batch_axes then string ";"
      else if axis < num_batch_axes + num_output_axes then string ";"
      else string ","
    in
    let open_delim =
      if axis < num_batch_axes then string "[|"
      else if axis < num_batch_axes + num_output_axes then string "["
      else if axis = num_batch_axes + num_output_axes then empty
      else string "("
    in
    let close_delim =
      if axis < num_batch_axes then string "|]"
      else if axis < num_batch_axes + num_output_axes then string "]"
      else if axis = num_batch_axes + num_output_axes then empty
      else string ")"
    in
    if axis = num_all_axes then
      string (Printf.sprintf "%.*f" Utils.settings.print_decimals_precision (get_as_float arr ind))
    else
      group
        (open_delim
        ^^ nest 2
             (break 1
             ^^ separate_map
                  (break 1 ^^ sep ^^ space)
                  (fun i ->
                    ind.(axis) <- i;
                    loop (axis + 1))
                  (List.init dims.(axis) ~f:(fun i -> i)))
        ^^ break 1 ^^ close_delim)
  in
  spec_doc ^^ loop 0

(** {2 *** Binary payload I/O for persistence ***} *)

(** Compute the C-layout linear offset from multi-dimensional index and dims. *)
let linear_offset_of_idx dims idx =
  let offset = ref 0 in
  let stride = ref 1 in
  for i = Array.length dims - 1 downto 0 do
    offset := !offset + (idx.(i) * !stride);
    stride := !stride * dims.(i)
  done;
  !offset

(** Count the number of logical (unpadded) elements in an ndarray. *)
let count_logical_elems ?padding nd =
  let dims = dims nd in
  if Array.is_empty dims then 1
  else
    Array.foldi dims ~init:1 ~f:(fun axis acc d ->
        match padding with
        | None -> acc * d
        | Some padding_arr when axis < Array.length padding_arr ->
            acc * (d - padding_arr.(axis).Ops.left - padding_arr.(axis).Ops.right)
        | Some _ -> acc * d)

let write_payload_to_channel ?padding nd oc =
  let prec = get_prec nd in
  let elem_bytes = Ops.prec_in_bytes prec in
  let n_elems = count_logical_elems ?padding nd in
  let buf = Bytes.create (n_elems * elem_bytes) in
  let pos = ref 0 in
  let write_elem (type ocaml elt_t) (prec : (ocaml, elt_t) Ops.precision)
      (arr : (ocaml, elt_t) bigarray) =
    let dims = A.dims arr in
    let idx = Array.create ~len:(Array.length dims) 0 in
    let rec iter axis =
      if axis = Array.length dims then begin
        let adjusted_idx = adjust_idx_for_padding ?padding idx in
        (match prec with
        | Ops.Byte ->
            let v = A.get arr adjusted_idx in
            Bytes.set buf !pos v
        | Ops.Fp8 ->
            let v = A.get arr adjusted_idx in
            Bytes.set buf !pos v
        | Ops.Uint16 ->
            let v = A.get arr adjusted_idx in
            Stdlib.Bytes.set_int16_le buf !pos v
        | Ops.Bfloat16 ->
            let v = A.get arr adjusted_idx in
            Stdlib.Bytes.set_int16_le buf !pos v
        | Ops.Half ->
            let v = A.get arr adjusted_idx in
            Stdlib.Bytes.set_int16_le buf !pos (Ops.single_to_half v)
        | Ops.Int32 ->
            let v = A.get arr adjusted_idx in
            Stdlib.Bytes.set_int32_le buf !pos v
        | Ops.Uint32 ->
            let v = A.get arr adjusted_idx in
            Stdlib.Bytes.set_int32_le buf !pos v
        | Ops.Single ->
            let v = A.get arr adjusted_idx in
            Stdlib.Bytes.set_int32_le buf !pos (Int32.bits_of_float v)
        | Ops.Int64 ->
            let v = A.get arr adjusted_idx in
            Stdlib.Bytes.set_int64_le buf !pos v
        | Ops.Uint64 ->
            let v = A.get arr adjusted_idx in
            Stdlib.Bytes.set_int64_le buf !pos v
        | Ops.Double ->
            let v = A.get arr adjusted_idx in
            Stdlib.Bytes.set_int64_le buf !pos (Int64.bits_of_float v)
        | Ops.Uint4x32 ->
            (* Raw byte access to preserve arbitrary bit patterns without float conversion. *)
            let base = bigarray_start_not_managed arr in
            let lin_off = linear_offset_of_idx dims adjusted_idx in
            let byte_off = lin_off * 16 in
            let char_ptr = Ctypes.(from_voidp char (ptr_of_raw_address base)) in
            for j = 0 to 15 do
              Bytes.set buf (!pos + j) Ctypes.(!@(char_ptr +@ (byte_off + j)))
            done);
        pos := !pos + elem_bytes
      end
      else
        let end_idx = compute_end_idx ?padding dims axis in
        for p = 0 to end_idx do
          idx.(axis) <- p;
          iter (axis + 1)
        done
    in
    if Array.is_empty dims then begin
      (* Scalar: single element *)
      (match prec with
      | Ops.Byte -> Bytes.set buf !pos (A.get arr [||])
      | Ops.Fp8 -> Bytes.set buf !pos (A.get arr [||])
      | Ops.Uint16 -> Stdlib.Bytes.set_int16_le buf !pos (A.get arr [||])
      | Ops.Bfloat16 -> Stdlib.Bytes.set_int16_le buf !pos (A.get arr [||])
      | Ops.Half -> Stdlib.Bytes.set_int16_le buf !pos (Ops.single_to_half (A.get arr [||]))
      | Ops.Int32 -> Stdlib.Bytes.set_int32_le buf !pos (A.get arr [||])
      | Ops.Uint32 -> Stdlib.Bytes.set_int32_le buf !pos (A.get arr [||])
      | Ops.Single -> Stdlib.Bytes.set_int32_le buf !pos (Int32.bits_of_float (A.get arr [||]))
      | Ops.Int64 -> Stdlib.Bytes.set_int64_le buf !pos (A.get arr [||])
      | Ops.Uint64 -> Stdlib.Bytes.set_int64_le buf !pos (A.get arr [||])
      | Ops.Double -> Stdlib.Bytes.set_int64_le buf !pos (Int64.bits_of_float (A.get arr [||]))
      | Ops.Uint4x32 ->
          let base = bigarray_start_not_managed arr in
          let char_ptr = Ctypes.(from_voidp char (ptr_of_raw_address base)) in
          for j = 0 to 15 do
            Bytes.set buf (!pos + j) Ctypes.(!@(char_ptr +@ j))
          done);
      pos := !pos + elem_bytes
    end
    else iter 0
  in
  apply_with_prec { f = write_elem } nd;
  Stdlib.Out_channel.output_bytes oc buf;
  Bytes.length buf

let read_payload_from_channel ?padding nd ic n_bytes =
  let buf = Bytes.create n_bytes in
  (try Stdlib.really_input ic buf 0 n_bytes
   with End_of_file -> failwith "read_payload_from_channel: unexpected end of file");
  let prec = get_prec nd in
  let elem_bytes = Ops.prec_in_bytes prec in
  let pos = ref 0 in
  let read_elem (type ocaml elt_t) (prec : (ocaml, elt_t) Ops.precision)
      (arr : (ocaml, elt_t) bigarray) =
    let dims = A.dims arr in
    let idx = Array.create ~len:(Array.length dims) 0 in
    let rec iter axis =
      if axis = Array.length dims then begin
        let adjusted_idx = adjust_idx_for_padding ?padding idx in
        (match prec with
        | Ops.Byte -> A.set arr adjusted_idx (Bytes.get buf !pos)
        | Ops.Fp8 -> A.set arr adjusted_idx (Bytes.get buf !pos)
        | Ops.Uint16 -> A.set arr adjusted_idx (Stdlib.Bytes.get_uint16_le buf !pos)
        | Ops.Bfloat16 -> A.set arr adjusted_idx (Stdlib.Bytes.get_uint16_le buf !pos)
        | Ops.Half ->
            A.set arr adjusted_idx (Ops.half_to_single (Stdlib.Bytes.get_uint16_le buf !pos))
        | Ops.Int32 -> A.set arr adjusted_idx (Stdlib.Bytes.get_int32_le buf !pos)
        | Ops.Uint32 -> A.set arr adjusted_idx (Stdlib.Bytes.get_int32_le buf !pos)
        | Ops.Single ->
            A.set arr adjusted_idx (Int32.float_of_bits (Stdlib.Bytes.get_int32_le buf !pos))
        | Ops.Int64 -> A.set arr adjusted_idx (Stdlib.Bytes.get_int64_le buf !pos)
        | Ops.Uint64 -> A.set arr adjusted_idx (Stdlib.Bytes.get_int64_le buf !pos)
        | Ops.Double ->
            A.set arr adjusted_idx (Int64.float_of_bits (Stdlib.Bytes.get_int64_le buf !pos))
        | Ops.Uint4x32 ->
            let base = bigarray_start_not_managed arr in
            let lin_off = linear_offset_of_idx dims adjusted_idx in
            let byte_off = lin_off * 16 in
            let char_ptr = Ctypes.(from_voidp char (ptr_of_raw_address base)) in
            for j = 0 to 15 do
              Ctypes.(char_ptr +@ (byte_off + j) <-@ Bytes.get buf (!pos + j))
            done);
        pos := !pos + elem_bytes
      end
      else
        let end_idx = compute_end_idx ?padding dims axis in
        for p = 0 to end_idx do
          idx.(axis) <- p;
          iter (axis + 1)
        done
    in
    if Array.is_empty dims then begin
      (match prec with
      | Ops.Byte -> A.set arr [||] (Bytes.get buf !pos)
      | Ops.Fp8 -> A.set arr [||] (Bytes.get buf !pos)
      | Ops.Uint16 -> A.set arr [||] (Stdlib.Bytes.get_uint16_le buf !pos)
      | Ops.Bfloat16 -> A.set arr [||] (Stdlib.Bytes.get_uint16_le buf !pos)
      | Ops.Half -> A.set arr [||] (Ops.half_to_single (Stdlib.Bytes.get_uint16_le buf !pos))
      | Ops.Int32 -> A.set arr [||] (Stdlib.Bytes.get_int32_le buf !pos)
      | Ops.Uint32 -> A.set arr [||] (Stdlib.Bytes.get_int32_le buf !pos)
      | Ops.Single -> A.set arr [||] (Int32.float_of_bits (Stdlib.Bytes.get_int32_le buf !pos))
      | Ops.Int64 -> A.set arr [||] (Stdlib.Bytes.get_int64_le buf !pos)
      | Ops.Uint64 -> A.set arr [||] (Stdlib.Bytes.get_int64_le buf !pos)
      | Ops.Double -> A.set arr [||] (Int64.float_of_bits (Stdlib.Bytes.get_int64_le buf !pos))
      | Ops.Uint4x32 ->
          let base = bigarray_start_not_managed arr in
          let char_ptr = Ctypes.(from_voidp char (ptr_of_raw_address base)) in
          for j = 0 to 15 do
            Ctypes.(char_ptr +@ j <-@ Bytes.get buf (!pos + j))
          done);
      pos := !pos + elem_bytes
    end
    else iter 0
  in
  apply_with_prec { f = read_elem } nd

(** {2 *** Payload ingestion: mapped or decoded ***} *)

type ingestion = Mapped | Decoded

let mapped_count = Atomic.make 0
let decoded_count = Atomic.make 0
let ingestion_counts () = (Atomic.get mapped_count, Atomic.get decoded_count)

let ingest_payload ?padding ?(mmap = true) ~(debug : string) (prec : Ops.prec) ~(dims : int array)
    ~(byte_offset : int) ~(nbytes : int) (ic : Stdlib.in_channel) =
  let numel = Array.fold dims ~init:1 ~f:( * ) in
  if
    mmap && Option.is_none padding
    && (not (Array.is_empty dims))
    && nbytes = numel * Ops.prec_in_bytes prec
    && mappable_file_region ~prec ~byte_offset ~nbytes
  then begin
    Atomic.incr mapped_count;
    (map_file_array prec ~dims ~byte_offset (Unix.descr_of_in_channel ic), Mapped)
  end
  else begin
    Atomic.incr decoded_count;
    let nd = create_array ~debug prec ~dims ~padding in
    Stdlib.seek_in ic byte_offset;
    read_payload_from_channel ?padding:(Option.map ~f:fst padding) nd ic nbytes;
    (nd, Decoded)
  end

let payloads_equal ?padding nd1 nd2 =
  let prec1 = get_prec nd1 and prec2 = get_prec nd2 in
  if not (Ops.equal_prec prec1 prec2) then false
  else
    let elem_bytes = Ops.prec_in_bytes prec1 in
    let n_elems = count_logical_elems ?padding nd1 in
    let n_bytes = n_elems * elem_bytes in
    let buf1 = Bytes.create n_bytes and buf2 = Bytes.create n_bytes in
    let write_to_buf buf nd =
      let pos = ref 0 in
      let write_elem (type ocaml elt_t) (prec : (ocaml, elt_t) Ops.precision)
          (arr : (ocaml, elt_t) bigarray) =
        let dims = A.dims arr in
        let idx = Array.create ~len:(Array.length dims) 0 in
        let rec iter axis =
          if axis = Array.length dims then begin
            let adjusted_idx = adjust_idx_for_padding ?padding idx in
            (match prec with
            | Ops.Byte -> Bytes.set buf !pos (A.get arr adjusted_idx)
            | Ops.Fp8 -> Bytes.set buf !pos (A.get arr adjusted_idx)
            | Ops.Uint16 -> Stdlib.Bytes.set_int16_le buf !pos (A.get arr adjusted_idx)
            | Ops.Bfloat16 -> Stdlib.Bytes.set_int16_le buf !pos (A.get arr adjusted_idx)
            | Ops.Half ->
                Stdlib.Bytes.set_int16_le buf !pos (Ops.single_to_half (A.get arr adjusted_idx))
            | Ops.Int32 -> Stdlib.Bytes.set_int32_le buf !pos (A.get arr adjusted_idx)
            | Ops.Uint32 -> Stdlib.Bytes.set_int32_le buf !pos (A.get arr adjusted_idx)
            | Ops.Single ->
                Stdlib.Bytes.set_int32_le buf !pos (Int32.bits_of_float (A.get arr adjusted_idx))
            | Ops.Int64 -> Stdlib.Bytes.set_int64_le buf !pos (A.get arr adjusted_idx)
            | Ops.Uint64 -> Stdlib.Bytes.set_int64_le buf !pos (A.get arr adjusted_idx)
            | Ops.Double ->
                Stdlib.Bytes.set_int64_le buf !pos (Int64.bits_of_float (A.get arr adjusted_idx))
            | Ops.Uint4x32 ->
                let base = bigarray_start_not_managed arr in
                let lin_off = linear_offset_of_idx dims adjusted_idx in
                let byte_off = lin_off * 16 in
                let char_ptr = Ctypes.(from_voidp char (ptr_of_raw_address base)) in
                for j = 0 to 15 do
                  Bytes.set buf (!pos + j) Ctypes.(!@(char_ptr +@ (byte_off + j)))
                done);
            pos := !pos + elem_bytes
          end
          else
            let end_idx = compute_end_idx ?padding dims axis in
            for p = 0 to end_idx do
              idx.(axis) <- p;
              iter (axis + 1)
            done
        in
        if Array.is_empty dims then begin
          (match prec with
          | Ops.Byte -> Bytes.set buf !pos (A.get arr [||])
          | Ops.Fp8 -> Bytes.set buf !pos (A.get arr [||])
          | Ops.Uint16 -> Stdlib.Bytes.set_int16_le buf !pos (A.get arr [||])
          | Ops.Bfloat16 -> Stdlib.Bytes.set_int16_le buf !pos (A.get arr [||])
          | Ops.Half -> Stdlib.Bytes.set_int16_le buf !pos (Ops.single_to_half (A.get arr [||]))
          | Ops.Int32 -> Stdlib.Bytes.set_int32_le buf !pos (A.get arr [||])
          | Ops.Uint32 -> Stdlib.Bytes.set_int32_le buf !pos (A.get arr [||])
          | Ops.Single -> Stdlib.Bytes.set_int32_le buf !pos (Int32.bits_of_float (A.get arr [||]))
          | Ops.Int64 -> Stdlib.Bytes.set_int64_le buf !pos (A.get arr [||])
          | Ops.Uint64 -> Stdlib.Bytes.set_int64_le buf !pos (A.get arr [||])
          | Ops.Double -> Stdlib.Bytes.set_int64_le buf !pos (Int64.bits_of_float (A.get arr [||]))
          | Ops.Uint4x32 ->
              let base = bigarray_start_not_managed arr in
              let char_ptr = Ctypes.(from_voidp char (ptr_of_raw_address base)) in
              for j = 0 to 15 do
                Bytes.set buf (!pos + j) Ctypes.(!@(char_ptr +@ j))
              done);
          pos := !pos + elem_bytes
        end
        else iter 0
      in
      apply_with_prec { f = write_elem } nd
    in
    write_to_buf buf1 nd1;
    write_to_buf buf2 nd2;
    Bytes.equal buf1 buf2
