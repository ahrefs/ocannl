(* gh-ocannl-3157: the bounds a pool-parallel [Grid] chunk computes for itself stay inside the loop
   index type, up to the widest extent that type holds.

   A loop of [2^31 - 1] iterations is too long to run and no node need be that wide, so the chunk's
   [_lo] and [_hi] declarations are rendered in memory and evaluated here, for both ways of starting
   the chunks. The evaluator refuses any value outside the index type, in the arm of a conditional C
   would take: that is stricter than C, whose arithmetic may be wider ([size_t] under
   [dispatch_apply]). It reads the integer expressions the renderer emits today and fails on any
   other token.

   An uneven extent then runs on the cc pool, which is [dispatch_apply] on macOS and OpenMP
   elsewhere. The serial rendering of a loop this wide is not covered. *)

open Base
module LL = Ir.Low_level
module Checked = Ir.Indexing.Checked.Int
open Ll_test
open Verdict.Claims

type width = Narrow | Wide

let index_range = function
  | Narrow -> (Int.of_int32_exn Int32.min_value, Int.of_int32_exn Int32.max_value)
  | Wide -> (Int.min_value, Int.max_value)

exception Unread of string

let tokens text =
  let is_word ch = Char.is_alphanum ch || Char.equal ch '_' in
  let rec go acc = function
    | [] -> List.rev acc
    | ch :: rest when Char.is_whitespace ch -> go acc rest
    | ch :: _ as chars when is_word ch ->
        let word, rest = List.split_while chars ~f:is_word in
        go (String.of_char_list word :: acc) rest
    | (('<' | '>') as ch) :: '=' :: rest -> go (String.of_char_list [ ch; '=' ] :: acc) rest
    | ch :: rest -> go (String.of_char ch :: acc) rest
  in
  go [] (String.to_list text)

(* The value of a C integer expression, or [None] when one the evaluation reaches leaves [lo, hi],
   or does not fit the type it is cast to. Each parser returns a delayed value, so an untaken arm is
   read and never computed. *)
let eval ~range:(lo, hi) ~env text =
  let lift2 f a b () = Option.bind (a ()) ~f:(fun a -> Option.bind (b ()) ~f:(f a)) in
  let rec cond toks =
    let test, toks = comparison toks in
    match toks with
    | "?" :: toks -> (
        let yes, toks = cond toks in
        match toks with
        | ":" :: toks ->
            let no, toks = cond toks in
            ((fun () -> Option.bind (test ()) ~f:(fun t -> if t <> 0 then yes () else no ())), toks)
        | _ -> raise (Unread text))
    | _ -> (test, toks)
  and comparison toks =
    let left, toks = sum toks in
    let compare op toks =
      let right, toks = sum toks in
      (lift2 (fun a b -> Some (Bool.to_int (op a b))) left right, toks)
    in
    match toks with
    | "<" :: toks -> compare ( < ) toks
    | "<=" :: toks -> compare ( <= ) toks
    | ">" :: toks -> compare ( > ) toks
    | ">=" :: toks -> compare ( >= ) toks
    | _ -> (left, toks)
  and sum toks =
    let rec more left = function
      | "+" :: toks -> arith Checked.add left toks
      | "-" :: toks -> arith Checked.sub left toks
      | toks -> (left, toks)
    and arith op left toks =
      let right, toks = product toks in
      more (lift2 (fun a b -> op ~lo ~hi a b) left right) toks
    in
    let left, toks = product toks in
    more left toks
  and product toks =
    let rec more left = function
      | "*" :: toks ->
          let right, toks = operand toks in
          more (lift2 (fun a b -> Checked.mul ~lo ~hi a b) left right) toks
      | toks -> (left, toks)
    in
    let left, toks = operand toks in
    more left toks
  and operand = function
    | "(" :: (("int32_t" | "int64_t") as ty) :: ")" :: toks ->
        let lo, hi = index_range (if String.equal ty "int32_t" then Narrow else Wide) in
        let value, toks = operand toks in
        ((fun () -> Option.bind (value ()) ~f:(Checked.in_range ~lo ~hi)), toks)
    | "(" :: toks -> (
        let inner, toks = cond toks in
        match toks with ")" :: toks -> (inner, toks) | _ -> raise (Unread text))
    | word :: toks ->
        let value =
          match (Int.of_string_opt word, List.Assoc.find env word ~equal:String.equal) with
          | Some n, _ | None, Some n -> n
          | None, None -> raise (Unread text)
        in
        ((fun () -> Checked.in_range ~lo ~hi value), toks)
    | [] -> raise (Unread text)
  in
  match cond (tokens text) with value, [] -> value () | _ -> raise (Unread text)

let with_width width f =
  let settings = Utils.settings in
  let large = settings.large_models and logging = settings.debug_log_from_routines in
  Exn.protect
    ~finally:(fun () ->
      settings.large_models <- large;
      settings.debug_log_from_routines <- logging)
    ~f:(fun () ->
      settings.large_models <- (match width with Narrow -> false | Wide -> true);
      (* Logging serializes Grid loops. *)
      settings.debug_log_from_routines <- false;
      f ())

let out = node_factory ~first_id:315700 ~dims:[| 23 |] () "pool_bounds"

let grid to_ =
  let i = sym () in
  (i, loop ~axis:LL.Grid ~upto:to_ i (set_at out (iter i) (tick i)))

let opt = optimize ~requests:(stored out) ~name:"pool_bounds" (snd (grid 22))

type rendered = { ident : string; nchunks : int; lo : string; hi : string; header : string }

(* Only the loop's bound is widened: nothing here is compiled or run. *)
let render_llc ~width ~syntax ~chunks (i, llc) =
  with_width width (fun () ->
      let module Pool = Ir.C_syntax.C_syntax (struct
        include Ir.C_syntax.Pure_C_config (struct
          let procs = [| opt.LL.llc |]
          let full_printf_support = true
        end)

        let parallel_grid_syntax = syntax
        let parallel_grid_chunks = chunks
      end) in
      let ident = Ir.Indexing.symbol_ident i in
      let _, doc, _ = Pool.compile_proc ~name:"pool_bounds" [] (sealed { opt with LL.llc }) in
      let lines = List.map (String.split_lines (Pool.doc_to_string doc)) ~f:String.strip in
      let ty = match width with Narrow -> "int32_t" | Wide -> "int64_t" in
      let line_after prefix =
        List.find_map_exn lines ~f:(fun line -> String.chop_prefix line ~prefix)
      in
      let initializer_ suffix =
        String.chop_suffix_exn ~suffix:";"
          (line_after ("const " ^ ty ^ " " ^ ident ^ suffix ^ " = "))
      in
      {
        ident;
        nchunks =
          Stdlib.Scanf.sscanf (line_after "/* Pool-backed Grid rendering: ") "%d chunks" Fn.id;
        lo = initializer_ "_lo";
        hi = initializer_ "_hi";
        header = line_after ("for (" ^ ty ^ " " ^ ident ^ " = ");
      })

let render ~width ~syntax ~chunks ~to_ = render_llc ~width ~syntax ~chunks (grid to_)

let bounds ~width r chunk =
  let range = index_range width in
  let env = [ (r.ident ^ "_chunk", chunk) ] in
  Option.bind (eval ~range ~env r.lo) ~f:(fun lo ->
      Option.map (eval ~range ~env:((r.ident ^ "_lo", lo) :: env) r.hi) ~f:(fun hi -> (lo, hi)))

(* Every chunk starts where the one before it ended, from zero to the extent. *)
let tiles ~width ~extent r =
  let rec from chunk start =
    if chunk = r.nchunks then start = extent
    else
      match bounds ~width r chunk with
      | Some (lo, hi) -> lo = start && hi > lo && from (chunk + 1) hi
      | None -> false
  in
  from 0 0

let refused ~width ~syntax ~why loop =
  match render_llc ~width ~syntax ~chunks:2 loop with
  | (_ : rendered) -> false
  | exception
      Ir.Schedule_outcome.Cause_at
        ( Ir.Schedule_outcome.Backend_codegen,
          Ir.Schedule_outcome.Unsupported { feature = "pool_grid_extent"; detail } ) ->
      String.is_substring detail ~substring:why

(* A legal schedule whose loop is wider than any node 32-bit indices admit. *)
let padded_past_int32 () =
  let i = sym () in
  let llc = loop ~upto:(snd (index_range Narrow) - 1) i (set_at out (iter i) (tick i)) in
  match
    with_width Narrow (fun () ->
        Ir.Schedule.(
          apply_classified
            [ Pad { axis = i; to_multiple_of = 2 }; Retype { axis = i; ty = LL.Grid } ]
            { opt with LL.llc }))
  with
  | Ok padded -> (i, padded.LL.llc)
  | Error _ -> failwith "cc_pool_chunk_bounds: Pad refused the largest 32-bit extent"

let () =
  let widest = snd (index_range Narrow) in
  List.iter
    [ ("dispatch_apply", `Dispatch); ("OpenMP", `Openmp) ]
    ~f:(fun (pool, syntax) ->
      let claim what = p (pool ^ ": " ^ what) in
      let last = render ~width:Narrow ~syntax ~chunks:2 ~to_:(widest - 1) in
      claim "the last of two chunks of 2^31 - 1 iterations is [2^30, 2^31 - 1)"
        (match bounds ~width:Narrow last (last.nchunks - 1) with
        | Some (lo, hi) -> lo = 1 lsl 30 && hi = widest
        | None -> false);
      claim "the chunk's loop runs between its two bounds"
        (String.is_prefix last.header
           ~prefix:
             (Printf.sprintf "%s_lo; %s < %s_hi; ++%s)" last.ident last.ident last.ident last.ident));
      p_all
        (pool ^ ": the chunks tile the extent inside the index type")
        ~f:(fun (width, extent, chunks) ->
          tiles ~width ~extent (render ~width ~syntax ~chunks ~to_:(extent - 1)))
        [
          (Narrow, 23, 4);
          (Narrow, 24, 4);
          (Narrow, 3, 64);
          (Narrow, widest - 1, 2);
          (Narrow, widest, 7);
          (Narrow, widest, 64);
          (Wide, widest + 1, 2);
          (Wide, Int.max_value, 2);
          (Wide, Int.max_value, 7);
        ];
      let past_int32 = "exceeds the 32-bit loop index type" in
      claim "an extent past the 32-bit index type is refused"
        (refused ~width:Narrow ~syntax ~why:past_int32 (grid widest));
      claim "a loop padded past the 32-bit index type is refused"
        (refused ~width:Narrow ~syntax ~why:past_int32 (padded_past_int32 ()));
      claim "an extent past the compiler's integers is refused as that"
        (refused ~width:Wide ~syntax ~why:"overflows the compiler's integers" (grid Int.max_value)))

(* The rule states four chunks and no launch floor: chunks of 6, 6, 6 and 5. *)
let () =
  let has_pool, pooled, values =
    with_width Narrow (fun () ->
        execute_then ~ctx:(Context.cpu ()) ~name:"pool_bounds" opt ~seed:[] ~read:[ out ]
          (fun _ routine values ->
            ( Context.Cc_backend.pool_parallel_grid (),
              List.exists routine.Context.grid.loops ~f:(fun e ->
                  match e.Ir.C_syntax.site with Grid_pool _ -> true | Grid_serial _ -> false),
              values )))
  in
  gated ~aggregation:`Environment ~when_:has_pool ~on:"cc without a native pool"
    "the uneven Grid loop ran on the pool" pooled;
  p "every cell of the uneven extent is computed"
    (Array.equal Float.equal (List.hd_exn values)
       (Array.init 23 ~f:(fun i -> Float.of_int (i + 1))))
