(* gh-ocannl-3157, gh-ocannl-3204: every loop the renderer accepts ends, and the bounds a
   pool-parallel [Grid] chunk computes for itself stay inside the loop index type, up to the widest
   extent that type holds. A wider extent is refused, whichever rendering the loop would take.

   A loop of [2^31 - 1] iterations is too long to run and no node need be that wide, so the chunk's
   [_lo] and [_hi] declarations are rendered in memory and evaluated here, for both ways of starting
   the chunks. The evaluator refuses any value outside the index type, in the arm of a conditional C
   would take: that is stricter than C, whose arithmetic may be wider ([size_t] under
   [dispatch_apply]). It reads the integer expressions the renderer emits today and fails on any
   other token.

   The serial, scan and vectorized headers are read the same way: the index at which the loop stops
   is inside the index type, and the condition is false there.

   An uneven extent then runs on the cc pool, which is [dispatch_apply] on macOS and OpenMP
   elsewhere. *)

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
    | "-" :: toks ->
        let value, toks = operand toks in
        ((fun () -> Option.bind (value ()) ~f:(Checked.neg ~lo ~hi)), toks)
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
let render_lines ?(opt = opt) ?(vector_bytes = 0) ?(entry = `Routine) ~width ~syntax ~chunks llc =
  with_width width (fun () ->
      let module Pool = Ir.C_syntax.C_syntax (struct
        include Ir.C_syntax.Pure_C_config (struct
          let procs = [| opt.LL.llc |]
          let full_printf_support = true
        end)

        let parallel_grid_syntax = syntax
        let parallel_grid_chunks = chunks
        let vector_file = { Ir.Vector_file.bytes = vector_bytes; registers = 0 }
      end) in
      let proc = sealed { opt with LL.llc } in
      let doc =
        match entry with
        | `Routine ->
            let _, doc, _ =
              Pool.compile_proc
                (Ir.Schedule.or_decline_kernel (Pool.check_kernel ~name:"pool_bounds" [] proc))
            in
            doc
        | `Body -> Pool.compile_main (Pool.create_render_ctx ~name:"pool_bounds" proc) llc
      in
      List.map (String.split_lines (Pool.doc_to_string doc)) ~f:String.strip)

let c_type = function Narrow -> "int32_t" | Wide -> "int64_t"

let render_llc ~width ~syntax ~chunks (i, llc) =
  let lines = render_lines ~width ~syntax ~chunks llc in
  let ident = Ir.Indexing.symbol_ident i in
  let ty = c_type width in
  let line_after prefix =
    List.find_map_exn lines ~f:(fun line -> String.chop_prefix line ~prefix)
  in
  let initializer_ suffix =
    String.chop_suffix_exn ~suffix:";" (line_after ("const " ^ ty ^ " " ^ ident ^ suffix ^ " = "))
  in
  {
    ident;
    nchunks = Stdlib.Scanf.sscanf (line_after "/* Pool-backed Grid rendering: ") "%d chunks" Fn.id;
    lo = initializer_ "_lo";
    hi = initializer_ "_hi";
    header = line_after ("for (" ^ ty ^ " " ^ ident ^ " = ");
  }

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

let refused ?vector_bytes ?entry ~width ~syntax ~why (i, llc) =
  match render_lines ?vector_bytes ?entry ~width ~syntax ~chunks:2 llc with
  | (_ : string list) -> false
  | exception
      Ir.Schedule_outcome.Cause_at
        ( Ir.Schedule_outcome.Backend_codegen,
          Ir.Schedule_outcome.Unsupported { feature = "loop_index_extent"; detail } ) ->
      String.is_substring detail ~substring:why
      && String.is_substring detail ~substring:("the loop " ^ Ir.Indexing.symbol_ident i ^ " ")

(* A legal schedule whose loop is wider than any node 32-bit indices admit. *)
let padded_past_int32 axis_type =
  let i = sym () in
  let llc = loop ~upto:(snd (index_range Narrow) - 1) i (set_at out (iter i) (tick i)) in
  match
    with_width Narrow (fun () ->
        Ir.Schedule.(
          apply_classified
            [ Pad { axis = i; to_multiple_of = 2 }; Retype { axis = i; ty = axis_type } ]
            { opt with LL.llc }))
  with
  | Ok padded -> (i, padded.LL.llc)
  | Error _ -> failwith "cc_pool_chunk_bounds: Pad refused the largest 32-bit extent"

let past_int32 = "exceeds the 32-bit loop index type"
let past_int = "overflows the compiler's integers"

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
      claim "an extent past the 32-bit index type is refused"
        (refused ~width:Narrow ~syntax ~why:past_int32 (grid widest));
      claim "a loop padded past the 32-bit index type is refused"
        (refused ~width:Narrow ~syntax ~why:past_int32 (padded_past_int32 LL.Grid));
      claim "an extent past the compiler's integers is refused as that"
        (refused ~width:Wide ~syntax ~why:past_int (grid Int.max_value)))

(* The three clauses of each [for] header that steps the index [ident]. *)
let headers ~ident lines =
  List.filter_map lines ~f:(fun line ->
      Option.bind (String.chop_prefix line ~prefix:"for (") ~f:(fun rest ->
          match String.split (String.prefix rest (String.rindex_exn rest ')')) ~on:';' with
          | [ start; test; step ] when String.is_substring step ~substring:ident ->
              Some (String.strip start, String.strip test, String.strip step)
          | _ -> None))

(* The loop runs its [last] iteration and stops at the next index, both computed inside the index
   type. *)
let stops_after ~width ~last ~by test ident =
  let range = index_range width in
  let holds i = eval ~range ~env:[ (ident, i) ] test in
  Option.equal Int.equal (holds last) (Some 1)
  && Option.value_map ~default:false
       (Checked.add ~lo:(fst range) ~hi:(snd range) last by)
       ~f:(fun past -> Option.equal Int.equal (holds past) (Some 0))

type counted = Serial | Forward | Backward

let scan_state =
  node_factory ~first_id:320400 ~dims:[| 1 |] ()
    ~kind:(Minted { role = Minted_virtual; by = Site "99:test-setup" })
    "pool_bounds_state"

let counted ?(from_ = 0) kind to_ =
  let i = sym () in
  ( i,
    match kind with
    | Serial -> loop ~from_ ~upto:to_ i (set_at out (iter i) (tick i))
    | (Forward | Backward) as kind ->
        let cr = carry ~init:(c 0.) scan_state in
        let direction = match kind with Backward -> LL.Backward | _ -> LL.Forward in
        scan ~direction ~from_ ~upto:to_ i ~carried:[ cr ]
          (seq (set_next cr (add (prev cr) (tick i))) (set_at out (iter i) (next cr))) )

(* The only loop over [ident] is a scalar one from [first] to [last]. *)
let one_scalar_loop ~width ~first ~last ident lines =
  let by, step = if last < first then (-1, "--") else (1, "++") in
  match headers ~ident lines with
  | [ (start, test, stepping) ] ->
      String.equal start (Printf.sprintf "%s %s = %d" (c_type width) ident first)
      && String.equal stepping (step ^ ident)
      && stops_after ~width ~last ~by test ident
  | _ -> false

let ends ~width ?(from_ = 0) kind to_ =
  let i, llc = counted ~from_ kind to_ in
  let first, last = match kind with Serial | Forward -> (from_, to_) | Backward -> (to_, from_) in
  one_scalar_loop ~width ~first ~last (Ir.Indexing.symbol_ident i)
    (render_lines ~width ~syntax:`None ~chunks:2 llc)

let () =
  let widest = snd (index_range Narrow) in
  List.iter
    [ ("a serial loop", Serial); ("a forward scan", Forward); ("a backward scan", Backward) ]
    ~f:(fun (name, kind) ->
      let claim what = p (name ^ ": " ^ what) in
      p_all
        (name ^ ": the header stops inside the index type")
        ~f:(fun (width, extent) -> ends ~width kind (extent - 1))
        [ (Narrow, 23); (Narrow, widest); (Wide, widest + 1); (Wide, Int.max_value) ];
      claim "an extent past the 32-bit index type is refused"
        (refused ~width:Narrow ~syntax:`None ~why:past_int32 (counted kind widest));
      claim "an extent past the compiler's integers is refused as that"
        (refused ~width:Wide ~syntax:`None ~why:past_int (counted kind Int.max_value)));
  let lowest = fst (index_range Narrow) in
  p "a backward scan ends one above the smallest index"
    (ends ~width:Narrow ~from_:(lowest + 1) Backward (lowest + 3));
  p "a backward scan down to the smallest index is refused"
    (refused ~width:Narrow ~syntax:`None ~why:past_int32
       (counted ~from_:lowest Backward (lowest + 2)));
  p "sibling loops that share an index are counted one by one"
    (let i = sym () in
     let once at = loop ~from_:at ~upto:at i (set_at out (fixed 0) (tick i)) in
     let llc = seq (once 0) (once Int.max_value) in
     let ident = Ir.Indexing.symbol_ident i in
     List.length (headers ~ident (render_lines ~width:Wide ~syntax:`None ~chunks:2 llc)) = 2);
  p "a loop padded past the 32-bit index type is refused when it stays serial"
    (refused ~width:Narrow ~syntax:`None ~why:past_int32 (padded_past_int32 LL.Serial))

(* A body rendered on its own, without [compile_proc], meets the same refusal. *)
let () =
  let widest = snd (index_range Narrow) and lowest = fst (index_range Narrow) in
  let refused = refused ~entry:`Body in
  p "body only: a loop padded past the 32-bit index type is refused when it stays serial"
    (refused ~width:Narrow ~syntax:`None ~why:past_int32 (padded_past_int32 LL.Serial));
  p "body only: a loop padded past the 32-bit index type is refused on the pool"
    (refused ~width:Narrow ~syntax:`Openmp ~why:past_int32 (padded_past_int32 LL.Grid));
  p "body only: a pool extent past the compiler's integers is refused as that"
    (refused ~width:Wide ~syntax:`Openmp ~why:past_int (grid Int.max_value));
  p "body only: a backward scan down to the smallest index is refused"
    (refused ~width:Narrow ~syntax:`None ~why:past_int32
       (counted ~from_:lowest Backward (lowest + 2)));
  let i, llc = counted Serial (widest - 1) in
  p "body only: the largest accepted serial loop ends"
    (one_scalar_loop ~width:Narrow ~first:0 ~last:(widest - 1) (Ir.Indexing.symbol_ident i)
       (render_lines ~entry:`Body ~width:Narrow ~syntax:`None ~chunks:2 llc))

(* [Schedule.Validated.check], which renders nothing, finds the same loops illegal by the same
   limits. *)
let () =
  let widest = snd (index_range Narrow) and lowest = fst (index_range Narrow) in
  let verdict (width, (i, llc)) =
    with_width width (fun () ->
        match Ir.Schedule.Validated.check ~facts:(cc_legality_facts ()) { opt with LL.llc } with
        | Ok (_ : Ir.Schedule.Validated.t) -> `Legal
        | Error (Ir.Schedule.Loop_index_extent { index; limit; _ })
          when Ir.Indexing.equal_symbol index i ->
            `Refused limit
        | Error _ -> `Other)
  in
  let refused_by limit case =
    match verdict case with
    | `Refused found -> Ir.Schedule.equal_loop_extent_limit found limit
    | `Legal | `Other -> false
  in
  p_all "without a renderer: a loop past the 32-bit index type is refused by its width"
    ~f:(refused_by Ir.Schedule.Index_width_exceeded)
    [
      (Narrow, counted Serial widest);
      (Narrow, padded_past_int32 LL.Grid);
      (Narrow, counted ~from_:lowest Backward (lowest + 2));
    ];
  p_all "without a renderer: an extent past the compiler's integers is refused by its count"
    ~f:(refused_by Ir.Schedule.Trip_count_overflow)
    [ (Wide, counted Serial Int.max_value); (Wide, grid Int.max_value) ];
  p_all "without a renderer: the largest accepted loops are legal"
    ~f:(fun case -> match verdict case with `Legal -> true | `Refused _ | `Other -> false)
    [ (Narrow, counted Serial (widest - 1)); (Wide, counted Serial (Int.max_value - 1)) ]

(* A vectorized main loop tests [index + step <= extent], so its last test reaches past the extent
   by up to a step. Where that leaves the index type the loop renders serially. *)
let () =
  let widest = snd (index_range Narrow) in
  (* As wide as the loops: a read past its node is refused. Never allocated. *)
  let xs = node_factory ~first_id:320401 ~dims:[| widest |] () "pool_bounds_xs" in
  let vectorized body to_ =
    let i = sym () in
    (i, loop ~axis:LL.Vectorized ~upto:to_ i (body (get xs [| iter i |]) i))
  in
  let elementwise = vectorized (fun x i -> set_at out (iter i) x)
  and reduction = vectorized (fun x _ -> set_at out (fixed 0) (add (get out [| fixed 0 |]) x)) in
  let opt =
    optimize ~requests:(stored out @ stored xs) ~name:"pool_bounds" (snd (elementwise 22))
  in
  List.iter
    [ ("elementwise", elementwise, 4); ("reduction", reduction, 16) ]
    ~f:(fun (name, build, step) ->
      let lines extent =
        let i, llc = build (extent - 1) in
        ( Ir.Indexing.symbol_ident i,
          render_lines ~opt ~vector_bytes:16 ~width:Narrow ~syntax:`None ~chunks:2 llc )
      in
      let main_loop extent =
        let ident, lines = lines extent in
        List.find_map (headers ~ident lines) ~f:(fun (_, test, stepping) ->
            Option.some_if
              (String.equal stepping (Printf.sprintf "%s += %d" ident step))
              (test, ident))
      in
      p_all
        ("vectorized " ^ name ^ ": the main loop stops inside the index type")
        ~f:(fun extent ->
          match main_loop extent with
          | None -> false
          | Some (test, ident) ->
              stops_after ~width:Narrow ~last:(((extent / step) - 1) * step) ~by:step test ident)
        [ 23; widest - step ];
      p
        ("vectorized " ^ name ^ ": an extent within a step of the limit renders serially")
        (let last = widest - step in
         let ident, lines = lines (last + 1) in
         one_scalar_loop ~width:Narrow ~first:0 ~last ident lines));
  let i = sym () in
  p "a Vectorized loop's extent past the 32-bit index type is refused"
    (refused ~vector_bytes:16 ~width:Narrow ~syntax:`None ~why:past_int32
       (i, loop ~axis:LL.Vectorized ~upto:widest i (set_at out (iter i) (tick i))))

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
