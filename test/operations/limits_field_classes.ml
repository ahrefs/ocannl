(* gh-ocannl-1253: every field of the device description has a cache-identity class, and the cache
   key hashes the Key-class projection only.

   [Backend_intf.limits_key] IS the classification: it destructures the whole [hardware_limits]
   record with no [; _], copying each [Key] field into [Limits_key.t] and binding each [Untimed] one
   to [_], so a new field is a compile error until it is classified. This test holds what the
   compiler cannot:

   The classes are read off the code rather than restated: a field is [Key] exactly when the
   projection's sexp names it, and the field set is what the derived sexp of a record with every
   field present names; a toggle per field (below) must cover that set exactly.

   Toggling an [Untimed] field leaves the schedule cache's codegen component
   ([Schedule_cache.codegen_tag], which hashes the projection) unchanged; toggling a [Key] field
   changes it.

   The projection renders byte-identically to the full record with its [Untimed] fields absent (they
   are [[@sexp.option]]), so the key of every record that existed before they did is the key it had,
   on every preset here ([schedule_cache_device] makes the same claim on the running backend's own
   limits; this scan holds no backend).

   No [Untimed] field is read outside [device_description.ml] (record literals SET them; a field
   access or a binding record pattern READS), the accessor [Backend_intf.untimed_limits] is
   referenced only from [arrayjit/lib/autotune_seeded.ml] and [arrayjit/lib/autotune_ranking.ml]. No
   top-level definition reachable from [Autotune.tune] may reach that accessor past two sanctions:
   the seeded plan, wherever a definition [tune] reaches that names the plan's digest calls it, and
   the seeded transform only where the search-less fallback spells it, the fallback called only from
   search-less branches or a path marked as not searching (gh-ocannl-1491, gh-ocannl-1570; its
   section below states the forms it reads). The codegen-stage modules are thereby covered by the
   first rule. The same two files may reference the Reporting accessor, with no sanctioned route
   from the forbidden roots. The graph reads the driver, ranking, calibration, sites, placement,
   replay, search state, candidate transforms, model decisions and the seeded default as one
   structure so a call from [tune] through [emit_calibration] into ranking cannot hide a forbidden
   read. The graph matches top-level bindings and modules by name (including the final component of
   qualified references). Shadowing can add edges. It does not resolve aliases or trace calls
   through other compilation units.

   The scan rules are pure functions over source text, run on synthetic violations and their nearest
   honest neighbours before the repository. *)

open Base
open Stdio
open Verdict.Claims
module BI = Ir.Backend_intf
module SC = Ir.Schedule_cache
open Ppxlib.Parsetree

(* The dependency set arrives as a `@<path>` response file, because a list that grows with the
   repository does not belong on a Windows command line (gh-ocannl-1748); see
   [Test_scan.Scan_argv]. *)
let argv = Test_scan.Scan_argv.expand Stdlib.Sys.argv

module Ast_traverse = Ppxlib.Ast_traverse

(* gh-ocannl-2929: [Autotune.Make]'s production instantiation moved out of
   [arrayjit/lib/autotune.ml] into [arrayjit/autotune/autotune.ml], so
   [Config_key_scan.structure_with_inlined_functors] no longer inlines [Make] on [autotune.ml]
   alone. Expand a top-level [module Make (D : ...) = struct ... end] functor's body into top-level
   items so the call graph still sees [tune], [model_default], and [seeded_default]. *)
let structure_of source =
  List.concat_map (Test_scan.Config_key_scan.structure_with_inlined_functors source) ~f:(fun item ->
      match item.pstr_desc with
      | Pstr_module { pmb_name = { txt = Some "Make"; _ }; pmb_expr; _ } -> (
          match (Test_scan.Config_key_scan.unwrap_module_expr pmb_expr).pmod_desc with
          | Pmod_functor _ ->
              Option.value (Test_scan.Config_key_scan.functor_body pmb_expr) ~default:[ item ]
          | _ -> [ item ])
      | _ -> [ item ])

(* A record with every field present (options [Some], the [[@sexp.option]] ones included), so its
   derived sexp names every field. A full literal, not a [with] update: a new field fails to compile
   here until it is given a value -- and a toggle below. *)
let full =
  {
    BI.max_bound_pools = Some 31;
    max_threads_per_workgroup = Some 1024;
    max_workgroup_memory_bytes = Some 49152;
    workgroup_residency =
      [
        {
          BI.mp_count = 64;
          mp_max_threads = 1536;
          mp_max_blocks = Some 24;
          mp_warp_size = Some 32;
          mp_workgroup_memory_bytes = 102400;
          mp_workgroup_memory_reserve_bytes = 1024;
          mp_integrated = false;
        };
      ];
    max_thread_private_bytes = Some 4096;
    max_work_items_per_dim = Some 0xffff_ffff;
    max_workgroup_dims = Some (1024, 1024, 64);
    max_grid_x = Some 0x7fff_ffff;
    max_grid_yz = Some 65535;
    mma = Some BI.minimal_mma_capability;
    simd_vector = { Ir.Vector_file.bytes = 16; registers = 32 };
    peak_flops = Some 1e13;
    peak_memory_bandwidth = Some 1e12;
    cache_capacity_bytes = Some (1 lsl 30);
    max_resident_threads = Some 65536;
    cache_bandwidth = Some 2e12;
    issue_rate = Some 3e12;
    dram_bandwidth = Some 5e11;
    mma_rate = Some 1e13;
    device_gather_rate = Some 3e10;
    multiprocessors = Some 64;
    fill_threads = Some 256;
    fill_chains = Some 8;
    transaction_rate = Some 2e11;
    device_wavefronts = [ Some 32 ];
    workgroup_bytes_per_multiprocessor = Some 131072;
    staged_copy_rate = Some 1e12;
    staged_idle_rate = Some 1e12;
    shared_load_rate = Some 1e13;
    fill_lane_width = Some 32;
    barrier_rate = Some 1.5e11;
    mma_peak_f16 =
      Some
        {
          BI.mma_peak_flops = 3e13;
          mma_peak_provenance = Datasheet_class "f16";
          mma_peak_accum = F32_accum_only;
        };
    mma_peak_bf16 =
      Some
        {
          BI.mma_peak_flops = 3e13;
          mma_peak_provenance = Datasheet_class "bf16";
          mma_peak_accum = F32_accum_only;
        };
    mma_peak_tf32 =
      Some
        {
          BI.mma_peak_flops = 1.5e13;
          mma_peak_provenance = Datasheet_class "tf32";
          mma_peak_accum = F32_accum_only;
        };
    mma_peak_fp8 =
      Some
        {
          BI.mma_peak_flops = 6e13;
          mma_peak_provenance = Datasheet_class "fp8";
          mma_peak_accum = F32_accum_only;
        };
    mma_uses_scalar_peak = true;
    native_fp16_arithmetic = true;
    simdgroup_width = Some 32;
    lane_scalar_recompute_cheap = true;
    lane_all_reduce_simdgroups = 4;
    online_softmax_auto_block = 16;
    worker_pool_tag = Some "w8";
    codegen_tag = Some "tag";
  }

(* Each toggle sets a value different from [full]. The vector file and workgroup residency have
   independent components that must move the key on their own. *)
let toggles : (string * (BI.hardware_limits -> BI.hardware_limits)) list =
  [
    ("max_bound_pools", fun l -> { l with max_bound_pools = Some 7 });
    ("max_threads_per_workgroup", fun l -> { l with max_threads_per_workgroup = Some 512 });
    ("max_workgroup_memory_bytes", fun l -> { l with max_workgroup_memory_bytes = Some 1 });
    ( "workgroup_residency",
      fun l ->
        {
          l with
          workgroup_residency =
            [
              {
                BI.mp_count = 16;
                mp_max_threads = 2048;
                mp_max_blocks = Some 32;
                mp_warp_size = Some 32;
                mp_workgroup_memory_bytes = 131072;
                mp_workgroup_memory_reserve_bytes = 0;
                mp_integrated = false;
              };
            ];
        } );
    (* Identical occupancy limits can seed different nopad menus on integrated and discrete GPUs. *)
    ( "workgroup_residency",
      fun l ->
        {
          l with
          workgroup_residency =
            List.map l.workgroup_residency ~f:(fun mp -> { mp with mp_integrated = true });
        } );
    ("max_thread_private_bytes", fun l -> { l with max_thread_private_bytes = Some 1 });
    ("max_workgroup_dims", fun l -> { l with max_workgroup_dims = Some (1, 1, 1) });
    ("max_grid_x", fun l -> { l with max_grid_x = Some 1 });
    ("max_work_items_per_dim", fun l -> { l with max_work_items_per_dim = Some 1 });
    ("max_grid_yz", fun l -> { l with max_grid_yz = Some 1 });
    ("mma", fun l -> { l with mma = None });
    (* Both halves of the vector file (gh-ocannl-1399): each moves the key on its own. *)
    ("simd_vector", fun l -> { l with simd_vector = { l.simd_vector with bytes = 64 } });
    ("simd_vector", fun l -> { l with simd_vector = { l.simd_vector with registers = 16 } });
    ("peak_flops", fun l -> { l with peak_flops = Some 1. });
    ("peak_memory_bandwidth", fun l -> { l with peak_memory_bandwidth = Some 1. });
    ("cache_capacity_bytes", fun l -> { l with cache_capacity_bytes = Some 1 });
    ("max_resident_threads", fun l -> { l with max_resident_threads = Some 1 });
    ("cache_bandwidth", fun l -> { l with cache_bandwidth = Some 1. });
    ("issue_rate", fun l -> { l with issue_rate = Some 1. });
    ("dram_bandwidth", fun l -> { l with dram_bandwidth = Some 1. });
    ("mma_rate", fun l -> { l with mma_rate = Some 1. });
    ("device_gather_rate", fun l -> { l with device_gather_rate = Some 1. });
    ("multiprocessors", fun l -> { l with multiprocessors = Some 1 });
    ("fill_threads", fun l -> { l with fill_threads = Some 1 });
    ("fill_chains", fun l -> { l with fill_chains = Some 1 });
    ("transaction_rate", fun l -> { l with transaction_rate = Some 1. });
    ("device_wavefronts", fun l -> { l with device_wavefronts = [ Some 64 ] });
    ( "workgroup_bytes_per_multiprocessor",
      fun l -> { l with workgroup_bytes_per_multiprocessor = Some 1 } );
    ("staged_copy_rate", fun l -> { l with staged_copy_rate = Some 1. });
    ("staged_idle_rate", fun l -> { l with staged_idle_rate = Some 1. });
    ("shared_load_rate", fun l -> { l with shared_load_rate = Some 1. });
    ("fill_lane_width", fun l -> { l with fill_lane_width = Some 64 });
    ("barrier_rate", fun l -> { l with barrier_rate = Some 1. });
    ( "mma_peak_f16",
      fun l ->
        {
          l with
          mma_peak_f16 =
            Some
              {
                BI.mma_peak_flops = 1.;
                mma_peak_provenance = Measured_run "toggle";
                mma_peak_accum = Any_accum;
              };
        } );
    ( "mma_peak_bf16",
      fun l ->
        {
          l with
          mma_peak_bf16 =
            Some
              {
                BI.mma_peak_flops = 1.;
                mma_peak_provenance = Measured_run "toggle";
                mma_peak_accum = Any_accum;
              };
        } );
    ( "mma_peak_tf32",
      fun l ->
        {
          l with
          mma_peak_tf32 =
            Some
              {
                BI.mma_peak_flops = 1.;
                mma_peak_provenance = Measured_run "toggle";
                mma_peak_accum = Any_accum;
              };
        } );
    ( "mma_peak_fp8",
      fun l ->
        {
          l with
          mma_peak_fp8 =
            Some
              {
                BI.mma_peak_flops = 1.;
                mma_peak_provenance = Measured_run "toggle";
                mma_peak_accum = Any_accum;
              };
        } );
    ("mma_uses_scalar_peak", fun l -> { l with mma_uses_scalar_peak = false });
    ("native_fp16_arithmetic", fun l -> { l with native_fp16_arithmetic = false });
    ("simdgroup_width", fun l -> { l with simdgroup_width = Some 64 });
    ("lane_scalar_recompute_cheap", fun l -> { l with lane_scalar_recompute_cheap = false });
    ("lane_all_reduce_simdgroups", fun l -> { l with lane_all_reduce_simdgroups = 1 });
    ("online_softmax_auto_block", fun l -> { l with online_softmax_auto_block = 0 });
    ("worker_pool_tag", fun l -> { l with worker_pool_tag = Some "w24" });
    ("codegen_tag", fun l -> { l with codegen_tag = Some "other" });
  ]

let field_names sexp =
  match sexp with
  | Sexp.List fields ->
      List.filter_map fields ~f:(function
        | Sexp.List (Sexp.Atom name :: _) -> Some name
        | _ -> None)
  | Sexp.Atom _ -> []

let all_fields = field_names (BI.sexp_of_hardware_limits full)
let key_fields = field_names (BI.Limits_key.sexp_of_t (BI.limits_key full))
let is_key name = List.mem key_fields name ~equal:String.equal
let non_key_fields = List.filter all_fields ~f:(Fn.non is_key)

let reporting_fields =
  [ "mma_peak_bf16"; "mma_peak_f16"; "mma_peak_fp8"; "mma_peak_tf32"; "mma_uses_scalar_peak" ]

let untimed_fields =
  List.filter non_key_fields ~f:(fun f -> not (List.mem reporting_fields f ~equal:String.equal))

let key_of limits =
  SC.codegen_tag ~facts:Ir.Backend_intf.cuda_facts ~limits ~capabilities:BI.no_codegen_capabilities
    ()

let () =
  let names = List.map toggles ~f:fst in
  p_all ~min:1 "every field of the record has a toggle here" all_fields ~f:(fun f ->
      List.mem names f ~equal:String.equal);
  p_all ~min:1 "every toggle here names a field of the record" names ~f:(fun f ->
      List.mem all_fields f ~equal:String.equal);
  (* The ranking score's capacity, residency, its cache, issue, DRAM, tile-MMA, device-gather,
     memory-transaction and staged-copy rates, its launch fill's three constants and its occupancy
     capacity. *)
  p "the Untimed fields are the ranking score's capacities, residency, seven rates and launch fill"
    (List.equal String.equal
       (List.sort untimed_fields ~compare:String.compare)
       [
         "barrier_rate";
         "cache_bandwidth";
         "cache_capacity_bytes";
         "device_gather_rate";
         "device_wavefronts";
         "dram_bandwidth";
         "fill_chains";
         "fill_lane_width";
         "fill_threads";
         "issue_rate";
         "max_resident_threads";
         "mma_rate";
         "multiprocessors";
         "shared_load_rate";
         "staged_copy_rate";
         "staged_idle_rate";
         "transaction_rate";
         "workgroup_bytes_per_multiprocessor";
       ]);
  p "the Reporting fields are the four per-format MMA peaks and the scalar-ALU flag"
    (List.equal String.equal
       (List.sort
          (List.filter non_key_fields ~f:(fun f ->
               not (List.mem untimed_fields f ~equal:String.equal)))
          ~compare:String.compare)
       reporting_fields);
  let base = key_of full in
  p_all ~min:(List.length all_fields)
    "toggling a Key field changes the cache key, toggling an Untimed or Reporting field leaves it \
     unchanged"
    toggles ~f:(fun (name, toggle) ->
      let moved = not (String.equal base (key_of (toggle full))) in
      if Bool.equal moved (is_key name) then true
      else (
        eprintf "field %s: key %s, class %s\n" name
          (if moved then "moved" else "unchanged")
          (if is_key name then "Key" else "non-Key");
        false))

let presets =
  [
    ("no_hardware_limits", BI.no_hardware_limits);
    ("every field present", full);
    ( "a CUDA-shaped record",
      {
        BI.no_hardware_limits with
        max_threads_per_workgroup = Some 1024;
        max_workgroup_memory_bytes = Some 49152;
        workgroup_residency =
          [
            {
              BI.mp_count = 70;
              mp_max_threads = 1536;
              mp_max_blocks = Some 24;
              mp_warp_size = Some 32;
              mp_workgroup_memory_bytes = 102400;
              mp_workgroup_memory_reserve_bytes = 1024;
              mp_integrated = false;
            };
          ];
        max_workgroup_dims = Some (1024, 1024, 64);
        max_grid_x = Some 0x7fff_ffff;
        max_grid_yz = Some 65535;
        mma = Some BI.minimal_mma_capability;
        simdgroup_width = Some 32;
        lane_scalar_recompute_cheap = true;
        lane_all_reduce_simdgroups = 4;
        peak_flops = Some 1.5e13;
        peak_memory_bandwidth = Some 8.0e12;
        cache_capacity_bytes = Some (1 lsl 30);
        max_resident_threads = Some 71680;
        cache_bandwidth = Some 3e12;
        issue_rate = Some 3.4e12;
        dram_bandwidth = Some 5.8e11;
        mma_rate = Some 1.37e13;
        device_gather_rate = Some 2.9e10;
        multiprocessors = Some 70;
        fill_threads = Some 128;
        fill_chains = Some 8;
        transaction_rate = Some 2e11;
        device_wavefronts = [ Some 32 ];
        workgroup_bytes_per_multiprocessor = Some 65536;
        staged_copy_rate = Some 1e12;
        staged_idle_rate = Some 1e12;
        shared_load_rate = Some 1e13;
        fill_lane_width = Some 32;
        barrier_rate = Some 1.5e11;
        codegen_tag = Some "graph-capture/no-device-debug";
      } );
  ]

let () =
  p_all ~min:(List.length presets)
    "the Key projection renders as the full record with its Untimed and Reporting fields absent, \
     on every preset"
    presets ~f:(fun (name, l) ->
      let without =
        {
          l with
          cache_capacity_bytes = None;
          max_resident_threads = None;
          cache_bandwidth = None;
          issue_rate = None;
          dram_bandwidth = None;
          mma_rate = None;
          device_gather_rate = None;
          multiprocessors = None;
          fill_threads = None;
          fill_chains = None;
          transaction_rate = None;
          device_wavefronts = [];
          workgroup_bytes_per_multiprocessor = None;
          staged_copy_rate = None;
          staged_idle_rate = None;
          shared_load_rate = None;
          fill_lane_width = None;
          barrier_rate = None;
          mma_peak_f16 = None;
          mma_peak_bf16 = None;
          mma_peak_tf32 = None;
          mma_peak_fp8 = None;
          mma_uses_scalar_peak = false;
        }
      in
      let ok =
        Sexp.equal (BI.Limits_key.sexp_of_t (BI.limits_key l)) (BI.sexp_of_hardware_limits without)
      in
      if not ok then eprintf "preset %s: projection differs\n" name;
      ok)

(* {2 The source scan} *)

let accessor = "untimed_limits"
let reporting_accessor = "reporting_limits"

(* Reads of an Untimed field in one source: field accesses, and record patterns binding the field to
   anything but [_]. Record expressions set fields and are not reads. *)
let field_reads ~fields (source : string) : string list =
  let found = ref [] in
  let last = Test_scan.Ocaml_source.last_opt in
  let hit lid =
    Option.value_map (last lid) ~default:false ~f:(List.mem fields ~equal:String.equal)
  in
  let iter =
    object
      inherit Ast_traverse.iter as super

      method! expression e =
        (match e.pexp_desc with
        | Pexp_field (_, { txt; _ }) when hit txt -> found := Option.value_exn (last txt) :: !found
        | _ -> ());
        super#expression e

      method! pattern p =
        (match p.ppat_desc with
        | Ppat_record (fields_pats, _) ->
            List.iter fields_pats ~f:(fun ({ Ppxlib.txt; _ }, (pat : pattern)) ->
                match pat.ppat_desc with
                | Ppat_any -> ()
                | _ -> if hit txt then found := Option.value_exn (last txt) :: !found)
        | _ -> ());
        super#pattern p
    end
  in
  iter#structure (Test_scan.Config_key_scan.structure_with_inlined_functors source);
  List.rev !found

(* Sorted, deduplicated fields from [fields] read inside the top-level value binding [binding_name]
   of [source] (e.g. [untimed_limits] or [reporting_limits] in [device_description.ml]). *)
let binding_field_reads ~binding_name ~fields (source : string) : string list =
  let found = ref [] in
  let last = Test_scan.Ocaml_source.last_opt in
  let hit lid =
    Option.value_map (last lid) ~default:false ~f:(List.mem fields ~equal:String.equal)
  in
  let iter =
    object
      inherit Ast_traverse.iter as super

      method! expression e =
        (match e.pexp_desc with
        | Pexp_field (_, { txt; _ }) when hit txt -> found := Option.value_exn (last txt) :: !found
        | _ -> ());
        super#expression e

      method! pattern p =
        (match p.ppat_desc with
        | Ppat_record (fields_pats, _) ->
            List.iter fields_pats ~f:(fun ({ Ppxlib.txt; _ }, (pat : pattern)) ->
                match pat.ppat_desc with
                | Ppat_any -> ()
                | _ -> if hit txt then found := Option.value_exn (last txt) :: !found)
        | _ -> ());
        super#pattern p
    end
  in
  List.iter (Test_scan.Config_key_scan.structure_with_inlined_functors source) ~f:(fun item ->
      match item.pstr_desc with
      | Pstr_value (_, bindings) ->
          List.iter bindings ~f:(fun vb ->
              match vb.pvb_pat.ppat_desc with
              | (Ppat_var { txt; _ } | Ppat_constraint ({ ppat_desc = Ppat_var { txt; _ }; _ }, _))
                when String.equal txt binding_name ->
                  iter#expression vb.pvb_expr
              | _ -> ())
      | _ -> ());
  List.dedup_and_sort !found ~compare:String.compare

(* Whether a source names [name] as a value (bare or qualified). *)
let references ~name (source : string) : bool =
  let found = ref false in
  let iter =
    object
      inherit Ast_traverse.iter as super

      method! expression e =
        (match e.pexp_desc with
        | Pexp_ident { txt = Lident s | Ldot (_, s); _ } when String.equal s name -> found := true
        | _ -> ());
        super#expression e
    end
  in
  iter#structure (Test_scan.Config_key_scan.structure_with_inlined_functors source);
  !found

let offset (loc : Ppxlib.Location.t) = loc.loc_start.pos_cnum

(* The top-level definitions of a source -- value bindings and modules, by name -- each with the
   names it references: bare identifiers, a qualified identifier's head module and its last
   component. A qualified [Other.f] thereby also counts as a reference to a top-level [f], one more
   way the reach over-approximates. [drop] lists the start offsets of bare identifiers that are not
   references: the sanctioned spellings of {!searchless_fallback}, and nothing else. *)
let top_level_graph ?(drop = []) (source : string) : (string * string list) list =
  let structure = structure_of source in
  let refs_of visit =
    let acc = ref [] in
    let iter =
      object
        inherit Ast_traverse.iter as super

        method! expression e =
          (match e.pexp_desc with
          | Pexp_ident { txt = Lident _; loc } when List.mem drop (offset loc) ~equal:Int.equal ->
              ()
          | Pexp_ident { txt = Lident s; _ } -> acc := s :: !acc
          | Pexp_ident { txt = Ldot (Lident m, s); _ } -> acc := m :: s :: !acc
          | Pexp_ident { txt = Ldot (_, s); _ } -> acc := s :: !acc
          | _ -> ());
          super#expression e

        method! module_expr m =
          (match m.pmod_desc with Pmod_ident { txt = Lident s; _ } -> acc := s :: !acc | _ -> ());
          super#module_expr m
      end
    in
    visit iter;
    !acc
  in
  List.concat_map structure ~f:(fun item ->
      match item.pstr_desc with
      | Pstr_value (_, bindings) ->
          List.filter_map bindings ~f:(fun vb ->
              match vb.pvb_pat.ppat_desc with
              | Ppat_var { txt; _ } | Ppat_constraint ({ ppat_desc = Ppat_var { txt; _ }; _ }, _) ->
                  Some (txt, refs_of (fun it -> it#expression vb.pvb_expr))
              | _ -> None)
      | Pstr_module { pmb_name = { txt = Some name; _ }; pmb_expr; _ } ->
          [ (name, refs_of (fun it -> it#module_expr pmb_expr)) ]
      | _ -> [])

(* The top-level definitions of [source] that [root] reaches (itself included), and those of them
   that (transitively) reach a definition referencing [reader]. *)
let reach ?(through = []) ?drop ?(add = []) ~root ~reader (source : string) :
    string list * string list =
  (* [add]: edges the source does not spell, each from a definition to another (gh-ocannl-1570). *)
  let graph =
    top_level_graph ?drop source @ List.map add ~f:(fun (from, into) -> (from, [ into ]))
  in
  let edges name =
    List.concat_map graph ~f:(fun (n, refs) -> if String.equal n name then refs else [])
    |> List.filter ~f:(fun r -> List.Assoc.mem graph r ~equal:String.equal)
  in
  let direct name =
    List.exists graph ~f:(fun (n, refs) ->
        String.equal n name && List.mem refs reader ~equal:String.equal)
  in
  let rec closure ?(cut = []) seen = function
    | [] -> seen
    | n :: rest ->
        if Set.mem seen n then closure ~cut seen rest
        else
          let next = List.filter (edges n) ~f:(fun r -> not (List.mem cut r ~equal:String.equal)) in
          closure ~cut (Set.add seen n) (next @ rest)
  in
  let names = List.dedup_and_sort (List.map graph ~f:fst) ~compare:String.compare in
  let reaches_reader n =
    Set.exists (closure ~cut:through (Set.empty (module String)) [ n ]) ~f:direct
  in
  (* [through]: sanctioned routes -- the root's reach does not continue into them. *)
  let reached =
    Set.to_list (closure ~cut:through (Set.empty (module String)) [ root ])
    |> List.filter ~f:(fun n -> List.mem names n ~equal:String.equal)
  in
  (reached, List.filter reached ~f:reaches_reader)

let reached_readers ?through ~root ~reader source = snd (reach ?through ~root ~reader source)

(* The route by which an [Untimed] reading may reach [Autotune.tune]: the seeded untuned plan
   (gh-ocannl-1253), whose [auto] gate reads the capacity, and whose resolved content digest joins
   the search trajectory's identity. The cut is pinned in one direction (gh-ocannl-1570): EVERY
   definition [tune] reaches that names the plan -- each edge the cut removes, read off the same
   graph -- also names [seeded_plan_digest] ({!plan_without_digest}). Naming the digest is read as
   recording it; where its value flows is not modelled. *)
let sanctioned = [ "seeded_plan" ]
let plan_digest = "seeded_plan_digest"

(* The definitions [root] reaches (the cut applied) that name the seeded plan but not its digest. *)
let plan_without_digest ~root source =
  let graph = top_level_graph source in
  let names n r =
    List.exists graph ~f:(fun (m, refs) -> String.equal m n && List.mem refs r ~equal:String.equal)
  in
  let reached, _ = reach ~through:sanctioned ~root ~reader:accessor source in
  List.filter reached ~f:(fun n -> names n "seeded_plan" && not (names n plan_digest))

(* {2 The search-less fallback}

   The seeded transform (gh-ocannl-1441) is sanctioned at fewer sites than the seeded plan: only
   inside the search-less fallback, through which a call that does not search compiles what the
   recipes' untuned compile ([Autotune.seeded_default]) compiles. Such a call times, stores and
   replays nothing, so the reading reaches no record a search compares or a cache replays. Any other
   spelling of the route in [tune]'s reach -- a search path calling it, or calling a wrapper of it
   such as [seeded_default] -- is a reference like any other, and reaches the accessor
   (gh-ocannl-1491).

   The fallback is read off the code, not named, by these forms and no others. Every name a form
   reads resolves through [Test_scan.Lexical_scope] at the point it is spelled; a local [open] or
   [include] of a module the scan does not read hides every name beneath it, and a hidden name
   satisfies no form (review round 4). The file's top-level opens are libraries, taken to bind
   nothing the forms read.

   THE FLAG is a parameter labelled [~search] or [?search] of [tune] itself, or of a TIED top-level
   function -- not of a nested helper, whose flag is whatever its caller passes (review round 4) --
   or a [let] binding the name [search] whose right-hand side names the flag ([let search =
   Option.value_or_thunk search ~default:...]). Any other binding named [search] is not the flag
   (review round 3). A claim below holds that [tune] takes [?search].

   A top-level function is TIED (gh-ocannl-1570) when [tune] reaches it and every spelling of its
   name in the definitions [tune] reaches is the head of an application passing, as its one argument
   labelled [search], the bare name [search] resolving to the flag: [helper ?search], [helper
   ~search]. A constant, an expression, a missing argument, a reference that is not a call, a
   qualified spelling or one under a local [open] leaves it untied, and its branches ordinary. Tying
   is a least fixpoint from [tune], so a helper's flag is the one [tune] forwards, through any chain
   of tied helpers; a recursive helper never ties. Spellings outside [tune]'s reach
   ([tune_deferred]'s call) run under another entry point and are not read. The DEFAULT each tied
   function or flag alias applies to an option [tune]'s caller left unset is not compared: two that
   default differently would disagree on such a call.

   A SEARCH-LESS BRANCH, in the top-level definitions [tune] reaches (the seeded plan's cut
   applied), is the [then] branch of an [if] whose [&&] chain has [not <the flag>] as a conjunct, or
   the right-hand side of a [match], [function] or [try] case whose guard has it so -- [not] and
   [&&] unbound by the source, so the library's (review round 4). Nothing else: [if search then ...
   else e], a [||], the flag passed on all leave [e] an ordinary branch.

   A branch CALLS a binding when it applies the binding's bare name as the head of an application --
   a reference passed on or ignored is not a call (review round 2) -- outside any function the
   branch itself let-binds, which runs only if called (review round 3). A call inside an anonymous
   function passed as an argument counts: that is the thunk [finish] runs.

   THE SEARCH-LESS FALLBACK is every local function binding that EVERY search-less branch calls: a
   [let] nested in another binding (never a top-level or module definition, which other paths
   share), whose right-hand side is a [fun] or [function] under any type constraint, so that what it
   calls runs only when it is called (review round 1).

   A CALL of [seeded_transform] by its bare name inside a fallback's right-hand side, resolving to
   the top-level route rather than a local of that name (review round 4), is dropped from the reach
   graph. Every other spelling of the route counts, a non-call inside the fallback included (review
   round 3).

   THE CALLERS of a fallback holding such a call are pinned by ADDING edges, never by dropping more
   (gh-ocannl-1570). Every spelling of its name in [tune]'s reach must be a call that a search-less
   branch counts (as above), or a call marked [(fallback ... [@searchless "<why this path does not
   search>"])]: the attribute on the application itself, its payload one non-empty string. Any other
   spelling -- a call on a search path, a reference passed on or stored, a call inside a function a
   branch let-binds, a call under a local [open] whose name the fallback's -- adds an edge from the
   definition holding it to the route, so the route's reading reaches [tune] again. So does a STRAY
   marker: one on anything but a call of such a fallback, or with no reason. The marker is the one
   trusted form: it says a path that tests no flag does not search either (a refused lineage, a
   failed deferred replay), which syntax cannot tell, and review reads the reason beside the call.

   WHAT THIS PINS, and the boundary. The rule is a safety pin with one direction: no call of the
   route in [tune]'s reach lies outside the fallback, and no call of the fallback lies outside the
   search-less branches and the marked paths. The other direction -- whether the fallback really
   runs the route, on every subpath of every search-less branch, rather than an uninvoked local or a
   conditional around it -- is not pinned (review round 5): a dropped site that never runs reads
   nothing, and a search-less call that ships the plain default instead reads nothing either. The
   claim below that the fallback calls the route is a staleness check, so a sanction with no site to
   cover fails, not an execution claim. The scan reads syntax and models no evaluation: it does not
   ask where a sanctioned call's result flows, whether a marked path really does not search (the
   marker's reason is the claim), whether a callee runs the thunk a branch hands it, nor whether a
   branch is reachable at all. Outside the forms above it refuses rather than passes: a search-less
   branch that does not call the fallback empties it, and then every call of the route counts. *)

let search_flag = "search"
let seeded_route = "seeded_transform"

let rec conjuncts ~is_free (e : expression) =
  match e.pexp_desc with
  | Pexp_apply
      ({ pexp_desc = Pexp_ident { txt = Lident "&&"; _ }; _ }, [ (Nolabel, a); (Nolabel, b) ])
    when is_free "&&" ->
      conjuncts ~is_free a @ conjuncts ~is_free b
  | _ -> [ e ]

(* Whether a condition holds only with the search off: [not search] is one of its conjuncts, the
   name resolving ([is_flag]) to the flag itself (review round 3: a decoy binding named [search] is
   not the flag). *)
let searchless_condition ~is_free ~is_flag e =
  List.exists (conjuncts ~is_free e) ~f:(fun (c : expression) ->
      match c.pexp_desc with
      | Pexp_apply
          ( { pexp_desc = Pexp_ident { txt = Lident "not"; _ }; _ },
            [ (Nolabel, { pexp_desc = Pexp_ident { txt = Lident flag; _ }; _ }) ] ) ->
          is_free "not" && String.equal flag search_flag && is_flag flag
      | _ -> false)

(* What a bare name resolves to: the value binding that binds it (by its start offset; [None] for a
   parameter, a case's pattern), and whether it is the search flag -- a parameter labelled [~search]
   or [?search] of a top-level function, or a [let] whose right-hand side names the flag by its own
   name ([let search = Option.value_or_thunk search ~default:...]). *)
type binding = { at : int option; flag : bool }

(* How a bare name resolves: to a binding of the source, through a local [open] or [include] of a
   module the scan does not read (whose exports may bind it: review round 4), or to nothing the
   source binds -- the library's, through the file's top-level opens. *)
type resolution = Resolved of binding | Opaque | Free

(* The frame a local [open] or [include] pushes: no identifier can spell it. *)
let opaque_frame = "<opaque>"

let resolve (env : (binding, unit) Test_scan.Lexical_scope.env) name =
  List.find_map env.frames ~f:(fun frame ->
      if Map.mem frame opaque_frame then Some Opaque
      else Option.map (Map.find frame name) ~f:(fun b -> Resolved b))
  |> Option.value ~default:Free

(* One spelling of a bare name: where it is, and what it resolves to. *)
type reference = {
  site : int;  (** The identifier's start offset. *)
  name : string;
  target : int option;
      (** The value binding it resolves to; [None] when a local [open] or [include] hides it. *)
  call : bool;  (** The head of an application. *)
  in_branch : bool;
      (** A call some search-less branch counts: outside the functions that branch let-binds. *)
  passes_flag : bool;
      (** A call whose one argument labelled [search] is the bare name [search] resolving to the
          flag. *)
}

let marker = "searchless"

type fallback_walk = {
  branches : (int * Set.M(Int).t) list;
      (** Each search-less branch's start offset, with the bindings it calls: a bare name applied to
          arguments -- a reference that is not a call (passed on, ignored) is not one (review round
          2), nor is a call inside a function the branch itself let-binds, which runs only if that
          function is called (review round 3). A call inside an anonymous function passed as an
          argument does count: that is the thunk [finish] runs. *)
  sites : (int * int list * int option) list;
      (** Each call of the route by a bare name, with the bindings enclosing it, innermost first,
          and the binding the name resolves to. A spelling that is not a call is not a site (review
          round 3), and so stays a reference. *)
  locals : Set.M(Int).t;
      (** The function bindings nested in another value binding: a [fun] or [function] right-hand
          side, under any type constraint. *)
  local_names : string list Map.M(Int).t;  (** The names each of [locals] binds. *)
  references : reference list;
      (** Every bare identifier resolving to a binding of the source, or hidden by a local [open] or
          [include]. *)
  qualified : (int * string) list;  (** Every qualified identifier, by its last component. *)
  markers : (int * int option) list;
      (** Every expression carrying [[@searchless]], with the start of the bare name its application
          calls -- [None] unless it is an application of a bare name and its payload is one
          non-empty string. *)
}

let rec is_function (e : expression) =
  match e.pexp_desc with
  | Pexp_function _ -> true
  | Pexp_constraint (inner, _) | Pexp_coerce (inner, _, _) -> is_function inner
  | _ -> false

let names_flag_label : Ppxlib.arg_label -> bool = function
  | Labelled label | Optional label -> String.equal label search_flag
  | Nolabel -> false

(* The marked call's head: an application of a bare name whose one [[@searchless]] payload is a
   non-empty string. *)
let marked_head (e : expression) =
  match
    List.filter e.pexp_attributes ~f:(fun (a : attribute) -> String.equal a.attr_name.txt marker)
  with
  | [
   {
     attr_payload =
       PStr
         [
           {
             pstr_desc = Pstr_eval ({ pexp_desc = Pexp_constant (Pconst_string (why, _, _)); _ }, []);
             _;
           };
         ];
     _;
   };
  ]
    when not (String.is_empty (String.strip why)) -> (
      match e.pexp_desc with
      | Pexp_apply ({ pexp_desc = Pexp_ident { txt = Lident _; loc }; _ }, _) -> Some (offset loc)
      | _ -> None)
  | _ -> None

(* [flag_holders]: the start offsets of the top-level bindings whose search parameter is the flag --
   [tune]'s and the tied ones'. *)
let walk_fallback ~flag_holders (source : string) : fallback_walk =
  let structure = structure_of source in
  let branches = ref [] and sites = ref [] and locals = ref (Set.empty (module Int)) in
  let local_names = ref (Map.empty (module Int)) in
  let references = ref [] and qualified = ref [] and markers = ref [] in
  (* The heads of applications, by start offset: whether a search-less branch counts the call, and
     whether it passes the flag. *)
  let heads = Hashtbl.create (module Int) in
  (* Each open branch's calls, and how many function bindings of its own body enclose the walk. *)
  let enclosing = ref [] and open_branches = ref [] and fun_depth = ref 0 in
  let is_flag env name =
    match resolve env name with Resolved { flag; _ } -> flag | Opaque | Free -> false
  in
  let is_free env name =
    match resolve env name with Free -> true | Resolved _ | Opaque -> false
  in
  let iter =
    object (self)
      inherit [binding, unit] Test_scan.Lexical_scope.scoped as super
      method local = { at = None; flag = false }

      (* Every module path and binding is recorded as some module, so [Option] bound by the source
         shows in the scope's modules. *)
      method module_path _ _ = Some ()
      method! shadowed = Some ()

      (* A local [open] or [include] of a module the scan does not read hides every name beneath it
         (review round 4); the file's top-level opens are libraries, taken to bind nothing the forms
         read. *)
      method! opened ~top ~include_:_ env _ =
        if top then env
        else
          Test_scan.Lexical_scope.push_frame env
            (Map.singleton (module String) opaque_frame self#local)

      (* Only a top-level function's own parameter is the flag: a nested helper's [~search] is
         whatever its caller passes (review round 4), and a top-level one's only when [tune] or a
         tied function forwards its own (gh-ocannl-1570). *)
      method! bind_parameter env label pattern =
        if
          names_flag_label label && !fun_depth = 1
          && match !enclosing with [ at ] -> Set.mem flag_holders at | _ -> false
        then
          Test_scan.Lexical_scope.bind_values env
            (Test_scan.Lexical_scope.pattern_vars [ pattern ])
            { at = None; flag = true }
        else super#bind_parameter env label pattern

      (* A flag alias preserves the flag's value, in one of a closed list of forms (review round 6):
         the flag itself, [Option.value <flag> ~default:_] or [Option.value_or_thunk <flag>
         ~default:_] -- [Option] the library's, bound by no module of the source and under no local
         open -- and its pattern is the bare name [search]. Any other right-hand side, a negation or
         a [let search = let search = false in search] included (review round 5), makes no flag:
         refused rather than resolved. *)
      method! binding_denotes env vb =
        let rec strip (e : expression) =
          match e.pexp_desc with Pexp_constraint (inner, _) -> strip inner | _ -> e
        in
        let names_flag (e : expression) =
          match (strip e).pexp_desc with
          | Pexp_ident { txt = Lident name; _ } -> String.equal name search_flag && is_flag env name
          | _ -> false
        in
        let library_option =
          (not (Map.mem env.Test_scan.Lexical_scope.modules "Option"))
          && not (List.exists env.frames ~f:(fun frame -> Map.mem frame opaque_frame))
        in
        let preserves =
          names_flag vb.pvb_expr
          ||
          match (strip vb.pvb_expr).pexp_desc with
          | Pexp_apply
              ( {
                  pexp_desc =
                    Pexp_ident { txt = Ldot (Lident "Option", ("value" | "value_or_thunk")); _ };
                  _;
                },
                ( [ (Nolabel, flag); (Labelled "default", _) ]
                | [ (Labelled "default", _); (Nolabel, flag) ] ) ) ->
              library_option && names_flag flag
          | _ -> false
        in
        let bare_name =
          match vb.pvb_pat.ppat_desc with
          | Ppat_var { txt; _ } | Ppat_constraint ({ ppat_desc = Ppat_var { txt; _ }; _ }, _) ->
              String.equal txt search_flag
          | _ -> false
        in
        { at = Some (offset vb.pvb_loc); flag = bare_name && preserves }

      method! value_binding env vb =
        let at = offset vb.pvb_loc in
        let deferred = is_function vb.pvb_expr in
        if (not (List.is_empty !enclosing)) && deferred then (
          locals := Set.add !locals at;
          local_names :=
            Map.set !local_names ~key:at ~data:(Test_scan.Lexical_scope.pattern_vars [ vb.pvb_pat ]));
        enclosing := at :: !enclosing;
        if deferred then List.iter !open_branches ~f:(fun (_, muted) -> Int.incr muted);
        let vb = super#value_binding env vb in
        if deferred then List.iter !open_branches ~f:(fun (_, muted) -> Int.decr muted);
        enclosing := List.tl_exn !enclosing;
        vb

      method private branch (body : expression) walk =
        let calls = ref (Set.empty (module Int)) in
        open_branches := (calls, ref 0) :: !open_branches;
        ignore (walk body : expression);
        open_branches := List.tl_exn !open_branches;
        branches := (offset body.pexp_loc, !calls) :: !branches

      method! ident env { txt; loc } =
        match txt with
        | Lident name ->
            let target =
              match resolve env name with
              | Resolved { at = Some at; _ } -> Some (Some at)
              | Opaque -> Some None
              | Resolved { at = None; _ } | Free -> None
            in
            Option.iter target ~f:(fun target ->
                let site = offset loc in
                let call, in_branch, passes_flag =
                  match Hashtbl.find heads site with
                  | Some (in_branch, passes_flag) -> (true, in_branch, passes_flag)
                  | None -> (false, false, false)
                in
                references := { site; name; target; call; in_branch; passes_flag } :: !references)
        | Ldot (_, name) -> qualified := (offset loc, name) :: !qualified
        | Lapply _ -> ()

      method! expression env e =
        if List.exists e.pexp_attributes ~f:(fun a -> String.equal a.attr_name.txt marker) then
          markers := (offset e.pexp_loc, marked_head e) :: !markers;
        match e.pexp_desc with
        | Pexp_function _ ->
            Int.incr fun_depth;
            let e = super#expression env e in
            Int.decr fun_depth;
            e
        | Pexp_ifthenelse (cond, then_, else_)
          when searchless_condition ~is_free:(is_free env) ~is_flag:(is_flag env) cond ->
            ignore (self#expression env cond : expression);
            self#branch then_ (self#expression env);
            Option.iter else_ ~f:(fun e -> ignore (self#expression env e : expression));
            e
        | Pexp_apply ({ pexp_desc = Pexp_ident { txt = Lident name; loc }; _ }, args) ->
            let resolved =
              match resolve env name with Resolved { at; _ } -> at | Opaque | Free -> None
            in
            if String.equal name seeded_route then
              sites := (offset loc, !enclosing, resolved) :: !sites;
            Option.iter resolved ~f:(fun at ->
                List.iter !open_branches ~f:(fun (calls, muted) ->
                    if !muted = 0 then calls := Set.add !calls at));
            let in_branch = List.exists !open_branches ~f:(fun (_, muted) -> !muted = 0) in
            let passes_flag =
              match List.filter args ~f:(fun (label, _) -> names_flag_label label) with
              | [ (_, { pexp_desc = Pexp_ident { txt = Lident flag; _ }; _ }) ] ->
                  String.equal flag search_flag && is_flag env flag
              | _ -> false
            in
            Hashtbl.set heads ~key:(offset loc) ~data:(in_branch, passes_flag);
            super#expression env e
        | _ -> super#expression env e

      method! case env c =
        let inner = self#bind_patterns env [ c.pc_lhs ] in
        match c.pc_guard with
        | Some guard
          when searchless_condition ~is_free:(is_free inner) ~is_flag:(is_flag inner) guard ->
            ignore (self#pattern env c.pc_lhs : pattern);
            ignore (self#expression inner guard : expression);
            self#branch c.pc_rhs (self#expression inner);
            c
        | None | Some _ -> super#case env c
    end
  in
  ignore
    (iter#structure
       { Test_scan.Lexical_scope.frames = []; modules = Map.empty (module String) }
       structure
      : structure);
  {
    branches = !branches;
    sites = !sites;
    locals = !locals;
    local_names = !local_names;
    references = !references;
    qualified = !qualified;
    markers = !markers;
  }

(* The top-level definitions of a source with their source spans, as {!top_level_graph} names
   them. *)
let top_level_spans (source : string) : (string * int * int) list =
  let span name (loc : Ppxlib.Location.t) = (name, offset loc, loc.loc_end.pos_cnum) in
  List.concat_map (structure_of source) ~f:(fun item ->
      match item.pstr_desc with
      | Pstr_value (_, bindings) ->
          List.filter_map bindings ~f:(fun vb ->
              match vb.pvb_pat.ppat_desc with
              | Ppat_var { txt; _ } | Ppat_constraint ({ ppat_desc = Ppat_var { txt; _ }; _ }, _) ->
                  Some (span txt vb.pvb_loc)
              | _ -> None)
      | Pstr_module { pmb_name = { txt = Some name; _ }; _ } -> [ span name item.pstr_loc ]
      | _ -> [])

type fallback = {
  tied : string list;  (** The top-level functions whose search parameter is the flag. *)
  searchless_branches : int;  (** In the definitions [root] reaches. *)
  fallbacks : int list;  (** The local bindings every one of them references. *)
  sanctioned_sites : int list;  (** The route's spellings inside a fallback. *)
  added_edges : (string * string) list;
      (** From each definition holding a spelling of a fallback that no sanctioned form covers, or a
          stray marker, to the route. *)
}

(* The top-level functions with a parameter labelled [search]. *)
let flag_candidates (source : string) : (string * int) list =
  List.concat_map (structure_of source) ~f:(fun item ->
      match item.pstr_desc with
      | Pstr_value (_, bindings) ->
          List.filter_map bindings ~f:(fun vb ->
              match (vb.pvb_pat.ppat_desc, vb.pvb_expr.pexp_desc) with
              | Ppat_var { txt = name; _ }, Pexp_function (params, _, _) ->
                  Option.some_if
                    (List.exists params ~f:(fun param ->
                         match param.pparam_desc with
                         | Pparam_val (label, _, _) -> names_flag_label label
                         | Pparam_newtype _ -> false))
                    (name, offset vb.pvb_loc)
              | _ -> None)
      | _ -> [])

let searchless_fallback ~root (source : string) : fallback =
  let reached, _ = reach ~through:sanctioned ~root ~reader:accessor source in
  let spans = top_level_spans source in
  let holder at =
    List.find_map spans ~f:(fun (name, start, stop) ->
        Option.some_if (start <= at && at < stop && List.mem reached name ~equal:String.equal) name)
  in
  let in_reach at = Option.is_some (holder at) in
  (* Tying, a least fixpoint from [root]: each round walks with the flags tied so far, and ties a
     candidate whose every spelling in the reach passes one of them. *)
  let candidates = flag_candidates source in
  let rec tie tied =
    let flag_holders =
      Set.of_list
        (module Int)
        (List.filter_map candidates ~f:(fun (name, at) ->
             Option.some_if (List.mem tied name ~equal:String.equal) at))
    in
    let walk = walk_fallback ~flag_holders source in
    let tied' =
      List.filter_map candidates ~f:(fun (name, at) ->
          let spellings =
            List.filter walk.references ~f:(fun r ->
                in_reach r.site
                && (Option.equal Int.equal r.target (Some at)
                   || (Option.is_none r.target && String.equal r.name name)))
          in
          Option.some_if
            (String.equal name root
            || List.mem reached name ~equal:String.equal
               && (not (List.is_empty spellings))
               && List.for_all spellings ~f:(fun r ->
                   Option.is_some r.target && r.call && r.passes_flag)
               && not
                    (List.exists walk.qualified ~f:(fun (site, s) ->
                         String.equal s name && in_reach site)))
            name)
    in
    if List.equal String.equal tied tied' then (tied, walk) else tie tied'
  in
  let tied, walk =
    tie
      (List.filter_map candidates ~f:(fun (name, _) -> Option.some_if (String.equal name root) name))
  in
  let branches = List.filter walk.branches ~f:(fun (at, _) -> in_reach at) in
  let fallbacks =
    match branches with
    | [] -> Set.empty (module Int)
    | (_, first) :: rest ->
        Set.inter walk.locals
          (List.fold rest ~init:first ~f:(fun acc (_, refs) -> Set.inter acc refs))
  in
  (* A call resolving to the top-level route, not to a local of that name (review round 4), with the
     fallbacks enclosing it. *)
  let sanctioned =
    let route =
      List.find_map spans ~f:(fun (name, start, _) ->
          Option.some_if (String.equal name seeded_route) start)
    in
    List.filter_map walk.sites ~f:(fun (at, enclosing, resolved) ->
        let holding = List.filter enclosing ~f:(Set.mem fallbacks) in
        Option.some_if
          (Option.is_some route
          && Option.equal Int.equal resolved route
          && not (List.is_empty holding))
          (at, holding))
  in
  (* The fallbacks a dropped site lies in: their callers are pinned. *)
  let pinned = Set.of_list (module Int) (List.concat_map sanctioned ~f:snd) in
  let pinned_names =
    List.concat_map (Set.to_list pinned) ~f:(fun at ->
        Option.value (Map.find walk.local_names at) ~default:[])
  in
  let pins r =
    match r.target with
    | Some at -> Set.mem pinned at
    | None -> List.mem pinned_names r.name ~equal:String.equal
  in
  let marked =
    List.filter_map walk.markers ~f:(fun (_, head) ->
        Option.bind head ~f:(fun head ->
            List.find walk.references ~f:(fun r ->
                r.site = head && Option.is_some r.target && pins r)))
  in
  let is_marked r = List.exists marked ~f:(fun m -> m.site = r.site) in
  let uncovered =
    List.filter_map walk.references ~f:(fun r ->
        Option.some_if
          (in_reach r.site && pins r
          && not (Option.is_some r.target && r.call && (r.in_branch || is_marked r)))
          r.site)
  in
  let stray =
    List.filter_map walk.markers ~f:(fun (at, head) ->
        Option.some_if
          (in_reach at
          && not
               (Option.value_map head ~default:false ~f:(fun head ->
                    List.exists marked ~f:(fun m -> m.site = head))))
          at)
  in
  {
    tied;
    searchless_branches = List.length branches;
    fallbacks = Set.to_list fallbacks;
    sanctioned_sites = List.map sanctioned ~f:fst;
    added_edges =
      List.filter_map (uncovered @ stray) ~f:(fun at ->
          Option.map (holder at) ~f:(fun name -> (name, seeded_route)));
  }

(* The reach of [root] past the seeded plan and its search-less fallback's spellings of the route,
   with an edge to the route from every spelling of the fallback no sanctioned form covers. *)
let reach_past_fallback ~root source =
  let fallback = searchless_fallback ~root source in
  reach ~through:sanctioned ~drop:fallback.sanctioned_sites ~add:fallback.added_edges ~root
    ~reader:accessor source

let () =
  let fields = [ "cache_capacity_bytes" ] in
  (* One source per rule, each holding the violation and its nearest honest neighbours, so the claim
     is that the rule finds exactly the violation: neither blind nor firing on the neighbours. *)
  p "the read rule finds the field access and the binding pattern, not the literal or the discard"
    (List.equal String.equal
       (field_reads ~fields
          "let a l = l.Backend_intf.cache_capacity_bytes\n\
           let b { cache_capacity_bytes = c; _ } = c\n\
           let c l = { l with cache_capacity_bytes = Some 1 }\n\
           let d { cache_capacity_bytes = _; x } = x")
       [ "cache_capacity_bytes"; "cache_capacity_bytes" ]);
  let synthetic =
    "let ranking () = Backend_intf.untimed_limits ()\n\
     let helper () = ranking ()\n\
     module M = struct let r () = untimed_limits () end\n\
     let model_default () = ranking ()\n\
     let unrelated () = 0\n\
     let via_helper () = helper ()\n\
     let via_module () = M.r ()\n\
     let tune () = unrelated ()"
  in
  let reach root = reached_readers ~root ~reader:accessor synthetic in
  p
    "the reach rule refuses a root reaching the accessor through a helper or a module only, and \
     not through a sanctioned route"
    (List.equal String.equal (reach "via_helper") [ "helper"; "ranking"; "via_helper" ]
    && List.equal String.equal (reach "via_module") [ "M"; "via_module" ]
    && List.equal String.equal (reach "model_default") [ "model_default"; "ranking" ]
    && List.equal String.equal (reach "tune") []
    && List.equal String.equal
         (reached_readers ~through:[ "helper" ] ~root:"via_helper" ~reader:accessor synthetic)
         []
    && List.equal String.equal
         (reached_readers ~through:[ "helper" ] ~root:"via_module" ~reader:accessor synthetic)
         [ "M"; "via_module" ]);
  (* The seeded plan's cut, pinned in one direction (gh-ocannl-1570): of two definitions reaching
     the plan, the rule finds the one not naming its digest, and the cut leaves the root reading
     nothing. *)
  let plan =
    "let ranking () = Backend_intf.untimed_limits ()\n\
     let seeded_plan () = ranking ()\n\
     let seeded_plan_digest p = p\n\
     let recorded () = seeded_plan_digest (seeded_plan ())\n\
     let unrecorded () = seeded_plan ()\n\
     let tune () = recorded () + unrecorded ()"
  in
  p
    "the plan rule finds the definition reaching the seeded plan without naming its digest, not \
     the one naming it"
    (List.equal String.equal (plan_without_digest ~root:"tune" plan) [ "unrecorded" ]
    && List.equal String.equal (plan_without_digest ~root:"recorded" plan) []
    && List.equal String.equal
         (reached_readers ~root:"tune" ~reader:accessor plan)
         [ "ranking"; "recorded"; "seeded_plan"; "tune"; "unrecorded" ]
    && List.equal String.equal
         (reached_readers ~through:sanctioned ~root:"tune" ~reader:accessor plan)
         []);
  (* The search-less fallback: each source is the route and a wrapper of it, then one [tune]. The
     honest one calls the fallback from both recognised forms and from a marked path that tests no
     flag, beside a search-less branch [tune] does not reach; each other one is its nearest
     violation. *)
  let route =
    "let ranking () = Backend_intf.untimed_limits ()\n\
     let seeded_transform () = ranking ()\n\
     let seeded_default () = seeded_transform ()\n"
  in
  let flagged = [ "ranking"; "seeded_transform"; "tune" ] in
  let cases =
    [
      ( "the fallback every search-less branch calls",
        "let unrelated ?(search = true) x = if not search then x else x\n\
         let tune ?search ~cache_dir x =\n\
        \  let search = Option.value search ~default:true in\n\
        \  let fallback () = seeded_transform () in\n\
        \  let finish ship = ship () in\n\
        \  let candidate () = x in\n\
        \  if (not search) && String.equal cache_dir \"\" then finish (fun () -> fallback ())\n\
        \  else if x = 0 then (fallback () [@searchless \"a refused lineage\"])\n\
        \  else match x with 1 when x > 0 && not search -> fallback () | _ -> candidate ()",
        [] );
      ( "a search path calling the fallback",
        "let tune ?(search = true) x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  if not search then fallback () else fallback () + x",
        flagged );
      ( "a search path passing the fallback on",
        "let tune ?(search = true) ~finish x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  if not search then fallback () else finish fallback x",
        flagged );
      ( "an unmarked path testing no flag",
        "let tune ?(search = true) x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  if not search then fallback () else if x = 0 then fallback () else x",
        flagged );
      ( "a marker with no reason",
        "let tune ?(search = true) x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  if not search then fallback () else if x = 0 then (fallback () [@searchless \" \"]) \
         else x",
        flagged );
      ( "a marker on another call",
        "let tune ?(search = true) ~candidate x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  if not search then fallback () else (candidate x [@searchless \"not the fallback\"])",
        flagged );
      ( "a search path calling the fallback under a local open",
        "module M = struct let other () = 0 end\n\
         let tune ?(search = true) x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  if not search then fallback () else M.(fallback ())",
        flagged );
      ( "a chain of helpers tune forwards its flag through",
        "let run ~search x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  if not search then fallback () else x\n\
         let outer ?search x = let search = Option.value search ~default:true in run ~search x\n\
         let tune ?search x = outer ?search x",
        [] );
      ( "a helper given a constant flag",
        "let run ?search x =\n\
        \  let search = Option.value search ~default:true in\n\
        \  let fallback () = seeded_transform () in\n\
        \  if not search then fallback () else x\n\
         let tune ?search x = run ~search:false x",
        "run" :: flagged );
      ( "a helper also called without the flag",
        "let run ?search x =\n\
        \  let search = Option.value search ~default:true in\n\
        \  let fallback () = seeded_transform () in\n\
        \  if not search then fallback () else x\n\
         let tune ?search x = run ?search x + run x",
        "run" :: flagged );
      ( "a helper passed on",
        "let run ?search x =\n\
        \  let search = Option.value search ~default:true in\n\
        \  let fallback () = seeded_transform () in\n\
        \  if not search then fallback () else x\n\
         let tune ?search x = ignore run; run ?search x",
        "run" :: flagged );
      ( "a second site on the search path",
        "let tune ?(search = true) ~cache_dir x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  let candidate () = seeded_transform () + x in\n\
        \  if (not search) && String.equal cache_dir \"\" then fallback () else candidate ()",
        flagged );
      ( "the search path calling a wrapper",
        "let tune ?(search = true) ~cache_dir x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  let candidate () = seeded_default () + x in\n\
        \  if (not search) && String.equal cache_dir \"\" then fallback () else candidate ()",
        "seeded_default" :: flagged );
      ( "a disjunction",
        "let tune ?(search = true) ~cache_dir x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  if (not search) || String.equal cache_dir \"\" then fallback () else x",
        flagged );
      ( "a binding shadowing the fallback",
        "let tune ?(search = true) x =\n\
        \  let fallback () = x in\n\
        \  let shipped = if not search then fallback () else x in\n\
        \  let fallback () = seeded_transform () in\n\
        \  shipped + fallback ()",
        flagged );
      ( "a search-less branch that does not call the fallback",
        "let tune ?(search = true) x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  match x with 0 when not search -> x | _ -> if not search then fallback () else x",
        flagged );
      ( "an eagerly evaluated fallback",
        "let tune ?(search = true) ~cache_dir x =\n\
        \  let fallback = seeded_transform () in\n\
        \  if (not search) && String.equal cache_dir \"\" then fallback else x",
        flagged );
      ( "a search-less branch that only names the fallback",
        "let tune ?(search = true) x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  match x with\n\
        \  | 0 when not search -> ignore fallback; x\n\
        \  | _ -> if not search then fallback () else x",
        flagged );
      ( "a fallback that only names the seeded transform",
        "let tune ?(search = true) x =\n\
        \  let fallback () = ignore seeded_transform; x in\n\
        \  if not search then fallback () else x",
        flagged );
      ( "a decoy flag",
        "let tune ?(search = true) x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  let decoy = let search = true in if not search then fallback () else x in\n\
        \  if search then x + decoy else x",
        flagged );
      ( "a search-less branch that only defines a call of the fallback",
        "let tune ?(search = true) x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  if not search then (let unused () = fallback () in ignore unused; x) else x",
        flagged );
      ( "a shadowed negation",
        "let tune ?(search = true) x =\n\
        \  let not b = b in\n\
        \  let fallback () = seeded_transform () in\n\
        \  if not search then fallback () else x",
        flagged );
      ( "a local of the route's name",
        "let tune ?(search = true) x =\n\
        \  let fallback () = let seeded_transform () = x in seeded_transform () in\n\
        \  if not search then fallback () else x",
        flagged );
      ( "a nested helper's flag",
        "let tune ?(search = true) x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  let helper ~search = if not search then fallback () else x in\n\
        \  if search then helper ~search:false else x",
        flagged );
      ( "a call under a local open",
        "module M = struct let fallback () = 0 end\n\
         let tune ?(search = true) x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  if not search then M.(fallback ()) else x",
        flagged );
      ( "a flag alias rebinding the name",
        "let tune ?(search = true) x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  let search = let search = false in search in\n\
        \  if not search then fallback () else x",
        flagged );
      ( "a negating flag alias",
        "let tune ?search x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  let search = not (Option.value search ~default:true) in\n\
        \  if not search then fallback () else x",
        flagged );
      ( "a flag alias through a local Option",
        "module Option = struct let value o ~default = not (Stdlib.Option.value o ~default) end\n\
         let tune ?search x =\n\
        \  let fallback () = seeded_transform () in\n\
        \  let search = Option.value search ~default:true in\n\
        \  if not search then fallback () else x",
        flagged );
      ( "a top-level fallback",
        "let fallback () = seeded_transform ()\n\
         let tune ?(search = true) x = if not search then fallback () else x",
        "fallback" :: flagged );
    ]
  in
  p_all ~min:(List.length cases)
    "the seeded transform is sanctioned only inside the local fallback every search-less branch \
     calls, called from nowhere else but a marked path, under the flag tune forwards"
    cases ~f:(fun (label, tune, expected) ->
      let readers = snd (reach_past_fallback ~root:"tune" (route ^ tune)) in
      let ok = List.equal String.equal readers (List.sort expected ~compare:String.compare) in
      if not ok then eprintf "case %s: tune reaches %s\n" label (String.concat ~sep:", " readers);
      ok)

let () =
  let sources =
    Test_scan.Config_key_scan.sources_among (Array.to_list (Array.subo argv ~pos:1))
    |> List.filter ~f:(fun path -> not (String.is_suffix path ~suffix:".pp.ml"))
  in
  let base path = Stdlib.Filename.basename path in
  let read path = In_channel.read_all path in
  let is_lib path = String.is_substring path ~substring:"arrayjit/lib/" in
  let device_description =
    List.find sources ~f:(fun f -> is_lib f && String.equal (base f) "device_description.ml")
  in
  p "the scan reads device_description.ml" (Option.is_some device_description);
  Option.iter device_description ~f:(fun f ->
      let source = read f in
      let untimed_reads = binding_field_reads ~binding_name:accessor ~fields:all_fields source in
      let reporting_reads =
        binding_field_reads ~binding_name:reporting_accessor ~fields:all_fields source
      in
      let sorted_untimed = List.sort untimed_fields ~compare:String.compare in
      let sorted_reporting = List.sort reporting_fields ~compare:String.compare in
      let untimed_ok = List.equal String.equal untimed_reads sorted_untimed in
      if not untimed_ok then
        eprintf "untimed_limits reads [%s], expected [%s]\n"
          (String.concat ~sep:", " untimed_reads)
          (String.concat ~sep:", " sorted_untimed);
      p "untimed_limits reads exactly the Untimed fields and no Reporting field" untimed_ok;
      let reporting_ok = List.equal String.equal reporting_reads sorted_reporting in
      if not reporting_ok then
        eprintf "reporting_limits reads [%s], expected [%s]\n"
          (String.concat ~sep:", " reporting_reads)
          (String.concat ~sep:", " sorted_reporting);
      p "reporting_limits reads exactly the Reporting fields and no Untimed field" reporting_ok;
      let disjoint =
        let combined = key_fields @ untimed_reads @ reporting_reads in
        Int.equal (List.length combined) (List.length all_fields)
        && List.equal String.equal
             (List.dedup_and_sort combined ~compare:String.compare)
             (List.sort all_fields ~compare:String.compare)
      in
      p "the Key, Untimed and Reporting projections partition hardware_limits pairwise-disjointly"
        disjoint);
  let outside_description =
    List.filter sources ~f:(fun f -> not (String.equal (base f) "device_description.ml"))
  in
  p_all ~min:20 "no source but device_description.ml reads an Untimed field" outside_description
    ~f:(fun f ->
      match field_reads ~fields:untimed_fields (read f) with
      | [] -> true
      | reads ->
          eprintf "%s reads %s\n" f (String.concat ~sep:", " reads);
          false);
  p_all ~min:20 "no source but device_description.ml reads a Reporting field" outside_description
    ~f:(fun f ->
      match field_reads ~fields:reporting_fields (read f) with
      | [] -> true
      | reads ->
          eprintf "%s reads %s\n" f (String.concat ~sep:", " reads);
          false);
  let core name = List.find sources ~f:(String.is_suffix ~suffix:("arrayjit/lib/" ^ name)) in
  let autotune = core "autotune.ml" and ranking = core "autotune_ranking.ml" in
  let seeded = core "autotune_seeded.ml" in
  let outside =
    List.filter outside_description ~f:(fun path ->
        not (List.mem [ seeded; ranking ] (Some path) ~equal:(Option.equal String.equal)))
  in
  p_all ~min:20 "only autotune_seeded.ml and autotune_ranking.ml may reference the Untimed accessor"
    outside ~f:(fun f ->
      let ok = not (references ~name:accessor (read f)) in
      if not ok then eprintf "%s references %s\n" f accessor;
      ok);
  p_all ~min:20
    "only autotune_seeded.ml and autotune_ranking.ml may reference the Reporting accessor" outside
    ~f:(fun f ->
      let ok = not (references ~name:reporting_accessor (read f)) in
      if not ok then eprintf "%s references %s\n" f reporting_accessor;
      ok);
  let helpers =
    Option.all
      [
        core "autotune_calibration.ml";
        core "autotune_sites.ml";
        core "autotune_placement.ml";
        core "autotune_replay.ml";
        core "autotune_search_state.ml";
        core "autotune_transform.ml";
        core "autotune_model.ml";
      ]
  in
  let inputs = Option.both (Option.both autotune ranking) (Option.both seeded helpers) in
  p
    "the scan reads arrayjit/lib/autotune.ml, autotune_ranking.ml, autotune_calibration.ml, \
     autotune_sites.ml, autotune_placement.ml, autotune_replay.ml, autotune_search_state.ml, \
     autotune_transform.ml, autotune_model.ml and autotune_seeded.ml"
    (Option.is_some inputs);
  Option.iter inputs ~f:(fun ((driver, ranking), (seeded, helpers)) ->
      let driver = read driver and ranking = read ranking and seeded = read seeded in
      p "autotune_seeded.ml references the Untimed accessor" (references ~name:accessor seeded);
      p "autotune_ranking.ml references the Reporting accessor"
        (references ~name:reporting_accessor ranking);
      (* Shared offsets keep a sanctioned fallback site from suppressing an unrelated edge at the
         same byte offset in another file. *)
      let source =
        String.concat ~sep:"\n;;\n" ((ranking :: List.map helpers ~f:read) @ [ seeded; driver ])
      in
      p "mma_peak_leg reaches the Reporting accessor (the reach is not blind)"
        (List.mem
           (reached_readers ~root:"mma_peak_leg" ~reader:reporting_accessor source)
           "mma_peak_leg" ~equal:String.equal);
      let reporting_forbidden_roots =
        [
          "tune";
          "model_default";
          "seeded_default";
          "seeded_plan";
          "model_score";
          "model_explain";
          "model_family_search";
          "envelope";
          "envelope_legs";
        ]
      in
      p_all "no autotune search, ranking or seeding root reaches the Reporting accessor"
        reporting_forbidden_roots ~f:(fun root ->
          let reached = reached_readers ~root ~reader:reporting_accessor source in
          if List.is_empty reached then true
          else (
            eprintf "%s reaches %s via: %s\n" root reporting_accessor
              (String.concat ~sep:", " reached);
            false));
      p "model_default reaches the Untimed accessor (the reach is not blind)"
        (List.mem
           (reached_readers ~root:"model_default" ~reader:accessor source)
           "model_default" ~equal:String.equal);
      p "tune is a top-level definition of autotune.ml"
        (List.Assoc.mem (top_level_graph driver) "tune" ~equal:String.equal);
      p "tune takes the ?search flag its search-less branches test"
        (List.exists (structure_of source) ~f:(fun item ->
             match item.pstr_desc with
             | Pstr_value (_, bindings) ->
                 List.exists bindings ~f:(fun vb ->
                     match (vb.pvb_pat.ppat_desc, vb.pvb_expr.pexp_desc) with
                     | Ppat_var { txt = "tune"; _ }, Pexp_function (params, _, _) ->
                         List.exists params ~f:(fun param ->
                             match param.pparam_desc with
                             | Pparam_val (Optional label, _, _) -> String.equal label search_flag
                             | Pparam_val _ | Pparam_newtype _ -> false)
                     | _ -> false)
             | _ -> false));
      p "the seeded transform reaches the Untimed accessor (its sanction is not stale)"
        (List.mem
           (reached_readers ~root:seeded_route ~reader:accessor source)
           seeded_route ~equal:String.equal);
      let fallback = searchless_fallback ~root:"tune" source in
      let found =
        fallback.searchless_branches > 0
        && (not (List.is_empty fallback.fallbacks))
        && not (List.is_empty fallback.sanctioned_sites)
      in
      if not found then
        eprintf
          "tune: %d search-less branches, %d fallback bindings, %d sanctioned sites (flag tied in \
           %s)\n"
          fallback.searchless_branches (List.length fallback.fallbacks)
          (List.length fallback.sanctioned_sites)
          (String.concat ~sep:", " fallback.tied);
      p "the local fallback every search-less branch tune reaches calls calls the seeded transform"
        found;
      List.iter fallback.added_edges ~f:(fun (from, _) ->
          eprintf "%s spells the search-less fallback outside a search-less branch or a marker\n"
            from);
      let reached, readers = reach_past_fallback ~root:"tune" source in
      let refs_of n =
        List.concat_map (top_level_graph source) ~f:(fun (m, refs) ->
            if String.equal m n then refs else [])
      in
      p_exists "a definition tune reaches names the seeded plan (its cut is not stale)" reached
        ~f:(fun n -> List.mem (refs_of n) "seeded_plan" ~equal:String.equal);
      let unrecorded = plan_without_digest ~root:"tune" source in
      if not (List.is_empty unrecorded) then
        eprintf "reach the seeded plan without naming its digest: %s\n"
          (String.concat ~sep:", " unrecorded);
      p_empty ~min:1
        "every definition tune reaches the seeded plan through names the plan's digest, which \
         joins its trajectory identity"
        ~over:reached unrecorded;
      if not (List.is_empty readers) then
        eprintf "tune reaches: %s\n" (String.concat ~sep:", " readers);
      p_empty ~min:10
        "nothing Autotune.tune reaches past the seeded plan and the search-less fallback reads an \
         Untimed field"
        ~over:reached readers);
  Test_scan.Refusal_control_manifest.print "limits_field_classes.ml"
