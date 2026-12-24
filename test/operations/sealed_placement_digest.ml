(* What a cache key says about placements (ahrefs/ocannl#1000 §4): [Schedule_cache.canonicalize]
   renders where the compile's seal puts each node, so two spellings of one layout share a key and
   two layouts of one code never do. Beyond the decision it marks what a schedule can still do with
   the node -- move an on-device one to workgroup memory, promote a [Local] one for a fission -- and
   whether the liveness planner may alias its buffer. [Schedule_cache.lineage_tag], which keys the
   decision problem instead, keeps why a node is placed as it is.

   Hand-built kernels, digested and never compiled. Digests are compared, never printed. *)

open Base
open Verdict.Claims
open Ll_test
module Tn = Ir.Tnode
module LL = Ir.Low_level
module SC = Ir.Schedule_cache
module Sched = Ir.Schedule

let n = 4

(* Every variant builds its own nodes: the digest is the program's shape, not its nodes' names. *)
let fresh_nodes =
  let next = ref 1_000_600 in
  fun () ->
    next := !next + 10;
    node_factory ~first_id:!next ~dims:[| n |] ()

type spelling = Constraint | Explicit of Tn.memory_mode

let declare tn = function
  | Constraint -> Tn.update_memory_mode tn Tn.Never_virtual (Site "1000:test-spelling")
  | Explicit mode -> Tn.update_memory_mode tn mode (Site "1000:test-spelling")

type chain = { x : Tn.t; mid : Tn.t; out : Tn.t; opt : LL.optimized }

(* [mid] is written and then read by another statement; [x] is only read, [out] only written. *)
let chain ?(x_as = Explicit Tn.On_device) ?(mid_as = Explicit Tn.On_device)
    ?(out_as = Explicit Tn.On_device) ?(observable = fun _ -> []) () =
  let node = fresh_nodes () in
  let x = node "spd_x" and mid = node "spd_mid" and out = node "spd_out" in
  declare x x_as;
  declare mid mid_as;
  declare out out_as;
  let i = sym () and j = sym () in
  let code =
    seq
      (loop_n i n (set mid [| iter i |] (add (get x [| iter i |]) (c 1.))))
      (loop_n j n (set out [| iter j |] (add (get mid [| iter j |]) (c 2.))))
  in
  let opt = optimize ~name:"spd_chain" ~dump:false code in
  let t = { x; mid; out; opt } in
  List.iter (observable t) ~f:Tn.set_observable;
  t

let digest ?with_placements opt = SC.digest (SC.canonicalize ?with_placements opt)

let key ?x_as ?mid_as ?out_as ?observable () =
  digest (chain ?x_as ?mid_as ?out_as ?observable ()).opt

let same = String.equal

(* The two settings a seal and the digest read here, stated so that no ambient one decides a claim.
   The chain's nodes are 16 bytes: under this threshold, and over the one below. *)
let () =
  List.iter
    [ ("stack_threshold_in_bytes", "16384"); ("buffer_aliasing", "false") ]
    ~f:(fun (key, data) -> Utils.state_config ~key ~data)

let over_threshold f = Utils.with_stated_config [ ("stack_threshold_in_bytes", "4") ] f
let with_aliasing f = Utils.with_stated_config [ ("buffer_aliasing", "true") ] f
let decision t tn = Tn.Placements.seal_node t.opt.LL.optimize_ctx.LL.placements tn

let () =
  let small = chain ~mid_as:Constraint () in
  p "premise: a small constrained node is sealed Local, a large one On_device"
    (Tn.equal_decision (decision small small.mid) Tn.Local
    && over_threshold (fun () -> Tn.equal_decision (decision small small.mid) Tn.On_device));
  let store tn = Map.find_exn small.opt.LL.traced_store tn in
  p "premise: one node is only read, one written and read, one only written"
    ((store small.x).LL.read_only && (store small.mid).LL.has_assignment
   && (store small.mid).LL.read_by_other && (store small.out).LL.has_assignment
    && not (store small.out).LL.read_by_other);
  p "the three-way decision separates two layouts of one code"
    (not (same (key ~mid_as:(Explicit Tn.Local) ()) (key ())));
  p "(control) the structural digest does not"
    (same
       (digest ~with_placements:false (chain ~mid_as:(Explicit Tn.Local) ()).opt)
       (digest ~with_placements:false (chain ()).opt));
  let at_default = digest small.opt in
  let at_low = over_threshold (fun () -> digest small.opt) in
  p "a stack threshold that moves a node moves the key" (not (same at_default at_low));
  p "a constraint sealed Local and a declared Local share a key"
    (same at_default (key ~mid_as:(Explicit Tn.Local) ()));
  p "a constraint sealed On_device and a declared On_device share a key on a node only read"
    (over_threshold (fun () -> same (key ~x_as:Constraint ()) (key ())));
  p "a constraint sealed On_device and a declared On_device share a key on a node only written"
    (over_threshold (fun () -> same (key ~out_as:Constraint ()) (key ())));
  let before = small.opt.LL.optimize_ctx in
  let entry () = placement_entry before.LL.placements small.mid in
  let declared = entry () in
  ignore (digest small.opt : string);
  p "digesting decides nothing in its argument"
    (Option.equal
       (fun (m, by) (m', by') -> Tn.equal_memory_mode m m' && Tn.equal_provenance by by')
       declared (entry ()))

(* The store-back of a tensorized contraction, by hand: [acc] is filled tile by tile from the
   fragment, then read by an elementwise tail. The one site a shared epilogue fusion accepts. *)
let contraction acc_as =
  let node = fresh_nodes () in
  let acc = node ~dims:[| n; n |] "spd_acc" and out = node ~dims:[| n; n |] "spd_tail" in
  let frag = node ~dims:[| 2; 2 |] "spd_frag" in
  declare acc acc_as;
  declare out (Explicit Tn.On_device);
  declare frag (Explicit Tn.On_device);
  let bi = sym () and bj = sym () and fi = sym () and fj = sym () in
  let ti = sym () and tj = sym () and lane = sym () and i = sym () and j = sym () in
  let fill =
    loop_n fi 2 (loop_n fj 2 (set frag [| iter fi; iter fj |] (add (embed bi) (embed bj))))
  in
  let store =
    loop ~axis:LL.Workgroup ~upto:0 lane
      (loop_n ti 2
         (loop_n tj 2
            (set acc
               [| aff [ (2, bi); (1, ti) ] 0; aff [ (2, bj); (1, tj) ] 0 |]
               (get frag [| iter ti; iter tj |]))))
  in
  let tail =
    loop_n i n
      (loop_n j n (set out [| iter i; iter j |] (add (get acc [| iter i; iter j |]) (c 1.))))
  in
  let code = seq (loop_n bi 2 (loop_n bj 2 (seq fill store))) tail in
  let opt = optimize ~name:"spd_contraction" ~dump:false code in
  (acc, { opt with LL.simdgroup_fragments = Set.singleton (module Tn) frag })

(* An on-device node that only the default placed can still be moved by a shared epilogue fusion;
   one declared on-device stays. Same code, same schedule, two kernels: so two keys. *)
let () =
  over_threshold (fun () ->
      let sealed_as (acc, (opt : LL.optimized)) =
        Tn.Placements.seal_node opt.LL.optimize_ctx.LL.placements acc
      in
      let defaulted = contraction Constraint and declared = contraction (Explicit Tn.On_device) in
      p "premise: both spellings are sealed On_device"
        (Tn.equal_decision (sealed_as defaulted) Tn.On_device
        && Tn.equal_decision (sealed_as declared) Tn.On_device);
      let fused (acc, opt) =
        let opt = Sched.apply [ Sched.Fuse_epilogue { target = acc; shared = true } ] opt in
        (Set.mem opt.LL.workgroup_shared acc, sealed_as (acc, opt))
      in
      p "a shared fusion moves the defaulted node to workgroup memory"
        (match fused defaulted with true, Tn.Local -> true | _ -> false);
      p "and leaves the declared one on the device"
        (match fused declared with false, Tn.On_device -> true | _ -> false);
      p "so a node a schedule can still move has its own key"
        (not (same (digest (snd defaulted)) (digest (snd declared)))))

(* The chain as a later routine finds it, once an earlier one placed [mid] as scratch. *)
let commit_mid_local t =
  let octx = LL.place t.opt.LL.optimize_ctx t.mid Tn.Local (Site "1000:test-spelling") in
  LL.with_placements t.opt (Tn.Placements.commit octx.LL.placements)

(* A fission promotes a [Local] this compile may still revise, and keeps the accesses of one an
   earlier routine committed in a single kernel: two search problems over the same code. *)
let () =
  let t = chain ~mid_as:Constraint () in
  let committed = commit_mid_local t in
  let state opt =
    (decision { t with opt } t.mid, Sched.committed_scratch opt.LL.optimize_ctx.placements t.mid)
  in
  p "premise: both are sealed Local, and an earlier routine committed only one"
    (match (state t.opt, state committed) with
    | (Tn.Local, false), (Tn.Local, true) -> true
    | _ -> false);
  p "a Local the lineage committed has its own key" (not (same (digest t.opt) (digest committed)))

(* Observability decides no placement of a declared node, but it keeps the node's bytes to itself:
   under the liveness planner that is what keeps [restrict] on its pointer. *)
let () =
  let observable_mid () = key ~observable:(fun t -> [ t.mid ]) () in
  let observable_out () = key ~observable:(fun t -> [ t.out ]) () in
  p "without buffer_aliasing, observability does not enter the key"
    (same (observable_mid ()) (key ()) && same (observable_out ()) (key ()));
  let plain = key () in
  with_aliasing (fun () ->
      p "with it, a node the planner may alias is marked" (not (same (key ()) plain));
      p "and one that observability takes from the planner is not" (same (observable_mid ()) plain);
      p "an output, which no planner may alias, has one key however observable"
        (same (observable_out ()) (key ())));
  let registered =
    let t = chain () in
    let octx = t.opt.LL.optimize_ctx in
    {
      t.opt with
      LL.optimize_ctx = { octx with LL.alias_candidates = Set.add octx.LL.alias_candidates t.mid };
    }
  in
  p "a node an earlier routine registered as aliased is marked whatever the setting"
    (not (same (digest registered) plain))

let planner_may_alias opt = LL.alias_eligible (LL.seal opt)

(* Scratch has no pointer to say [restrict] of, until a fission cuts between its accesses and
   promotes it: then observability decides what it decides of any buffer. The key is taken before
   the fission, so it has to tell the two programs apart already. *)
let () =
  let scratch observed =
    chain ~mid_as:(Explicit Tn.Local) ~observable:(fun t -> if observed then [ t.mid ] else []) ()
  in
  let cut t =
    let _, segments =
      Sched.or_raise_transform
        (Sched.fission_replay
           ~plan:[ (`Solo, 1); (`Solo, 1) ]
           ~schedule:(fun _ _ -> Ok (Some []))
           ~preset:(fun _ -> Ok [])
           ~zero_sched:(fun _ -> [])
           ~static_indices:[] t.opt)
    in
    List.map segments ~f:(fun (_, _, _, post) ->
        LL.with_placements t.opt post.LL.optimize_ctx.LL.placements)
  in
  let plain = scratch false and observed = scratch true in
  let on_device t opt = Tn.equal_decision (decision { t with opt } t.mid) Tn.On_device in
  p "premise: the scratch node starts Local, observed or not"
    (Tn.equal_decision (decision plain plain.mid) Tn.Local
    && Tn.equal_decision (decision observed observed.mid) Tn.Local);
  p_all "a fission between its accesses promotes it" [ plain; observed ] ~f:(fun t ->
      let cut = cut t in
      List.length cut = 2 && List.for_all cut ~f:(on_device t));
  p_all "after which the planner may alias it" (cut plain) ~f:(fun opt ->
      planner_may_alias opt plain.mid);
  p_none "but not when it is observable" (cut observed) ~f:(fun opt ->
      planner_may_alias opt observed.mid);
  p "without buffer_aliasing the two share a key" (same (digest plain.opt) (digest observed.opt));
  with_aliasing (fun () ->
      p "with it they do not" (not (same (digest plain.opt) (digest observed.opt)));
      p "(control) their structural digests agree"
        (same
           (digest ~with_placements:false plain.opt)
           (digest ~with_placements:false observed.opt));
      p "and scratch the lineage committed, which no fission promotes, has one key either way"
        (same (digest (commit_mid_local plain)) (digest (commit_mid_local observed))))

(* A promotion reaches further than the promoted node. An observable virtual node cannot be replayed
   while its computation reads scratch; once the scratch is promoted it can, and the planner has to
   leave alone every buffer the replay reads. *)
let () =
  let replayed_with_mid reads_mid =
    let node = fresh_nodes () in
    let x = node "spd_x" and mid = node "spd_mid" and scratch = node "spd_scratch" in
    let out = node "spd_out" and view = node "spd_view" in
    List.iter [ x; mid; out ] ~f:(fun tn -> declare tn (Explicit Tn.On_device));
    declare scratch (Explicit Tn.Local);
    declare view (Explicit Tn.Virtual);
    let i = sym () and j = sym () and k = sym () and v = sym () in
    let code =
      seq
        (loop_n i n (set mid [| iter i |] (add (get x [| iter i |]) (c 1.))))
        (seq
           (loop_n j n (set scratch [| iter j |] (add (get x [| iter j |]) (c 3.))))
           (loop_n k n
              (set out [| iter k |] (add (get mid [| iter k |]) (get scratch [| iter k |])))))
    in
    let opt = optimize ~name:"spd_replay" ~dump:false code in
    let read = get scratch [| iter v |] in
    let read = if reads_mid then add read (get mid [| iter v |]) else read in
    let octx = opt.LL.optimize_ctx in
    let computations =
      Map.set octx.LL.computations ~key:view
        ~data:[ (None, loop_n v n (set view [| iter v |] read)) ]
    in
    Tn.set_observable view;
    (mid, { opt with LL.optimize_ctx = { octx with LL.computations } })
  in
  let mid, reading = replayed_with_mid true and mid', sparing = replayed_with_mid false in
  p "scratch in its computation keeps an observable virtual node from holding a buffer"
    (planner_may_alias reading mid && planner_may_alias sparing mid');
  let promoted = Sched.promote_revisable_scratch in
  p "with the scratch promoted, the planner loses the buffers the node reads"
    ((not (planner_may_alias (promoted reading) mid)) && planner_may_alias (promoted sparing) mid');
  p "without buffer_aliasing what the node reads does not enter the key"
    (same (digest reading) (digest sparing));
  with_aliasing (fun () -> p "with it, it does" (not (same (digest reading) (digest sparing))))

(* A store entry the code never names is still declared, counted or allocated. The digest lists it
   by content: it has no place in the code to be numbered by. *)
let () =
  let held ?(f = Fn.id) ?(ascending = true) spellings =
    let t = chain () in
    let node = fresh_nodes () in
    let names = List.mapi spellings ~f:(fun i _ -> "spd_held" ^ Int.to_string i) in
    (* Creation order is the order of ids, hence of the store's map. *)
    let mint =
      List.map ~f:(fun (spelling, name) ->
          let dims = if String.is_suffix name ~suffix:"0" then [| n |] else [| 2; n |] in
          let tn = node ~dims name in
          declare tn spelling;
          tn)
    in
    let specs = List.zip_exn spellings names in
    let nodes = mint (if ascending then specs else List.rev specs) in
    List.fold nodes ~init:t.opt ~f:(fun opt tn ->
        let data = f (LL.default_traced_array tn) in
        { opt with LL.traced_store = Map.add_exn opt.LL.traced_store ~key:tn ~data })
  in
  let local = Explicit Tn.Local and on_device = Explicit Tn.On_device in
  let bare = digest (chain ()).opt in
  let keys = List.map [ [ local ]; [ on_device ]; [ local; local ] ] ~f:(Fn.compose digest held) in
  p "a stored node the code never names enters the key: where it lives, and how much there is"
    (not (List.contains_dup (bare :: keys) ~compare:String.compare));
  p "one the seal stores nowhere does not" (same (digest (held [ Explicit Tn.Virtual ])) bare);
  p "nor does the spelling of its placement"
    (same (digest (held [ Constraint ])) (digest (held [ local ])));
  p "nor the order such nodes were created in"
    (same
       (digest (held [ local; on_device ]))
       (digest (held ~ascending:false [ local; on_device ])));
  p "a zero-filled declaration has its own key"
    (not
       (same
          (digest
             (held ~f:(fun node -> { node with LL.zero_initialized_by_code = true }) [ local ]))
          (digest (held [ local ]))));
  let register_all opt =
    let octx = opt.LL.optimize_ctx in
    { opt with LL.optimize_ctx = { octx with LL.alias_candidates = LL.store_nodes opt } }
  in
  let opt = held [ local; on_device ] in
  p "nor is the lineage's aliasing of one left out"
    (let unregister_held opt =
       let octx = opt.LL.optimize_ctx in
       let registry = SC.base_registry (SC.canonicalize opt) in
       let named =
         Set.filter octx.LL.alias_candidates ~f:(fun tn ->
             Option.is_some (SC.resolve_tn registry tn))
       in
       { opt with LL.optimize_ctx = { octx with LL.alias_candidates = named } }
     in
     let all = register_all opt in
     not (same (digest all) (digest (unregister_held all))));
  p "(control) the structural digest leaves it out"
    (same (digest ~with_placements:false opt) (digest ~with_placements:false (chain ()).opt));
  let numbered ~with_placements =
    let registry = SC.base_registry (SC.canonicalize ~with_placements opt) in
    List.map (Map.keys opt.LL.traced_store) ~f:(SC.resolve_tn registry)
  in
  p "and it gets no number, so a saved schedule's references resolve as before"
    (let by_structure = numbered ~with_placements:false in
     List.count by_structure ~f:Option.is_none = 2
     && List.equal (Option.equal Int.equal) by_structure (numbered ~with_placements:true))

(* The walk emits nodes no store entry describes (a local scope's, a carried value's); each is
   resolved as it is emitted. *)
let () =
  let t = chain ~mid_as:Constraint () in
  let storeless = { t.opt with LL.traced_store = Map.remove t.opt.LL.traced_store t.mid } in
  p "a node outside the store is digested as the seal would place it"
    (same (digest storeless) (digest t.opt)
    && with_aliasing (fun () -> not (String.is_empty (digest storeless))))

(* The decision problem's key keeps why: a cap's constraint can be flipped back, another's not. *)
let () =
  let mid = fresh_nodes () "spd_tagged" in
  let tag prov =
    let octx = LL.place (LL.empty_optimize_ctx ()) mid Tn.Never_virtual prov in
    SC.lineage_tag octx.LL.placements octx mid
  in
  let site = Tn.Site "1000:test-spelling" in
  p "the lineage tag tells a cap's constraint from another's"
    (not (same (tag Tn.Visit_cap) (tag site)));
  p "the lineage tag moves with the threshold that decides an undecided node"
    (not (same (tag site) (over_threshold (fun () -> tag site))));
  let octx = LL.empty_optimize_ctx () in
  let preferring = { octx with LL.inline_preferences = Set.add octx.LL.inline_preferences mid } in
  p "the lineage tag keeps the inline preference"
    (not
       (same
          (SC.lineage_tag octx.LL.placements octx mid)
          (SC.lineage_tag preferring.LL.placements preferring mid)))
