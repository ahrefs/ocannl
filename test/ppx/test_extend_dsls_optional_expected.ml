open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
type scale_t = float
let default_runs = ref 0
let last_k = ref 0.0
let last_pair = ref (0.0, 0.0)
let last_opt = ref None
let record_default v = incr default_runs; v
module DSL_modules =
  struct
    module Ir = Ir
    module Shape = Shape
    module Tensor = Tensor
    module TDSL =
      struct
        include TDSL
        let scaled =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label ?(k= 2.0) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.pointmul ?node_label:__ocannl_node_label
                     (last_k := k; x) (TDSL.O.(!.) k))
        and scaled_renamed =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label ?scale:(s= 3.0) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.pointmul ?node_label:__ocannl_node_label
                     (last_k := s; x) (TDSL.O.(!.) s))
        and scaled_shadowed =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label ?k:((k : scale_t)= 4.0)
              (type scale_t) (_tag : scale_t) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.pointmul ?node_label:__ocannl_node_label
                     (last_k := k; x) (TDSL.O.(!.) k))
        and scaled_pair =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label ?pair:((a, b)= (1.0, 2.0)) x
              ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.pointmul ?node_label:__ocannl_node_label
                     (last_pair := (a, b); x) (TDSL.O.(!.) (a +. b)))
        and scaled_dep =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label ?(k= 2.0) ?(m=
              Float.mul k 3.0) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.pointmul ?node_label:__ocannl_node_label
                     (last_k := m; x) (TDSL.O.(!.) m))
        and scaled_counted =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label ?(k= record_default 5.0) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.pointmul ?node_label:__ocannl_node_label
                     (last_k := k; x) (TDSL.O.(!.) k))
        and scaled_opt =
          let open! TDSL.O in
            fun ?node_label:__ocannl_node_label ?k x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   TDSL.pointmul ?node_label:__ocannl_node_label
                     (last_opt := k; x)
                     (TDSL.O.(!.) (Option.value ~default:1.0 k)))
        module O =
          struct
            open
              struct
                let __ocannl_ext_0 = scaled
                and __ocannl_ext_1 = scaled_renamed
                and __ocannl_ext_2 = scaled_shadowed
                and __ocannl_ext_3 = scaled_pair
                and __ocannl_ext_4 = scaled_dep
                and __ocannl_ext_5 = scaled_counted
                and __ocannl_ext_6 = scaled_opt
              end
            include TDSL.O
            let scaled ?label ?node_label ?(k= 2.0) x =
              __ocannl_ext_0 ?node_label ~k x ?label ()
            and scaled_renamed ?label ?node_label ?scale:(s= 3.0) x =
              __ocannl_ext_1 ?node_label ~scale:s x ?label ()
            and scaled_shadowed ?label ?node_label ?k:((k : scale_t)= 4.0)
              (type scale_t) (_tag : scale_t) x =
              __ocannl_ext_2 ?node_label ~k _tag x ?label ()
            and scaled_pair ?label ?node_label ?pair:((a, b)= (1.0, 2.0)) x =
              __ocannl_ext_3 ?node_label ~pair:(a, b) x ?label ()
            and scaled_dep ?label ?node_label ?(k= 2.0) ?(m= Float.mul k 3.0)
              x = __ocannl_ext_4 ?node_label ~k ~m x ?label ()
            and scaled_counted ?label ?node_label ?(k= record_default 5.0) x
              = __ocannl_ext_5 ?node_label ~k x ?label ()
            and scaled_opt ?label ?node_label ?k x =
              __ocannl_ext_6 ?node_label ?k x ?label ()
          end
      end
    module NTDSL =
      struct
        include NTDSL
        let scaled =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label ?(k= 2.0) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointmul ?node_label:__ocannl_node_label
                     (last_k := k; x) (NTDSL.O.(!.) k))
        and scaled_renamed =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label ?scale:(s= 3.0) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointmul ?node_label:__ocannl_node_label
                     (last_k := s; x) (NTDSL.O.(!.) s))
        and scaled_shadowed =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label ?k:((k : scale_t)= 4.0)
              (type scale_t) (_tag : scale_t) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointmul ?node_label:__ocannl_node_label
                     (last_k := k; x) (NTDSL.O.(!.) k))
        and scaled_pair =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label ?pair:((a, b)= (1.0, 2.0)) x
              ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointmul ?node_label:__ocannl_node_label
                     (last_pair := (a, b); x) (NTDSL.O.(!.) (a +. b)))
        and scaled_dep =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label ?(k= 2.0) ?(m=
              Float.mul k 3.0) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointmul ?node_label:__ocannl_node_label
                     (last_k := m; x) (NTDSL.O.(!.) m))
        and scaled_counted =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label ?(k= record_default 5.0) x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointmul ?node_label:__ocannl_node_label
                     (last_k := k; x) (NTDSL.O.(!.) k))
        and scaled_opt =
          let open! NTDSL.O in
            fun ?node_label:__ocannl_node_label ?k x ->
              Tensor.Scheme.For_ppx.at_site Stdlib.__POS__
                (fun () ->
                   NTDSL.pointmul ?node_label:__ocannl_node_label
                     (last_opt := k; x)
                     (NTDSL.O.(!.) (Option.value ~default:1.0 k)))
        module O =
          struct
            open
              struct
                let __ocannl_ext_0 = scaled
                and __ocannl_ext_1 = scaled_renamed
                and __ocannl_ext_2 = scaled_shadowed
                and __ocannl_ext_3 = scaled_pair
                and __ocannl_ext_4 = scaled_dep
                and __ocannl_ext_5 = scaled_counted
                and __ocannl_ext_6 = scaled_opt
              end
            include NTDSL.O
            let scaled ?label ?node_label ?(k= 2.0) x =
              __ocannl_ext_0 ?node_label ~k x ?label ()
            and scaled_renamed ?label ?node_label ?scale:(s= 3.0) x =
              __ocannl_ext_1 ?node_label ~scale:s x ?label ()
            and scaled_shadowed ?label ?node_label ?k:((k : scale_t)= 4.0)
              (type scale_t) (_tag : scale_t) x =
              __ocannl_ext_2 ?node_label ~k _tag x ?label ()
            and scaled_pair ?label ?node_label ?pair:((a, b)= (1.0, 2.0)) x =
              __ocannl_ext_3 ?node_label ~pair:(a, b) x ?label ()
            and scaled_dep ?label ?node_label ?(k= 2.0) ?(m= Float.mul k 3.0)
              x = __ocannl_ext_4 ?node_label ~k ~m x ?label ()
            and scaled_counted ?label ?node_label ?(k= record_default 5.0) x
              = __ocannl_ext_5 ?node_label ~k x ?label ()
            and scaled_opt ?label ?node_label ?k x =
              __ocannl_ext_6 ?node_label ?k x ?label ()
          end
      end
  end
module type S  =
  sig
    val scaled :
      ?label:string list ->
        ?node_label:Ir.Tnode.Label.t -> ?k:float -> Tensor.t -> Tensor.t
    val scaled_renamed :
      ?label:string list ->
        ?node_label:Ir.Tnode.Label.t -> ?scale:float -> Tensor.t -> Tensor.t
    val scaled_shadowed :
      ?label:string list ->
        ?node_label:Ir.Tnode.Label.t ->
          ?k:scale_t -> 'a -> Tensor.t -> Tensor.t
    val scaled_pair :
      ?label:string list ->
        ?node_label:Ir.Tnode.Label.t ->
          ?pair:(float * float) -> Tensor.t -> Tensor.t
    val scaled_dep :
      ?label:string list ->
        ?node_label:Ir.Tnode.Label.t ->
          ?k:float -> ?m:float -> Tensor.t -> Tensor.t
    val scaled_counted :
      ?label:string list ->
        ?node_label:Ir.Tnode.Label.t -> ?k:float -> Tensor.t -> Tensor.t
    val scaled_opt :
      ?label:string list ->
        ?node_label:Ir.Tnode.Label.t -> ?k:float -> Tensor.t -> Tensor.t
  end
let check_dsl ((module O)  : (module S)) name x =
  ignore (O.scaled x : Tensor.t);
  pf "%s defaulted optional omitted uses default" name
    (Float.equal (!last_k) 2.0);
  ignore (O.scaled ~k:7.5 x : Tensor.t);
  pf "%s defaulted optional labelled overrides default" name
    (Float.equal (!last_k) 7.5);
  ignore (O.scaled ?k:None x : Tensor.t);
  pf "%s defaulted optional ?k:None uses default" name
    (Float.equal (!last_k) 2.0);
  ignore (O.scaled ?k:(Some 8.5) x : Tensor.t);
  pf "%s defaulted optional ?k:(Some _) overrides default" name
    (Float.equal (!last_k) 8.5);
  ignore (O.scaled_renamed x : Tensor.t);
  pf "%s renamed defaulted optional omitted uses default" name
    (Float.equal (!last_k) 3.0);
  ignore (O.scaled_renamed ~scale:6.5 x : Tensor.t);
  pf "%s renamed defaulted optional overrides default" name
    (Float.equal (!last_k) 6.5);
  ignore (O.scaled_shadowed "tag" x : Tensor.t);
  pf "%s shadowed-type defaulted optional omitted uses default" name
    (Float.equal (!last_k) 4.0);
  ignore (O.scaled_shadowed ~k:9.5 42 x : Tensor.t);
  pf "%s shadowed-type defaulted optional overrides default" name
    (Float.equal (!last_k) 9.5);
  ignore (O.scaled_pair x : Tensor.t);
  pf "%s destructured defaulted optional omitted uses default" name
    ((Float.equal (fst (!last_pair)) 1.0) &&
       (Float.equal (snd (!last_pair)) 2.0));
  ignore (O.scaled_pair ~pair:(3.0, 4.0) x : Tensor.t);
  pf "%s destructured defaulted optional overrides default" name
    ((Float.equal (fst (!last_pair)) 3.0) &&
       (Float.equal (snd (!last_pair)) 4.0));
  ignore (O.scaled_dep x : Tensor.t);
  pf "%s dependent defaulted optional uses earlier default" name
    (Float.equal (!last_k) 6.0);
  ignore (O.scaled_dep ~k:5.0 x : Tensor.t);
  pf "%s dependent defaulted optional uses earlier override" name
    (Float.equal (!last_k) 15.0);
  default_runs := 0;
  ignore (O.scaled_counted x : Tensor.t);
  pf "%s side-effecting default runs once on omission" name
    ((Int.equal (!default_runs) 1) && (Float.equal (!last_k) 5.0));
  default_runs := 0;
  ignore (O.scaled_counted ~k:7.0 x : Tensor.t);
  pf "%s side-effecting default does not run when labelled" name
    ((Int.equal (!default_runs) 0) && (Float.equal (!last_k) 7.0));
  default_runs := 0;
  ignore (O.scaled_counted ?k:None x : Tensor.t);
  pf "%s side-effecting default runs once on ?k:None" name
    ((Int.equal (!default_runs) 1) && (Float.equal (!last_k) 5.0));
  default_runs := 0;
  ignore (O.scaled_counted ?k:(Some 9.0) x : Tensor.t);
  pf "%s side-effecting default does not run on ?k:(Some _)" name
    ((Int.equal (!default_runs) 0) && (Float.equal (!last_k) 9.0));
  ignore (O.scaled_opt x : Tensor.t);
  pf "%s un-defaulted optional omitted forwards None" name
    (Option.is_none (!last_opt));
  ignore (O.scaled_opt ~k:6.0 x : Tensor.t);
  pf "%s un-defaulted optional labelled forwards Some" name
    (Option.equal Float.equal (!last_opt) (Some 6.0));
  ignore (O.scaled_opt ?k:None x : Tensor.t);
  pf "%s un-defaulted optional ?k:None forwards None" name
    (Option.is_none (!last_opt));
  ignore (O.scaled_opt ?k:(Some 8.0) x : Tensor.t);
  pf "%s un-defaulted optional ?k:(Some _) forwards Some" name
    (Option.equal Float.equal (!last_opt) (Some 8.0))
let () =
  let x = TDSL.range 3 in
  check_dsl (module DSL_modules.TDSL.O) "TDSL.O" x;
  check_dsl (module DSL_modules.NTDSL.O) "NTDSL.O" x
