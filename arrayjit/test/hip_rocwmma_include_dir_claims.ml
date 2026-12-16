(* gh-ocannl-2866: pure resolution of the rocWMMA include directory under hiprtc/comgr's search
   order, spelled once for both alternatives of the hipjit [select] (gh-ocannl-1703).
   [test_hip_rocwmma_include_dir.real.ml] runs them on [Hip_backend.resolve_rocwmma_include_dir]
   wherever hipjit is installed (no device or SDK needed); [test_hip_rocwmma_include_dir.missing.ml]
   closes the leg for an environment reason. *)

open Base
open Verdict.Claims

let eq_opt = Option.equal String.equal
let has_files files path = List.mem files path ~equal:String.equal
let hip_files root = [ root ^ "/include/hip/hip_fp16.h" ]
let complete_rocwmma dir = [ dir ^ "/rocwmma/rocwmma.hpp"; dir ^ "/rocwmma/internal/types.hpp" ]
let incomplete_rocwmma dir = [ dir ^ "/rocwmma/rocwmma.hpp" ]

let run ~leg ~resolve =
  let check ?(realpath = Fn.id) ?hip_sdk_include_dir ?latched_rocm_path ?latched_hip_path
      ?(extra_options = []) ?rocwmma_path ?localappdata ?rocm_path ?hip_path files =
    resolve ~realpath ~hip_sdk_include_dir ~latched_rocm_path ~latched_hip_path ~extra_options
      ~rocwmma_path ~localappdata ~rocm_path ~hip_path ~file_exists:(has_files files) ()
  in
  let claim label holds = in_leg ~leg label (fun label -> p label (holds ())) in
  claim
    "with HIP_PATH complete, ROCM_PATH unset or empty, and an incomplete default root, MMA is \
     declined" (fun () ->
      let usr_incomplete =
        hip_files "/sdk" @ complete_rocwmma "/sdk/include" @ hip_files "/usr"
        @ incomplete_rocwmma "/usr/include"
      in
      let opt_incomplete =
        hip_files "/sdk" @ complete_rocwmma "/sdk/include" @ hip_files "/opt/rocm"
        @ incomplete_rocwmma "/opt/rocm/include"
      in
      Option.is_none (check ~hip_path:"/sdk" usr_incomplete)
      && Option.is_none (check ~rocm_path:"" ~hip_path:"/sdk" usr_incomplete)
      && Option.is_none (check ~hip_path:"/sdk" opt_incomplete));
  claim
    "with HIP_PATH complete, ROCM_PATH unset, and no rocWMMA under the default root, HIP_PATH is \
     accepted" (fun () ->
      let with_usr_hip_only =
        hip_files "/sdk" @ complete_rocwmma "/sdk/include" @ hip_files "/usr"
      in
      let no_default_root = hip_files "/sdk" @ complete_rocwmma "/sdk/include" in
      eq_opt (check ~hip_path:"/sdk" with_usr_hip_only) (Some "/sdk/include")
      && eq_opt (check ~hip_path:"/sdk" no_default_root) (Some "/sdk/include"));
  claim
    "with HIP_PATH complete, ROCM_PATH unset, and a single complete default root, the default root \
     that hiprtc compiles is named" (fun () ->
      let both_complete =
        hip_files "/sdk" @ complete_rocwmma "/sdk/include" @ hip_files "/usr"
        @ complete_rocwmma "/usr/include"
      in
      eq_opt (check ~hip_path:"/sdk" both_complete) (Some "/usr/include"));
  claim
    "with ROCM_PATH set beside HIP_PATH, ROCM_PATH wins over an incomplete default root and an \
     incomplete ROCM_PATH declines" (fun () ->
      let sdk_complete_usr_incomplete =
        hip_files "/sdk" @ complete_rocwmma "/sdk/include" @ hip_files "/usr"
        @ incomplete_rocwmma "/usr/include"
      in
      let sdk_incomplete_usr_complete =
        hip_files "/sdk" @ incomplete_rocwmma "/sdk/include" @ hip_files "/usr"
        @ complete_rocwmma "/usr/include"
      in
      eq_opt
        (check ~rocm_path:"/sdk" ~hip_path:"/sdk" sdk_complete_usr_incomplete)
        (Some "/sdk/include")
      && Option.is_none (check ~rocm_path:"/sdk" ~hip_path:"/sdk" sdk_incomplete_usr_complete));
  claim
    "a ROCWMMA_PATH clone outside comgr's directories wins, an incomplete clone declines, and a \
     ROCWMMA_PATH aliasing HIP_PATH stays behind an incomplete default root" (fun () ->
      let base_files =
        hip_files "/sdk" @ complete_rocwmma "/sdk/include" @ hip_files "/usr"
        @ incomplete_rocwmma "/usr/include"
      in
      let clone_lib = base_files @ complete_rocwmma "/clone/library/include" in
      let clone_inc = base_files @ complete_rocwmma "/clone/include" in
      let clone_direct = base_files @ complete_rocwmma "/clone" in
      let clone_incomplete =
        hip_files "/usr" @ complete_rocwmma "/usr/include" @ incomplete_rocwmma "/clone/include"
      in
      eq_opt
        (check ~rocwmma_path:"/clone" ~hip_path:"/sdk" clone_lib)
        (Some "/clone/library/include")
      && eq_opt (check ~rocwmma_path:"/clone" ~hip_path:"/sdk" clone_inc) (Some "/clone/include")
      && eq_opt (check ~rocwmma_path:"/clone" ~hip_path:"/sdk" clone_direct) (Some "/clone")
      && Option.is_none (check ~rocwmma_path:"/clone" clone_incomplete)
      && Option.is_none (check ~rocwmma_path:"/sdk" ~hip_path:"/sdk" base_files)
      && Option.is_none
           (check
              ~realpath:(function "/alias/include" -> "/sdk/include" | p -> p)
              ~rocwmma_path:"/alias" ~hip_path:"/sdk"
              (base_files @ complete_rocwmma "/alias/include")));
  claim
    "the fleet environments (HIP_PATH=/usr and everything unset) and a vendor /opt/rocm install \
     resolve unchanged" (fun () ->
      let fleet = hip_files "/usr" @ complete_rocwmma "/usr/include" in
      let vendor_with_broken_usr =
        hip_files "/opt/rocm"
        @ complete_rocwmma "/opt/rocm/include"
        @ hip_files "/usr" @ incomplete_rocwmma "/usr/include"
      in
      eq_opt (check ~hip_path:"/usr" fleet) (Some "/usr/include")
      && eq_opt (check fleet) (Some "/usr/include")
      && eq_opt (check vendor_with_broken_usr) (Some "/opt/rocm/include"));
  claim
    "the Windows LOCALAPPDATA junction and LOCALAPPDATA/rocwmma clone keep their precedence and \
     no-spaces spelling" (fun () ->
      let local = "C:\\Users\\u\\AppData\\Local" in
      let local_fwd = "C:/Users/u/AppData/Local" in
      let win_clone =
        hip_files (local_fwd ^ "/hip_path_link")
        @ complete_rocwmma (local_fwd ^ "/rocwmma/library/include")
      in
      let junction_with_rocwmma =
        hip_files (local_fwd ^ "/hip_path_link")
        @ complete_rocwmma (local_fwd ^ "/hip_path_link/include")
        @ hip_files "/usr" @ complete_rocwmma "/usr/include"
      in
      let junction_incomplete_with_clone =
        hip_files (local_fwd ^ "/hip_path_link")
        @ incomplete_rocwmma (local_fwd ^ "/hip_path_link/include")
        @ complete_rocwmma "/clone/include"
      in
      let win_spaced_sdk = "C:/Program Files/AMD/ROCm/7.1" in
      let junction_to_spaced_hip_path =
        hip_files (local_fwd ^ "/hip_path_link")
        @ complete_rocwmma (local_fwd ^ "/hip_path_link/include")
        @ complete_rocwmma (win_spaced_sdk ^ "/include")
      in
      eq_opt (check ~localappdata:local win_clone) (Some (local_fwd ^ "/rocwmma/library/include"))
      && eq_opt
           (check ~localappdata:local junction_with_rocwmma)
           (Some (local_fwd ^ "/hip_path_link/include"))
      && eq_opt
           (check
              ~realpath:(fun p ->
                if String.equal p (local_fwd ^ "/hip_path_link/include") then
                  win_spaced_sdk ^ "/include"
                else p)
              ~localappdata:local ~hip_path:"C:\\Program Files\\AMD\\ROCm\\7.1"
              junction_to_spaced_hip_path)
           (Some (local_fwd ^ "/hip_path_link/include"))
      && Option.is_none
           (check ~rocwmma_path:"/clone" ~localappdata:local junction_incomplete_with_clone));
  claim
    "with ROCM_PATH unset and two present default roots disagreeing on the winning tree, MMA is \
     declined" (fun () ->
      let dual_complete =
        hip_files "/opt/rocm"
        @ complete_rocwmma "/opt/rocm/include"
        @ hip_files "/usr" @ complete_rocwmma "/usr/include" @ hip_files "/sdk"
        @ complete_rocwmma "/sdk/include"
      in
      let opt_complete_usr_incomplete =
        hip_files "/opt/rocm"
        @ complete_rocwmma "/opt/rocm/include"
        @ hip_files "/usr" @ incomplete_rocwmma "/usr/include"
      in
      Option.is_none (check ~hip_path:"/sdk" dual_complete)
      && Option.is_none (check ~hip_path:"/opt/rocm" dual_complete)
      && Option.is_none (check ~hip_path:"/opt/rocm" opt_complete_usr_incomplete));
  claim
    "a headerless runtime-only /opt/rocm root declines an incomplete or shadowed HIP_PATH while \
     keeping /usr/include when HIP_PATH is /usr or unset" (fun () ->
      let runtime_opt_sdk_incomplete =
        [ "/opt/rocm" ] @ hip_files "/usr" @ complete_rocwmma "/usr/include" @ hip_files "/sdk"
        @ incomplete_rocwmma "/sdk/include"
      in
      let runtime_opt_sdk_complete =
        [ "/opt/rocm" ] @ hip_files "/usr" @ complete_rocwmma "/usr/include" @ hip_files "/sdk"
        @ complete_rocwmma "/sdk/include"
      in
      Option.is_none (check ~hip_path:"/sdk" runtime_opt_sdk_incomplete)
      && Option.is_none (check ~hip_path:"/sdk" runtime_opt_sdk_complete)
      && eq_opt (check ~hip_path:"/usr" runtime_opt_sdk_incomplete) (Some "/usr/include")
      && eq_opt (check runtime_opt_sdk_incomplete) (Some "/usr/include"));
  claim
    "caller hip_extra_compile_options -I and -isystem participate in search precedence and \
     indeterminate include flags decline" (fun () ->
      let usr_complete_partial_extra =
        hip_files "/usr" @ complete_rocwmma "/usr/include" @ incomplete_rocwmma "/tmp/partial"
      in
      let usr_complete_complete_extra =
        hip_files "/usr" @ complete_rocwmma "/usr/include" @ complete_rocwmma "/tmp/complete"
      in
      let usr_incomplete_clone_complete =
        hip_files "/usr" @ incomplete_rocwmma "/usr/include" @ complete_rocwmma "/clone/include"
      in
      Option.is_none
        (check ~hip_path:"/usr" ~extra_options:[ "-I/tmp/partial" ] usr_complete_partial_extra)
      && Option.is_none
           (check ~hip_path:"/usr" ~extra_options:[ "-I"; "/tmp/partial" ]
              usr_complete_partial_extra)
      && Option.is_none
           (check ~hip_path:"/usr"
              ~extra_options:[ "--include-directory=/tmp/partial" ]
              usr_complete_partial_extra)
      && eq_opt
           (check ~hip_path:"/usr" ~extra_options:[ "-I/tmp/complete" ] usr_complete_complete_extra)
           (Some "/tmp/complete")
      && Option.is_none
           (check ~rocwmma_path:"/clone" ~hip_path:"/usr"
              ~extra_options:[ "-isystem"; "/clone/include" ] usr_incomplete_clone_complete)
      && Option.is_none
           (check ~rocwmma_path:"/clone" ~hip_path:"/usr"
              ~extra_options:[ "-isystem/clone/include" ] usr_incomplete_clone_complete)
      && eq_opt
           (check ~hip_path:"/usr"
              ~extra_options:
                [
                  "-ffp-contract=off";
                  "-include";
                  "/tmp/forced.h";
                  "-Xclang";
                  "-target-feature";
                  "-Xclang";
                  "+real-true16";
                ]
              usr_complete_partial_extra)
           (Some "/usr/include")
      && Option.is_none
           (check ~hip_path:"/usr" ~extra_options:[ "-idirafter"; "/tmp/after" ]
              usr_complete_partial_extra)
      && Option.is_none
           (check ~hip_path:"/usr" ~extra_options:[ "-iquote"; "/tmp/q" ] usr_complete_partial_extra)
      && Option.is_none
           (check ~hip_path:"/usr" ~extra_options:[ "-nostdinc" ] usr_complete_partial_extra)
      && Option.is_none
           (check ~hip_path:"/usr"
              ~extra_options:[ "-Xclang"; "-isystem"; "-Xclang"; "/tmp/sys" ]
              usr_complete_partial_extra)
      && Option.is_none (check ~hip_path:"/usr" ~extra_options:[ "-I" ] usr_complete_partial_extra)
      && Option.is_none
           (check ~hip_path:"/usr" ~extra_options:[ "@flags.rsp" ] usr_complete_partial_extra));
  claim
    "cached hip_sdk_include_dir and first-compile latched ROCM_PATH/HIP_PATH keep in-process env \
     switches from advertising a shadowed or incomplete tree" (fun () ->
      let cached_sdk_incomplete_usr_complete =
        hip_files "/sdk" @ incomplete_rocwmma "/sdk/include" @ hip_files "/usr"
        @ complete_rocwmma "/usr/include"
      in
      let cached_sdk_complete_usr_complete =
        hip_files "/sdk" @ complete_rocwmma "/sdk/include" @ hip_files "/usr"
        @ complete_rocwmma "/usr/include"
      in
      let usr_incomplete_sdk_complete =
        hip_files "/sdk" @ complete_rocwmma "/sdk/include" @ hip_files "/usr"
        @ incomplete_rocwmma "/usr/include"
      in
      let hip_switch_files =
        hip_files "/sdk1"
        @ incomplete_rocwmma "/sdk1/include"
        @ hip_files "/sdk2" @ complete_rocwmma "/sdk2/include"
      in
      let fleet = hip_files "/usr" @ complete_rocwmma "/usr/include" in
      Option.is_none
        (check ~hip_sdk_include_dir:(Some "/sdk/include") ~hip_path:"/usr"
           cached_sdk_incomplete_usr_complete)
      && eq_opt
           (check ~hip_sdk_include_dir:(Some "/sdk/include") ~hip_path:"/usr"
              cached_sdk_complete_usr_complete)
           (Some "/sdk/include")
      && Option.is_none
           (check ~latched_rocm_path:(Some "/usr") ~rocm_path:"/sdk" ~hip_path:"/sdk"
              usr_incomplete_sdk_complete)
      && Option.is_none
           (check ~latched_rocm_path:None ~rocm_path:"/sdk" ~hip_path:"/sdk"
              usr_incomplete_sdk_complete)
      && Option.is_none
           (check ~hip_sdk_include_dir:None ~latched_hip_path:(Some "/sdk1") ~rocm_path:"/empty"
              ~hip_path:"/sdk2" hip_switch_files)
      && eq_opt
           (check ~hip_sdk_include_dir:(Some "/usr/include") ~latched_rocm_path:None
              ~latched_hip_path:(Some "/usr") ~hip_path:"/usr" fleet)
           (Some "/usr/include"))
