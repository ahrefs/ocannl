(** The numbering of the schedule cache's versions, one line per value.

    A version's number is its change's place in the list that defines it ([Schedule_cache.Version]),
    so the source shows no numbers and an entry removed or moved renumbers the ones after it: what
    is on disk under a later value would then read as another's. The type cannot refuse that; the
    golden shows it, and says which change set a version found on disk. A bump adds its line. *)

open Base
module SC = Ir.Schedule_cache

let show name version =
  Stdio.printf "%s = %d\n" name (SC.Version.number version);
  List.iteri (SC.Version.changes version) ~f:(fun i change ->
      let cited =
        match change with
        | SC.Version.Gh (n, _) -> Printf.sprintf "gh-ocannl-%d" n
        | Staging (n, _) -> Printf.sprintf "staging#%d" n
      in
      Stdio.printf "  %d: %s\n" (i + 1) cited)

let () =
  show "entry_version" SC.entry_version;
  show "placement_entry_version" SC.placement_entry_version;
  show "cache_regime_version" SC.cache_regime_version;
  show "queued_objective_version" SC.queued_objective_version
