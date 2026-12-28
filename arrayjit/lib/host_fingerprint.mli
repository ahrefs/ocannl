(** Host identity and the files that determine a backend's capabilities. *)

val macos_platform_uuid : string -> string option
val macos_timing_environment : unit -> (string * string option) option
val capability_file : string -> string option
val included_headers : string -> string list
val capability_dir : requires:string list -> string option -> string
val files_content_digest : string list -> string option
