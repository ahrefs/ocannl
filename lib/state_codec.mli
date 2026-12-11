(** The one-line text encoding of the host-side training state machines ({!Train.Outlier_detector},
    {!Mixed_prec.Loss_scaler}), which a resumable loop carries in [Checkpoint.progress]'s [extra]: a
    version tag, then space-separated [key=value] fields. The tag names the field set: a later
    change to the fields bumps it, and a decode refuses a tag it does not read rather than guessing
    at its fields.

    Library-internal: [Ocannl] does not re-export it. *)

val encode : tag:string -> (string * string) list -> string
(** [encode ~tag fields] is [tag] followed by each [key=value], space-separated. Neither keys nor
    values may contain a space. *)

type decoded
(** An encoding whose tag matched, with the decoding function's name for its refusals. *)

val decode : owner:string -> tag:string -> string -> decoded
(** Raises [Failure], naming [owner] and quoting the encoding, if it does not start with [tag]. *)

val fail : decoded -> string -> 'a
(** [fail d what] raises [Failure "<owner>: <what> in the saved state: <encoding>"]. *)

val field : decoded -> string -> string
(** The value of the one field named [key]; refused through {!fail} when it is missing or repeated.
*)

val int_field : decoded -> string -> int
(** {!field}, parsed; refused through {!fail} when malformed. *)

val float_field : decoded -> string -> float
(** {!field}, parsed; refused through {!fail} when malformed. *)
