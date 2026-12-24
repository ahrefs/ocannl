(* Pin each unsplit result independently, then check every pair of chunks, including empty chunks at
   either end. The marker head stands in for the pipe's per-process nonce. *)
open Base
open Verdict.Claims

let head = "\000test:"
let marker id = head ^ Int.to_string id ^ "\000\n"

let cases =
  [
    ("complete record", "!@#one\n", "", [ `Record "one" ]);
    ("several records", "!@#one\n!@#two\n!@#\n", "", [ `Record "one"; `Record "two"; `Record "" ]);
    ("CRLF", "progress\r\n!@#one\r\n", "progress\r\n", [ `Record "one" ]);
    ( "text around a nested record",
      "status: " ^ marker 12 ^ "!@#ready\n",
      "status: !@#ready\n",
      [ `Nested 12 ] );
    ("unended program line", "status: !@# ready", "status: !@# ready", []);
    ("unended record", "!@#last", "", [ `Record "last" ]);
    ("partial prefix continued as text", "!@x\n!@", "!@x\n!@", []);
    ( "nested markers",
      marker 1 ^ "!" ^ marker 2 ^ "@#be" ^ marker 3 ^ "fore\n",
      "",
      [ `Nested 1; `Record "before"; `Nested 2; `Nested 3 ] );
    ("false marker", head ^ "12x\n", head ^ "12x\n", []);
    ("embedded NUL", "a\000b\n!@#c\000d\n\000t", "a\000b\n\000t", [ `Record "c\000d" ]);
    ("empty input", "", "", []);
  ]

let read chunks =
  let text = Stdlib.Buffer.create 32 and records = ref [] in
  Utils.Stdout_reader.read_chunks ~head ~prefix:"!@#" ~emit:(Stdlib.Buffer.add_string text)
    ~logged:(fun entry -> records := entry :: !records)
    (fun feed ->
      List.iter chunks ~f:(fun chunk ->
          feed (Bytes.of_string (chunk ^ "unused")) ~len:(String.length chunk)));
  (Stdlib.Buffer.contents text, List.rev !records)

let equal (text, records) (expected, entries) =
  String.equal text expected && List.equal Poly.equal records entries

let () =
  List.iter cases ~f:(fun (name, input, text, records) ->
      let unsplit = read [ input ] in
      pf "%s emits the expected bytes and records" name (equal unsplit (text, records));
      p_all (name ^ " agrees at every split")
        (List.range 0 (String.length input + 1))
        ~f:(fun i -> equal unsplit (read [ String.prefix input i; String.drop_prefix input i ])))
