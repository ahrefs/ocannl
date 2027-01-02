(* [%cd] replaces some operators by its own operations, whatever their names are bound to. Where the
   definition binds such a name, [%cd] refuses the use with an error that names it (gh-ocannl-3227).
   The operators are read from the tables of the PPX, so a new entry is covered here too. What [%cd]
   leaves as written must get the same projection as a call to an ordinary function
   (gh-ocannl-3266).

   Not covered: names from an [open] of any module but the [O] of a DSL, which the PPX cannot see;
   [%cd]'s special identifiers ([v], [t1], ...), which are no operators; and named einsum functions
   ([einsum1]), whose call goes to the definition's own (gh-ocannl-3218). *)

open Base
open Stdio
open Verdict.Claims
module Ppx = Ppx_ocannl.For_testing

(* The messages of the error nodes in the expansion of [[%cd source]]. *)
let errors source =
  let expr = Ppxlib.Parse.expression (Stdlib.Lexing.from_string source) in
  let expanded = Ppx.cd_expr_expander ~loc:expr.pexp_loc ~path:"" expr in
  let found = ref [] in
  object
    inherit Ppxlib.Ast_traverse.iter as super

    method! extension ext =
      (match ext with
      | ( { txt = "ocaml.error"; _ },
          PStr
            ({
               pstr_desc =
                 Pstr_eval ({ pexp_desc = Pexp_constant (Pconst_string (message, _, _)); _ }, _);
               _;
             }
            :: _) ) ->
          found := message :: !found
      | _ -> ());
      super#extension ext
  end
    #expression
    expanded;
  List.rev !found

let spelled name = if Ppx.is_operator name then "( " ^ name ^ " )" else name

let refuses name source =
  let start = Printf.sprintf "ppx_ocannl %%cd: %s stands for the operation of %%cd here" name in
  let errors = errors source in
  (* No other error may join it: OCaml shows the first. *)
  let ok = match errors with [ message ] -> String.is_prefix message ~prefix:start | _ -> false in
  if not ok then
    eprintf "not refused for %s: %s\n  %s\n" name source (String.concat ~sep:"\n  " errors);
  ok

let accepts source =
  match errors source with
  | [] -> true
  | errors ->
      List.iter errors ~f:(eprintf "refused: %s\n  %s\n" source);
      false

(* Each operator of a table, in [body], where the definition binds its name and where it does
   not. *)
let table what names body =
  let definition binder name =
    Printf.sprintf "fun ~f:%s ~t ~t1 ~t2 ~t3 ~projections -> %s" binder (body (spelled name))
  in
  let names = List.sort names ~compare:String.compare in
  printf "%s: %s\n" what (String.concat ~sep:" " names);
  p_all (what ^ ": refused where the definition binds the name") names ~f:(fun name ->
      refuses (spelled name) (definition (spelled name) name));
  p_all (what ^ ": translated where it does not") names ~f:(fun name ->
      accepts (definition "_" name))

let () =
  let keys table = List.map (table ()) ~f:fst in
  let apply = Printf.sprintf in
  table "assignment" (keys Ppx.assignment_ops) (apply "%s v t1");
  table "unary" (keys Ppx.unary_ops) (apply "v =: %s t1");
  table "vector unary" (keys Ppx.vec_unary_ops) (apply "v =: %s t1");
  table "binary" (keys Ppx.binary_ops) (apply "v =: %s t1 t2");
  table "ternary" (keys Ppx.ternary_ops) (apply "v =: %s t1 t2 t3");
  let names = List.map ~f:fst in
  table "einsum, unary"
    (names Einsum_parser.unary_operator_functions)
    (apply {|v =: %s t1 "ij => ij"|});
  table "einsum, binary"
    (names Einsum_parser.binary_operator_functions)
    (apply {|v =: %s t1 ("ij; ij => ij" t1)|});
  table "power" [ "**." ] (apply "v =: %s t1 2.0");
  table "embedding" [ "!."; "!.." ] (apply "v =: t1 + %s 2");
  table "block comment" [ "~~" ] (apply {|%s ("a comment"; v =: t1)|})

let () =
  let case refusal what source =
    match refusal with
    | Some name -> pf "%s: refused" what (refuses name source)
    | None -> pf "%s: translated" what (accepts source)
  in
  let power = case (Some "( **. )") and add = case (Some "add") and accepted = case None in
  (* Where the name is bound. *)
  power "an inner parameter" "fun pow -> (fun ( **. ) -> x =: a **. 2.0) pow";
  power "a part of a parameter's pattern" "fun (n, ( **. )) -> x =: a **. 2.0";
  power "a match case" "match pow with Some ( **. ) -> x =: a **. 2.0 | None -> x =: a";
  power "a function case" "function Some ( **. ) -> x =: a **. 2.0 | None -> x =: a";
  accepted "another case's pattern" "match pow with Some ( **. ) -> x =: b | None -> x =: a **. 2.0";
  power "under an open of any other module" "fun ( **. ) -> let open M in x =: a **. 2.0";
  accepted "under an open of a DSL's operators" "fun ( **. ) -> NTDSL.O.(x =: a **. 2.0)";
  case (Some "fst") "under it, a name that it does not bind" "fun fst -> NTDSL.O.(x =: fst a b)";
  (* The forms of an assignment. *)
  add "with ~logic" {|fun add -> x =: add a b ~logic:"."|};
  add "with ~logic and captures" {|fun add -> x =: add a b ~logic:"i; i => i" [ "i" ]|};
  add "with ~projections" "fun add p -> x =: add a b ~projections:p";
  add "without either" "fun add -> x =: add a b";
  add "on a tuple" "fun add -> x =: add (a, b)";
  add "declaring its target" "fun add -> { x } =: add a b";
  (* Around it. *)
  power "in an operand" "fun ( **. ) -> x =: a + (b **. 2)";
  power "in a sequence" "fun ( **. ) -> x =: a; y =: b **. 2.0";
  power "in a branch" "fun ( **. ) c -> if c then x =: a **. 2.0 else x =: a";
  power "in a commented block" {|fun ( **. ) -> ~~("about" x; x =: a **. 2.0)|};
  case (Some "( ~~ )") "a comment of several parts" {|fun ( ~~ ) -> ~~("about" x; x =: a)|};
  case (Some "( ++ )") "an einsum with captures" {|fun ( ++ ) -> x =: a ++ "i => i" [ "i" ]|};
  (* Inside an operand whose projection would be read off its parts. *)
  let operand what rhs = power what ("fun ( **. ) ~t ~t1 ~projections c f x -> v =: " ^ rhs) in
  operand "in a branch of an operand" "(if c then t1 **. 2.0 else t1)";
  operand "in a case of an operand" "((function true -> t1 **. 2.0 | false -> t1) c)";
  operand "beside an unknown argument" "f (t1 **. 2.0) x";
  operand "beside another slot" "f (t1 **. 2.0) t";
  power "twice" "fun ( **. ) -> x =: a **. 2.0; y =: b **. 2.0";
  (* Uses that OCaml resolves, to the definition's own. *)
  accepted "a primitive in an operand" "fun add -> x =: relu (add a b)";
  accepted "a primitive that is not applied" "fun relu -> x =: f relu";
  accepted "an escaped call" "fun ( **. ) -> x =: [%oc a **. 2.0]";
  accepted "a copy, beside a parameter id" "fun id -> x =: a";
  errors "fun ~pow:( **. ) ~t ~t1 ~projections -> v =: t1 **. 2.0" |> List.iter ~f:print_endline

(* Check both spellings against the expected verdict. The operand text in a diagnostic differs. *)
let () =
  let conflict = Some "conflicting slots (rhs1, rhs2)" in
  let unknown = Some "insufficient slot filler information" in
  let check what expected binder rhs =
    let source = Printf.sprintf "fun %s ~t ~t1 ~t2 ~projections -> v =: %s" binder rhs in
    let label = Printf.sprintf "%s: %s" what rhs in
    match expected with
    | None -> p label (accepts source)
    | Some substring -> p_all label (errors source) ~f:(String.is_substring ~substring)
  in
  let written rhs = "(" ^ rhs ^ " : Tensor.t)" in
  check "own" conflict "~pow:( **. )" (written "t1 **. t2");
  check "ordinary" conflict "~power" (written "power t1 t2");
  check "inner parameter" conflict "~pow" (written "(fun ( **. ) -> t1 **. t2) pow");
  check "inner pattern" conflict "~pow" (written "match pow with ( **. ) -> t1 **. t2");
  check "DSL open" None "~embed:( !. )" (written "NTDSL.O.(!.c)");
  (* Pair the result with [t2] to distinguish RHS1 from any other accepted projection. *)
  let beside_t2 rhs = written ("f (" ^ rhs ^ ") t2") in
  let own op rhs = check "own" conflict ("~op:" ^ spelled op) (beside_t2 rhs) in
  List.iter [ "!."; "!.." ] ~f:(fun op -> own op (op ^ "t1"));
  check "ordinary" conflict "~embed" (beside_t2 "embed t1");
  (* The second argument of a binary operator is an ordinary OCaml application. *)
  List.iter Einsum_parser.unary_operator_functions ~f:(fun (op, _) ->
      own op ("t1 " ^ op ^ {| "ij => ji"|}));
  check "ordinary" conflict "~unary" (beside_t2 {|unary t1 "ij => ji"|});
  List.iter Einsum_parser.binary_operator_functions ~f:(fun (op, _) ->
      own op ("t1 " ^ op ^ " spec t1"));
  check "ordinary" conflict "~binary" (beside_t2 "binary t1 (spec t1)");
  (* Only true application can ignore the unknown function slot beside a scalar. *)
  check "qualified" None "~pipe:( |> )" (written "Stdlib.( |> ) (!.c) f");
  List.iter [ Fn.id; written ] ~f:(fun wrap ->
      check "own" unknown "~pipe:( |> )" (wrap "(!.c |> f)");
      check "ordinary" unknown "~pipe" (wrap "pipe (!.c) f");
      check "own" unknown "~apply:( @@ )" (wrap "(f @@ !.c)");
      check "ordinary" unknown "~apply" (wrap "apply f (!.c)"))
