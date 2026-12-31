(* What an initializer calls where its result sits in each form of expression (gh-ocannl-3218): the
   table that settled the rule of [docs/syntax_extensions.md]. The form stands in an arm of a
   [match] and, outside of one, under a [let]. In each it applies, inside an escape that is not the
   whole initializer: an operator that only an enclosing definition can have, a function of the DSL,
   a function of the user's, and an operator that the initializer binds. *)

open Base
open Stdio
open Verdict.Claims
module Ppx = Ppx_ocannl.For_testing

(* A form is given what its result calls: [app], an application, and [head], the function alone,
   which is applied to [a], and to [b] where it is an operator. *)
type kind =
  | Rule  (** Under the rule for arms: DSL names are prefixed, the user's functions are not. *)
  | Operators  (** Only an operator is prefixed. *)
  | Exception  (** As written, on purpose. *)

let forms =
  [
    ("direct", Rule, fun ~app ~head:_ -> app);
    ("let", Rule, fun ~app ~head:_ -> "let _x = 1 in " ^ app);
    ("if", Rule, fun ~app ~head:_ -> Printf.sprintf "if c then %s else %s" app app);
    ("sequence", Rule, fun ~app ~head:_ -> "(); " ^ app);
    ("match", Rule, fun ~app ~head:_ -> "match c with _ -> " ^ app);
    ("try, its body", Rule, fun ~app ~head:_ -> Printf.sprintf "try %s with E -> z" app);
    ("try, a case", Rule, fun ~app ~head:_ -> "try z with E -> " ^ app);
    ("applied function", Rule, fun ~app ~head:_ -> Printf.sprintf "(function _ -> %s) c" app);
    ("let exception", Rule, fun ~app ~head:_ -> "let exception E in " ^ app);
    ("let module", Rule, fun ~app ~head:_ -> "let module M = X in " ^ app);
    ("let*", Operators, fun ~app ~head:_ -> "let* x = a in " ^ app);
    ("constraint", Rule, fun ~app ~head:_ -> Printf.sprintf "(%s : _)" app);
    ("coercion", Rule, fun ~app ~head:_ -> Printf.sprintf "(%s :> t)" app);
    ("locally abstract type", Rule, fun ~app ~head:_ -> "fun (type t) -> " ^ app);
    ("constrained head", Rule, fun ~app:_ ~head -> Printf.sprintf "((%s) : _) a b" head);
    ("open of NTDSL.O", Rule, fun ~app ~head:_ -> Printf.sprintf "NTDSL.O.(%s)" app);
    ("escape in let exception", Rule, fun ~app ~head:_ -> Printf.sprintf "let exception E in [%%oc %s]" app);
    ("function", Operators, fun ~app ~head:_ -> "fun () -> " ^ app);
    ("match in a function", Operators, fun ~app ~head:_ -> "fun () -> match c with _ -> " ^ app);
    ("let exception in a function", Operators, fun ~app ~head:_ -> "fun () -> let exception E in " ^ app);
    ("function of |>", Operators, fun ~app:_ ~head -> Printf.sprintf "b |> (%s) a" head);
    ("function of |>, not applied", Operators, fun ~app:_ ~head -> Printf.sprintf "b |> (%s)" head);
    ("function of @@", Operators, fun ~app:_ ~head -> Printf.sprintf "(%s) a @@ b" head);
    ("let as a function", Operators, fun ~app:_ ~head -> Printf.sprintf "(let _x = 1 in (%s)) a b" head);
    ("if as a function", Operators, fun ~app:_ ~head -> Printf.sprintf "(if c then (%s) else (%s)) a b" head head);
    ("not applied", Operators, fun ~app:_ ~head -> Printf.sprintf "(%s)" head);
    ("open of another module", Exception, fun ~app ~head:_ -> "let open M in " ^ app);
    ("|> under such an open", Exception, fun ~app:_ ~head -> Printf.sprintf "let open M in b |> (%s) a" head);
    ("let as a function, there", Exception, fun ~app:_ ~head -> Printf.sprintf "let open M in (let _x = 1 in (%s)) a b" head);
    ("match under such an open", Exception, fun ~app ~head:_ -> "let open M in match c with _ -> " ^ app);
    ("operand", Exception, fun ~app ~head:_ -> Printf.sprintf "g (%s)" app);
  ]
[@@ocamlformat "disable"]

let unknown = ("mod", "a mod b")
let dsl = ("neg", "neg a")
let user = ("my_init", "my_init a")
let own = ("<+>", "a <+> b")
let binding_own code = "let ( <+> ) x y = g x y in " ^ code

(* Every spelling of [name] in the expansion of [[%op { w = initializer }]], bare or prefixed. *)
let spellings name source =
  let expr = Ppxlib.Parse.expression (Stdlib.Lexing.from_string source) in
  let expanded = Ppx.op_expr_expander ~loc:expr.pexp_loc ~path:"" expr in
  let found = ref [] in
  object
    inherit Ppxlib.Ast_traverse.iter as super

    method! expression e =
      (match e.pexp_desc with
      | Pexp_ident { txt = Lident n; _ } when String.equal n name -> found := n :: !found
      | Pexp_ident { txt = Ldot (Lident m, n); _ } when String.equal n name ->
          found := (m ^ "." ^ n) :: !found
      | Pexp_extension ({ txt = ("oc" | "ocaml.error") as left; _ }, _) ->
          found := ("[%" ^ left ^ "]") :: !found
      | _ -> ());
      super#expression e
  end
    #expression
    expanded;
  List.dedup_and_sort !found ~compare:String.compare |> String.concat ~sep:", "

let in_arm code = Printf.sprintf "{ w = (match k with 0 -> [%%oc %s] | _ -> z) }" code
let under_let code = Printf.sprintf "{ w = (let _u = 1 in [%%oc %s]) }" code

(* The escape as a whole initializer, the third exception. *)
let whole code = Printf.sprintf "{ w = [%%oc %s] }" code

let calls ?(bind = Fn.id) position (head, app) (_, _, form) =
  spellings head (position (bind (form ~app ~head)))

let () =
  List.iter
    [ ("in an arm", in_arm); ("under a let", under_let) ]
    ~f:(fun (where, position) ->
      printf "%s:\n" where;
      List.iter forms ~f:(fun ((name, _, _) as form) ->
          printf "  %-28s %-10s %-10s %-14s %s\n" name (calls position unknown form)
            (calls position dsl form) (calls position user form)
            (calls position ~bind:binding_own own form)));
  let of_kind kind = List.filter forms ~f:(fun (_, k, _) -> Poly.equal k kind) in
  let ruled = of_kind Rule and operators = of_kind Operators in
  p_all "an unknown operator is prefixed at each result position" (ruled @ operators)
    ~f:(fun form ->
      List.for_all [ in_arm; under_let ] ~f:(fun position ->
          String.equal (calls position unknown form) "NTDSL.mod"));
  p_all "a name of the DSL is prefixed in each form under the rule for arms" ruled ~f:(fun form ->
      String.equal (calls in_arm dsl form) "NTDSL.neg");
  p_all "in an arm a function of the user's is called as written in each form" forms ~f:(fun form ->
      String.equal (calls in_arm user form) "my_init");
  p_all "an operator that the initializer binds is called as written in each form" forms
    ~f:(fun form ->
      List.for_all [ in_arm; under_let ] ~f:(fun position ->
          String.equal (calls position ~bind:binding_own own form) "<+>"));
  p_all "nothing is prefixed where the whole initializer is escaped" (ruled @ operators)
    ~f:(fun form ->
      List.for_all [ unknown; dsl; user ] ~f:(fun ((head, _) as call) ->
          not (String.is_substring (calls whole call form) ~substring:("NTDSL." ^ head))))
