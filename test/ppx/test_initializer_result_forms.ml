(* What an initializer calls where its result sits in each form of expression (gh-ocannl-3218): the
   table behind the rule of [docs/syntax_extensions.md]. The form stands in an arm of a [match] and,
   outside of one, under a [let]. In each it applies, inside an escape that is not the whole
   initializer: an operator of the user's from outside the definition, a function of the user's, a
   function of the DSL, and an operator that the initializer binds. *)

open Base
open Stdio
open Verdict.Claims
module Ppx = Ppx_ocannl.For_testing

(* A form is given what its result calls: [app], an application, and [head], the function alone,
   which is applied to [a], and to [b] where it is an operator. *)
type kind =
  | Arm  (** In an arm the DSL's names are prefixed. *)
  | As_written  (** In an arm nothing is. *)

let forms =
  [
    ("direct", Arm, fun ~app ~head:_ -> app);
    ("let", Arm, fun ~app ~head:_ -> "let _x = 1 in " ^ app);
    ("if", Arm, fun ~app ~head:_ -> Printf.sprintf "if c then %s else %s" app app);
    ("sequence", Arm, fun ~app ~head:_ -> "(); " ^ app);
    ("match", Arm, fun ~app ~head:_ -> "match c with _ -> " ^ app);
    ("try, its body", Arm, fun ~app ~head:_ -> Printf.sprintf "try %s with E -> z" app);
    ("try, a case", Arm, fun ~app ~head:_ -> "try z with E -> " ^ app);
    ("applied function", Arm, fun ~app ~head:_ -> Printf.sprintf "(function _ -> %s) c" app);
    ("let exception", Arm, fun ~app ~head:_ -> "let exception E in " ^ app);
    ("let module", Arm, fun ~app ~head:_ -> "let module M = X in " ^ app);
    ("let*", As_written, fun ~app ~head:_ -> "let* x = a in " ^ app);
    ("constraint", Arm, fun ~app ~head:_ -> Printf.sprintf "(%s : _)" app);
    ("coercion", Arm, fun ~app ~head:_ -> Printf.sprintf "(%s :> t)" app);
    ("locally abstract type", Arm, fun ~app ~head:_ -> "fun (type t) -> " ^ app);
    ("constrained head", Arm, fun ~app:_ ~head -> Printf.sprintf "((%s) : _) a b" head);
    ("open of NTDSL.O", Arm, fun ~app ~head:_ -> Printf.sprintf "NTDSL.O.(%s)" app);
    ("escape in let exception", Arm, fun ~app ~head:_ -> Printf.sprintf "let exception E in [%%oc %s]" app);
    ("function", As_written, fun ~app ~head:_ -> "fun () -> " ^ app);
    ("match in a function", As_written, fun ~app ~head:_ -> "fun () -> match c with _ -> " ^ app);
    ("let exception in a function", As_written, fun ~app ~head:_ -> "fun () -> let exception E in " ^ app);
    ("function of |>", As_written, fun ~app:_ ~head -> Printf.sprintf "b |> (%s) a" head);
    ("function of |>, not applied", As_written, fun ~app:_ ~head -> Printf.sprintf "b |> (%s)" head);
    ("function of @@", As_written, fun ~app:_ ~head -> Printf.sprintf "(%s) a @@ b" head);
    ("let as a function", As_written, fun ~app:_ ~head -> Printf.sprintf "(let _x = 1 in (%s)) a b" head);
    ("if as a function", As_written, fun ~app:_ ~head -> Printf.sprintf "(if c then (%s) else (%s)) a b" head head);
    ("not applied", As_written, fun ~app:_ ~head -> Printf.sprintf "(%s)" head);
    ("open of another module", As_written, fun ~app ~head:_ -> "let open M in " ^ app);
    ("match under such an open", As_written, fun ~app ~head:_ -> "let open M in match c with _ -> " ^ app);
    ("operand", As_written, fun ~app ~head:_ -> Printf.sprintf "g (%s)" app);
  ]
[@@ocamlformat "disable"]

let operator = ("mod", "a mod b")
let user = ("my_init", "my_init a")
let dsl = ("neg", "neg a")
let comparison = (">", "a > b")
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

(* The escape as a whole initializer. *)
let whole code = Printf.sprintf "{ w = [%%oc %s] }" code

let calls ?(bind = Fn.id) position (head, app) (_, _, form) =
  spellings head (position (bind (form ~app ~head)))

let () =
  List.iter
    [ ("in an arm", in_arm); ("under a let", under_let) ]
    ~f:(fun (where, position) ->
      printf "%s:\n" where;
      List.iter forms ~f:(fun ((name, _, _) as form) ->
          printf "  %-28s %-10s %-14s %-10s %s\n" name (calls position operator form)
            (calls position user form) (calls position dsl form)
            (calls position ~bind:binding_own own form)));
  let prefixed position ((head, _) as call) form =
    String.equal (calls position call form) ("NTDSL." ^ head)
  in
  let as_written position ((head, _) as call) form = String.equal (calls position call form) head in
  p_all "in an arm the user's operator and function are called as written in each form" forms
    ~f:(fun form -> as_written in_arm operator form && as_written in_arm user form);
  p_all "outside of one the operator is prefixed exactly where the function is" forms
    ~f:(fun form -> Bool.equal (prefixed under_let operator form) (prefixed under_let user form));
  p_all "in an arm the DSL's names are prefixed in each form under the rule for arms"
    (List.filter forms ~f:(fun (_, kind, _) -> Poly.equal kind Arm))
    ~f:(fun form -> prefixed in_arm dsl form && prefixed in_arm comparison form);
  p_all "an operator that the initializer binds is called as written in each form" forms
    ~f:(fun form ->
      List.for_all [ in_arm; under_let ] ~f:(fun position ->
          String.equal (calls position ~bind:binding_own own form) "<+>"));
  p_all "nothing is prefixed where the whole initializer is escaped" forms ~f:(fun form ->
      List.for_all [ operator; user; dsl ] ~f:(fun call -> not (prefixed whole call form)))
