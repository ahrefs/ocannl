(* The inference session's cells (gh-ocannl-2846): what a cell's kind decides about the serial and
   the fingerprint, and what a layer's capture puts back. Every write here is to a probe layer of
   this test's own, so the frontend's session is not touched; the serial is process-wide, so each
   claim about it compares readings taken around one write. *)
open Base
open Verdict.Claims
module Session = Ocannl_tensor.Session
module Row = Ocannl_tensor.Row

let () =
  let layer = Session.layer "Probe" in
  let counted = Session.counted layer "counted" 0 in
  let fingerprinted = Session.fingerprinted layer "fingerprinted" [ 1 ] in
  let other = Session.counted (Session.layer "Other") "other" "o" in
  let before = Session.serial () in
  Session.set counted 1;
  p "a counted cell's write advances the serial" (Session.serial () > before);
  let fp = Session.fingerprint () in
  let held = Session.get fingerprinted in
  let unmoved = Session.serial () in
  Session.set fingerprinted [ 2 ];
  p "a fingerprinted cell's write advances no serial, and the fingerprint sees it"
    (Session.serial () = unmoved && Session.mutated_since fp);
  Session.set fingerprinted held;
  p "putting the very value back leaves the fingerprint unmoved" (not (Session.mutated_since fp));
  (* A fresh list: a second literal [ [ 1 ] ] may be the same static constant. *)
  Session.set fingerprinted (List.map held ~f:Fn.id);
  p "an equal value that is not the same one moves it" (Session.mutated_since fp);
  Session.set fingerprinted held;
  let snapshot = Session.capture layer in
  Session.set counted 5;
  Session.set fingerprinted [ 3 ];
  Session.set other "p";
  p "a capture's differences name its layer's changed cells, and only those"
    (List.equal String.equal (Session.differences snapshot)
       [ "Probe.counted"; "Probe.fingerprinted" ]);
  p "a capture holds the values it took" (Session.find snapshot counted = 1);
  let at_restore = Session.serial () in
  Session.restore snapshot;
  p "a restore puts every cell of the layer back, counting nothing"
    (Session.get counted = 1
    && phys_equal (Session.get fingerprinted) held
    && Session.serial () = at_restore);
  p "a restore leaves another layer's cells as they are" (String.equal (Session.get other) "p");
  Session.set_at_boundary counted 7;
  p "a boundary write counts nothing" (Session.serial () = at_restore);
  let replaced = Session.replace snapshot counted 9 in
  Session.restore replaced;
  p "a replaced capture restores the replacement, and the original keeps its value"
    (Session.get counted = 9 && Session.find snapshot counted = 1);
  p "a capture refuses a cell of another layer"
    (match Session.find snapshot other with _ -> false | exception Invalid_argument _ -> true);
  let later = Session.counted layer "later" 0 in
  p "a capture refuses a cell its layer made after it, to read or to replace"
    ((match Session.find snapshot later with _ -> false | exception Invalid_argument _ -> true)
    &&
    match Session.replace snapshot later 1 with
    | _ -> false
    | exception Invalid_argument _ -> true);
  (* A boundary of the frontend's own: a role claim is a counted write, and the drop a rewind makes
     of it changes the value without counting. *)
  let sym = Ir.Indexing.make_static_symbol ~static_range:4 (Ir.Indexing.get_symbol ()) in
  let unclaimed = Session.serial () in
  Row.claim_symbol_role sym `Extent;
  let claimed = Row.is_used_as_extent sym and at_claim = Session.serial () in
  Row.drop_symbol_roles ();
  p "a role claim counts; the drop a rewind makes changes the value back and counts nothing"
    (claimed && at_claim > unclaimed
    && (not (Row.is_used_as_extent sym))
    && Session.serial () = at_claim)
