open Ocannl.Nn_blocks.DSL_modules

(* Expansion-only errors: an absent capture must be refused at its string literal, before inference.
   Every capture-bearing operator arm is covered, including the mixfix binary form. *)
let%op unary x = x ++ "ab => a" [ "ab" ]
let%op digit x = x ++ "f0 => f0" [ "f0" ]
let%op multichar x = x ++ "a, b => a" [ "ab" ]
let%op missing x = x ++ "ab => a" [ "c" ]

(* A placeholder is not a variable (gh-ocannl-2637): each [_] is an axis of its own, so a capture of
   it is refused at its literal, with no binder or reference named [_]. *)
let%op placeholder x = x ++ "__ => 0" [ "_" ]
let%cd cd_placeholder x = (x ++ "__ => 0" [ "_" ]).forward
let%op binary x y = x +* "ab; bc => ac" [ "missing" ] y
let%op mixfix x y = x +* y "ab; bc => ac" [ "missing" ]
let%op concat x y = (x, y) ++^ "a; b => a^b" [ "missing" ]
let%cd cd_unary x = (x ++ "ab => a" [ "ab" ]).forward
let%cd cd_binary x y = (x +* "ab; bc => ac" [ "missing" ] y).forward
let%cd cd_mixfix x y = (x +* y "ab; bc => ac" [ "missing" ]).forward

(* The label inventory includes rows, labels in the result only, convolution constituents and
   concatenated components. Coefficient identifiers and fixed indices are not capture labels. *)
let%op rows x = x ++ "..batch..|..input..->..output.., a => a" [ "batch"; "input"; "output" ]
let%op result_only x = x ++ "a => b" [ "b" ]
let%op window ~stride ~dilation x = x ++ "stride*o<+dilation*k => o" [ "o"; "k" ]
let%op segments x = x ++ "left^middle^right => middle" [ "left"; "middle"; "right" ]
let%op multichar_ok x = x ++ "ab, => ab," [ "ab" ]
let%cd cd_multichar_ok x = (x ++ "ab, => ab," [ "ab" ]).forward
let%op row_only x = x ++ "..axes,.. => ..axes,.." [ "axes" ]
let%op coefficient x = x ++ "stride*o<+k => o" [ "stride" ]
let%op dilation_coefficient x = x ++ "o<+dilation*k => o" [ "dilation" ]

(* ~logic assignment captures share the operator checks and shape-logic references. *)
let%cd logic_unary tgt x = tgt =: id x ~logic:"a^c => a^b^c" [ "missing" ]
let%cd logic_binary tgt x y = tgt =: x * y ~logic:"a; a => a" [ "a" ]
let%cd logic_binary_tuple tgt x y = tgt =: mul (x, y) ~logic:"a; a => a" [ "a" ]
let%cd logic_ternary tgt x y z = tgt =: where x y z ~logic:"a; a; a => a" [ "a" ]
let%cd logic_ternary_tuple tgt x y z = tgt =: where (x, y, z) ~logic:"a; a; a => a" [ "a" ]
let%cd logic_unary_parens tgt x = tgt =: (id x) ~logic:"a => a" [ "a" ]
let%cd logic_empty tgt x = tgt =: id x ~logic:"a => a" []

(* Shortcut shape logic has no einsum labels to capture. *)
let%cd logic_pointwise_capture tgt x = tgt =: id x ~logic:"." [ "a" ]
let%cd logic_transpose_capture tgt x = tgt =: id x ~logic:"T" [ "a" ]
let%cd logic_compose_capture tgt x y = tgt =: x * y ~logic:"@" [ "a" ]

(* Empty capture lists retain the shortcut expansions at each supported arity. *)
let%cd logic_pointwise_empty tgt x = tgt =: id x ~logic:"." []
let%cd logic_transpose_empty tgt x = tgt =: id x ~logic:"T" []
let%cd logic_binary_pointwise_empty tgt x y = tgt =: x * y ~logic:"." []
let%cd logic_compose_empty tgt x y = tgt =: x * y ~logic:"@" []
let%cd logic_ternary_pointwise_empty tgt x y z = tgt =: where x y z ~logic:"." []
let%cd logic_accumulate_empty tgt x y z = tgt =: fma x y z ~logic:"@" []

(* Shortcut spellings used at the wrong assignment arity, with either capture syntax. *)
let%cd logic_unary_compose tgt x = tgt =: id x ~logic:"@"
let%cd logic_unary_compose_empty tgt x = tgt =: id x ~logic:"@" []
let%cd logic_binary_transpose tgt x y = tgt =: x * y ~logic:"T"
let%cd logic_binary_transpose_empty tgt x y = tgt =: mul (x, y) ~logic:"T" []
let%cd logic_ternary_transpose tgt x y z = tgt =: where x y z ~logic:"T"
let%cd logic_ternary_transpose_empty tgt x y z = tgt =: where (x, y, z) ~logic:"T" []

(* Other one-character strings remain einsum specs; explicit arrows disambiguate labels. *)
let%cd logic_one_char tgt x = tgt =: id x ~logic:"a"
let%cd logic_transpose_label tgt x = tgt =: id x ~logic:"T => T"

(* Non-identifier capture labels are refused at their literal, with no binder or reference
   (gh-ocannl-2714): uppercase names, OCaml keywords (including OCaml 5.3+ [effect]), empty strings
   and non-identifier characters. Valid lowercase/underscore/prime identifiers still pass to the
   spec check (or bind when present). *)
let%op upper_single x = x ++ "Ab => A" [ "A" ]
let%op upper_multi x = x ++ "Batch, feat => Batch" [ "Batch" ]
let%op keyword_in x = x ++ "in, out => out" [ "in" ]
let%op keyword_mod x = x ++ "mod, out => out" [ "mod" ]
let%op keyword_effect x = x ++ "effect, out => out" [ "effect" ]
let%op empty_label x = x ++ "a => a" [ "" ]
let%op non_ident_chars x = x ++ "a => a" [ "1"; "a-b"; "M.x" ]
let%op mixed_valid_invalid x = x ++ "Ab => A" [ "A"; "b" ]
let%cd cd_upper x = (x ++ "Ab => A" [ "A" ]).forward
let%cd logic_upper tgt x = tgt =: id x ~logic:"A => A" [ "A" ]
let%op camel_case_ok x = x ++ "aB, => aB," [ "aB" ]
let%op valid_ident_absent x = x ++ "a => a" [ "_a"; "a'" ]
let%op uppercase_stride x = x ++ "Stride*o<+k => o"
let%cd keyword_dilation x = (x ++ "o<+in*k => o").forward
let%op named_keyword_stride x = einsum1 "in*o<+k => o" x
