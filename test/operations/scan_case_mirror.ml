(* Matching the modules together checks the types shared across their signatures. *)
module _ : Tuner_stub.Mirror = struct
  module Ir = Ir
  module Assignments = Assignments
  module Context = Context
  module Autotune = Autotune
end
