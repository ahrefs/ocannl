(* The sealed components of a device description, for the tests that vary or check them: one waiver
   of each reader's alert, so a test that reads a component without going through here still fails
   to compile. *)

module BI = Ir.Backend_intf

let untimed (limits : BI.hardware_limits) =
  (BI.untimed_limits [@alert "-untimed_limits"]) limits.untimed

let reporting (limits : BI.hardware_limits) =
  (BI.reporting_limits [@alert "-reporting_limits"]) limits.reporting

let with_untimed (limits : BI.hardware_limits) (f : BI.untimed_limits -> BI.untimed_limits) =
  { limits with untimed = BI.seal_untimed (f (untimed limits)) }

let with_reporting (limits : BI.hardware_limits) (f : BI.reporting_limits -> BI.reporting_limits) =
  { limits with reporting = BI.seal_reporting (f (reporting limits)) }
