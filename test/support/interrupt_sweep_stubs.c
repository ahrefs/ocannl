/* gh-ocannl-3297: whether this domain's runtime is running a [Gc.finalise] or [Gc.finalise_last]
   function. The runtime keeps the flag so that finalisers do not nest, and exports no function that
   reads it; a call stack does not show it, as a finaliser's frames sit on those of the code the
   collection interrupted, like any callee's. */

#define CAML_INTERNALS
#include <caml/mlvalues.h>
#include <caml/domain_state.h>
#include <caml/finalise.h>

CAMLprim value ocannl_test_running_finaliser(value unit) {
  (void)unit;
  return Val_bool(Caml_state->final_info->running_finalisation_function);
}
