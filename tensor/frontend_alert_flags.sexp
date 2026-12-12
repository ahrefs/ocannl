; The frontend library's alert flags, included by tensor/dune's ocannl_tensor stanza and read by
; test/operations/shape_private_compile_control, so the control compiles its probes under the flags
; the library actually receives. `@` and not `++`: after the root dune's `-alert
; -frontend_unrecorded`, `++` reports nothing at all once a file holds a waiver.

(-alert @frontend_unrecorded -alert @session_boundary)
