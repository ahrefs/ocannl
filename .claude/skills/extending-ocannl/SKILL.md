---
name: extending-ocannl
description: Touch-lists for common OCANNL extension tasks: adding a primitive operation, adding or extending a backend, extending shape inference, and diagnosing output differences between backends. Use when adding an op to ops.ml, implementing a new backend, changing projection/constraint logic, or when the same computation gives different results on cc vs cuda vs metal.
---

# Extending OCANNL

## Adding New Primitive Operations

1. Add primitive operation to `arrayjit/lib/ops.ml`
2. Implement interpretation in the same file
3. Add syntax support in `tensor/ppx_*.ml` if needed
4. Add high-level wrappers in `tensor/operation.ml`
5. For neural network blocks, see `lib/nn_blocks.ml` for patterns

## Debugging Backend Discrepancies

When outputs differ between backends:

1. Compare runtime logs in `<backend>-<device>-<stream>.log` files (might require minimizing test tensors)
2. Check generated code in `build_files/<exe-name>/*.c` vs `*.cu` / `*.metal` for differences
3. Common issues:
   - Incorrect type conversion in `convert_precision` overrides
   - Different numerical precision between CPU and GPU operations

## Backend Extensions

1. Implement device-specific module following `Backend_impl` signatures; backends implement stream-based execution with FIFO queuing, plus events and synchronization between streams/devices
2. Add compilation logic in `arrayjit/lib/backends.ml`, and the backend's name to `Backends.accepted_names`
3. State the backend's capability facts: a `Backend_intf.backend_facts` literal beside `cc_facts` / `cuda_facts` / ... in `device_description.ml`, bound as the module's `backend_facts` (and its missing-toolkit placeholder's). Compiler decisions read these, never the backend's name (gh-ocannl-1723; `docs/agent-notes/backend-dialects-and-idents.md#backend-capability-facts`)
4. Handle memory management and synchronization
5. Add configuration options in `ocannl_config.reference`
6. Type the compiler's rejection of generated code as `Backend_rejected { stage = "compiler"; severity = Compiler_bug }`: raise `Schedule_outcome.Cause_at` at the compiler call (cc, Metal) or answer the toolchain's compile status in `classify_failure` (CUDA, HIP), and nothing else the toolchain raises — a header it could not open (`C_syntax.missing_include`) included. Untyped, it is `Fatal` and one rejected kernel ends a search or the per-kernel table; `test/operations/compile_failure_declines` pins it per backend (ahrefs/ocannl#1387)

### Code generation architecture

- `c_syntax.ml` provides a functor with default C code generation patterns from `Low_level.t`
- `c_syntax.ml` re-exports the text tooling no hook touches: reserved names and derived-name templates (`c_identifiers.ml`), compile-time probes and compiler-report reading (`codegen_probes.ml`), token scans (`source_tokens.ml`)
- `vector_spelling.ml` spells the GNU C vector-extension renderings, over the few dialect spellings its `Dialect` signature lists; `parallel_grid.ml` decides which `Grid` loops may run on cc's thread pool
- `cc_backend.ml` uses the defaults with minimal overrides, over `cc_toolchain.ml` (compiler command, flags and target probes), `cc_pool.ml` (the worker pool), `cc_identity.ml` (cache and timing identities) and `cc_compile.ml` (compile and load); `cuda_backend.ml` overrides more functions for CUDA-specific syntax (e.g. `__float2half`); `metal_backend.ml` overrides using MSL-specific syntax; `hip_backend.ml` mirrors the CUDA backend
- Backends must provide `convert_precision` for type conversions
- Builtin functions (e.g. type conversions) must be implemented in the per-backend builtin modules prepended to generated code: `builtins_cc.ml` for the C backends, `builtins_cuda.ml` (CUDA), `builtins_hip.ml` (HIP), `builtins_metal.ml` (Metal); a definition CUDA and HIP share goes in `builtins_cuda_like.ml`, which both concatenate with their own entries. All these tables are stdlib-only libraries of their own (`arrayjit.builtins_cc`, `arrayjit.builtins_cuda_like`, `arrayjit.builtins_cuda`, `arrayjit.builtins_hip`, `arrayjit.builtins_metal`), so `dune build @check` compiles the vendor ones without cudajit, hipjit or Metal (gh-ocannl-1353, gh-ocannl-1580): keep them free of backend dependencies. The host tests `cuda_like_builtins_emulation` and `metal_builtins_emulation` compile each vendor table's helpers it shares with the C table and compare them bitwise: a new shared helper needs a probe shape or a named exclusion there. `builtins.c` provides the host-side FFI stubs compiled into the library
- When adding new precision types, ensure conversion functions exist in all backend builtins
- A change to a codegen default moves emitted text outside `test/` too: `dune build @test/operations/runtest-codegen_text_inventory` lists every pinning file. A change to `Register_tile.default`, for one, re-promotes `arrayjit/test/test_vectorized_codegen`, which a `test/operations`-only batch never reaches

## Shape Inference Extensions

1. Modify projection logic in `arrayjit/lib/indexing.ml`
2. Update shape constraint generation in `tensor/shape.ml`
3. Test with various einsum patterns in e.g. `test/einsum_trivia.ml`
