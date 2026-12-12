# Changelog

## [Unreleased]

- Add an optional structure-aware MIP start driver and independent dispatch checker under `tools/structure-primal`. The driver enables the new `structure-trace` observer feature. Solver defaults remain unchanged.

## 0.1.0 (11 December 2026)

This is the first release. It is an exact Rust port of HiGHS v1.16.1 (`ae2dc9ee98`), complete up to the LP driver, with presolve, interior point and MIP in progress. Depend on it by tag:

```toml
highs-rust = { git = "https://github.com/dietmarwo/highs-rust", tag = "v0.1.0" }
```

### Exact against HiGHS v1.16.1

These are bit-identical in both `HighsInt` widths.

- **Phases 1–4:**
  - the scalar kernels, every container and sort, options and logging;
  - file I/O: free and fixed MPS, LP files, writers, matrix pictures, and compressed input with feature `zlib`.
- **Phase 5:** the data model, and the LP and model utilities:
  - assessment and scaling;
  - solution and basis files;
  - KKT checks;
  - ranging.
- **Phase 6:** the basis factorisation (`HFactor`, `HSimplexNla`).
- **Phase 7:** the dual simplex (serial, SIP, PAMI) and the primal simplex, with Dantzig, Devex and steepest-edge pricing. Every iteration is compared with the reference.
- **Phase 8:** the LP driver.
  - The `Highs` class: options, models, `run` for an LP, callbacks.
  - The model-change API, with re-solves from the modified basis.
  - The basis and analysis API: ranging, IIS, feasibility relaxation, rays, basis solves.
  - The `highs` command-line program (crate `highs-cli`).
- **Stage 9a:** LP presolve and postsolve, so LPs solve with the default presolve options.
- **Stage 10a:** BasicLU, with IPX's BasicLU wrapper.

### In progress

- **MIP presolve (9b).** Most passes run: probing, dominated columns, enumeration, Fourier–Motzkin, coefficient strengthening and `scaleMIP`.
  - The presolved model matches HiGHS on 65 of 71 frozen MIPLIB inputs.
  - Known differences: `3768` and `issue-3634` in `check/instances`.
  - Developer logging of MIP presolve reports "not ported".
- **IPX (10b):** the analytic centre used by the MIP root. Any other IPX solve reports "not ported".
- **MIP (11a, 11b).**
  - A MIP that presolve reduces to empty is solved, with output off.
  - A serial MIP backend (root LP, separation, heuristics, tree search) runs with the port-only option `rust_serial_mip`. It does not yet replay HiGHS's search, so its answers can differ from HiGHS.

### Port-only additions

- `embed::guarded` runs a call and returns `Outside` when it leaves the ported domain. The cases are: not ported, undefined behaviour in the original, an endless loop in the original, or a port bug.
- Options that are not HiGHS options, all off by default:
  - `rust_serial_mip`: the serial MIP backend;
  - `rust_node_reoptimization`: kept factorizations and edge weights between successive node LP re-solves, for embedding;
  - `rust_node_keep_parent_basis`: a one-shot hint used with `rust_node_reoptimization`.
- `examples/solve_lp.rs`.

### Not ported

Crossover, ICrash basis recovery, QP, PDLP, HiPO, more than one thread, the C API, and the full CLI11 command line (for example `--help`). Each reports "not ported". The `highs` program exits with code 3 in that case.

### Requirements

- Rust 1.80 or later.
- Linux. Exactness is claimed on x86-64 Linux with glibc only. macOS is untested, and Windows does not link yet.
- Set `threads = 1` and `solver = "simplex"`.

### Verification

- **Oracle gate:** 242 tests per width against the compiled reference. The phase gates are run at 10× and 50× before each stage closes.
- **Mutation check:** 1,568 mutants.
- **CI:** the gate runs on every push in both widths, and nightly at 10×.
- **Upstream findings:** H23–H72 are drafted in `docs/upstream/`; none has been filed.
