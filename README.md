![highs-rust: linear and mixed-integer optimization in Rust](docs/images/banner.png)

# highs-rust

An exact, layer-by-layer Rust port of the [HiGHS](https://github.com/ERGO-Code/HiGHS) optimization suite, pinned to HiGHS v1.16.1. Each layer is accepted only when differential tests against the compiled C++ original show identical behaviour.

- [PLAN.md](PLAN.md): goal, rules, verification method, the 15 phases, the hazard register and the LP-IP-craft API rules (§10)
- [docs/completion-plan.md](docs/completion-plan.md): the plan for Phases 9–15, with the order after Phase 8
- [docs/implementation-context.md](docs/implementation-context.md): what the port contains, its public API, where it stops, a first speed measurement, and how to embed it
- [docs/lp-ip-craft-plan.md](docs/lp-ip-craft-plan.md): how LP-IP-craft takes the port up, step by step
- [docs/performance/kernel-campaign-60-log.md](docs/performance/kernel-campaign-60-log.md): the first kernel performance campaign (60 trials; two kept). Speed changes must keep every result identical to the reference, so they pass the same gates.
- [LOG-phases-2-4.md](LOG-phases-2-4.md): work log for Phases 2–4
- [LOG-phase5.md](LOG-phase5.md): work log for Phase 5
- [LOG-phase6.md](LOG-phase6.md): work log for Phase 6
- [LOG-phase7.md](LOG-phase7.md): work log for Phase 7
- [LOG-phase8.md](LOG-phase8.md): work log for Phase 8
- [LOG.md](LOG.md): what was done, with results

**Status:** Phases 1–8 of 15 are done. The port solves LPs with simplex through the `Highs` class and the `highs` program. Phases 9, 10 and 11 are in progress; an opt-in serial MIP backend exists.

- **Phases 1–4:** the scalar kernels, every container and sort, options and logging, and all of HiGHS's file I/O. That covers both MPS readers, the LP reader, both writers, the reader dispatch, matrix pictures and compressed input (cargo feature `zlib`).
- **Phase 5:** the data model and the LP and model utilities.
  - The data model: sparse matrices, `HVector`, the LP and Hessian methods, `HighsInfo`.
  - Assessment, scaling and changes of an LP.
  - Solution and basis files, with a libstdc++-exact `istream`.
  - KKT measures and checks.
  - The solution, Glpsol and ranging writers.
- **Phase 6:** the basis factorisation.
  - `HFactor`: build with the Markowitz kernel, sparse and hyper-sparse FTRAN and BTRAN, the FT, PF, MPF and APF updates, refactorisation, and adding or removing rows and columns.
  - `HSimplexNla`: scaling, the product-form update and the frozen invert.
- **Phase 7:** the simplex solver.
  - The foundations: constants and structs, the analysis and iteration log, the HSimplex utilities.
  - The `HEkk` core: basis and factor set-up, costs and bounds, solves and prices, updates, edge weights, infeasibilities, bad-basis bookkeeping, dualize, the simplex callback, and its debug checks and reports.
  - The dual simplex: serial, SIP and PAMI, with Dantzig, Devex and steepest edge pricing.
  - The primal simplex, with Dantzig, Devex and steepest edge pricing.
  - `solveLpSimplex` on a solver object: scaling, dualize, the unscaled-solution strategies, alien bases and ranging.
  - Every solve is compared with the reference at each iteration.
- **Phase 8:** the LP driver.
  - `solveLp` with the solver selection (its fitted models included), unconstrained LPs and a serial `highs::parallel`.
  - The `Highs` class: options, info, models in every form, names, model, basis and solution files, `run` for an LP, the simplex and logging callbacks.
  - The model-change API: add, delete, change, scale and get for columns, rows and coefficients, with re-solves from the modified basis.
  - The basis and analysis API: basis inverse rows and columns, basis solves, reduced rows and columns, the condition number, rays, ranging, the standard form and fixed LPs, IIS, feasibility relaxation, ill-conditioning and multi-objective optimisation.
  - The `highs` command-line program (crate `highs-cli`), with a small parser in place of CLI11.
- **Phase 9:** The LP presolve driver covers the initial sweep,
  forcing and singleton rows, fixed and empty columns, primal and dual
  implied bounds, doubleton elimination, dual fixing, column stuffing,
  zero-cost singletons, free-column substitution, aggregation, parallel
  rows and columns, and dependent equations. The nonbasis path also
  supports sparsification and nearly parallel equation additions, with
  primal and dual recovery. The Phase 9a oracle compares the ordered
  reduction IDs, reduced LP, postsolve and simplex solve against the
  pinned C++ library. Explicit continuous relaxation of integer models
  uses the same LP rules. MIP presolve and ICrash basis recovery remain
  open. ICrash can produce the crash point and iteration trace.
  Unlike Phases 1–8, the 9a presolve is not yet a function-by-function
  port (rule R1): it rebuilds the LP rules in segments and keeps the
  postsolve stack as a Rust list of reductions. Its results are gated
  bitwise; see the completion plan.
  MIP presolve (9b) runs the initial scans and most MIP passes
  (probing, dominated columns, enumeration, Fourier–Motzkin elimination,
  coefficient strengthening, `scaleMIP`). Its written model matches the
  reference on 65 of 71 frozen MIPLIB inputs and on all but two of the
  MIPs in `check/instances`; see the completion plan. With developer
  logging on, MIP presolve reports "not ported". A MIP that presolve
  reduces to empty is solved without the search, with output off only.
- **Phase 10:** 10a is done: BasicLU and IPX's BasicLU wrapper and
  sparse-matrix routines. 10b has started: IPX runs for analytic
  centring (weighted crash basis, centring replays); any other IPX solve
  reports "not ported".
- **Phase 11:** 11a ported parts of the MIP data structures. 11b adds a
  serial MIP backend: root LP, separation, heuristics and tree search.
  It does not yet replay the reference's search, so it runs only when
  the port-only option `rust_serial_mip` is on (off by default); without
  it, a MIP that needs a search reports "not ported".

All of it is gated against the reference library; see the work logs above. Upstream bug reports found on the way are drafted in `docs/upstream/`.

## Running the gate

Requirements: x86-64 Linux, GCC, CMake and Rust 1.80 or later.

```sh
git clone https://github.com/ERGO-Code/HiGHS upstream/HiGHS
git -C upstream/HiGHS checkout v1.16.1
tools/build_reference.sh int32   # the reference library the oracle links (Phase 3 on)
tools/build_reference.sh int64
tools/gate.sh            # both integer widths plus the mutation check
tools/gate.sh 10         # the sign-off scale of Phases 1–6
```

The `zlib` feature (Phase 4) also needs `tools/build_reference.sh int32-zlib` and `int64-zlib`.

## Licence

MIT, keeping the HiGHS copyright notice (see LICENSE).
