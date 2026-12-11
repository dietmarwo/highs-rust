# LP-IP-craft: plan to continue with highs-rust

Date: 9 December 2026
Updates: the route plan of 8 December (project doc `claude/lp-ip-craft-highs-route-iterative-plan-2026-12-08.md`, not in this repository). Its goal, scoreboard, standing gates and stop rules stay; this document replaces its status, its next steps and the detail of the work in LP-IP-craft.
Inputs: LP-IP-craft `main` at `70f22c9` (0.34.0 plus #76); highs-rust `main` at `83caba0` (Phases 1 to 8, HiGHS v1.16.1).
Companions: [implementation-context.md](implementation-context.md) (API and usage), [completion-plan.md](completion-plan.md) (the port's own plan).

> **Status at highs-rust 0.1.0 (11 December 2026).** The plan below is kept as written on 9 December. Since then, in LP-IP-craft (pinned to highs-rust `4465699`):
>
> - **W1:** the adapter crate `lp-ip-craft-highs` exists, with `HighsRustSolver` for LPs.
> - **W3:** the `simplex-ab` node-LP seam runs on the port (`LPIP_SIMPLEX_AB=highs-rust`). It uses the port-only `rust_node_reoptimization`.
> - **W6:** `HighsRustPresolvingSolver` uses the port's LP presolve.
> - **W8, development only:**
>   - `HighsRustMipSolver` solves the MIPs the port completes exactly.
>   - `HighsRustSerialMipSolver` runs the serial backend behind `rust_serial_mip`, which is not yet exact.
> - **D1:** the CI oracle uses `highspy==1.16.1`, the release the port reproduces.
>
> W4 is still open: the nine overlapping `highs_layers` modules are still in LP-IP-craft. The port's side is in [completion-plan.md](completion-plan.md) §2.

## 1. Summary

- **The goal is unchanged:** on general MIP, at least HiGHS's repeat-stable proof count and at most 1.10 times its capped time on both frozen panels, with every returned point checked on the original model. General-MIP presolve, root and search come from the exact port; the native general-MIP heuristics stay frozen.
- **What changed since 8 December:**
  - The port finished Phases 7 and 8 and is on GitHub. It solves LPs with the dual and the primal simplex through a `Highs` object, changes models and re-solves from the modified basis, and has the analysis API (ranging, IIS, rays, basis inverse rows).
  - **First speed numbers exist.** Twelve Netlib LPs, same pivots as C++ in every case: median slowdown 1.10 (dual) and 1.11 (primal); sum of times 1.08 and 1.18. By the route plan's own rule for iteration 1 (median at most 1.15: carry on, optimise later) the route continues. The time gate allows about 1.13, so the margin is thin and the primal simplex is above it.
  - The port's order is now fixed to match what the route plan suspected: IPX (without crossover) comes before the MIP.
- **What LP-IP-craft can do now, without waiting for more porting:** the adapter crate, an LP engine, the node-LP seam on the port, the retirement of nine `highs_layers` modules, and the three measurements of iteration 0, which were never run.
- **Nothing in this plan touches `lp-ip-craft-native`'s default path.** The port enters through a separate optional crate.

## 2. Where the route plan stands

| Iteration (route plan) | Port side | LP-IP-craft side |
|---|---|---|
| 0. Baseline, ceiling run, presolve swap test, decisions D1 to D6 | — | **Open.** I find no log of it in the project. |
| 1. Simplex complete, speed probe P1 | **Done** (7e, 7f; Phase 7 signed off) | The `simplex-ab` harness is not yet pointed at the port. P1 exists only as the indicative probe of 9 December. |
| 2. LP driver, first use in LP-IP-craft | **Done** (Phase 8), repository published | **Open:** adapter crate, LP engine, the cold LP panel. The port has no `portable` feature and no CI yet. |
| 3. Presolve | Next (stage 9a) | Waits |
| 4. IPX for the MIP root | After 9a (stages 10a, 10b) | None |
| 5. MIP | 11a, 9b, 11b to 11e | Waits |
| 6 to 8. Speed, product, beyond parity | — | Waits |

**Decisions D1 to D6 of the route plan:** I have no record that they were taken. Their state today:

| # | Decision | What is known now |
|---|---|---|
| D1 | One HiGHS pin | Still two: LP-IP-craft's CI installs `highspy==1.16.0`; the port is 1.16.1. |
| D2 | How the port enters LP-IP-craft | Still open. The audit (`rg 'highs|bindgen|cmake|blas|lapack'` over `cargo tree -p lp-ip-craft-native`) forces a separate crate. Section 4 assumes it. |
| D3 | A `portable` feature in the port | Still open, and now concrete: the port links `clock_gettime` and `snprintf` by name, so it does not link on Windows as it is. |
| D4 | Status contract for engine results | Still open. One addition: **for an LP the bound can be verified independently** (`bound::safe_dual_bound` from the port's row duals). Only the MIP bound stays "numerical, as HiGHS reports it". |
| D5 | Home of the port | Done in fact: https://github.com/dietmarwo/highs-rust. CI is missing. |
| D6 | Release of the merged work (0.35.0) | Still open. |

## 3. Facts this plan adds

### 3.1 Speed (indicative)

Same program in C++ and Rust, `presolve = off`, one thread, solve time only, best of 7, on a shared two-core machine. Details and the table are in the context document, section 7.

| | Dual simplex | Primal simplex |
|---|---:|---:|
| Median ratio port / C++ | 1.10 | 1.11 |
| Sum of times | 1.08 | 1.18 |
| Worst | 1.16 | 1.24 |
| Pivots and objective equal to C++ | 12 of 12 | 12 of 12 |

Against the route plan's table (section 3.3 there): a uniform slowdown of 1.10 gives a capped ratio of 1.079 on MIPLIB 2017 and keeps all 53 proofs; 1.25 gives 1.196. HiGHS's MIP re-solves its node LPs with the dual simplex, which is the better of the two columns. This is not yet a measurement of presolve, cuts or search in Rust.

### 3.2 What the port's API gives the adapter

- `pass_model` accepts a row-wise matrix, so a `CsrMatrix` goes in without transposition (checked).
- `Highs` is not `Send`. `simplex_ab::Engine` requires `Send`. The engine has to own its `Highs` on the thread that uses it.
- Leaving the ported domain shows as a panic (`not yet ported: …`, `the original does not end: …`) or as notes inside `ub::capture`. The adapter must catch both and must not return a result then.
- Options needed today: `presolve = off`, `threads = 1`, `solver = simplex`, `output_flag = false`.
- The port is MSRV 1.80, edition 2021, no dependencies: compatible with LP-IP-craft's 1.85 and `--locked`.

### 3.3 CI shape of LP-IP-craft that matters here

- `cargo clippy --workspace` and `cargo test --workspace --locked` run on Ubuntu only. A new workspace member is built and tested there.
- The three-platform job is the Python wheel (`pip install .`, `pytest`), and it asserts `BACKENDS == ('dummy', 'native')`. As long as `crates/python` does not depend on the adapter, macOS and Windows never build the port.
- So the adapter can land **before** the `portable` feature exists, as long as it stays out of the wheel.

## 4. Work packages in LP-IP-craft

Each package is one pull request with the standing gates of the route plan (section 7 there): fmt, clippy, workspace tests, pytest, default controls identical, the 16 tutorial summaries, the oracles, the dependency audit, and no returned point failing the original-model check.

### W1. The adapter crate `lp-ip-craft-highs` (LP only)

**Why first:** everything else hangs on it, and it needs nothing more from the port.

- **Layout.** `crates/highs/` with package name `lp-ip-craft-highs`, `publish = false`, a workspace member but not a default member. Dependencies: `lp-ip-craft` (core) and `highs-rust` by git revision `83caba05…`. `lp-ip-craft-native` is not touched; its audit stays green by construction.
- **Conversion** (`convert.rs`): `Model` to `HighsLp` with a row-wise matrix; `usize` to `HighsInt` with a checked conversion and a clear `Error::InvalidInput` when the model is too large for `i32`; sense, offset, bounds; `kinds` to `integrality_` (used from W6 on). And back: `HighsSolution` to `candidate` and `Duals`.
- **Guard** (`guard.rs`): `catch_unwind` plus `ub::capture`. A later-phase panic becomes `Error::Unsupported("highs-rust: <what>")`. A note or any other panic becomes `Error::Backend("outside the ported domain: <what>")`. No partial result is returned. (When the port has its own `embed` helper, use that.)
- **Solver** (`HighsRustSolver: LpIpSolver`): rejects MIPs with `Error::Unsupported` until W6; sets the four options of section 3.2 and the tolerances; passes the model; `CancellationToken` through the simplex interrupt callback; runs; maps the status; then **checks**: `check::evaluate` on the original model, `check::lp_residuals`, and `bound::safe_dual_bound` for `best_bound`. `BackendReport.name = "highs-rust"`, `version = "1.16.1+<rev>"`, `raw_status` = the HiGHS model status, the conversion, solve and check times filled.
- **Tests in the crate:**
  1. The dual sign convention on a minimise and a maximise LP, against `lp_residuals` (do not assume it).
  2. Status mapping: optimal, infeasible, unbounded, iteration limit, cancelled.
  3. The same optimum as `NativeSolver` on the workspace's small LP fixtures, objective compared through `check::evaluate`.
  4. A MIP returns `Unsupported`; `presolve = on` forced through a test hook returns `Unsupported` and not a panic.
  5. The adapter never returns a point that fails the original-model check (property test over the fixtures).
- **Not in this package:** the Python backend, the job API profile, macOS and Windows.

**Done when:** `cargo test -p lp-ip-craft-highs --locked` passes on Linux, the audit is unchanged, and the default controls are identical.

### W2. Measurement M1: the cold LP panel with three arms

- Extend `benchmarks/generic/cold_lp.py` (or its Rust runner) with the arm `highs-rust` next to native and C++ HiGHS. Report pivots, time, status and the independently evaluated objective.
- **Estimate:** the port equals C++ in pivots on every LP **when C++ runs with the same four options** (no presolve). Against C++ with presolve it loses on the models where presolve matters (`rentacar`).
- **Decision rule (from the route plan):** any LP where the port and C++ differ in pivots under equal options is a gate hole in the port; fix the gate before Phase 9 goes further.
- **Second use:** this is the proper version of speed probe P1 for cold LPs. Add the root LPs of the 59 + 7 panel models, pinned CPU, three repeats.

### W3. The node-LP seam on the port (`simplex-ab`)

- Implement `simplex_ab::Engine` with a `Highs` object per engine: `Request { lower, upper, costs, basis, seconds, iterations, tolerances }` maps to `change_cols_bounds_*`, `change_cols_cost_*`, `set_basis`, limits and `run`; `Answer` is filled from `get_basis`, `get_solution`, `get_info` and the rays; `tableau_row` from `get_reduced_row`.
- `Engine: Send` and `Highs` is not `Send`: the factory creates the engine on the search thread and it never leaves it. If the trait bound cannot be met honestly, relax the bound in the `simplex-ab` feature (it is a serial benchmark seam) and do not write `unsafe impl Send`.
- Point `benchmarks/highs-port/simplex_ab.py` and its smoke test at this engine. The C++ build of that harness (`reference/build.sh`) is then needed only for the stage 0 replay.
- **Measurement M2:** native B&B with native node LPs against native B&B with port node LPs, on the frozen profile, single repeat screen first. This answers the question the review of 8 December set aside (`neos18`): same tree, different LP engine.
- **Estimate:** node counts change little; time per node LP is within 0.8 to 1.3 of native. If the port's node LPs are clearly faster on a class, that is a reason to bring iteration 8's "engine" ideas forward for that class, not to change the default.

### W4. Retire the overlapping `highs_layers` modules

`crates/native/src/highs_layers` has 33 modules (18,052 lines) behind the `highs-layers` feature. The port now covers these bit for bit: `random`, `pdq_order`, `compensated`, `highs_hash`, `factor`, `factor_build`, `dual_phase`, `dual_choose`, `pricing`.

- For each: find the benchmarks under `benchmarks/highs-port` and the tests that use it; move the comparison to the adapter crate (against the port) or drop it with a CHANGELOG line; delete the module.
- The remaining modules wait for their phase, as in the route plan's table (presolve modules for stage 9a/9b, `ipx/*` for 10b, the MIP modules for Phase 11).
- **Gate:** `cargo test -p lp-ip-craft-native --features highs-layers` still passes for what is left; default path identical.

### W5. Iteration 0 of the route plan (still open, needs no porting)

1. **Reference at one pin (D1).** Rerun the HiGHS arm with 1.16.1 on the 59 + 7 + 5 + 3 models; keep the 1.16.0 records. Estimate: 53 ± 1 and 7.
2. **Ceiling run.** C++ HiGHS behind LP-IP-craft's model conversion and point check, as a fourth arm. It prices the wrapper. Rule: above 5 %, fix the conversion first.
3. **Presolve swap test.** HiGHS presolves, the frozen native profile solves the reduced model, HiGHS postsolves, LP-IP-craft checks the point on the original. On the 37 missed and the 16 proved models. Rule: a gain of 4 or more proofs means port presolve is wired in front of the native MIP in W7; 2 or fewer means presolve reaches LP-IP-craft only inside the full engine.
4. **The timing protocol** needs nine cores (three repeats, rotated arms, pinned). On a two-core machine only a single-repeat screen is possible; say so in the log.

### W6. After port stage 9a: LP presolve

- The adapter drops `presolve = off` for LPs (keeps it as an option). M1 again with presolve: the port should now equal default C++ HiGHS in pivots on every LP of the panel.
- Retire `presolve_sweep` from `highs_layers`.
- **Rule:** a difference in pivots or in the reduced model is a port gate hole, not an adapter matter.

### W7. After port stage 9b: presolve in front of the native MIP (only if W5.3 says so)

- A step in the adapter crate: port presolve on the MIP, native frozen profile on the reduced model, port postsolve, the original-model check. Opt-in profile.
- **Rule:** the proof count must equal the swap test of W5.3 exactly, since the reductions are the same. If it differs, the wiring (conversion or postsolve) is wrong.

### W8. After port Phase 11: the MIP engine and qualification Q1

- The adapter accepts MIPs. Status contract D4: the point is checked on the original; the bound is HiGHS's numerical bound and is labelled so in `BackendReport`; the `certified` incumbent policy stays native-only.
- **Q1** with the full protocol and four arms (native frozen profile, port engine, C++ HiGHS at the pin, native defaults), reported against the scoreboard.
- **Rules (route plan):** proof gate and time gate met: go to the product step. Proof gate met, time gate missed: optimise under the port's gates, at most three rounds, then state the measured ratio instead of claiming parity. A model whose node count differs from C++: a port gate hole.

### W9. Product (route plan, iteration 7)

- Routing as a documented function of the model: structured classes with native strength stay native; general MIP goes to the engine when the adapter crate is present.
- The Python backend `highs-rust` as a feature of `crates/python` (needs the port's `portable` feature for the macOS and Windows wheels; the CI assertion on `BACKENDS` changes with it), and a job API profile.
- Prune or mark the frozen general-MIP options (`NativeOptions` has 235 fields; the frozen profile sets 56). Replace the wall-clock constants in whatever native heuristic survives by work limits.
- `ai-context.md`, `docs/api.md`, CHANGELOG, release.

### W10. Beyond parity (route plan, iteration 8)

Unchanged: native start for the engine, closed-form recognisers first, a two-thread race reported separately. Target: capped time below 1.0 against HiGHS with no proof lost; stop rule 0.97.

## 5. Order

| Step | Packages | Needs from the port | Can start |
|---|---|---|---|
| A | W1 (adapter, LP) | `83caba0` | now |
| B | W2 (M1 and P1), W3 (node-LP seam, M2), W4 (retire nine modules) | — | after A; the three are independent |
| C | W5 (iteration 0) | — | now, in parallel with A and B; needs the panel inputs and, for timing, the nine-core machine |
| D | W6 | stage 9a | when 9a is merged |
| E | W7 | stage 9b (after 11a) | only if W5.3 gained 4 or more |
| F | W8 | Phase 11 and stage 10b | when 11e is merged |
| G | W9, W10 | — | after F |

Steps A to C are about LP-IP-craft only and do not compete with the port for attention, except for the session's own time. My recommendation is to do **A and the P1 part of B first**: they turn the speed question from "indicative" into a measurement on the panel's own root LPs, and that number decides how much optimisation the port has to plan for before Phase 11.

## 6. Scoreboard (carried over, with today's values)

| Measure | Today | Target |
|---|---:|---:|
| MIPLIB 2017 stable proofs (of 59), native | 16 | at least HiGHS at the pin |
| MIPLIB 2017 capped time against HiGHS | 2.679 | at most 1.10 |
| MIPLIB 3 stable proofs (of 7) | 5 | 7 |
| MIPLIB 3 capped time against HiGHS | 1.739 | at most 1.10 |
| Transfer set proofs (of 3) | 2 | at least HiGHS |
| Returned points rejected by the original-model check | 0 | 0 |
| Port slowdown against C++ at equal pivots, LP | 1.10 median (indicative) | at most 1.10, measured by P1 |
| LPs where the port and C++ differ in pivots (equal options) | 0 of 12 | 0 on the cold LP panel |

The native numbers are those of the qualification of 7 December (HiGHS 1.16.0 as reference); nothing in LP-IP-craft was run for this document.

## 7. Risks, and what would change the plan

| Risk | Signal | Response |
|---|---|---|
| The adapter leaks a result from outside the ported domain | A test passes with notes present | The guard is the first thing tested (W1, tests 4 and 5); no code path returns a result after a note. |
| Two pins hide a difference | M1 differs from the recorded C++ numbers | Do D1 (W5.1) before reading any comparison as a port result. |
| P1 on the panel is worse than on Netlib | Median above 1.15 on the root LPs | Schedule optimisation under the port's gates before Phase 11 (port plan, item X4). Above 1.5: stop adding layers, as the route plan says. |
| Windows and macOS | The wheel job fails once the Python backend exists | Keep the adapter out of the wheel until the port's `portable` feature exists (D3). |
| The seam tempts new native MIP work | M2 shows the port's node LPs faster on a family | Record it; act on it only under W10, with a transfer set and a control set. |
| The exact MIP stalls in the port | A stage of Phase 11 open after three gate rounds | The route plan's alternative: the port stays an LP and presolve provider (W1 to W7), and LP-IP-craft says plainly that general MIP at HiGHS's level is out of scope. |

## 8. Decisions for Dietmar

1. **D2:** the separate adapter crate `lp-ip-craft-highs` as in W1. Recommended.
2. **D1:** HiGHS 1.16.1 as the one pin, with the reference re-measured (W5.1). Recommended.
3. **D4:** the status contract, with the LP bound verified independently and the MIP bound labelled numerical. Recommended.
4. **D3:** the `portable` feature in the port. Needed only for the Python wheel (W9), so it can wait, but it should be decided before the port's Phase 9 adds more clock reads.
5. **D6:** whether 0.35.0 waits for the pruning of W9. No new information.
6. **Order:** A and P1 first, then the port's stage 9a, with W3, W4 and W5 as they fit. Recommended.

## 9. Brief for the next LP-IP-craft session

1. Decide section 8, items 1 to 3.
2. W1: the adapter crate with its five tests, as one pull request. Inputs: LP-IP-craft at `70f22c9`, highs-rust at `83caba0`, the context document (sections 4 to 6 and 8).
3. W2 as a single-repeat screen on the work machine (cold LP panel, three arms, equal options), and the request for the nine-core machine for the timed version.
4. In parallel in the port: CI and the embedding helper, then stage 9a.
