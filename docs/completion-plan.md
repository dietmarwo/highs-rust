# highs-rust: updated plan to complete the port

Date: 9 December 2026
Replaces the order of [PLAN.md](../PLAN.md) §5 ("After Phase 8, four tracks can run in parallel") and its status parts. The rules of PLAN.md (what "exact" means, the oracle, the translation rules, how a layer is verified, the hazard register) are unchanged.
Repository: https://github.com/dietmarwo/highs-rust, `main` at `83caba0`. Pin: HiGHS v1.16.1 (`ae2dc9ee98`).
Companions: [docs/implementation-context.md](implementation-context.md), [docs/lp-ip-craft-plan.md](lp-ip-craft-plan.md).

## 1. Summary

- **Done:** Phases 1 to 8, about 85,000 of 222,000 C++ lines (38 %). The port solves LPs with the simplex solver through the `Highs` class and the `highs` program, without presolve, on one thread.
- **Left:** 137,000 lines in seven phases. The part LP-IP-craft needs for general MIP is Phases 9, 10 and 11: **75,200 lines**.
- **Three changes against the plan of 7 December:**
  1. **Order.** The MIP root computes an analytic centre with IPX, so Phase 10 (without crossover) is a predecessor of Phase 11 and not a parallel track. And the MIP part of presolve needs the MIP's domain, clique table and implications, so Phases 9 and 11 interleave.
  2. **Speed is measured now.** A first probe on twelve Netlib LPs gives a median slowdown of 1.10 against C++ for the dual simplex and 1.11 for the primal (sum of times 1.08 and 1.18). The plan no longer has to assume "slow until Phase 15".
  3. **The method has four additions** from Phase 8 (section 3).
- **Recommended order:** 9a (LP presolve) → 10a/10b (basiclu, IPX without crossover) → 11a (MIP data structures) → 9b (MIP presolve) → 11b to 11e (MIP) → 10c (crossover) → 12, 13 → 15 → 14 if wanted. The library and CI work of section 6 runs alongside from the start.

## 2. Status

| Phase | Scope | C++ lines | State |
|---|---|---:|---|
| 1 | Scalar kernels, `cxx` semantics | 1.7k | ✅ |
| 2 | Containers, sorting, utilities | 8.1k | ✅ |
| 3 | Data model, options, logging | 11.8k | ✅ |
| 4 | Readers and writers | 6.4k | ✅ |
| 5 | LP and model utilities | 10.1k | ✅ |
| 6 | Basis factorisation | 5.7k | ✅ |
| 7 | Simplex (dual with SIP and PAMI, primal) | 20.2k | ✅ |
| 8 | LP driver: `Highs` class, model changes, analysis API, IIS, CLI | 21.0k | ✅ (9 December) |
| 9 | Presolve, postsolve, ICrash | 18.0k | 9a done; 9b prefix (10 December) |
| 10 | IPX, basiclu, crossover | 23.0k | 10a done (10 December) |
| 11 | MIP, symmetry | 34.2k | 11a started (10 December) |
| 12 | QP (QUASS) | 5.1k | open |
| 13 | PDLP on CPU | 13.2k | open |
| 14 | HiPO with AMD, METIS, RCM, QDLDL, BLAS routines | 27.3k | optional, undecided |
| 15 | Threads, C API, Python bindings, CLI11 | 16.2k | open |

What exists in Rust: 109 files and 71,700 lines in the library, 1,000 in the CLI, about 47,000 in the gate (tests and C++ shims), 1,509 mutants.

**Open items carried over from Phase 8** (none blocks Phase 9):

- A rerun of all mutants on the final tree (about 15 hours on two cores). Each stage's mutants ran in the tree of their stage.
- 21 unreached Phase 8 mutants wait for later phases (presolve, IPX, MIP, a callback type). Each names what it needs; they are rerun when that phase lands.
- Upstream drafts H23 to H72 are written and not filed.
- No CI yet.

**MIP checkpoint (10 December 2026).** BasicLU and IPX's BasicLU
wrapper and sparse-matrix routines (10a), parts of the 11a data
structures and a first MIP presolve prefix (9b) are merged; see
`docs/checkpoints/mip-basiclu-2026-12-10.md`. Two points from the
review:

- The MIP presolve prefix extends the 9a structure, so the R1 decision
  above covers it too. The cold MIP route (a MIP the prefix reduces to
  empty) is not a port of `HighsMipSolver::run` and `cleanupSolve`: it
  rebuilds their results. It is admitted only with output off and no
  improving-solution file; with output on it reports "not ported",
  because the MIP report and the solving report are not ported.
- With presolve off, `HPresolve` still runs `scaleMIP`. The port checks
  whether that would transform a column and otherwise publishes the
  incumbent, as the reference does; when it would, the port reports
  "not ported".
- Gate gaps found by mutants: no 10a or 11a input reaches the IPX
  refactor decision's update-cost threshold (`update_cost() > 1.0`), the
  clique table's single-literal fixing, the implications' variable bound
  at the column's upper bound, or the `HighsHashTree` merge threshold.
  The first three match the C++ on reading. The `HighsHashTree` port
  keeps the leaf size classes as a capacity on one leaf type (an enum
  in place of tagged pointers), so its merge rule is written differently
  from the C++; it needs its own iteration-order gate in 9b.

**Serial MIP checkpoint (11 December 2026).** The quiet, single-threaded
MIP entry point can run presolve, root and tree through the regular solver
API when the port-only option `rust_serial_mip` is on (see the review note
below). The opt-in LP-IP-craft adapter checks lifted solutions on the original
model with the requested tolerances. It accepts checked MIP starts, reports
the numerical best bound, and shares time and cancellation with nested
solves.

The presolved MPS matches the pinned reference on 65 of the 71 frozen MIP
inputs. The supportcase4 reduced model has 1,112 columns. The acc-tight5
reduction-cap replay matches through cap 736. The next probing round produces
different clique extensions. Objective reformulation for Fourier–Motzkin,
its dual and basis recovery, and nondefault probing lifting are open.

Both integer widths pass the admitted weighted IPX crash-basis and centring
replays. The serial root schedules the centre, snapshots the branching
point, and runs implication, clique, tableau, path, mod-k and scheduling
separation. The search reuses the simplex basis, propagates global cut rows,
learns watched conflicts, and constructs tableau cuts from global bounds at
queued subroots. An improved incumbent can activate saved root reduced-cost
bounds across the frontier. Restricted RENS and RINS, a bounded root restart,
and certified binary twin ordering run with the broader profile. The
remaining exact trace differences include the general symmetry engine,
restart state transfer, conflict reasons and recursive search behavior.

The complete controlled MIPLIB 2017 run has 38 repeat-stable verified Rust
proofs versus 41 in pinned HiGHS. Its capped shifted time ratio is 1.131.
On MIPLIB 3 both have seven proofs and the ratio is 0.856. The controlled run
returned no Rust incumbent rejected by the frozen checker. The broader
profile and exact serial root and tree still require qualification.

**Review of the serial MIP checkpoint (11 December 2026).** Merged with
the integer-domain branching fallback; the probing-credit follow-up is
filed in `docs/checkpoints/serial-mip-2026-12-11/` and not applied, since
it regresses `decomp2` end to end. Review changes:

- The serial search and the root and tree closures do not replay the
  reference: on `check/instances` the closures returned different
  solutions on four models and an error on one, with default options. They
  now need `rust_serial_mip`; without it a MIP that needs a search reports
  "not ported", as before the checkpoint. Options alone (`mip_rel_gap = 0`
  and so on) no longer select the backend.
- MIP presolve reports progress as the main loop of `HPresolve::presolve`
  does, and logs the dominated-columns summary. Its probing, enumeration
  and coefficient-strengthening summaries are not ported, so with
  developer logging on the public MIP presolve reports "not ported"
  (unless `rust_serial_mip` is on).
- Known divergences of the written presolved model: `3768` (two finite
  implied upper bounds kept) and `issue-3634` (row `r24` scaled
  differently, one column more removed) in `check/instances`, and the six
  frozen MIPLIB inputs of the checkpoint log (`acc-tight5`, `decomp2`,
  `neos-932721`, `physiciansched6-2`, `piperout-08`, `hanoi5` in entry
  order). The dominated-columns work count differs on three inputs.
- The admission test checks the opt-in in both directions (a MIP the root
  closures prove, and a MIP reduced to empty with a start solution). Five
  stale patterns in `tools/mutants.py` were repaired; the new mutants
  `P9-M44` and `P11-M03` to `P11-M05` are killed.

## 3. Method: what stays and what is added

Unchanged: translate literally; write the gate with the port; generated programs with arguments that are wrong on purpose; both integer widths; mutation check per stage; every panic classified; every upstream finding verified on the unmodified reference; logs per phase.

Added after Phase 8:

1. **50× before closing a stage.** It found an uninitialised read (H47), an endless loop (H48), a port bug and a gap in the gate's domain that 10× had missed.
2. **Stale-mutant check.** After each stage, a script checks that every pattern in `tools/mutants.py` still occurs exactly once. Six had gone stale during Phase 8.
3. **The gate's domain is applied to every operation that can solve**, not only to `run`. New solving entry points of a phase are added to that list when they are ported.
4. **A panic after a note is the note's case** (outside the ported domain), in the CLI as in the API gate.

Also kept, because it made a one-day phase possible: Opus agents port and write gate code from a written brief with scope, rules, machine limits and a definition of done; the main session plans, reviews, reruns gates at 10× and 50×, classifies, verifies upstream findings and logs. Mutation checks run in a copy of the tree. The verified state is pushed after each stage.

## 4. The phases that are left

Sizes are upstream line counts (`wc -l`), so they include comments. "Gate" is what has to be identical to the reference.

### Phase 9: presolve and postsolve (18.0k)

The `presolve/` directory has 27 source files. `HPresolve.cpp` alone has 5,166 lines and refers to the MIP solver in 81 places; `HPresolveProbing`, `HPresolveProbingUtil`, `HPresolveEnumeration` and `HPresolveVarBndAggregation` are MIP rules. So the phase splits by who can run it.

| Stage | Content | About | Gate | Needs |
|---|---|---:|---|---|
| **9a** | `HighsPostsolveStack` (3.1k). `HPresolve` for an LP (`mipsolver == nullptr`): the driver, initial sweep, singletons, doubleton equations, dominated columns, dual fixing, parallel rows and columns, dependent equations, sparsify, aggregator, zero-cost singletons, column stuffing, the analysis log. `PresolveComponent`. The presolve and postsolve stubs in `Highs` (inside `run`, and the public `presolve()` and `postsolve()`), `getPresolvedLp`, `writePresolvedModel`. | 9k | The same sequence of reductions (rule and index); the reduced LP bitwise; postsolved solution and basis bitwise; `presolve_rule_off` for every rule; then **the Phase 8 gates again with `presolve = choose` and `on`**, and the CLI gate with default presolve. | — |
| **9b** | The MIP side of `HPresolve`: `HighsHashTree`, probing, clique-table presolve, enumeration, variable-bound aggregation, Fourier–Motzkin, implied integers, strengthening, and the MIP branches of the driver. | 7k | Reduction sequence and reduced MIP bitwise on the MIPs of `check/instances` (34 of its 93 MPS files have integer markers) and on the MIPLIB panel. | 11a |
| **9c** | `ICrash`, `ICrashX`, `ICrashUtil` (1.1k). Only reached with the `icrash` options. | 1k | Iteration trace of ICrash; the crash basis bitwise. | 9a, 10c for the crash basis |

The Phase 9a simplex route is qualified on the pinned 43-LP corpus with
`presolve = choose` and `on`. The gate compares ordered reduction tags and
affected original indices, the reduced LP, model accounting, and recovered
solutions and bases. Explicit LP relaxation is also exercised by the oracle.
The LP driver supports sparsification and nearly parallel equation additions
when solving without basis recovery. Both paths have dedicated bitwise tests.
The developer tests cover LP aggregation, parallel rows and columns, and
column stuffing. The diagnostic Fourier–Motzkin entry point and the MIP
dominance, clique and implication rules remain with 9b and 11a. Phase 9c
has the numerical ICrash path. Qualifying the returned crash basis requires
the IPX crossover called from `ICrashX::callCrossover`.

**Structure of 9a (open decision).** The 9a code (about 5,800 lines
in `presolve/`) is a results-exact reimplementation, not a port that
follows `HPresolve.cpp` and `HighsPostsolveStack.cpp` function by
function as rule R1 asks. The driver is split into segments
(`initial_rows`, `columns`, `late`, `aggregator`, `sparsify`), and the
postsolve stack is a Rust `Reduction` list instead of the C++ byte
stack. The gate compares results bitwise, but a later upstream change
cannot be mapped line by line, and 9b (the MIP branches of the same
driver) has no C++-shaped code to extend. Either 9a is re-ported
function by function before 9b, or R1 gets a documented exception for
presolve. ICrash (9c) follows R1.

**Gate gaps in 9a (found by mutants, 10 December 2026).** These sites
match the C++ on reading, but no gate input distinguishes a one-spot
change in them, at 10× scale or on the corpus: the dual tolerance of
the implied-equation test in column bound propagation, dual fixing when
a column's first lock is an equation and more locks follow, the
dynamism scaling of the forcing-row closeness tolerance, and the
centring of crossed singleton-row bounds (`checkOriginalModelBounds`
rejects crossed rows, so the last is probably unreachable). The
max-entry tie rule of the parallel-row pass is reached only by the
corpus audit without basis postsolve. Targeted LPs for the first three
belong to 9b.

Hazards to expect:

- **Iteration order.** Gate the order of the LP's matrix visits and hash-table entries before comparing reductions. At the pinned revision `HPresolve::presolve` enables Fourier–Motzkin only when there is a MIP solver. The `HighsHashTree` call sites are in MIP probing and variable-bound aggregation. Stage 9b must separately gate tree iteration order.
- **Presolve reads the clock** for its time limit and for the "reductions per second" decisions. Use the gate's time-limit domain (infinity, 0, 1e-300) and list every clock read in the brief.
- **Postsolve of a basis** is where upstream has had most of its presolve bugs; the gate has to compare the basis, not only the point.
- After 9a, **the unreached Phase 8 mutants that name presolve** are rerun.

### Phase 10: interior point (23.0k)

`ipm/ipx` has 31 `.cc` files (13.0k lines with headers), `ipm/basiclu` 28 `.c` files (8.4k), `IpxWrapper` 1.6k.

| Stage | Content | About | Gate | Needs |
|---|---|---:|---|---|
| **10a** | `basiclu`: factor, solve, update, the object wrapper. | 8.4k | Programs on random and on simplex-trace bases: L, U and the permutations bitwise, solves bitwise, the same refactorisation decisions. | — |
| **10b** | IPX without crossover: the model and its scaling, the starting point, the KKT solvers (diagonal and basis preconditioner, conjugate residuals), the IPM iteration, `run_centring`; `IpxWrapper`; the conversions moved here from Phase 5 (`ipxSolutionToHighsSolution`). | 11k | The IPM iteration trace (residuals, step lengths, mu) bitwise on all LP instances; the analytic centre of each MIP root in the panel bitwise. | 10a, 8 |
| **10c** | Crossover and the basis it builds; `ipxBasicSolutionToHighsBasicSolution`; `Highs::crossover`. | 3.6k | Pivot sequence of the crossover; final basis and solution bitwise. | 10b |

Hazards to expect:

- **Floating-point order in dense loops.** IPX uses `std::valarray` and hand-written dot products. The port must keep the order of every sum. Confirm in the first step, from the reference's compiler flags and a disassembly of two kernels, that the build does not contract `a*b+c` into an FMA or vectorise a reduction in these loops.
- **IPX reads the clock** for its time limit and its progress log; same domain rule as above.
- **HiPO is not needed here.** The MIP's analytic centre is hard-wired to IPX (`use_hipo = false` in `HighsMipSolverData.cpp`).

### Phase 11: MIP (34.2k)

`mip/` has 31.2k lines; `HighsSymmetry` (2.2k) and a few utilities make up the rest. The stages follow the route plan of 8 December, with the interleaving of section 1.

| Stage | Content | About | Gate | Needs |
|---|---|---:|---|---|
| **11a** | `HighsDomain` (5.1k), `HighsCliqueTable` (2.9k), `HighsImplications` (1.4k), `HighsPseudocost`, `HighsNodeQueue`, `HighsConflictPool`, `HighsDynamicRowMatrix`, `HighsObjectiveFunction`, `HighsGFkSolve`. | 12k | Operation programs with full state dumps, as for the containers of Phase 2: every propagation, every clique operation, every queue operation. | 8 |
| **11b** | `HighsLpRelaxation` (2.1k), `HighsCutPool`, `HighsCutGeneration` (1.6k), `HighsTransformedLp`, the separators (tableau, path, mod-k, machine scheduling), `HighsSeparation`, `HighsRedcostFixing`. | 8k | Programs on captured LP points: the cuts generated, their order, the cut pool bitwise. | 11a |
| **11c** | `HighsMipSolverData` (3.6k): set-up, root presolve, the root loop, restarts, the analytic centre; `HighsSymmetry`. | 6k | The root trace on `check/` MIPs and on the 59 + 7 panel models: bound, cut rounds, fixings, restart decisions. | 9b, 10b, 11b |
| **11d** | `HighsPrimalHeuristics` (2.0k) with its sub-MIPs, `HighsFeasibilityJump`, the trivial heuristics. | 3k | Heuristic calls replayed from captured states; sub-MIP results identical. | 11c |
| **11e** | `HighsSearch` (2.2k), `HighsMipSolver` (1.9k), `HighsMipWorker`, the MIP callbacks, `solveMip`, the MIP log. | 5k | Node trace identical with `threads = 1`; final status, point, bound and node count identical; the CLI gate on MIPs. | 11d |

Hazards to expect:

- **Tasks.** The MIP uses `highs::parallel::TaskGroup` (the analytic centre, symmetry detection, the clique table's `for_each`). With one thread the serial scheduler of Phase 8 runs them at defined points; the gate has to check that the points are the reference's.
- **The clock.** `mip/*.cpp` refers to the timer or a time limit in about 30 places. Every one that can change a decision (and not only a log line) is listed before 11c, and the virtual clock of `PLAN.md` (R12) is used on both sides where needed.
- **Sub-MIP recursion** (RINS, RENS, local branching) creates nested solver objects; H47 already showed that nested solvers expose uninitialised data. Expect more notes of that kind.
- **Checkpoints:** after 11c the root trace matches on all panel models; after 11e the node counts equal C++ on every model that finishes. A model whose node count differs is a gate hole, not a tuning matter.
- **If exactness stalls** on order effects in one stage after three gate rounds with a moving first difference: record it, fall back to "same result and node count within a stated band" for that stage only, and keep the exact gates below it.

### Phases 12 and 13: QP and PDLP (5.1k and 13.2k)

Independent of 9 to 11, and not needed by LP-IP-craft's MIP route. Each is one stage with an iteration-trace gate. They replace the stubs `solveQpAsm` and `solveLpCupdlp`/HiPDLP. PDLP is C code with its own linear algebra; GPU PDLP stays out of scope.

### Phase 15: threads and interfaces (16.2k)

- The work-stealing executor (`HighsTaskExecutor`, `HighsSplitDeque`), with "results equal across thread counts wherever the reference's are" as the gate.
- The C API as an ABI-compatible `cdylib`, checked by running upstream's `check/` suite against it; the C callback.
- CLI11's behaviour for the full command line (20 forms are "not ported" today).
- Python bindings.

### Phase 14: HiPO (27.3k, optional)

Open decision from 7 December: in scope or not. Nothing in LP-IP-craft's route needs it.

## 5. Order and dependencies

```
8 ✅ ──┬── 9a ──┬───────────────────────────── 9c
       │        │
       ├── 10a ─┴─ 10b ──┬───────────────────── 10c
       │                 │
       ├── 11a ── 9b ────┴─ 11b ─ 11c ─ 11d ─ 11e
       │
       ├── 12
       └── 13                                    … 15, (14)
```

- **Critical path for LP-IP-craft:** 9a → {10a, 10b, 11a in any order} → 9b → 11b → 11c → 11d → 11e.
- **What can run side by side:** 9a, 10a and 11a share no code. With one main session and several agents, two of them at a time is realistic (the limit so far was the two-core machine and the agents' usage limit, not the work).
- **First deliverable to LP-IP-craft:** 9a (LP presolve). It is useful on its own and unlocks the Phase 8 gates with presolve on.

| Step | Stages | C++ lines | Delivers |
|---|---|---:|---|
| S1 | 9a | 9k | LP presolve and postsolve; default options work for LPs |
| S2 | 10a, 10b | 19k | IPX without crossover; `solver = ipm` with `run_crossover = off` |
| S3 | 11a, 9b | 19k | MIP data structures; MIP presolve |
| S4 | 11b, 11c | 14k | The MIP root |
| S5 | 11d, 11e | 8k | The MIP solver end to end |
| S6 | 10c, 9c | 5k | Crossover, ICrash |
| S7 | 12, 13 | 18k | QP, PDLP |
| S8 | 15 | 16k | Threads, C API, full CLI |

**Pace so far, for orientation only:** Phase 8 (21k lines, six stages, six mutation checks) took one long session day including three usage-limit stops. The remaining critical path (S1 to S5, 69k lines) is a little more than three times that in lines, and harder per line: presolve and the MIP have more order effects than the driver had. I would not plan on better than the Phase 8 pace.

## 6. Work that runs alongside the phases

| # | Item | Why now | Done when |
|---|---|---|---|
| X1 | **CI on GitHub.** One job builds the library, the CLI and the docs without the reference. One job builds the reference (cached by the pin) and runs the gate at 1× in both widths. A nightly job runs 10×. | The repository is public and has no check on a push. LP-IP-craft will depend on a revision. | A push to `main` is red when the gate fails. |
| X2 | **A `portable` feature.** The clock through `std::time`; number formatting and parsing without linking C symbols by name. | LP-IP-craft's CI builds on macOS and Windows; the port links `clock_gettime` and `snprintf` by name, which Windows does not have. | The library builds and its unit tests pass on the three platforms with `--features portable`. Exactness is claimed for the default build on x86-64 Linux only. |
| X3 | **Embedding helper.** A small port-only module (for example `highs_rust::embed`) with `guarded(|| ...) -> Result<T, Outside>` that wraps `ub::capture` and `catch_unwind` and classifies the three exits (later phase, undefined in the original, does not end). | Every consumer needs it; the CLI has its own copy today. | The CLI and the LP-IP-craft adapter both use it. |
| X4 | **Speed probe P1, properly.** The protocol of the LP-IP-craft plan: Netlib and the root LPs of the panel, pinned CPU, split into factor, price and ratio test. Then optimisation under the gate where it pays: bounds checks in `HFactor` and the pricing loops first. | The first probe (median 1.10, sum 1.08 dual and 1.18 primal) is close to what LP-IP-craft's time gate allows (about 1.13). The primal simplex and two dual cases (`stair`, `standata`) are above it. | Median and sum at most 1.10 for both simplex variants, with the gate still green after every change. |
| X5 | **Full mutant rerun** on the final tree, as a nightly or weekend job. | Not done at the Phase 8 sign-off. | All 1,509 give the expected outcome in one run. |
| X6 | **Upstream reports.** Decide which of H23 to H72 to file. The ones with a public reproducer: H52, H53, H57, H61, H65, H67, H68, H69, H48 (NaN). | They are found, verified and drafted; value decays as upstream moves. | Dietmar's decision. |
| X7 | **Upstream updates.** Stay on v1.16.1 until S5 is done. Then apply the upstream diff per file and rerun the gates. | A moving pin during presolve and MIP would double the work. | — |
| X8 | **Keep `PLAN.md` current** in the repository (it is the authoritative plan now) and write a `LOG-phase9.md` and so on per phase. | The project docs are copies. | — |

**Status of these items (9 December, evening).**

- **X1 (CI):** done. `.github/workflows/ci.yml` builds the library and the CLI, and runs the gate at 1× in both widths against a reference built from the pin (10× on the nightly schedule).
- **X3 (embedding helper):** done. `highs_rust::embed::guarded` classifies a call as not ported, endless, undefined in the original, or an unexpected panic; the `highs` program uses it.
- **X4 (speed):** first round done. A campaign of 60 kernel trials kept two (a 64-entry re-index scan, and the lower BTRAN loop as a reversed iterator) on top of an earlier change to the upper BTRAN rows ([docs/performance/kernel-campaign-60-log.md](performance/kernel-campaign-60-log.md)). Its three-way panel puts the port at a median of 1.034 times C++ for the dual simplex and 1.083 for the primal. Upper FTRAN is the largest remaining cost.
- **X5 (full mutant rerun):** still open. The mutants in the functions the campaign changed were rerun; four patterns the change had made stale were repaired and five mutants were added for the new code.

## 7. Risks

| Risk | Signal | Response |
|---|---|---|
| Presolve order effects (hash tree, clock) | The first differing reduction moves between gate rounds | Gate the hash tree's iteration order first; list the clock reads; only then compare rules. |
| IPX arithmetic not reproducible | Residuals differ in the last bits from the first iteration | Compare loop by loop against a shim of the single kernels (dot, axpy, the triangular solves) before the iteration trace. |
| MIP exactness stalls | A stage of 11 open after three gate rounds | The fallback of section 4 (stated band for that stage), written into the plan when taken. |
| The port is too slow for LP-IP-craft's time gate | P1 above 1.15 after optimisation | LP-IP-craft keeps the proof gate and states the measured time ratio (its plan, iteration 6). |
| Usage limits and restarts | An agent stops mid-stage | As in Phase 8: transcripts resume, scripts restart, the tree is on a backup branch. |
| Scope creep | Requests for HiPO, GPU PDLP, other platforms as "exact" | Each is an open decision (section 8), not part of the critical path. |

## 8. Decisions for Dietmar

1. **Order:** the critical path of section 5 (presolve, IPX without crossover, MIP) before QP, PDLP and Phase 15. My recommendation: yes.
2. **HiPO (Phase 14):** in scope or not. My recommendation: not until Phase 15 is done; nothing needs it.
3. **`portable` feature (X2)** and what it may cost: a second, non-exact code path for the clock and number formatting. My recommendation: yes, because LP-IP-craft's three-platform CI needs it.
4. **CI (X1):** the reference build takes several minutes per width; cached by the pin it is cheap. My recommendation: set it up before Phase 9 starts.
5. **Upstream reports (X6):** which to file, and when.
6. **Crate name and publication:** `highs` is taken on crates.io. Stay with a git dependency by revision until at least S5.

## 9. Brief for the next session

1. Decide section 8, items 1, 3 and 4.
2. X1 (CI) and X3 (embedding helper): small, and both remove risk for everything after.
3. Stage 9a. First step: from `tools/include_graph.py` and the call graph, fix the list of `HPresolve` functions that run with `mipsolver == nullptr`, the order of LP matrix visits and hash-table entries, and every clock read. Then the brief, the port, the gate (reduction trace, reduced LP, postsolve), 10×, 50×, the mutation check, and the Phase 8 gates with presolve on.
