# LP-IP-craft standalone HiGHS MIP implementation log

10 December 2026

This checkpoint implements and qualifies the BasicLU factorization and update lifecycle from phase 10a. It adds a live prefix to public MIP presolve and a cold solve path for models that this prefix reduces to an empty model. It also advances the domain, clique, implication and IPX dependencies. The general standalone MIP backend and its LP-IP-craft release gate remain open.

## Revisions and verification

| Input | Revision or tree |
|---|---|
| HiGHS-Rust patch base | e4dad2f33d2ed1272d33011a95a4180425293d9d |
| LP-IP-craft patch base | 97b74516fccc93f9038e79fb99db5787e7fe2ad8 |
| Pinned C++ HiGHS 1.16.1 | ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da |
| Previous HiGHS-Rust checkpoint | 87b09c644c92c009815393acdf10fb0e43222a32 |
| This HiGHS-Rust tree | b593e1fc1a052d4d2c5b46ac883973e9a928d227 |
| This LP-IP-craft tree | b391e3961ddf43ee68d793505805f3bcd371fe7b |

Both combined patches applied with `git apply --index` in detached worktrees at the specified bases. The incremental HiGHS-Rust patch applied to the previous checkpoint and produced the same staged tree as the combined patch. The ZIP carries the earlier LP-IP-craft adapter patch to preserve the combined checkout.

## Changes and evidence

| Area | Implementation | Evidence |
|---|---|---|
| BasicLU elimination | Five sparse pivot kernels and the bump loop. The code preserves the pivot, workspace and rank across a capacity retry. It checks interruption periodically during elimination. | Direct workspace comparison for all five pivot paths, including both sides of the 64-entry switch, retaining the selected pivot across reallocation, and interruption at the periodic check. |
| BasicLU lifecycle | Owned factors and scratch arrays, factorization, factor export, forward and transpose solves, sparse update preparation, column replacement, rank deficiency, rejected updates and refactorization. | Long paired runs at 50× generated-case scale in each integer width. The tests compare the pivot and update diagnostics and verify residuals against the represented basis. A deliberate pivot-elimination sign mutation failed at trial 3, attempt 2, factor-value position 26. |
| IPX linear algebra | A BasicLU adapter with IPX factorization and update flags, strict lower factors and refactor decisions. The sparse matrix routines cover transpose, matrix-vector accumulation, normal products and four triangular solve directions. | Saved tape from the pinned IPX starting basis and KKT matrix. The tape refactors the basic set in ascending solver-column order and chooses a replacement from the KKT matrix. It compares factors, permutations, dense products and solves, update status and refactor decisions. |
| Model-row domain | Maintains compensated activities and infinite-bound counts through bound changes, propagates rows in batches, and restores activities and the bound history on rollback. | A continuous bound fixes a binary variable. An opposite assignment makes a row contradictory and rolls back. The oracle compares bounds, row activities, reasons, change order and calls through the pinned propagation scheduler on the isolated model-row path. |
| State compaction | Adds stable active-to-original index maps. Rebuilds implication stores and cliques using retained coordinates and current binary domains. Cleans up fixed clique vertices and preserves an equality when all active literals survive. | Two successive map compactions, cached and variable-bound remapping, and cleanup of an intact equality and an equality relaxed after losing literals. |
| Public MIP presolve | Wires the initial scans for normalized mixed domains, redundant rows, singleton rows, fixed and empty columns, and activity-based fixing when an integer column spans two consecutive values. It retains reductions and maps on a reduction-limit return. | Pinned public presolve and postsolve return the same reduced state, recovered primal point and objective for minimum, maximum, infeasible integer bounds and activity-driven binary fixing. A limited pass followed by an unlimited call on the same object exercises re-entry. |
| Cold MIP proof | When the admitted initial scans reduce a cold MIP to empty, the normal solve entry point lifts the point, recomputes row activity, checks integrality and original feasibility, and publishes the objective and best bound. | Pinned and Rust results agree for the fully reduced mixed fixtures, including zero search nodes and simplex iterations. Independent rational enumeration checks objectives −0.75, 15.25 and 3.5. Warm starts, semi-variable solves and MIP callbacks still require broader driver support. |

An earlier update replay used different workspace growth factors across Rust and C++. The corrected replay uses the same growth factor, then exercises accepted and rejected updates. Some generated updates are genuinely singular after earlier replacements. The paired test checks rejection and verifies that the preceding basis still solves both systems correctly. The public presolve tape also caught a discrepancy in the raw sparse buffers after all columns were removed. The Rust path now retains those inactive buffers at the same return boundary as pinned C++.

## Regression results

| Suite | 32-bit | 64-bit |
|---|---:|---:|
| 10a BasicLU and IPX basis replay | 16 passed | 16 passed |
| 11a MIP component replay | 12 passed | 12 passed |
| 9b maps, recovery and public presolve and solve | 5 passed | 5 passed |
| 9a LP regression | 23 passed, one diagnostic ignored | 23 passed, one diagnostic ignored |

The LP-IP-craft release-build adapter tests passed all 11 checks with the local HiGHS-Rust dependency and `simplex-node-replay`. The tests cover the existing LP adapter and warm-node path. New standalone MIP admission through the LP-IP-craft adapter remains open.

The replay commands and captured outputs are in the ZIP. Production changes use safe Rust. The pinned C++ library is used by the differential shims.

## Plan witnesses

| Witness | Rust result | Pinned HiGHS 1.16.1 |
|---|---|---|
| `sweep-fixed-singleton` | LP presolve reduces to empty and solves to 14. | Objective 14. |
| `small_mip` | The general MIP presolve path reaches an unsupported rule. | Reduces to empty with objective 3.2368421052631575. The first recorded reduction is a MIP doubleton, followed by fixed-column and singleton-row records. |
| `infeasible-mip0` | General presolve and tree required. | Proves infeasible in seven nodes. |
| `p0548` | General presolve and root required. | Public presolve publishes 372 columns, 119 rows and 1,101 nonzeros. Full solve proves objective 8691 in one node. |

The initial mixed-domain proof fixtures exercise the new cold path. The three nontrivial MIP witnesses above still fail the end-to-end admission gate. Their raw Rust outputs and the pinned reduction traces are included.

## Qualification inputs and remaining gates

The SHA-256 of the historical qualification archive matches the repository record. Every archive entry listed in its manifest passed its checksum. Replaying the strict scorer reproduced its summary byte for byte over 666 main-panel records and 36 supplemental records. That evidence freezes the digests and definitions for the 59-model MIPLIB 2017 panel and the seven-model MIPLIB 3 panel. Its 53 and seven repeat-stable proof counts are from HiGHS 1.16.0. The comparison for this plan requires a fresh 1.16.1 reference and a candidate with the full serial route.

Eight work items remain at the level of the plan.

| Open item | Dependency still required |
|---|---|
| 11a domain and MIP state | Complete clique extraction and substitutions, objective and cut watchers, watched conflicts and analysis, and node queue lifecycle. |
| 9b general MIP presolve | Extend the ordered reduction driver through integer strengthening, MIP doubletons, live probing and its cleanup, and compaction of all live stores. Recover the nontrivial witnesses through the original-coordinate stack. |
| 10b IPX centring | Port IPX model conversion and scaling, the iterate and both KKT paths, iteration and stopping, and the analytic-centre wrapper and publication. |
| 11b relaxation and separation | Implement the live relaxation, cuts and reoptimization against the completed domain. |
| 11c serial root | Wire presolve, relaxation, separation, symmetry, incumbent accounting and centre consumption through the root exit and restart paths. |
| 11d primal heuristics | Qualify the live heuristic triggers, budgets and incumbent admission. |
| 11e serial tree | Qualify search, branching, pruning, frontier bounds, recursive sub-MIPs and limit accounting. |
| LP-IP-craft standalone integration and qualification | Connect the full solver to the opt-in adapter and run both frozen panels. Verify original-space incumbents, repeat-stable proofs and the 1.10× capped shifted-time gate. |

The BasicLU work can support IPX development. The first blocker on `small_mip` is the general MIP presolve path, and `p0548` needs that path before root-level comparisons are meaningful. The frozen scorer replay establishes the scoring inputs for the eventual end-to-end comparison.
