# LP-IP-craft standalone serial MIP backend

11 December 2026

The pure-Rust backend runs through LP-IP-craft's optional serial MIP adapter. The release gate remains open. This patch contains the current implementation and the benchmark records for the successive binaries.

## Source revisions

| Repository | Base |
|---|---|
| `dietmarwo/highs-rust` | `b49be2fa9272b87d157bfeadd3cb2d99fc8637fd` |
| `dietmarwo/LP-IP-craft` | `f6bbb810a0a1bebd964c0d57000f4eeb80537d99` |
| C++ HiGHS oracle | `ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da`, v1.16.1 |

The tree manifest records the patched Git trees and benchmark binaries. The two patches apply from the respective bases. Build the adapter against the patched Rust checkout through its Cargo dependency override. The normal serial adapter and the cold qualification example use the same `LpIpSolver` integration.

## Current implementation

- MIP presolve maintains row-derived variable bounds through compaction and clique information through binary substitutions and fixings. The latest full written-MPS comparison matches 65 of 71 cases. The `acc-tight5` sampled reduction caps through 736 match. Cap 737 exposes different clique extensions in a later probing pass.
- Weighted IPX centring, sparse BasicLU and the admitted stopping replays pass in both integer widths. The root consumes the centre and runs all six implemented separation families. It reconsiders separation after heuristic fixings and passes the common time limit into nested solves.
- The tree supports basis reuse, ordered queuing, strong branching, watched conflicts, clique-reason resolution, cut propagation and globally valid tableau generation at queued subroots. An improving incumbent can activate saved root reduced-cost bounds and prune outstanding branches.
- Restricted neighborhoods have their own bounded search, a limited subproblem root schedule and the parent's cancellation signal. Certified binary symmetry includes direct column swaps and those that exchange identical constraints. The default-option profile is opt-in.
- Every accepted incumbent is lifted and checked in original coordinates. A near-feasible postsolve point can be repaired by a bounded simplex solve with its integer assignment fixed and the original constraints restored. A repaired point is checked again before it changes the cutoff. Independent enumeration confirmed both profiles on 883 feasible and 117 infeasible mixed models. The maximization reproducer returns 20 after repair. The repaired `neos-3075395-nile` witness returns a checked 6,021,720.

## Qualification

| Completed campaign | Panel | Rust stable proofs | C++ stable proofs | Capped shifted time |
|---|---|---:|---:|---:|
| Controlled serial settings | MIPLIB 2017 | 38 / 59 | 41 / 59 | 1.131× |
| Controlled serial settings | MIPLIB 3 | 7 / 7 | 7 / 7 | 0.856× |
| Default solver profiles before original-point repair | MIPLIB 2017 | 46 / 59 | 54 / 59 | 1.443× |
| Default solver profiles before original-point repair | MIPLIB 3 | 7 / 7 | 7 / 7 | 0.880× |

Each completed run has 426 trials, including the five supplemental cases and three matched repeats per solver. The controlled Rust run returned zero original-point rejects. The pre-repair default-profile Rust run returned rejected points on `australia-abs-cta` and `neos-3075395-nile`. Both arms in the subsequent strict campaign use the frozen checker tolerances. The scorer, published targets, per-model caps and original-model checker are the frozen versions.

The strict campaign has completed all 426 trials. Rust verified 50 of 59 MIPLIB 2017 models in all three repeats, with 55 verified by C++. The capped shifted time ratio is 1.323×. On MIPLIB 3, Rust verified 6 of 7 versus 7 in C++. Its capped shifted time ratio was 1.075×. Rust returned no incumbent rejected by the original-model checker and neither arm recorded a technical error. These results apply to the strict-repair binary. Subsequent changes have separate component tests and targeted runs.

## Open release gates

- Six written presolved models still differ. The final hanoi5 model matches after ordering the sparse entries by coordinate. The cap traces localize divergences between caps 8666 and 8667 for `hanoi5`, 12,000 for `decomp2` and `neos-932721`, and 30,000 for `physiciansched6-2`. These are observed matching checkpoints.
- Full IPX publication and root traces on every admitted live model remain to be captured. The centring component tests pass.
- The exact serial root and tree replay still has gaps in the general symmetry engine, restarts, recursive heuristics and conflict reasons. On `drayage-25-23`, Rust reaches the known incumbent and still needs stronger dual-bound progress to close the proof.
- Qualification requires at least the C++ repeat-stable verified proof count, capped shifted time at most 1.10×, and zero rejected Rust incumbents in every frozen panel.

A later search produced a candidate whose integer residual was below 3e-12, while a large row coefficient amplified it beyond the original-model feasibility tolerance. The current backend rounds eligible integer values and rechecks the point before attempting continuous repair. The reproduced `neos-3075395-nile` solve again verifies 6,021,720. The adapter also allows the search tolerance to be set independently of original-model verification. The 1e-6 search and 1e-7 verification configuration passed 1,000 exhaustive cases for each Rust profile.

The archive includes the raw records and independent checker scripts alongside the two patches. The initial default-profile, strict-repair and subsequent targeted runs use different binary digests. Each result is tied to its own campaign metadata.
