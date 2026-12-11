# LP-IP-craft serial MIP continuation

December 11, 2026

The release gate remains open. Both December 11 source trees were restored exactly. The new Rust candidate recovers an omitted cut-generation step and brings the early root restart check closer to HiGHS. A follow-up presolve patch fixes the accumulation of probing work credit across passes. The archive retains the original checkpoint, the cumulative candidate patches and the follow-up as an incremental patch.

## Source and input verification

| Source | Pinned base | Restored or candidate tree |
|---|---|---|
| `highs-rust` checkpoint | `b49be2fa9272b87d157bfeadd3cb2d99fc8637fd` | `0d9533a4f8ef403e4eca84de41c9246164536f9a` |
| `highs-rust` qualification candidate | same base | `22fa49d154b413d9b92b3e5152f60bba0bcf1844` |
| `highs-rust` with probing credit | same base | `42d2e0ea3d90b883433c81ece57792602a42f7e9` |
| LP-IP-craft adapter | `f6bbb810a0a1bebd964c0d57000f4eeb80537d99` | `1407f1048fd43deb6e15a26133fa2e3089270e44` |
| C++ HiGHS 1.16.1 | `ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da` | unmodified reference for qualification |

Every file in the original checkpoint passed its checksum. Replaying the original default-profile and strict scores reproduced both saved JSON files byte for byte. All 71 re-fetched inputs passed their frozen SHA-256 checks. The new cumulative patches and the probing-credit follow-up applied to clean Git worktrees and produced the exact trees above.

## Root and analytic centre

The port previously discarded transformed tableau rows above the cut length limit. The candidate shortens dense rows by eliminating terms whose LP values are at their finite minimizing bound. For each eliminated term it uses the bound contribution to relax the right-hand side. It then applies the existing cut generation and violation checks.

On raw `22433`, the pre-change root generated zero cuts in round one. The candidate and C++ each generated 238 pool cuts, installed one LP row and raised the LP objective from 21,240.526170798894 to 21,279.713803363225 in 276 cumulative pivots. On raw `drayage-25-23`, the initial root and first eight recorded rounds agree field for field. Round nine differs in fractional count and pivots. Both sides report the same ordered IPX centre digest after 24 iterations on 7,745 coordinates. C++ subsequently restarted and proved the optimum. The converted Rust adapter still timed out on this model in the frozen campaign.

The Rust driver now checks for an early restart when at least 10% of the initially unfixed integer columns at the current root have been fixed. This is the fixed-column part of the upstream restart trigger. The nested solver also rechecks the remaining parent time immediately before solving. The restart-only experiment left the converted `drayage-25-23` bound and status unchanged at 20 seconds. Broader upstream restart state, including symmetry, pseudocost and basis transfer, remains open.

The ten-second, one-node diagnostics attempted all 71 frozen raw inputs. Both engines reached the initial root on 61 inputs, with 52 exact recorded snapshots. They published paired IPX centres on 52 inputs, with 49 matching status, iteration count, size and digest. The three centre divergences were `acc-tight5`, `decomp2` and `neos-3075395-nile`. First-round snapshots agreed on 31 of 57 pairs. Presolve closure, early limits and two Rust diagnostic watchdogs account for incomplete capture. The raw traces and case lists are included.

## MIP presolve

The restored port reproduces the checkpoint's 65 of 71 byte-identical written MPS files after allowing `ab72-40-100` a longer diagnostic cap. The probing-credit patch carries forward fixed and substituted column counts when calculating the next probing pass's neighbourhood-query allowance. The full presolve rerun with that patch has **67 of 71 byte-identical outputs and 68 of 71 canonical matches**. `decomp2` and `physiciansched6-2` account for the two gains. The remaining canonical mismatches are `acc-tight5`, `neos-932721` and `piperout-08`.

`acc-tight5` still matches at sampled cap 736 and differs at cap 737. At cap 737, row and column names, dimensions, objective and bounds agree, while 34 matrix coordinates differ across four rows. The archive records those coordinates. `hanoi5` has a written-entry order difference and identical canonical contents. The probing-credit change is supplied as its own patch with its own executable digests and evidence.

## Strict end-to-end qualification

The rebuilt engines completed all **426 trials**, with three matched repeats for each model and arm.

| Campaign and panel | Rust repeat-stable verified optima | C++ repeat-stable verified optima | Capped shifted time, Rust / C++ |
|---|---:|---:|---:|
| December 11 archived strict, MIPLIB 2017 | 50 / 59 | 55 / 59 | 1.323× |
| December 11 archived strict, MIPLIB 3 | 6 / 7 | 7 / 7 | 1.075× |
| Fresh strict, MIPLIB 2017 | 37 / 59 | 50 / 59 | 1.221× |
| Fresh strict, MIPLIB 3 | 6 / 7 | 7 / 7 | 0.985× |
| Fresh strict, Supplemental | 0 / 5 | 0 / 5 | 1.000× |

The checker accepted every point that Rust returned in this campaign. Both arms had objective or bound discrepancies against the frozen targets for `mkc1` and `neos-585192`. The C++ arm also differed from the frozen `australia-abs-cta` target. Those runs were excluded from verified optimum counts.

The gate requires a Rust proof count at least equal to C++, capped shifted time at most 1.10×, zero rejected Rust incumbents and no technical or solver errors.

Each trial gave one solver one thread, with the frozen 60-second allowance and original-space checker. Both arms and all repeats for a model used the same logical CPU. The nine CPU lanes were balanced from prior work estimates. Other verification jobs ran during part of this campaign, so the results measure this environment under that load. The historical December 11 measurements remain tied to their original binaries and machine conditions.

The historical scorer records runner and watchdog failures. The updated wrapper also makes explicit solver error statuses fail the integrity gate. The target values, proof predicate, timing rule and original-space checker stayed frozen.

The qualification candidate returned `SolveError` on all three `australia-abs-cta` trials. The restored adapter timed out with a checked incumbent. Instrumentation isolated the candidate error to `NeedsBranching` at node 444, with a lower bound around 106.904668. The LP had no fractional branching candidate. The follow-up ports the reference's integer-domain split fallback, which inherits the parent bound in both children. It leaves the all-integer-fixed recovery case open. With the fallback alone and with the fallback plus probing credit, the witness continued to its time limit and returned the same checked incumbent of 828.342025151067. The independent Python checker measured primal violation `7.77e-10` and integrality violation `2.41e-14` for the combined run. The remaining gap to the bound is substantial.

## Verification

- LP-IP-craft adapter tests passed with 9 successful tests and 1 ignored test on both the restored and candidate code.
- Rust component tests passed with 20 tests in each integer width. The candidate passed all 44 C++ differential tests in the 32-bit zlib build, including analytic centring, sparse LP updates and live root proofs.
- Independent exhaustive enumeration checked 1,000 models per serial profile at each of the two search tolerance settings on the qualification candidate. Each setting reproduced 883 feasible optima and 117 infeasible models, with the original-space checks enforced at `1e-7`.

The probing-credit and combined follow-up builds each passed the 1,000-model enumeration at the strict search setting. On the probing-credit build, `physiciansched6-2` and `neos-932721` passed all three targeted Rust trials. `decomp2` timed out three times even though its raw written presolve, initial root, first separation round and centre match C++. The full qualification candidate solved it in all three trials. The fallback-only build solved and independently verified `decomp2` in its one targeted repeat. The fallback-only build also passed the 1,000-case enumeration. The combined follow-up passed 21 Rust unit tests, including the integer interval split regression. Each build has its own source tree and binary digest.

## Remaining release gates

| Gate | Remaining work |
|---|---|
| MIP presolve | Resolve the three canonical differences. Compare clique extensions on the four `acc-tight5` rows at cap 737 and trace the later divergence on `neos-932721` and `piperout-08`. Resolve the `decomp2` end-to-end regression before adopting the probing-credit patch. |
| IPX publication | Recheck unmatched and uncaptured centres against matching presolved inputs. Retain the publication status, iterations and ordered coordinate digest. |
| Serial root and tree | On `drayage-25-23`, inspect round nine, post-restart basis transfer and the root-to-tree bound. Full symmetry, recursive heuristics, restart state and ordered node replay remain open. The domain fallback still needs full qualification. |
| End-to-end MIPLIB | Close the repeat-stable proof and capped timing gaps using the frozen checker and targets. Clear the solver error gate on the exact build being qualified. |
