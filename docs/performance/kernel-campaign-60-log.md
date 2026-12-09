# highs-rust 60-iteration performance log

9 December 2026

**Completed 60 source experiments. Retained trials 26, 45.** The screen recorded
1,000 paired solves and 0 numerical differences.
The three-way release comparison of trial selection 26, 45 completed
295 triplets with 0 numerical differences.

The control was the combined LP-IP-craft and highs-rust patch with trial
30's upper BTRAN slices and 16-entry vector scan.

## All 60 screens

The screen used one build per topic, the same dispatch for candidate and
control, two alternating repeats, three inner solves for faster models
and a 3,500-pivot cap. Optimal and iteration-limited solves were compared
at the same status, pivot count, objective bits, primal and row-dual
fingerprints and reported maximum primal infeasibility. The median gives
each case one vote. The sum gives larger cases more weight.

| Trial | Source experiment | Candidate/control median | Candidate/control sum | Pairs | Material slowdowns | Disposition |
|---:|---|---:|---:|---:|---|---|
| 01 | Slice and zip sparse scatter rows | 0.993× | 1.048× | 14 | 25fv47/1, supportcase4/1 | Screened |
| 02 | Zip scatter with a local RHS borrow | 1.073× | 1.005× | 14 | greenbea/1, neos18/1, drayage-25-23/1 | Screened |
| 03 | Stage two ordered scatter updates | 0.993× | 0.996× | 14 | 25fv47/1 | Screened |
| 04 | Stage four ordered scatter updates | 0.951× | 0.953× | 14 | drayage-25-23/1 | Release confirmation |
| 05 | Fast path for rows of length 0–2 | 0.988× | 0.978× | 14 | — | Screened |
| 06 | Reverse-enumerate pivot positions | 1.009× | 1.028× | 14 | neos18/1, supportcase4/1 | Screened |
| 07 | Zip pivot rows with diagonals | 0.987× | 0.978× | 14 | greenbea/1 | Screened |
| 08 | Zip pivots with diagonals and offsets | 0.985× | 0.976× | 14 | neos18/1 | Screened |
| 09 | Borrow the pivot RHS slot once | 1.047× | 1.059× | 14 | greenbea/1, neos18/1, drayage-25-23/1 | Screened |
| 10 | Separate the removed-pivot exit | 0.983× | 0.991× | 14 | — | Screened |
| 11 | Pre-slice hyper-sparse end offsets | 0.997× | 0.998× | 14 | greenbea/1 | Screened |
| 12 | Cache the current DFS column end | 1.049× | 1.061× | 14 | greenbea/1, neos18/1, drayage-25-23/1, supportcase4/1 | Screened |
| 13 | Reuse the visited-marker reference | 1.003× | 1.000× | 14 | — | Screened |
| 14 | Read DFS frames in pairs | 1.037× | 1.036× | 14 | 25fv47/1, neos18/1, supportcase4/1 | Screened |
| 15 | Reverse-iterate the completed hyper-sparse list | 0.978× | 0.956× | 14 | — | Release confirmation |
| 16 | Zip hyper-sparse row updates | 1.030× | 1.051× | 14 | greenbea/1, neos18/1, supportcase4/1 | Screened |
| 17 | Cache DFS end and reuse marker | 1.039× | 0.983× | 14 | 25fv47/1, drayage-25-23/1, supportcase4/1 | Screened |
| 18 | Cache offsets and reverse-iterate list | 1.035× | 1.020× | 14 | 25fv47/1, drayage-25-23/1, supportcase4/1 | Screened |
| 19 | Zip sparse rows and cache hyper-sparse DFS ends | 0.994× | 0.996× | 14 | drayage-25-23/1 | Screened |
| 20 | Combine sparse pivot and hyper-sparse scatter changes | 0.981× | 0.977× | 14 | — | Screened |
| 21 | Four-entry mask | 1.021× | 1.031× | 16 | neos18/1, supportcase4/1 | Screened |
| 22 | Eight-entry mask | 0.997× | 1.013× | 16 | — | Screened |
| 23 | Twelve-entry mask | 1.014× | 1.021× | 16 | neos18/1, supportcase4/1 | Screened |
| 24 | Twenty-four-entry mask | 0.992× | 0.978× | 16 | stair/1 | Screened |
| 25 | Thirty-two-entry mask | 1.003× | 1.009× | 16 | neos18/1, supportcase4/1 | Screened |
| 26 | Sixty-four-entry mask | 0.978× | 0.983× | 16 | — | Retained |
| 27 | Scalar value scan with local count | 1.054× | 1.068× | 16 | greenbea/1, neos18/1, stair/1, supportcase4/1 | Screened |
| 28 | Scalar scan with an output iterator | 1.033× | 1.035× | 16 | greenbea/1, neos18/1, supportcase4/1, 25fv47/4 | Screened |
| 29 | Branch-free destination count | 1.056× | 1.067× | 16 | greenbea/1, neos18/1, supportcase4/1, 25fv47/4, perold/4 | Screened |
| 30 | Sixteen-entry mask with an output iterator | 0.990× | 0.994× | 16 | — | Screened |
| 31 | Sixteen-entry integer zero test | 0.992× | 1.000× | 16 | neos18/1 | Screened |
| 32 | Thirty-two-entry integer zero test | 0.994× | 0.972× | 16 | — | Release confirmation |
| 33 | Eight-entry integer zero test | 1.010× | 1.008× | 16 | greenbea/1 | Screened |
| 34 | Extract set bits in pairs | 1.030× | 1.020× | 16 | greenbea/1, neos18/1, perold/4 | Screened |
| 35 | Extract set bits in groups of four | 1.005× | 0.974× | 16 | neos18/1, perold/4 | Screened |
| 36 | Separate low and high masks in a 16-entry block | 1.001× | 0.982× | 16 | 25fv47/4 | Screened |
| 37 | Use an eight-entry tail before the scalar tail | 1.023× | 1.028× | 16 | greenbea/1, supportcase4/1 | Screened |
| 38 | Use mask popcount to reserve each output prefix | 1.003× | 0.995× | 16 | neos18/1 | Screened |
| 39 | Unroll the scalar scan four values at a time | 1.020× | 1.018× | 16 | neos18/1, 25fv47/4 | Screened |
| 40 | Distinguish all-zero and full blocks | 1.009× | 1.004× | 16 | — | Screened |
| 41 | Zip lower BTRAN row slices | 1.008× | 1.028× | 20 | greenbea/4, 25fv47/4 | Screened |
| 42 | Stage two lower BTRAN updates | 0.991× | 0.987× | 20 | perold/4 | Screened |
| 43 | Stage four lower BTRAN updates | 1.018× | 1.022× | 20 | bandm/4 | Screened |
| 44 | Specialize short lower BTRAN rows | 0.986× | 0.993× | 20 | — | Screened |
| 45 | Reverse-enumerate lower BTRAN pivots | 0.987× | 0.989× | 20 | — | Retained |
| 46 | Zip lower BTRAN pivots and offset windows | 0.989× | 0.995× | 20 | 80bau3b/4 | Screened |
| 47 | Stage two upper BTRAN updates | 0.997× | 0.997× | 20 | — | Screened |
| 48 | Stage four upper BTRAN updates | 1.002× | 1.005× | 20 | — | Screened |
| 49 | Specialize short upper BTRAN rows | 0.996× | 1.017× | 20 | greenbea/4 | Screened |
| 50 | Zip upper BTRAN pivots and diagonals | 1.011× | 1.006× | 20 | — | Screened |
| 51 | Zip upper BTRAN pivots and offset pairs | 0.995× | 1.000× | 20 | 80bau3b/4 | Screened |
| 52 | Reuse upper BTRAN pivot RHS slot | 1.005× | 1.025× | 20 | greenbea/4, stair/4 | Screened |
| 53 | Zip Forrest–Tomlin backward update rows | 0.989× | 0.994× | 20 | — | Screened |
| 54 | Reuse Forrest–Tomlin RHS slots | 1.001× | 1.007× | 20 | — | Screened |
| 55 | Reverse-enumerate Forrest–Tomlin pivots | 1.000× | 1.002× | 20 | — | Screened |
| 56 | Zip Forrest–Tomlin pivot offsets | 1.003× | 1.003× | 20 | — | Screened |
| 57 | Combine lower BTRAN slices and FT slots | 0.985× | 0.979× | 20 | — | Release confirmation |
| 58 | Combine upper offset iteration and FT slots | 1.004× | 0.989× | 20 | bandm/4 | Screened |
| 59 | Combine lower and upper offset iteration | 0.981× | 0.987× | 20 | perold/4 | Screened |
| 60 | Combine lower slices and upper short rows | 0.987× | 0.998× | 20 | perold/4 | Screened |

Shortlist ranking added a penalty of 0.009 per model with both more than
3% and 1 ms slowdown to the geometric mean of the median and summed
ratios. Each topic supplied its two highest-ranked matching variants.

| Same-binary control | Pairs | Median | Sum |
|---|---:|---:|---:|
| Upper FTRAN | 14 | 1.035× | 1.017× |
| Re-index | 16 | 0.994× | 0.997× |
| Primal basis solves | 20 | 1.000× | 0.992× |

## Ordinary release confirmation

The six shortlist builds contained only their source edits. The tests
used one codegen unit with no dispatch and ran to optimality. Each
model had three alternating paired repeats.

| Trial | Workload | Pairs | Median | Sum | Output differences | Material slowdowns |
|---:|---|---:|---:|---:|---:|---|
| 04 | Cold dual simplex | 24 | 1.047× | 1.150× | 0 | 25fv47/1, neos18/1, neos-1122047/1 |
| 04 | Cold primal simplex | 21 | 0.984× | 0.983× | 0 | — |
| 04 | Cold dual holdouts | 9 | 0.989× | 1.071× | 0 | — |
| 15 | Cold dual simplex | 24 | 0.997× | 0.982× | 0 | stair/1 |
| 15 | Cold primal simplex | 21 | 0.996× | 0.996× | 0 | perold/4 |
| 15 | Cold dual holdouts | 9 | 0.955× | 0.945× | 0 | — |
| 26 | Cold dual simplex | 24 | 0.972× | 0.972× | 0 | — |
| 26 | Cold primal simplex | 21 | 0.986× | 1.007× | 0 | — |
| 26 | Cold dual holdouts | 9 | 0.915× | 0.904× | 0 | — |
| 32 | Cold dual simplex | 24 | 0.980× | 0.983× | 0 | — |
| 32 | Cold primal simplex | 21 | 0.994× | 1.008× | 0 | — |
| 32 | Cold dual holdouts | 9 | 0.948× | 0.921× | 0 | — |
| 45 | Cold dual simplex | 24 | 0.897× | 0.946× | 0 | — |
| 45 | Cold primal simplex | 21 | 0.973× | 0.936× | 0 | — |
| 45 | Cold dual holdouts | 9 | 0.951× | 1.047× | 0 | — |
| 57 | Cold dual simplex | 24 | 0.975× | 0.991× | 0 | neos-1122047/1 |
| 57 | Cold primal simplex | 21 | 0.982× | 0.956× | 0 | — |
| 57 | Cold dual holdouts | 9 | 0.979× | 0.990× | 0 | — |

**Final selection was 26 and 45.** Trial 26 packs 64 value tests into a
word and scans set bits in row order. It improved the ordinary release
dual median by 2.8% with no material slowdown in that comparison.
Trial 45 uses a descending iterator over the active lower BTRAN pivots.
It preserves the update order and removes the explicit signed loop
counter. Its release confirmation improved both simplex medians.

The upper FTRAN screen leader, trial 04, grew 14.98% slower in summed
dual CPU in the normal release comparison. Trial 15's median dual gain
was 0.3%, with a material slowdown on the small stair LP. Both fell
short of the release gate.

The combined build improved the median and summed CPU time on both
main cold panels. On the alternate CPU, the 80bau3b dual slowdown
reversed. The two apparent material primal warm slowdowns on 25fv47
and perold also reversed on alternate CPUs. Perold's warm sequence had
zero pivots, so its replay chiefly measures work around the simplex
kernel.

The supportcase4 replay matched 12,403 pivots per sequence and reduced
solve CPU by 14.6% in the main comparison and 25.8% by paired median
on the alternate CPU. It accounted for most of the summed warm dual
gain. Across eight models and strategies, the 576 warm edits per arm
had matching pivots, basis-validity flags and solution fingerprints.

The 64-entry scan adds a targeted extension to the existing C++
differential regression. Sizes 63, 64 and 65 exercise the tail and the
highest live bit of the mask for both vector real types.

## Three-way cold qualification

Ratios to C++ are medians of the per-model engine median ratios. The
trial/control median uses the per-model median of paired solve times.

| Workload | Cases | Triplets | Control/C++ | Trial/C++ | Trial/control median | Trial/control sum |
|---|---:|---:|---:|---:|---:|---:|
| Cold dual simplex | 14 | 110 | 1.058× | 1.034× | 0.985× | 0.962× |
| Cold primal simplex | 6 | 50 | 1.134× | 1.083× | 0.976× | 0.960× |
| Cold dual holdouts | 9 | 135 | 1.093× | 1.082× | 1.004× | 0.993× |

### Cold dual simplex

| Model | C++ CPU ms | Control CPU ms | Trial CPU ms | Trial/control paired ratio | Pivots |
|---|---:|---:|---:|---:|---:|
| greenbea | 938.816 | 948.995 | 951.123 | 1.002× | 5,124 |
| 80bau3b | 155.998 | 158.138 | 164.560 | 1.043× | 3,681 |
| 25fv47 | 261.310 | 275.104 | 260.207 | 0.946× | 3,005 |
| perold | 123.548 | 136.141 | 135.584 | 0.985× | 1,328 |
| stair | 30.976 | 34.279 | 34.591 | 1.011× | 508 |
| bandm | 21.195 | 22.968 | 23.149 | 1.006× | 536 |
| shell | 6.687 | 7.496 | 7.091 | 0.995× | 623 |
| etamacro | 13.395 | 14.751 | 14.297 | 0.933× | 513 |
| neos18 | 254.756 | 263.106 | 253.239 | 0.965× | 3,592 |
| drayage-25-23 | 31.413 | 30.652 | 29.496 | 0.958× | 519 |
| neos-1122047 | 3675.334 | 4517.148 | 4466.662 | 0.985× | 10,474 |
| neos-787933 | 7049.699 | 6588.515 | 6557.505 | 0.985× | 5,394 |
| supportcase4 | 1292.286 | 1232.108 | 1184.683 | 0.984× | 4,624 |
| ns1116954 | 10450.479 | 11101.667 | 10284.864 | 0.926× | 3,540 |

### Cold primal simplex

| Model | C++ CPU ms | Control CPU ms | Trial CPU ms | Trial/control paired ratio | Pivots |
|---|---:|---:|---:|---:|---:|
| greenbea | 5377.738 | 6154.286 | 5865.230 | 0.947× | 25,803 |
| 80bau3b | 791.191 | 751.420 | 754.704 | 1.004× | 7,818 |
| 25fv47 | 389.986 | 387.721 | 377.693 | 0.992× | 3,816 |
| perold | 149.343 | 167.849 | 160.720 | 0.960× | 2,044 |
| stair | 17.574 | 20.865 | 21.091 | 1.003× | 470 |
| bandm | 17.001 | 19.649 | 18.868 | 0.959× | 636 |

### Cold dual holdouts

| Model | C++ CPU ms | Control CPU ms | Trial CPU ms | Trial/control paired ratio | Pivots |
|---|---:|---:|---:|---:|---:|
| adlittle | 0.923 | 0.927 | 0.984 | 1.030× | 74 |
| dcmulti | 5.046 | 5.238 | 5.274 | 0.995× | 397 |
| e226 | 9.826 | 10.831 | 11.220 | 1.004× | 328 |
| avgas | 0.078 | 0.084 | 0.085 | 1.030× | 6 |
| gesa2 | 6.528 | 6.631 | 6.697 | 1.035× | 562 |
| israel | 2.794 | 3.053 | 2.994 | 0.999× | 151 |
| scrs8 | 12.018 | 13.899 | 13.292 | 1.011× | 604 |
| standata | 1.186 | 1.597 | 1.436 | 0.971× | 72 |
| standgub | 1.226 | 1.514 | 1.487 | 0.962× | 68 |

### Alternate-CPU check for 80bau3b

The dual solve was 4.3% slower in the three-way panel. The repeat
used seven alternating Rust pairs for each comparison on logical CPU 4.

| Candidate | Candidate/control paired median | CPU medians ratio | Output differences |
|---|---:|---:|---:|
| combined | 0.985× | 0.985× | 0 |
| 26 | 1.024× | 1.004× | 0 |
| 45 | 0.989× | 1.002× | 0 |
| control | 1.001× | 1.005× | 0 |

## Warm basis replay

After an initial optimal solve, a persistent solver object receives 24
deterministic column-bound and objective edits. The initial solve is
excluded. Warm solve CPU is the median summed time over three complete
edit sequences per case. Edit CPU and basis validity are recorded
separately. This replay measures the solver interface with a valid basis.
The LP-IP-craft tree benchmark adds node scheduling and tableau work.

| Model | Strategy | C++ ms | Control ms | Trial ms | Trial/control | Pivots per sequence | Retained basis per arm | Trial/control diffs | C++/control diffs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 25fv47 | Dual | 35.414 | 39.257 | 39.712 | 1.012× | 196/196/196 | 72/72/72 | 0 | 0 |
| 25fv47 | Primal | 28.685 | 35.495 | 39.941 | 1.125× | 165/165/165 | 72/72/72 | 0 | 0 |
| 80bau3b | Primal | 125.053 | 156.157 | 152.797 | 0.978× | 269/269/269 | 72/72/72 | 0 | 0 |
| greenbea | Dual | 82.410 | 98.313 | 99.023 | 1.007× | 28/28/28 | 72/72/72 | 0 | 0 |
| greenbea | Primal | 124.884 | 132.174 | 111.670 | 0.845× | 740/740/740 | 72/72/72 | 0 | 0 |
| neos18 | Dual | 279.496 | 295.474 | 291.042 | 0.985× | 521/521/521 | 72/72/72 | 0 | 0 |
| perold | Primal | 9.919 | 13.379 | 14.415 | 1.077× | 0/0/0 | 72/72/72 | 0 | 0 |
| supportcase4 | Dual | 5808.245 | 6266.390 | 5354.448 | 0.854× | 12403/12403/12403 | 72/72/72 | 0 | 0 |

The pivot and retained-basis columns list C++, control Rust, and trial
Rust in that order. Difference counts refer to individual output fields.

Dual warm solves measured 0.996× trial/control by median model, 0.863× summed, and 0.932× summed trial/C++ across 4 cases.

Primal warm solves measured 1.028× trial/control by median model, 0.945× summed, and 1.105× summed trial/C++ across 4 cases.

| Warm alternate-CPU repeat | Strategy | Trial/control paired median | CPU medians ratio | Output differences |
|---|---|---:|---:|---:|
| 25fv47 | Primal | 0.965× | 0.978× | 0 |
| perold | Primal | 0.895× | 0.873× | 0 |
| supportcase4 | Dual | 0.742× | 0.762× | 0 |

## Follow-up sampling

The control and trial binaries collected 9,921 thread-CPU
samples on four LPs with sampling on logical CPU 4. Each estimate scales
the share of stacks containing a symbol by that engine's uninstrumented
median CPU time. The estimates include sampling variation and inlining
effects.

| Model | Strategy | Re-index ms, control → trial | Upper FTRAN ms, control → trial | Lower BTRAN ms, control → trial |
|---|---|---:|---:|---:|
| neos18 | dual | 16.4 → 7.8 | 133.1 → 133.5 | 3.6 → 0.9 |
| ns1116954 | dual | 1241.3 → 662.1 | 4287.7 → 4040.5 | 192.3 → 213.1 |
| greenbea | primal | 187.3 → 100.6 | 707.2 → 774.7 | 524.6 → 573.4 |
| 25fv47 | primal | 7.8 → 3.3 | 36.8 → 52.6 | 28.5 → 23.6 |

Re-indexing showed lower estimated cost on all four LPs. Lower BTRAN
varied by case. Upper FTRAN still took about four seconds of estimated
CPU time on ns1116954.


## Validation and packaging

The C++ reference was HiGHS 1.16.1 at ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da.
The Rust port base was 71c4b9fd2be7bb4a965ff8dea710170abe5579e7.
Cold tests used presolve off, one thread and the same columnwise LP
bytes and 1e-8 primal and dual tolerances. The benchmark driver used
Rust 1.90 and kept frame pointers. Solve timings were thread CPU time
with fixed per-case CPU affinity. The numerical oracle used one test
thread at default CPU affinity.

| HiGHS index width | Passed | Failed | Ignored |
|---:|---:|---:|---:|
| 32-bit | 132 | 0 | 4 |
| 64-bit | 132 | 0 | 4 |

The combined ZIP contains the two application-ready Git patches, this
log, and the plan. The LP-IP-craft patch carries its original published
dependency pin. Its README describes how to use the patched Rust checkout.
