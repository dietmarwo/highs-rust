# highs-rust performance plan for 60 iterations

9 December 2026

Start from the combined LP-IP-craft and highs-rust patch, including trial
30's upper BTRAN slices and 16-entry re-index scan. The latest cold medians
are 1.058× C++ for dual simplex and 1.128× for primal simplex. The
follow-up samples put upper FTRAN at 23–54% of solve CPU on three cases.
The warm node-LP gap needs a separate measurement using retained bases.

## Trial matrix

Each iteration changes one implementation or measures a specified
combination. The comparisons use the existing combined patch as control.
All experiments preserve pivot traversal and floating-point operation
order. The re-index cutoff, NaN handling and index order follow the
existing port.

| Upper FTRAN | Vector re-indexing | Primal basis solves |
|---|---|---|
| 01. Slice and zip sparse scatter rows | 21. Four-entry mask | 41. Zip lower BTRAN row slices |
| 02. Zip scatter with a local RHS borrow | 22. Eight-entry mask | 42. Stage two lower BTRAN updates |
| 03. Stage two ordered scatter updates | 23. Twelve-entry mask | 43. Stage four lower BTRAN updates |
| 04. Stage four ordered scatter updates | 24. Twenty-four-entry mask | 44. Specialize short lower BTRAN rows |
| 05. Fast path for rows of length 0–2 | 25. Thirty-two-entry mask | 45. Reverse-enumerate lower BTRAN pivots |
| 06. Reverse-enumerate pivot positions | 26. Sixty-four-entry mask | 46. Zip lower BTRAN pivots and offset windows |
| 07. Zip pivot rows with diagonals | 27. Scalar value scan with local count | 47. Stage two upper BTRAN updates |
| 08. Zip pivots with diagonals and offsets | 28. Scalar scan with an output iterator | 48. Stage four upper BTRAN updates |
| 09. Borrow the pivot RHS slot once | 29. Branch-free destination count | 49. Specialize short upper BTRAN rows |
| 10. Separate the removed-pivot exit | 30. Sixteen-entry mask with an output iterator | 50. Zip upper BTRAN pivots and diagonals |
| 11. Pre-slice hyper-sparse end offsets | 31. Sixteen-entry integer zero test | 51. Zip upper BTRAN pivots and offset pairs |
| 12. Cache the current DFS column end | 32. Thirty-two-entry integer zero test | 52. Reuse upper BTRAN pivot RHS slot |
| 13. Reuse the visited-marker reference | 33. Eight-entry integer zero test | 53. Zip Forrest–Tomlin backward update rows |
| 14. Read DFS frames in pairs | 34. Extract set bits in pairs | 54. Reuse Forrest–Tomlin RHS slots |
| 15. Reverse-iterate the completed hyper-sparse list | 35. Extract set bits in groups of four | 55. Reverse-enumerate Forrest–Tomlin pivots |
| 16. Zip hyper-sparse row updates | 36. Separate low and high masks in a 16-entry block | 56. Zip Forrest–Tomlin pivot offsets |
| 17. Cache DFS end and reuse marker | 37. Use an eight-entry tail before the scalar tail | 57. Combine lower BTRAN slices and FT slots |
| 18. Cache offsets and reverse-iterate list | 38. Use mask popcount to reserve each output prefix | 58. Combine upper offset iteration and FT slots |
| 19. Zip sparse rows and cache hyper-sparse DFS ends | 39. Unroll the scalar scan four values at a time | 59. Combine lower and upper offset iteration |
| 20. Combine sparse pivot and hyper-sparse scatter changes | 40. Distinguish all-zero and full blocks | 60. Combine lower slices and upper short rows |

## Screening and confirmation

1. Generate three experimental binaries. Each pairs its 20 source
   alternatives with the control in the same binary. Use alternating
   execution order on pinned, serial LP solves. Since experimental
   dispatch changes the generated executable, use these timings to
   shortlist candidates.
2. Screen FTRAN on representative dual LPs, re-indexing on dual and
   primal LPs, and backward basis solves on primal LPs. Record every
   model, count, timing and comparison. Include models with different
   matrix sizes and shares of hyper-sparse work. A material screen
   regression means more than 3% and 1 ms slower for a case.
3. Advance the strongest candidates based on median model times, summed
   time and reproducibility. Build them as ordinary release binaries
   without experimental dispatch. Use cold dual, primal, and unseen LPs
   for confirmation. Require useful replicated benefit, stable results
   on the other simplex strategy and no reproducible material loss.
4. Compare the resulting build to both trial 30 and pinned C++ HiGHS
   1.16.1. Replay deterministic LP bound and objective edits in a
   persistent solver instance to measure warm solves. Record pivot counts
   and separate solve CPU from modification and initial solve time.
5. Require matching status, pivots, objective bits and solution
   fingerprints for paired cold runs. Require equivalent warm outputs
   and verify kept changes with pinned C++ differential tests in both
   index widths. Compare the complete combined patch against both GitHub
   bases before delivering it with the plan and execution log.

The warm replay probes solver basis reuse. The native LP-IP-craft
branch-and-bound harness remains a separate test of node scheduling,
tableau queries, and end-to-end search. Presolve and pivot-rule changes
are outside these three kernel experiments.
