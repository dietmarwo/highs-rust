"""Assign every HiGHS source file to a port phase and count lines (used for PLAN.md)."""
import os, re, sys, collections, fnmatch
src = sys.argv[1]  # upstream/HiGHS
rules = [  # (phase, glob relative to upstream/HiGHS) -- first match wins
 (1, ['highs/util/HighsInt.h','highs/util/HighsType.h','highs/util/HighsCDouble.h','highs/util/HighsHash.cpp','highs/util/HighsRandom.h','highs/util/HighsIntegers.h']),
 (1.5, ['highs/util/HighsHash.h']),  # split: helpers in phase 1, tables in phase 2
 (2, ['highs/util/HighsHashTree.h','highs/util/HSet.*','highs/util/HighsDisjointSets.h','highs/util/HighsDataStack.h','highs/util/HighsSplay.h','highs/util/HighsRbTree.h','highs/util/HighsSort.*','highs/util/HighsMatrixSlice.h','highs/util/HighsSparseVectorSum.h','highs/util/HighsLinearSumBounds.*','highs/util/HighsUndoStack.h','highs/util/HighsTimer.h','highs/util/stringutil.*','highs/util/HighsMemoryAllocation.h','highs/util/HighsComponent.h','highs/util/HighsUtils.*','highs/util/HighsAvailableMemory.*','highs/util/HighsDynamicLibrary.*','extern/pdqsort/*']),
 (3, ['highs/lp_data/HConst.h','highs/lp_data/HStruct.h','highs/lp_data/HighsStatus.*','highs/lp_data/HighsOptions.*','highs/lp_data/HighsInfo.*','highs/lp_data/HighsLp.*','highs/lp_data/HighsSolution.h','highs/lp_data/HighsCallbackStruct.h','highs/lp_data/HighsAnalysis.h','highs/lp_data/HighsRunData.*','highs/model/*','highs/util/HighsSparseMatrix.*','highs/util/HVector*','highs/util/HighsMatrixUtils.*','highs/io/HighsIO.*']),
 (4, ['highs/io/*','highs/util/HighsMatrixPic.*','extern/zstr/*']),
 (5, ['highs/lp_data/HighsLpUtils.*','highs/lp_data/HighsModelUtils.*','highs/lp_data/HighsSolution.cpp','highs/lp_data/HighsSolutionDebug.*','highs/lp_data/HighsDebug.*','highs/lp_data/HighsInfoDebug.*','highs/lp_data/HighsRanging.*']),
 (6, ['highs/util/HFactor*','highs/util/FactorTimer.h','highs/simplex/HSimplexNla*']),
 (7, ['highs/simplex/*']),
 (8, ['highs/Highs.h','highs/lp_data/*','highs/util/HighsSolverSelect*','highs/HighsExternal*','highs/parallel/*','app/*']),
 (9, ['highs/presolve/HighsSymmetry.*']),
 (9.1, ['highs/presolve/*']),
 (10, ['highs/ipm/ipx/*','highs/ipm/basiclu/*','highs/ipm/Ipx*']),
 (11, ['highs/mip/*']),
 (12, ['highs/qpsolver/*']),
 (13, ['highs/pdlp/*']),
 (14, ['highs/ipm/hipo/*','extern/amd/*','extern/metis/*','extern/qdldl/*','extern/rcm/*','extern/blas/*','extern/*.h','extern/*.cpp']),
 (15, ['highs/interfaces/*','extern/cli11/*']),
]
lines = collections.Counter(); files = collections.Counter(); unmatched = []
for top in ['highs', 'extern', 'app']:
    for dp, _, fs in os.walk(os.path.join(src, top)):
        for f in fs:
            if not f.endswith(('.h','.hpp','.cpp','.c','.cc','.hh')): continue
            rel = os.path.relpath(os.path.join(dp, f), src)
            if '/cuda/' in rel or 'extern/catch' in rel: continue
            n = sum(1 for _ in open(os.path.join(dp, f), errors='replace'))
            for ph, globs in rules:
                if any(fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(rel, g.rstrip('*') + '*/*') or rel.startswith(g.rstrip('*')) and g.endswith('/*') for g in globs):
                    lines[ph] += n; files[ph] += 1; break
            else:
                unmatched.append((rel, n))
for ph in sorted(lines): print(f"phase {ph}: {files[ph]:4d} files {lines[ph]:7d} lines")
print("unmatched:", unmatched[:30], sum(n for _, n in unmatched))
