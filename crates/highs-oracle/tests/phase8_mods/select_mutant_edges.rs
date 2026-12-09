//! Stage 8a mutation check: edge cases of the solver selection that the
//! other tests of this binary do not draw (see `tools/mutants.py`, P8-M*).

use super::*;

/// `selectSolverByHeuristic` on LPs that are dense only through their dense
/// rows: density at most 1e-2, at most 25 nonzeros per row, and more than
/// 1% of the rows longer than ten times the mean row length (P8-M63). The
/// LPs are stored column- and row-wise.
#[test]
fn solver_select_mutant_edges_match() {
    let inf = f64::INFINITY;
    let mut t = Tally::default();
    let mut cases = Vec::new();
    // n rows and columns: a diagonal, and `dense` rows of `len` entries.
    for (n, dense, len) in [(1000usize, 11usize, 100usize), (1000, 10, 100), (500, 6, 60), (2000, 21, 50)] {
        let mut a = vec![vec![0.0; n]; n];
        for (i, row) in a.iter_mut().enumerate() {
            row[i] = 1.0 + (i % 7) as f64;
        }
        for row in a.iter_mut().take(dense) {
            for v in row.iter_mut().take(len) {
                *v = 2.0;
            }
        }
        let lp = lp_from_rows(&a, vec![1.0; n], vec![0.0; n], vec![inf; n], vec![-inf; n], vec![1.0; n]);
        cases.push(FCase { lp: rowwise(&lp), strategies: ALL_STRATEGIES.to_vec(), features: true });
        cases.push(FCase { lp, strategies: ALL_STRATEGIES.to_vec(), features: true });
    }
    for (k, c) in cases.chunks(4).enumerate() {
        check_features("selectSolver mutant edges", k as u64, c);
        t.cases += c.len() as u64;
    }
    t.report("selectSolver mutant edges");
}
