//! Stage 8a: edge programs added for the mutation check of `HighsSolve.cpp`
//! (`tools/mutants.py`, P8-M1 onwards). The programs are compared as in
//! `lp_solver.rs`.

use super::lp_solver::LEdge;
use super::*;

/// The edges for the stage 8a mutants.
#[test]
fn solve_lp_mutant_edges_match() {
    let inf = f64::INFINITY;
    let mut t = Tally::default();
    let mut case = 2000;
    // 1. solveUnconstrainedLp with costs whose dual equals the dual
    //    feasibility tolerance (+ and -), on every kind of column: a dual
    //    at the tolerance is "sufficiently positive" (P8-M21), and a dual
    //    infeasibility equal to the tolerance is not counted (P8-M24). With
    //    the default tolerance (1e-7) and with 1e-5 set; minimizing and
    //    maximizing; both overloads.
    for tol in [None, Some(1e-5)] {
        let d = tol.unwrap_or(f64::from_bits(0x3e7ad7f29abcaf48));
        let bounds: [(f64, f64); 5] = [(0.0, inf), (-inf, 4.0), (-inf, inf), (0.0, 5.0), (-1.0, 1.0)];
        for maximize in [false, true] {
            for op in [16i64, 17] {
                for sign in [1.0, -1.0] {
                    // one column of each kind at a time, so that the model
                    // status shows each count
                    for &(l, u) in bounds.iter() {
                        let mut e = LEdge::new(1);
                        if let Some(v) = tol {
                            e.option_d(5, v);
                        }
                        let lp = lp_colwise(&[sign * d], &[l], &[u], &[], &[], &[0, 0], &[], &[], maximize, b"at tolerance");
                        e.load(&lp, true);
                        e.op(|one| {
                            one.i(op);
                        });
                        case += 1;
                        e.check(&mut t, case);
                    }
                }
            }
        }
    }
    report(&t, "solveLp mutant edges");
}
