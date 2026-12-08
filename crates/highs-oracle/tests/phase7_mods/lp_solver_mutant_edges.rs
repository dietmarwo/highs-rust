//! Stage 7f: edge programs added for the mutation check of the LP solver
//! object (`tools/mutants.py`, P7-M354 onwards). Each states the state it
//! reaches; the programs are compared as in `lp_solver.rs`.

use super::lp_solver::{badly_scaled_lp, small_lp, LEdge};
use super::*;

/// The edges for the stage 7f mutants.
#[test]
fn lp_simplex_mutant_edges_match() {
    let inf = f64::INFINITY;
    let mut t = Tally::default();
    let mut case = 1000;
    let mut next = || {
        case += 1;
        case
    };
    // 1. The unscaled LP solved directly (simplex_unscaled_solution_strategy
    //    2) reaches the objective bound for the first time with primal
    //    infeasibilities and no dual ones: solveLpSimplex does not solve
    //    again with the primal simplex (P7-M369). Found by a search on the
    //    port: badly scaled LPs, a bound below the optimal objective.
    {
        let mut g = Gen::new(0x6c70_6f62);
        let mut found = 0;
        let mut tried = 0;
        while found < 3 && tried < 2000 {
            tried += 1;
            let (n, m) = (4 + g.below(6) as usize, 3 + g.below(5) as usize);
            let lp = badly_scaled_lp(&mut g, n, m);
            // The optimal objective without a bound.
            let mut e = LEdge::new(0);
            e.option_f(0, 2);
            e.option_f(1, 2);
            e.load(&lp, false);
            e.lg.caps();
            if !e.lg.solve_with(true, true, 0) || e.lg.st.model_status != HighsModelStatus::Optimal {
                continue;
            }
            let objective = e.lg.st.info.objective_function_value;
            let bound = objective - pick(&mut g, &[0.5, 0.1, 0.01]) * objective.abs() - 1e-3;
            let set_up = |e: &mut LEdge| {
                e.option_f(0, 2);
                e.option_f(1, 2);
                e.option_d(27, bound);
            };
            let mut e = LEdge::new(1);
            set_up(&mut e);
            e.load(&lp, false);
            e.lg.caps();
            if !e.lg.solve_with(true, true, 0) {
                continue;
            }
            let st = &e.lg.st;
            if st.model_status != HighsModelStatus::ObjectiveBound || st.info.num_primal_infeasibilities <= 0 || !st.lp.scale_.has_scaling {
                continue;
            }
            found += 1;
            let mut e = LEdge::new(1);
            set_up(&mut e);
            e.load(&lp, false);
            e.solve();
            e.check(&mut t, next());
        }
        eprintln!("    edges for the objective bound of the direct strategy: {found} LPs found in {tried} tried");
        assert!(found > 0);
    }
    // 2. Ranging with a nonbasic free column of zero dual whose increasing
    //    primal ratio test finds a row and whose decreasing one does not
    //    (the basic logical has one infinite bound): the column enters the
    //    dual ratio test of that row, and getRangingData reads
    //    dxi_inc[-1] or dxi_dec[-1] (H54, P7-M426). The port rejects that
    //    ranging; with the note dropped, the program holds it.
    {
        let mut hits = 0;
        for (a2, rl, ru) in [(1.0, 0.0, inf), (1.0, -inf, 0.0), (-1.0, 0.0, inf), (-1.0, -inf, 0.0)] {
            let lp = small_lp(&[vec![1.0, a2]], &[1.0, 0.0], &[0.0, -inf], &[10.0, inf], &[rl], &[ru]);
            let mut e = LEdge::new(0);
            e.load(&lp, false);
            // A valid basis: x0 at its lower bound, the free x1 nonbasic at
            // zero, the logical basic (optimal).
            e.op(|one| {
                one.i(2).i(1).i(0).i(1).vi(&[0i64, 3]).vi(&[1i64]);
            });
            e.solve();
            let ranged = e.lg.op(|one| {
                one.i(7);
            });
            if !ranged && e.lg.last_notes.iter().any(|n| n.starts_with("H54")) {
                hits += 1;
            }
            e.check(&mut t, next());
        }
        eprintln!("    edges for H54: {hits} of 4 reach it");
    }
    // 3. A logical basis that is dual feasible for a dual feasibility
    //    tolerance of 4 but has a dual infeasibility of 3: the dual simplex
    //    is near-optimal without forced phase 2, so it reads dualInfeasCount
    //    before setting it (H47 in the solve frame of solveLpSimplex,
    //    P7-M425). The port rejects that solve; with the note dropped, the
    //    program holds it.
    {
        let mut hits = 0;
        // (In the second form the same LP is first solved with the default
        // tolerance, so that the dual solver of that solve leaves its
        // dualInfeasCount in the frame.)
        for (k, (cost, tol)) in [(-3.0, 4.0), (-1.5, 2.0), (-30.0, 100.0), (-3.0, 4.0), (-30.0, 100.0)].into_iter().enumerate() {
            let lp = small_lp(&[vec![1.0, 1.0]], &[cost, 0.5], &[0.0, 0.0], &[10.0, 10.0], &[1e-4], &[inf]);
            let mut e = LEdge::new(1);
            e.option(0, 1);
            if k >= 3 {
                e.load(&lp, false);
                e.solve();
            }
            e.option_d(5, tol);
            e.load(&lp, false);
            e.lg.caps();
            if !e.lg.solve_with(true, true, 0) && e.lg.last_notes.iter().any(|n| n.starts_with("H47")) {
                hits += 1;
            }
            e.check(&mut t, next());
        }
        eprintln!("    edges for H47 (dualInfeasCount): {hits} of 5 reach it");
    }
    report(&t, "LP solver object mutant edges");
}

/// Dual simplex states that the gate's programs reach too rarely since
/// stage 7e, found in the closing rerun of the stage 7d and 7e mutants.
/// First a maximization LP with a finite objective bound, which the bound
/// check takes with the sense (P7-M237).
#[test]
fn hekk_solve_rerun_mutant_edges_match() {
    let mut t = Tally::default();
    let log = Rc::new(RefCell::new(Vec::new()));
    let opt = rust_options(&log, 0);
    let inf = f64::INFINITY;
    let mut case = 0;
    let mut lp = lp_of(
        &[vec![1.0, 2.0, 0.5], vec![1.0, -1.0, 1.0], vec![0.0, 3.0, 1.0]],
        &[1.0, 2.0, 1.0],
        &[0.0, 0.0, 0.0],
        &[inf, inf, 10.0],
        &[-inf, -inf, -inf],
        &[8.0, 5.0, 6.0],
    );
    lp.sense_ = ObjSense::Maximize;
    for bound in [-1000.0, -5.0, 0.5, 5.0, 1000.0] {
        for strategy in [1, 4] {
            let mut e = Edge::new(&opt);
            e.option(0, strategy);
            e.option_d(27, bound);
            e.load(&lp);
            e.solve(false, 0);
            e.check(&mut t, case, 2);
            case += 1;
        }
    }
    // PAMI on badly scaled narrow boxes: a major update meets numerical
    // trouble and rolls back its minor iterations, in a solve inside the
    // domain (P7-M260: the rollback restores the iteration count). The
    // LPs are those of a search on the port (most such solves stop on an
    // H48 cycle); only the three of 600 whose solve rolls back and is
    // accepted are compared.
    let mut g = Gen::new(0x7061_6d69);
    for seed in 0..474u64 {
        let (nc, nr) = (12 + g.below(40) as usize, 6 + g.below(24) as usize);
        let mut lp = HighsLp::default();
        lp.num_col_ = nc as HighsInt;
        lp.num_row_ = nr as HighsInt;
        lp.col_cost_ = (0..nc).map(|j| [-1.3, 0.7, -0.45, 2.1, -0.9][j % 5] + j as f64 * 0.013).collect();
        lp.col_lower_ = vec![0.0; nc];
        lp.col_upper_ = (0..nc).map(|j| 0.2 + (j % 3) as f64 * 0.05).collect();
        lp.row_lower_ = (0..nr).map(|i| if i % 2 == 0 { 2.0 + i as f64 * 0.13 } else { -f64::INFINITY }).collect();
        lp.row_upper_ = (0..nr).map(|i| if i % 2 == 0 { f64::INFINITY } else { 1.5 + i as f64 * 0.07 }).collect();
        lp.a_matrix_.start_ = vec![0];
        let dens = pick(&mut g, &[2usize, 3, 4]);
        for j in 0..nc {
            for i in 0..nr {
                if (i * 7 + j * 3) % 5 < dens {
                    lp.a_matrix_.index_.push(i as HighsInt);
                    let v = ((i * 13 + j * 5) % 11) as f64 * 0.17 - 0.6;
                    lp.a_matrix_.value_.push(v * pick(&mut g, &[1.0, 1e-5, 3e3, 1e-3, 7.0, 1e4, 1e-6]));
                }
            }
            lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
        }
        lp.model_name_ = b"rollback".to_vec();
        let edge = pick(&mut g, &[0i64, 1, 2, -1]);
        if ![113, 271, 473].contains(&seed) {
            continue;
        }
        let mut e = Edge::new(&opt);
        e.option(25, 0);
        e.option(21, 1);
        e.option(0, 3);
        e.option(1, edge);
        e.option(19, 8);
        e.option(20, 8);
        e.option(8, 400);
        e.option(9, 5);
        e.load(&lp);
        e.solve(false, 0);
        e.check(&mut t, case, 0);
        case += 1;
    }
    report(&t, "HEkk solve rerun mutant edges");
}
