//! Stage 8c mutation check: edge programs for `Highs::run` that the
//! generator and the edges of `highs_run.rs` do not draw, or draw without
//! asserting what happens to them (see `tools/mutants.py`, P8-M244 on).
//! Runs are built on the port's shadow as the other edges are, and most are
//! also checked for being kept or rejected: a run that ends in a stub (the
//! presolve component, the MIP or QP solver) is rejected, so a mutant that
//! sends a run to a stub, or away from one, changes which runs are compared.

use super::highs_object::{check_prog_in, diag_hessian, enc_lp, enc_model, enc_solution, ensure_header, report_gen, G8, REJECTIONS};
use highs_oracle::ffi5::Prog;
use highs_oracle::Tally;
use highs_rust::lp_data::hconst::{HighsVarType, ObjSense};
use highs_rust::lp_data::highs_lp::HighsLp;
use highs_rust::lp_data::hstruct::HighsSolution;
use highs_rust::model::highs_model::HighsModel;
use highs_rust::util::highs_int::HighsInt;

const INF: f64 = f64::INFINITY;

/// Rejections so far whose reason contains `note`.
fn rejections(note: &str) -> u64 {
    REJECTIONS.with(|c| c.borrow().iter().filter(|(k, _)| k.contains(note)).map(|(_, v)| *v).sum())
}

/// The operation must be rejected, for a reason containing `note`.
fn rejected(g8: &mut G8, what: &str, note: &str, f: impl FnOnce(&mut Prog)) {
    let before = rejections(note);
    assert!(!g8.op(f), "{what}: the operation must be rejected (\"{note}\")");
    if rejections(note) != before + 1 {
        let all: Vec<String> = REJECTIONS.with(|c| c.borrow().keys().cloned().collect());
        panic!("{what}: rejected for another reason than \"{note}\" (rejections so far: {all:?})");
    }
}

/// The operation must be kept (it reaches no stub).
fn kept(g8: &mut G8, what: &str, f: impl FnOnce(&mut Prog)) {
    assert!(g8.op(f), "{what}: the operation must be kept");
}

fn set_bool(g8: &mut G8, name: &str, v: bool) {
    kept(g8, name, |p| {
        p.i(6).s(name.as_bytes()).i(v as i64);
    });
}

fn set_int(g8: &mut G8, name: &str, v: i64) {
    kept(g8, name, |p| {
        p.i(7).s(name.as_bytes()).i(v);
    });
}

fn set_double(g8: &mut G8, name: &str, v: f64) {
    kept(g8, name, |p| {
        p.i(8).s(name.as_bytes()).d(v);
    });
}

fn set_string(g8: &mut G8, name: &str, v: &str) {
    kept(g8, name, |p| {
        p.i(9).s(name.as_bytes()).s(v.as_bytes());
    });
}

fn pass_lp(g8: &mut G8, lp: &HighsLp) {
    kept(g8, "passModel(lp)", |p| {
        p.i(27);
        enc_lp(p, lp);
    });
}

fn pass_model(g8: &mut G8, m: &HighsModel) {
    kept(g8, "passModel", |p| {
        p.i(26);
        enc_model(p, m);
    });
}

fn run_kept(g8: &mut G8, what: &str) {
    kept(g8, what, |p| {
        p.i(72);
    });
}

fn run_rejected(g8: &mut G8, what: &str, note: &str) {
    rejected(g8, what, note, |p| {
        p.i(72);
    });
}

fn simple(g8: &mut G8, what: &str, code: i64) {
    kept(g8, what, |p| {
        p.i(code);
    });
}

/// The options every run program starts with (`highs_run::prologue`).
fn prologue(g8: &mut G8) {
    set_bool(g8, "timeless_log", true);
    set_int(g8, "threads", 1);
    set_string(g8, "presolve", "off");
    g8.run_domain = true;
}

fn lp_from(cost: &[f64], cl: &[f64], cu: &[f64], rows: &[(&[f64], f64, f64)]) -> HighsLp {
    let nc = cost.len();
    let mut lp = HighsLp::new();
    lp.num_col_ = nc as HighsInt;
    lp.num_row_ = rows.len() as HighsInt;
    lp.col_cost_ = cost.to_vec();
    lp.col_lower_ = cl.to_vec();
    lp.col_upper_ = cu.to_vec();
    let mut start = vec![0];
    for c in 0..nc {
        for (r, (a, _, _)) in rows.iter().enumerate() {
            if a[c] != 0.0 {
                lp.a_matrix_.index_.push(r as HighsInt);
                lp.a_matrix_.value_.push(a[c]);
            }
        }
        start.push(lp.a_matrix_.index_.len() as HighsInt);
    }
    lp.a_matrix_.start_ = start;
    for (_, lo, up) in rows {
        lp.row_lower_.push(*lo);
        lp.row_upper_.push(*up);
    }
    lp.set_matrix_dimensions();
    lp
}

/// A small feasible LP with a unique optimum (3 columns, 2 rows).
fn edge_lp() -> HighsLp {
    lp_from(
        &[1.0, -2.0, 0.5],
        &[0.0, -1.0, 0.0],
        &[INF, 4.0, 1.0],
        &[(&[1.0, 1.0, 0.0], -INF, 4.0), (&[2.0, -1.0, 1.0], 1.0, 1.0)],
    )
}

/// A larger feasible LP needing several iterations, with a 0.5 entry.
fn edge_lp_iter() -> HighsLp {
    lp_from(
        &[-1.0, -2.0, -3.0, -1.0, 2.0],
        &[0.0, 0.0, 0.0, 0.0, -1.0],
        &[4.0, 3.0, 2.0, INF, 1.0],
        &[
            (&[1.0, 1.0, 1.0, 1.0, 0.0], -INF, 6.0),
            (&[1.0, -1.0, 2.0, 0.0, 0.5], -2.0, 5.0),
            (&[0.0, 2.0, 1.0, 1.0, -1.0], 1.0, 7.0),
            (&[3.0, 0.0, 0.0, 1.0, 1.0], 0.0, 9.0),
        ],
    )
}

fn programs() -> Vec<(&'static str, Prog, String)> {
    let mut out = Vec::new();
    let mut add = |name: &'static str, f: &dyn Fn(&mut G8)| {
        let mut g8 = G8::new();
        prologue(&mut g8);
        f(&mut g8);
        let (p, dir) = g8.finish();
        out.push((name, p, dir));
    };

    // P8-M249, P8-M250: model_.assess fails (an error) or changes the model
    // (a warning) with user scaling on: run returns an error and undoes the
    // scaling first.
    add("assess failing with user scaling", &|g8| {
        pass_lp(g8, &edge_lp_iter());
        set_int(g8, "user_objective_scale", 1);
        set_int(g8, "user_bound_scale", 2);
        set_double(g8, "large_matrix_value", 2.5);
        run_kept(g8, "assess error");
        set_double(g8, "large_matrix_value", 1e15);
        set_double(g8, "small_matrix_value", 0.6);
        run_kept(g8, "assess warning");
        run_kept(g8, "after the warning");
        set_double(g8, "small_matrix_value", 1e-9);
        set_int(g8, "user_objective_scale", 0);
        set_int(g8, "user_bound_scale", 0);
        pass_lp(g8, &edge_lp_iter());
        set_double(g8, "small_matrix_value", 0.6);
        run_kept(g8, "assess warning without scaling");
    });

    // Runs that must reach no stub, and runs that must end in one.
    // P8-M274 (non-convex QP), P8-M276 (MIP relaxation), P8-M286
    // (unconstrained LP with presolve on), P8-M303, P8-M304 (presolve's
    // time limit).
    add("runs kept and rejected", &|g8| {
        let neg = HighsModel { lp_: edge_lp(), hessian_: {
            let mut h = diag_hessian(3);
            h.value_ = vec![-2.0; 3];
            h
        } };
        pass_model(g8, &neg);
        run_kept(g8, "non-convex QP");
        let qp = HighsModel { lp_: edge_lp(), hessian_: diag_hessian(3) };
        pass_model(g8, &qp);
        run_rejected(g8, "convex QP", "solveQpAsm");
        let mut mip = edge_lp_iter();
        mip.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous, HighsVarType::Integer, HighsVarType::Continuous, HighsVarType::Continuous];
        pass_lp(g8, &mip);
        run_rejected(g8, "MIP", "HighsMipSolver");
        set_bool(g8, "solve_relaxation", true);
        run_kept(g8, "MIP relaxation");
        set_bool(g8, "solve_relaxation", false);
        // Presolve on
        set_string(g8, "presolve", "on");
        let unconstrained = lp_from(&[1.0, -1.0, 0.0], &[0.0, -2.0, -INF], &[3.0, 5.0, INF], &[]);
        pass_lp(g8, &unconstrained);
        run_kept(g8, "unconstrained LP with presolve");
        let with_rows_no_nz = lp_from(&[1.0, -1.0], &[0.0, -2.0], &[3.0, 5.0], &[(&[0.0, 0.0], -1.0, 1.0)]);
        pass_lp(g8, &with_rows_no_nz);
        run_kept(g8, "rows without entries with presolve");
        pass_lp(g8, &edge_lp());
        run_rejected(g8, "LP with presolve", "PresolveComponent");
        set_double(g8, "time_limit", 1e-300);
        simple(g8, "clearSolver", 3);
        run_kept(g8, "presolve times out");
        kept(g8, "presolve() times out", |p| {
            p.i(73);
        });
        set_double(g8, "time_limit", 0.0);
        simple(g8, "clearSolver", 3);
        run_rejected(g8, "no time limit", "PresolveComponent");
        rejected(g8, "presolve() without a time limit", "PresolveComponent", |p| {
            p.i(73);
        });
        set_double(g8, "time_limit", INF);
        set_string(g8, "presolve", "off");
    });
    // P8-M333, P8-M334, P8-M336: callback types stopped, and setCallback
    // clearing the active types, each followed by a run that would call
    // the stopped or cleared type.
    add("callbacks stopped and cleared before a run", &|g8| {
        let cb = |g8: &mut G8, kind: i64| {
            kept(g8, "setCallback", |p| {
                p.i(74).i(kind).i(-1).i(0);
            });
        };
        let start_stop = |g8: &mut G8, code: i64, t: i64| {
            kept(g8, "start/stopCallback", |p| {
                p.i(code).i(t);
            });
        };
        pass_lp(g8, &edge_lp_iter());
        cb(g8, 1);
        start_stop(g8, 75, 1);
        start_stop(g8, 76, 0);
        start_stop(g8, 77, 1);
        start_stop(g8, 78, 0);
        simple(g8, "clearSolver", 3);
        run_kept(g8, "after both are stopped");
        start_stop(g8, 75, 1);
        start_stop(g8, 75, 0);
        cb(g8, 1);
        simple(g8, "clearSolver", 3);
        run_kept(g8, "after setCallback cleared them");
        start_stop(g8, 76, 1);
        simple(g8, "clearSolver", 3);
        run_kept(g8, "interrupt callback only");
    });
    // P8-M341: postsolve after presolve() has timed out goes on to its
    // checks (here the size of the primal solution fails).
    add("postsolve after a presolve timeout", &|g8| {
        pass_lp(g8, &edge_lp());
        set_double(g8, "time_limit", 1e-300);
        kept(g8, "presolve() times out", |p| {
            p.i(73);
        });
        set_double(g8, "time_limit", INF);
        let s = HighsSolution { col_value: vec![1.0], ..HighsSolution::default() };
        kept(g8, "postsolve", |p| {
            p.i(80).i(0);
            enc_solution(p, &s);
        });
    });
    // P8-M360, P8-M361: hot starts from a solution (basisForSolution): the
    // primal tolerance differs from the dual one and decides whether a value
    // is at a bound; a column whose bounds are closer than the tolerance is
    // at its lower bound first.
    add("basis from a solution: tolerance and bound order", &|g8| {
        let narrow = lp_from(
            &[1.0, -1.0, 0.5],
            &[0.0, 0.0, -1.0],
            &[1e-8, 4.0, 3.0],
            &[(&[1.0, 1.0, 1.0], -INF, 4.0), (&[2.0, -1.0, 1.0], -2.0, 1.0)],
        );
        for lp in [narrow, edge_lp_iter()] {
            pass_lp(g8, &lp);
            run_kept(g8, "solve");
            let mut s = g8.h().get_solution().clone();
            for v in s.col_value.iter_mut() {
                *v += 1e-5;
            }
            for tol in [1e-7, 1e-3] {
                set_double(g8, "primal_feasibility_tolerance", tol);
                simple(g8, "clearSolver", 3);
                kept(g8, "setSolution", |p| {
                    p.i(47);
                    enc_solution(p, &s);
                });
                set_int(g8, "simplex_iteration_limit", 0);
                run_kept(g8, "hot start without iterations");
                set_int(g8, "simplex_iteration_limit", HighsInt::MAX as i64);
                simple(g8, "clearSolver", 3);
                kept(g8, "setSolution", |p| {
                    p.i(47);
                    enc_solution(p, &s);
                });
                run_kept(g8, "hot start");
            }
            set_double(g8, "primal_feasibility_tolerance", 1e-7);
        }
    });

    // P8-M366: an infinite cost on an integer column with a fractional
    // lower bound fixes it at the rounded bound.
    add("infinite cost on an integer column at its lower bound", &|g8| {
        set_bool(g8, "solve_relaxation", true);
        let mut mip = edge_lp();
        mip.col_cost_[2] = INF;
        mip.col_lower_[2] = 0.25;
        mip.col_upper_[2] = 3.0;
        mip.integrality_ = vec![HighsVarType::Continuous, HighsVarType::Continuous, HighsVarType::Integer];
        pass_lp(g8, &mip);
        run_kept(g8, "minimise");
        mip.sense_ = ObjSense::Maximize;
        mip.col_cost_[2] = -INF;
        pass_lp(g8, &mip);
        run_kept(g8, "maximise");
    });
    // P8-M386, P8-M387, P8-M389: inconsistent bounds between the dual and
    // the (larger) primal feasibility tolerance; more than ten small ones;
    // a relaxed semi-continuous column whose bounds become inconsistent (not
    // assessed there).
    add("inconsistent bounds: tolerance, count, semi-variables", &|g8| {
        let mut lp = edge_lp();
        lp.col_lower_[2] = 1.0;
        lp.col_upper_[2] = 1.0 - 1e-5;
        pass_lp(g8, &lp);
        run_kept(g8, "default tolerance: infeasible");
        set_double(g8, "primal_feasibility_tolerance", 1e-3);
        run_kept(g8, "larger tolerance: rectified");
        set_double(g8, "primal_feasibility_tolerance", 1e-7);
        let n = 12;
        let cost = vec![1.0; n];
        let lower: Vec<f64> = (0..n).map(|k| 1.0 + k as f64).collect();
        let upper: Vec<f64> = lower.iter().map(|l| l - 1e-9).collect();
        let row = vec![1.0; n];
        let many = lp_from(&cost, &lower, &upper, &[(&row[..], -INF, 1000.0)]);
        pass_lp(g8, &many);
        run_kept(g8, "twelve small inconsistencies");
        let bad: Vec<f64> = lower.iter().map(|l| l - 1.0).collect();
        let many_bad = lp_from(&cost, &lower, &bad, &[(&row[..], -INF, 1000.0)]);
        pass_lp(g8, &many_bad);
        run_kept(g8, "twelve large inconsistencies");
        let mut semi = edge_lp();
        semi.col_lower_[2] = 3.0;
        semi.col_upper_[2] = -1.0;
        semi.integrality_ = vec![HighsVarType::Continuous, HighsVarType::Continuous, HighsVarType::SemiContinuous];
        set_bool(g8, "solve_relaxation", true);
        pass_lp(g8, &semi);
        run_kept(g8, "relaxed semi-variable with inconsistent bounds");
        set_bool(g8, "solve_relaxation", false);
    });
    // P8-M393: H65. User scaling makes every Hessian value small, the
    // run's assessment removes them and fails; the next run reads past the
    // Hessian's values in okHessianDiagonal: rejected for the H65 note.
    add("H65: Hessian value removed by a failed scaled run", &|g8| {
        let mut h = diag_hessian(3);
        h.value_ = vec![1e-3; 3];
        let qp = HighsModel { lp_: edge_lp(), hessian_: h };
        pass_model(g8, &qp);
        set_int(g8, "user_bound_scale", 20);
        run_kept(g8, "scaled run: the assessment removes a value");
        set_int(g8, "user_bound_scale", 0);
        run_rejected(g8, "next run", "H65");
    });
    out
}

#[test]
fn highs_run_mutant_edges_match() {
    ensure_header();
    let mut t = Tally::default();
    for (case, (name, p, dir)) in programs().into_iter().enumerate() {
        check_prog_in(name, case as u64, &p, dir);
        t.cases += 1;
    }
    report_gen(&t, "Highs run mutant edges");
}
