//! Stage 8e mutation check: edge programs for the basis and analysis API,
//! the IIS and multi-objective optimisation that the generator and the
//! edges of `highs_analysis.rs` do not draw, or draw without asserting what
//! happens to them (see `tools/mutants.py`, P8-M600 on). Programs are built
//! on the port's shadow as the other edges are; some operations are also
//! asserted to be kept or rejected.

use super::highs_object::{check_prog_in, enc_arr_d, enc_arr_i, enc_lp, enc_objective, enc_solution, ensure_header, report_gen, G8, REJECTIONS};
use highs_oracle::ffi5::Prog;
use highs_oracle::Tally;
use highs_rust::lp_data::hconst::HighsVarType;
use highs_rust::lp_data::highs_lp::HighsLp;
use highs_rust::lp_data::hstruct::{HighsLinearObjective, HighsSolution};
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

/// The operation must be kept.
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

fn run_kept(g8: &mut G8, what: &str) {
    kept(g8, what, |p| {
        p.i(72);
    });
}

fn get_iis_kept(g8: &mut G8, what: &str) {
    kept(g8, what, |p| {
        p.i(134);
    });
}

fn add_col(g8: &mut G8, cost: f64, lower: f64, upper: f64) {
    kept(g8, "addCol", |p| {
        p.i(82).d(cost).d(lower).d(upper).i(0);
        enc_arr_i(p, &None);
        enc_arr_d(p, &None);
    });
}

/// The options every program starts with (as in stage 8c).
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
    lp.a_matrix_.start_ = vec![0];
    for c in 0..nc {
        for (r, (a, _, _)) in rows.iter().enumerate() {
            if a[c] != 0.0 {
                lp.a_matrix_.index_.push(r as HighsInt);
                lp.a_matrix_.value_.push(a[c]);
            }
        }
        lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
    }
    for (_, l, u) in rows {
        lp.row_lower_.push(*l);
        lp.row_upper_.push(*u);
    }
    lp.set_matrix_dimensions();
    lp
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

    // P8-M601: a column whose bounds are inconsistent by more than the
    // primal feasibility tolerance but less than twice it is not a trivial
    // IIS (light strategy: nothing more is tried).
    add("trivial: column bounds inconsistent by 1.5 tolerances", &|g8| {
        let lp = lp_from(&[0.0, 0.0], &[1.0, 0.0], &[1.0 - 1.5e-7, 1.0], &[(&[0.0, 1.0], 0.0, 1.0)]);
        pass_lp(g8, &lp);
        set_int(g8, "iis_strategy", 0);
        get_iis_kept(g8, "getIis (light)");
        set_int(g8, "iis_strategy", 8);
        pass_lp(g8, &lp);
        get_iis_kept(g8, "getIis (light, column priority)");
    });
    // P8-M639: an LP without rows and consistent bounds is validated
    // without a solve, for every strategy.
    add("getIis: no rows, deeper strategies", &|g8| {
        let lp = lp_from(&[1.0, -1.0], &[0.0, -1.0], &[1.0, 2.0], &[]);
        for strategy in [4, 2, 6, 12] {
            pass_lp(g8, &lp);
            set_int(g8, "iis_strategy", strategy);
            get_iis_kept(g8, "getIis without rows");
        }
    });
    // P8-M637: the IIS LP is solved by lpOk with the caller's options; an
    // infinite_bound below its column bound makes it feasible there, so
    // lpOk fails: the IIS is invalidated, its status unknown, and a warning.
    add("lpOk fails: infinite_bound below an IIS bound", &|g8| {
        let lp = lp_from(&[0.0, 1.0], &[0.0, 0.0], &[1e16, 1.0], &[(&[1.0, 0.0], 1e17, INF), (&[0.0, 1.0], 0.0, 1.0)]);
        pass_lp(g8, &lp);
        set_double(g8, "infinite_bound", 1e15);
        set_int(g8, "iis_strategy", 0);
        get_iis_kept(g8, "getIis: the row value bounds find the row");
        get_iis_kept(g8, "getIis again (no valid IIS)");
    });
    // P8-M665: the elastic columns are unbounded above: a column bound
    // violated by more than 1e10 is still relaxed (feasibility relaxation
    // with elastic columns only).
    add("feasibilityRelaxation: a violation above 1e10", &|g8| {
        let lp = lp_from(&[1.0, 0.0], &[2e10, 0.0], &[3e10, 1.0], &[(&[1.0, 0.0], -INF, 0.0), (&[0.0, 1.0], 0.0, 1.0)]);
        pass_lp(g8, &lp);
        kept(g8, "feasibilityRelaxation", |p| {
            p.i(131).d(1.0).d(1.0).d(-1.0);
            enc_arr_d(p, &None);
            enc_arr_d(p, &None);
            enc_arr_d(p, &None);
        });
    });
    // P8-M679: getFixedLp fixes a semi-continuous column only if its value
    // is nearer zero than its lower bound: values between half the lower
    // bound and the lower bound are not fixed.
    add("getFixedLp: semi-continuous value between l/2 and l", &|g8| {
        let mut lp = lp_from(&[1.0, 1.0, 1.0], &[2.0, 0.0, 4.0], &[5.0, 3.0, 9.0], &[(&[1.0, 1.0, 1.0], -INF, 20.0)]);
        lp.integrality_ = vec![HighsVarType::SemiContinuous, HighsVarType::Integer, HighsVarType::SemiContinuous];
        pass_lp(g8, &lp);
        for v in [[1.5, 1.0, 1.0], [0.9, 2.0, 2.0], [1.0, 2.0, 3.9], [2.5, 2.0, 0.0]] {
            let sol = HighsSolution { value_valid: true, dual_valid: false, col_value: v.to_vec(), col_dual: Vec::new(), row_value: Vec::new(), row_dual: Vec::new() };
            kept(g8, "setSolution", |p| {
                p.i(47);
                enc_solution(p, &sol);
            });
            kept(g8, "getFixedLp", |p| {
                p.i(125);
            });
        }
    });
    // P8-M704: getKappa with a row-wise incumbent whose basic columns lie
    // past the row starts: rejected for the port's note.
    add("getKappa with a row-wise matrix", &|g8| {
        let lp = lp_from(&[0.0, 0.0, -1.0], &[0.0, 0.0, 0.0], &[10.0, 10.0, 10.0], &[(&[1.0, 1.0, 1.0], -INF, 5.0)]);
        pass_lp(g8, &lp);
        run_kept(g8, "run: column 2 basic");
        kept(g8, "ensureRowwise", |p| {
            p.i(71).i(3);
        });
        rejected(g8, "getKappa", "getKappa reads the matrix outside its arrays", |p| {
            p.i(143).i(0).i(0);
        });
    });
    // P8-M709: H71. putIterate, a new column, getIterate: rejected for the
    // port's note.
    add("getIterate after a new column (H71)", &|g8| {
        let lp = lp_from(&[1.0, -1.0], &[0.0, 0.0], &[4.0, 3.0], &[(&[1.0, 1.0], 1.0, 5.0)]);
        pass_lp(g8, &lp);
        run_kept(g8, "run");
        kept(g8, "putIterate", |p| {
            p.i(144);
        });
        add_col(g8, 1.0, 0.0, 1.0);
        run_kept(g8, "run with the new column");
        rejected(g8, "getIterate", "getIterate restores a simplex iterate of an LP of other dimensions", |p| {
            p.i(145);
        });
    });
    // P8-M710: crossover refuses a MIP before its stub (kept, an error).
    add("crossover of a MIP", &|g8| {
        let mut lp = lp_from(&[1.0, -1.0], &[0.0, 0.0], &[4.0, 3.0], &[(&[1.0, 1.0], 1.0, 5.0)]);
        lp.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous];
        pass_lp(g8, &lp);
        let sol = HighsSolution { value_valid: true, dual_valid: false, col_value: vec![1.0, 0.0], col_dual: Vec::new(), row_value: vec![1.0], row_dual: Vec::new() };
        kept(g8, "crossover (MIP)", |p| {
            p.i(146);
            enc_solution(p, &sol);
        });
    });
    // P8-M711: passModel clears the ray records, so the rays of a model
    // that has not been solved are read (kept, no ray).
    add("rays after passModel", &|g8| {
        let lp = lp_from(&[1.0, -1.0], &[0.0, 0.0], &[4.0, 3.0], &[(&[1.0, 1.0], 1.0, 5.0)]);
        pass_lp(g8, &lp);
        for op in [126, 129] {
            kept(g8, "ray (no vector)", |p| {
                p.i(op).i(0).i(0);
            });
        }
    });
    // P8-M713: a basis on which the kappa estimate takes all five passes
    // (seven free columns, all basic; no scaling).
    add("getKappa: five passes of the estimate", &|g8| {
        let b: [[f64; 7]; 7] = [
            [-0.01, -0.34, -1.49, 0.3, 0.13, 0.38, -1.3],
            [-0.61, 0.23, 1.46, -0.44, -1.56, 0.31, 0.41],
            [-0.05, -1.39, -0.6, -0.84, 0.41, -1.39, -0.26],
            [0.91, -1.63, 0.36, -1.5, -0.6, -0.33, -0.19],
            [-0.91, 0.48, -1.79, 0.45, 0.08, -1.77, -2.7],
            [-0.11, 0.06, 0.65, -0.81, 0.15, 0.46, 0.51],
            [0.6, 0.1, -1.1, -0.93, 0.57, -0.4, -1.21],
        ];
        let rows: Vec<(&[f64], f64, f64)> = b.iter().map(|r| (&r[..], 1.0, 1.0)).collect();
        let lp = lp_from(&[0.0; 7], &[-INF; 7], &[INF; 7], &rows);
        set_int(g8, "simplex_scale_strategy", 0);
        pass_lp(g8, &lp);
        run_kept(g8, "run: all columns basic");
        for (exact, report) in [(false, false), (true, false), (true, true)] {
            kept(g8, "getKappa", |p| {
                p.i(143).i(exact as i64).i(report as i64);
            });
        }
    });
    // P8-M712: getKappa after a basis solve has pointed the NLA at the
    // incumbent, on a scaled LP, before and after model changes that keep
    // the invert.
    add("getKappa: the NLA's LP, scaled", &|g8| {
        let lp = lp_from(
            &[1.0, 2.0, -1.0],
            &[0.0, 0.0, 0.0],
            &[INF, 50.0, 4.0],
            &[(&[1000.0, 0.002, 3.0], 1.0, INF), (&[0.5, 400.0, 0.01], -INF, 900.0), (&[2.0, 0.0, 700.0], -INF, 800.0)],
        );
        pass_lp(g8, &lp);
        run_kept(g8, "run");
        kept(g8, "getBasisSolve", |p| {
            p.i(139);
            enc_arr_d(p, &Some(vec![1.0, -2.0, 0.5]));
            p.i(1).i(3).i(0).i(0).i(0);
        });
        for exact in [false, true] {
            kept(g8, "getKappa", |p| {
                p.i(143).i(exact as i64).i(0);
            });
        }
        kept(g8, "changeColCost", |p| {
            p.i(94).i(0).d(5.0);
        });
        for exact in [false, true] {
            kept(g8, "getKappa after a cost change", |p| {
                p.i(143).i(exact as i64).i(0);
            });
        }
        add_col(g8, 1.0, 0.0, 1.0);
        for exact in [false, true] {
            g8.op(|p| {
                p.i(143).i(exact as i64).i(0);
            });
        }
    });
    // P8-M763: lexicographic maximisation with a negative optimum and only
    // a relative tolerance.
    add("lexicographic: negative maximum, relative tolerance", &|g8| {
        let lp = lp_from(&[0.0, 0.0], &[0.0, 0.0], &[1.0, 1.0], &[(&[1.0, 1.0], -INF, 1.5)]);
        pass_lp(g8, &lp);
        set_bool(g8, "blend_multi_objectives", false);
        let objectives = [
            HighsLinearObjective { weight: -1.0, offset: -5.0, coefficients: vec![0.0, 1.0], abs_tolerance: -1.0, rel_tolerance: 0.1, priority: 1 },
            HighsLinearObjective { weight: 1.0, offset: 0.0, coefficients: vec![-1.0, 2.0], abs_tolerance: -1.0, rel_tolerance: -1.0, priority: 0 },
        ];
        for obj in &objectives {
            kept(g8, "addLinearObjective", |p| {
                p.i(35);
                enc_objective(p, obj);
                p.i(-1);
            });
        }
        run_kept(g8, "run");
    });
    out
}

#[test]
fn highs_analysis_mutant_edges_match() {
    ensure_header();
    let mut t = Tally::default();
    for (case, (name, p, dir)) in programs().into_iter().enumerate() {
        check_prog_in(name, case as u64, &p, dir);
        t.cases += 1;
    }
    report_gen(&t, "Highs analysis mutant edges");
}
