//! Stage 8d mutation check: edge programs for the model changes that the
//! generator and the edges of `highs_changes.rs` do not draw, or draw
//! without asserting what happens to them (see `tools/mutants.py`, P8-M397
//! on). A null array that the original never reads is read by a port
//! mutant that drops the check, and the read is noted, so the operation is
//! asserted to be kept; a hazard the port notes is asserted to be rejected
//! with its note.

use super::highs_object::{check_prog_in, enc_arr_d, enc_arr_i, enc_lp, ensure_header, report_gen, G8, REJECTIONS};
use highs_oracle::ffi5::Prog;
use highs_oracle::Tally;
use highs_rust::lp_data::highs_lp::HighsLp;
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

fn set_int(g8: &mut G8, name: &str, v: i64) {
    kept(g8, name, |p| {
        p.i(7).s(name.as_bytes()).i(v);
    });
}

fn set_bool(g8: &mut G8, name: &str, v: bool) {
    kept(g8, name, |p| {
        p.i(6).s(name.as_bytes()).i(v as i64);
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

/// The options every change program starts with (`highs_changes::prologue8`).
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

/// The LP of the change edges (`highs_changes::edge_lp8`).
fn edge_lp() -> HighsLp {
    lp_from(
        &[-1.0, -2.0, -3.0, -1.0, 2.0],
        &[0.0, 0.0, 0.0, 0.0, -1.0],
        &[4.0, 3.0, 2.0, INF, 1.0],
        &[
            (&[1.0, 1.0, 1.0, 1.0, 0.0], -INF, 6.0),
            (&[1.0, -1.0, 2.0, 0.0, 1.0], -2.0, 5.0),
            (&[0.0, 2.0, 1.0, 1.0, -1.0], 1.0, 7.0),
            (&[3.0, 0.0, 0.0, 1.0, 1.0], 0.0, 9.0),
        ],
    )
}

/// A denser LP whose dual simplex takes several iterations.
fn dense_lp(n: usize) -> HighsLp {
    let cost: Vec<f64> = (0..n).map(|j| -1.0 - ((j * 7) % 5) as f64).collect();
    let rows: Vec<(Vec<f64>, f64, f64)> =
        (0..n).map(|i| ((0..n).map(|j| 1.0 + ((i * 3 + j * 5) % 7) as f64).collect(), -INF, 10.0 + i as f64)).collect();
    let r: Vec<(&[f64], f64, f64)> = rows.iter().map(|(a, l, u)| (&a[..], *l, *u)).collect();
    lp_from(&cost, &vec![0.0; n], &vec![INF; n], &r)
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

    // P8-M404, P8-M411: null arrays that the original rejects before
    // reading them (a port that reads them notes the read).
    add("null arrays rejected before they are read", &|g8| {
        pass_lp(g8, &edge_lp());
        kept(g8, "addRows with null upper bounds", |p| {
            p.i(87).i(1);
            enc_arr_d(p, &Some(vec![0.0]));
            enc_arr_d(p, &None);
            p.i(0);
            enc_arr_i(p, &None);
            enc_arr_i(p, &None);
            enc_arr_d(p, &None);
        });
        kept(g8, "changeColsIntegrality on one column with null integrality", |p| {
            p.i(91).i(2).i(2);
            enc_arr_i(p, &None);
        });
        run_kept(g8, "run");
    });

    // P8-M517 to P8-M520: H47 in PAMI. A hot start of the dual simplex with
    // simplex_strategy 3 (PAMI) after a cost change: the first major
    // iteration finds updates on the factor and reads multi_chooseAgain
    // before it is set. A cold PAMI solve sets it first and is kept.
    add("H47: PAMI from a cold and a hot start", &|g8| {
        set_int(g8, "simplex_strategy", 3);
        pass_lp(g8, &dense_lp(8));
        run_kept(g8, "cold PAMI solve");
        kept(g8, "changeColCost", |p| {
            p.i(94).i(3).d(-9.0);
        });
        rejected(g8, "hot PAMI solve", "H47", |p| {
            p.i(72);
        });
    });
    // P8-M480, P8-M482: without a basis (setBasis() after a solve) a
    // feasible primal solution is kept when it stays within the new bounds
    // up to the primal feasibility tolerance. min x s.t. 2x in [4, 100], x
    // in [0, 50]: x = 2 and the row value is 4.
    add("feasibleWrtBounds: tolerance and the row values", &|g8| {
        let lp = lp_from(&[1.0], &[0.0], &[50.0], &[(&[2.0], 4.0, 100.0)]);
        pass_lp(g8, &lp);
        run_kept(g8, "run");
        kept(g8, "setBasis()", |p| {
            p.i(50);
        });
        kept(g8, "changeColBounds: lower 1e-9 above the value", |p| {
            p.i(98).i(0).d(2.0 + 1e-9).d(50.0);
        });
        run_kept(g8, "run again");
        kept(g8, "setBasis()", |p| {
            p.i(50);
        });
        kept(g8, "changeRowBounds: the row value inside, the column value outside", |p| {
            p.i(102).i(0).d(3.0).d(100.0);
        });
        run_kept(g8, "last run");
    });

    // P8-M522 to P8-M524: H34. After all rows of a named LP are deleted, the
    // row names vector is empty but keeps its buffer; a solve moves the LP
    // into HEkk and back (a true move keeps the buffer); a row with
    // inconsistent bounds is then reported with a name read past the end.
    add("H34: stale row names after a solve", &|g8| {
        let mut lp = edge_lp();
        lp.col_names_ = (0..lp.num_col_).map(|k| format!("x{k}").into_bytes()).collect();
        lp.row_names_ = (0..lp.num_row_).map(|k| format!("y{k}").into_bytes()).collect();
        pass_lp(g8, &lp);
        kept(g8, "deleteRows(0, 3)", |p| {
            p.i(118).i(0).i(3);
        });
        kept(g8, "addRow", |p| {
            p.i(86).d(-INF).d(6.0).i(2);
            enc_arr_i(p, &Some(vec![0, 1]));
            enc_arr_d(p, &Some(vec![1.0, 1.0]));
        });
        run_kept(g8, "run with a stale, unread names vector");
        kept(g8, "addRow with inconsistent bounds", |p| {
            p.i(86).d(2.0).d(1.0).i(1);
            enc_arr_i(p, &Some(vec![2]));
            enc_arr_d(p, &Some(vec![1.0]));
        });
        rejected(g8, "run reporting the inconsistent row", "H34", |p| {
            p.i(72);
        });
    });
    out
}

#[test]
fn highs_changes_mutant_edges_match() {
    ensure_header();
    let mut t = Tally::default();
    for (case, (name, p, dir)) in programs().into_iter().enumerate() {
        check_prog_in(name, case as u64, &p, dir);
        t.cases += 1;
    }
    report_gen(&t, "Highs changes mutant edges");
}
