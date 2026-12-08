//! Stage 8d: the model-change API, gated as more operations of program 8
//! (`oracle8b_run` and `step8d` in `shim/phase8.cpp`, `step` in
//! `highs_object.rs`).
//!
//! - **Operations 82 to 123**, one per public method or overload: `addCol`,
//!   `addCols`, `addVar`, `addVars`, `addRow`, `addRows`,
//!   `changeObjectiveSense`, `changeObjectiveOffset`, `changeColIntegrality`
//!   and the three `changeColsIntegrality`, `changeColCost` and the three
//!   `changeColsCost`, `changeColBounds` and the three `changeColsBounds`,
//!   `changeRowBounds` and the three `changeRowsBounds`, `changeCoeff`, the
//!   three `getCols` and `getRows`, `getCoeff`, the three `deleteCols`,
//!   `deleteVars` (its three forms in one operation), the three
//!   `deleteRows`, `scaleCol`, `scaleRow`, and `getObjectiveSense` with
//!   `getObjectiveOffset`.
//! - **Arrays** are passed as in stage 8b (`Arr`: a presence flag and the
//!   values, so null pointers are generated on purpose). An array shorter
//!   than the count the original reads is read past its end there: the
//!   port notes it and the generator rejects the operation. The getters'
//!   output arrays have a presence flag and a capacity; they start with a
//!   sentinel and are dumped whole, so a write past the entries the call
//!   reports would show; a capacity below what the call writes is noted by
//!   the port and rejected. `deleteCols`/`deleteRows` with a mask dump the
//!   mask they overwrite.
//! - **The point is the interplay with solving**: the programs solve,
//!   change, and solve again from what the change left (the basis, the
//!   simplex basis and its invert, the scaling), with the per-iteration
//!   callback and the development logs of 8c. Every rule of 8c applies
//!   (threads, time limits, `timeless_log`, the masks). The generator keeps
//!   the runs in the gate's domain: before a run, a model with a NaN cost
//!   or a NaN matrix value (which the changes can make, and which the
//!   simplex may loop on, H48) is replaced.
//! - **Counts:** runs tried and accepted, the accepted runs that follow a
//!   change (re-solves), and the rejected runs by reason (with H47, the
//!   indeterminate `dualInfeasCount` of a hot-started near-optimal solve).

use super::*;
use crate::{pick, random_lp};
use highs_rust::lp_data::highs::GetOut;
use std::cell::Cell;

const INF: f64 = f64::INFINITY;

// ---------------------------------------------------------------------
// The interpreter's stage 8d operations

fn out_d(r: &mut Reader) -> Option<Vec<f64>> {
    let present = r.i() != 0;
    let cap = r.i() as usize;
    present.then(|| vec![-7.5; cap])
}

fn out_i(r: &mut Reader) -> Option<Vec<HighsInt>> {
    let present = r.i() != 0;
    let cap = r.i() as usize;
    present.then(|| vec![-7; cap])
}

/// The six output arrays of `getCols`/`getRows` (`GetOut8` in the shim).
struct GetBufs {
    cost: Option<Vec<f64>>,
    lower: Option<Vec<f64>>,
    upper: Option<Vec<f64>>,
    start: Option<Vec<HighsInt>>,
    index: Option<Vec<HighsInt>>,
    value: Option<Vec<f64>>,
}

fn get_bufs(r: &mut Reader) -> GetBufs {
    GetBufs { cost: out_d(r), lower: out_d(r), upper: out_d(r), start: out_i(r), index: out_i(r), value: out_d(r) }
}

impl GetBufs {
    fn out(&mut self, cols: bool) -> GetOut<'_> {
        GetOut {
            cost: if cols { self.cost.as_deref_mut() } else { None },
            lower: self.lower.as_deref_mut(),
            upper: self.upper.as_deref_mut(),
            start: self.start.as_deref_mut(),
            index: self.index.as_deref_mut(),
            value: self.value.as_deref_mut(),
        }
    }

    fn dump(&self, o: &mut Dump, num: HighsInt, num_nz: HighsInt, cols: bool) {
        o.i("num", num as i64);
        o.i("num_nz", num_nz as i64);
        if cols {
            if let Some(v) = &self.cost {
                o.vd("out.cost", v);
            }
        }
        if let Some(v) = &self.lower {
            o.vd("out.lower", v);
        }
        if let Some(v) = &self.upper {
            o.vd("out.upper", v);
        }
        if let Some(v) = &self.start {
            o.vi("out.start", v);
        }
        if let Some(v) = &self.index {
            o.vi("out.index", v);
        }
        if let Some(v) = &self.value {
            o.vd("out.value", v);
        }
    }
}

fn types_of(a: Option<Vec<HighsInt>>) -> Option<Vec<HighsVarType>> {
    a.map(|v| v.into_iter().map(|t| HighsVarType::from_u8(t as u8)).collect())
}

fn sense_of(v: i64) -> ObjSense {
    if v < 0 {
        ObjSense::Maximize
    } else {
        ObjSense::Minimize
    }
}

/// Operations 82 to 123 (the twin of the shim's `step8d`); returns whether
/// the operation has a status.
pub(super) fn step_8d(st: &mut Interp, r: &mut Reader, o: &mut Dump, op: i64, status: &mut HighsStatus) -> bool {
    let h = st.h();
    match op {
        82 => {
            let (cost, lower, upper) = (r.d(), r.d(), r.d());
            let nnz = h_of(r);
            let index = arr_i(r);
            let value = arr_d(r);
            *status = h.add_col(cost, lower, upper, nnz, opt_slice(&index), opt_slice(&value));
        }
        83 => {
            let n = h_of(r);
            let (cost, lower, upper) = (arr_d(r), arr_d(r), arr_d(r));
            let nnz = h_of(r);
            let (start, index) = (arr_i(r), arr_i(r));
            let value = arr_d(r);
            *status = h.add_cols(
                n,
                opt_slice(&cost),
                opt_slice(&lower),
                opt_slice(&upper),
                nnz,
                opt_slice(&start),
                opt_slice(&index),
                opt_slice(&value),
            );
        }
        84 => {
            let (lower, upper) = (r.d(), r.d());
            *status = h.add_var(lower, upper);
        }
        85 => {
            let n = h_of(r);
            let (lower, upper) = (arr_d(r), arr_d(r));
            *status = h.add_vars(n, opt_slice(&lower), opt_slice(&upper));
        }
        86 => {
            let (lower, upper) = (r.d(), r.d());
            let nnz = h_of(r);
            let index = arr_i(r);
            let value = arr_d(r);
            *status = h.add_row(lower, upper, nnz, opt_slice(&index), opt_slice(&value));
        }
        87 => {
            let n = h_of(r);
            let (lower, upper) = (arr_d(r), arr_d(r));
            let nnz = h_of(r);
            let (start, index) = (arr_i(r), arr_i(r));
            let value = arr_d(r);
            *status =
                h.add_rows(n, opt_slice(&lower), opt_slice(&upper), nnz, opt_slice(&start), opt_slice(&index), opt_slice(&value));
        }
        88 => *status = h.change_objective_sense(sense_of(r.i())),
        89 => *status = h.change_objective_offset(r.d()),
        90 => {
            let col = h_of(r);
            *status = h.change_col_integrality(col, HighsVarType::from_u8(r.i() as u8));
        }
        91 => {
            let (from, to) = (h_of(r), h_of(r));
            let t = types_of(arr_i(r));
            *status = h.change_cols_integrality_by_range(from, to, opt_slice(&t));
        }
        92 => {
            let n = h_of(r);
            let set = arr_i(r);
            let t = types_of(arr_i(r));
            *status = h.change_cols_integrality_by_set(n, opt_slice(&set), opt_slice(&t));
        }
        93 => {
            let mask = arr_i(r);
            let t = types_of(arr_i(r));
            *status = h.change_cols_integrality_by_mask(opt_slice(&mask), opt_slice(&t));
        }
        94 => {
            let col = h_of(r);
            *status = h.change_col_cost(col, r.d());
        }
        95 => {
            let (from, to) = (h_of(r), h_of(r));
            let c = arr_d(r);
            *status = h.change_cols_cost_by_range(from, to, opt_slice(&c));
        }
        96 => {
            let n = h_of(r);
            let set = arr_i(r);
            let c = arr_d(r);
            *status = h.change_cols_cost_by_set(n, opt_slice(&set), opt_slice(&c));
        }
        97 => {
            let mask = arr_i(r);
            let c = arr_d(r);
            *status = h.change_cols_cost_by_mask(opt_slice(&mask), opt_slice(&c));
        }
        98 | 102 => {
            let ix = h_of(r);
            let (lower, upper) = (r.d(), r.d());
            *status = if op == 98 { h.change_col_bounds(ix, lower, upper) } else { h.change_row_bounds(ix, lower, upper) };
        }
        99 | 103 => {
            let (from, to) = (h_of(r), h_of(r));
            let (lower, upper) = (arr_d(r), arr_d(r));
            *status = if op == 99 {
                h.change_cols_bounds_by_range(from, to, opt_slice(&lower), opt_slice(&upper))
            } else {
                h.change_rows_bounds_by_range(from, to, opt_slice(&lower), opt_slice(&upper))
            };
        }
        100 | 104 => {
            let n = h_of(r);
            let set = arr_i(r);
            let (lower, upper) = (arr_d(r), arr_d(r));
            *status = if op == 100 {
                h.change_cols_bounds_by_set(n, opt_slice(&set), opt_slice(&lower), opt_slice(&upper))
            } else {
                h.change_rows_bounds_by_set(n, opt_slice(&set), opt_slice(&lower), opt_slice(&upper))
            };
        }
        101 | 105 => {
            let mask = arr_i(r);
            let (lower, upper) = (arr_d(r), arr_d(r));
            *status = if op == 101 {
                h.change_cols_bounds_by_mask(opt_slice(&mask), opt_slice(&lower), opt_slice(&upper))
            } else {
                h.change_rows_bounds_by_mask(opt_slice(&mask), opt_slice(&lower), opt_slice(&upper))
            };
        }
        106 => {
            let (row, col) = (h_of(r), h_of(r));
            *status = h.change_coeff(row, col, r.d());
        }
        107 | 110 => {
            let (from, to) = (h_of(r), h_of(r));
            let mut b = get_bufs(r);
            let (mut num, mut num_nz) = (-5, -5);
            let cols = op == 107;
            *status = if cols {
                h.get_cols_by_range(from, to, &mut num, &mut num_nz, b.out(true))
            } else {
                h.get_rows_by_range(from, to, &mut num, &mut num_nz, b.out(false))
            };
            b.dump(o, num, num_nz, cols);
        }
        108 | 111 => {
            let n = h_of(r);
            let set = arr_i(r);
            let mut b = get_bufs(r);
            let (mut num, mut num_nz) = (-5, -5);
            let cols = op == 108;
            *status = if cols {
                h.get_cols_by_set(n, opt_slice(&set), &mut num, &mut num_nz, b.out(true))
            } else {
                h.get_rows_by_set(n, opt_slice(&set), &mut num, &mut num_nz, b.out(false))
            };
            b.dump(o, num, num_nz, cols);
        }
        109 | 112 => {
            let mask = arr_i(r);
            let mut b = get_bufs(r);
            let (mut num, mut num_nz) = (-5, -5);
            let cols = op == 109;
            *status = if cols {
                h.get_cols_by_mask(opt_slice(&mask), &mut num, &mut num_nz, b.out(true))
            } else {
                h.get_rows_by_mask(opt_slice(&mask), &mut num, &mut num_nz, b.out(false))
            };
            b.dump(o, num, num_nz, cols);
        }
        113 => {
            let (row, col) = (h_of(r), h_of(r));
            let mut v = -7.5;
            *status = h.get_coeff(row, col, &mut v);
            o.d("value", v);
        }
        114 | 118 => {
            let (from, to) = (h_of(r), h_of(r));
            *status = if op == 114 { h.delete_cols_by_range(from, to) } else { h.delete_rows_by_range(from, to) };
        }
        115 | 119 => {
            let n = h_of(r);
            let set = arr_i(r);
            *status = if op == 115 { h.delete_cols_by_set(n, opt_slice(&set)) } else { h.delete_rows_by_set(n, opt_slice(&set)) };
        }
        116 | 120 => {
            let mut mask = arr_i(r);
            *status = if op == 116 { h.delete_cols_by_mask(mask.as_deref_mut()) } else { h.delete_rows_by_mask(mask.as_deref_mut()) };
            if let Some(m) = &mask {
                o.vi("mask", m);
            }
        }
        117 => match r.i() {
            0 => {
                let (from, to) = (h_of(r), h_of(r));
                *status = h.delete_vars_by_range(from, to);
            }
            1 => {
                let n = h_of(r);
                let set = arr_i(r);
                *status = h.delete_vars_by_set(n, opt_slice(&set));
            }
            _ => {
                let mut mask = arr_i(r);
                *status = h.delete_vars_by_mask(mask.as_deref_mut());
                if let Some(m) = &mask {
                    o.vi("mask", m);
                }
            }
        },
        121 => {
            let col = h_of(r);
            *status = h.scale_col(col, r.d());
        }
        122 => {
            let row = h_of(r);
            *status = h.scale_row(row, r.d());
        }
        123 => {
            let mut sense = ObjSense::Minimize;
            let mut offset = -7.5;
            let s1 = h.get_objective_sense(&mut sense);
            let s2 = h.get_objective_offset(&mut offset);
            o.i("sense", sense as i64);
            o.i("status_sense", s1 as i64);
            o.d("offset", offset);
            *status = s2;
        }
        _ => return false,
    }
    true
}

// ---------------------------------------------------------------------
// Tallies

thread_local! {
    /// A change was accepted since the last run of this generator.
    static CHANGED: Cell<bool> = const { Cell::new(false) };
    /// (runs tried, runs accepted, accepted runs after a change, models
    /// replaced before a run)
    static RUNS: Cell<(u64, u64, u64, u64)> = const { Cell::new((0, 0, 0, 0)) };
}

/// The operation codes that change the model (the getters and the
/// objective queries do not).
fn is_change(op: i64) -> bool {
    (82..=106).contains(&op) || (114..=122).contains(&op)
}

/// An operation of this stage: noted as a change when accepted.
fn op8(g8: &mut G8, f: impl FnOnce(&mut Prog)) -> bool {
    let mut one = Prog::default();
    f(&mut one);
    let op = one.ia[0];
    let kept = g8.try_op(one);
    if kept && is_change(op) {
        CHANGED.with(|c| c.set(true));
    }
    kept
}

/// Whether the shadow model holds a NaN cost or matrix value.
fn model_has_nan(g8: &G8) -> bool {
    let lp = g8.h().get_lp();
    lp.col_cost_.iter().any(|v| v.is_nan()) || lp.a_matrix_.value_.iter().any(|v| v.is_nan())
}

/// A run of this stage's programs: a model with a NaN cost or matrix
/// value is replaced first (outside the gate's domain for a solve).
fn run8(g8: &mut G8, g: &mut Gen) -> bool {
    if model_has_nan(g8) {
        let lp = change_lp(g);
        pass_lp8(g8, &lp);
        RUNS.with(|c| {
            let mut v = c.get();
            v.3 += 1;
            c.set(v)
        });
    }
    run_counted(g8)
}

/// A run, counted (tried, accepted, after a change).
fn run_counted(g8: &mut G8) -> bool {
    let changed = CHANGED.with(|c| c.get());
    let kept = g8.op(|p| {
        p.i(72);
    });
    RUNS.with(|c| {
        let mut v = c.get();
        v.0 += 1;
        if kept {
            v.1 += 1;
            if changed {
                v.2 += 1;
            }
        }
        c.set(v)
    });
    if kept {
        CHANGED.with(|c| c.set(false));
    }
    kept
}

fn report8(t: &Tally, what: &str) {
    report_gen(t, what);
    let (tried, accepted, resolves, replaced) = RUNS.with(|c| c.get());
    REJECTIONS.with(|c| {
        let c = c.borrow();
        let runs: Vec<(&String, &u64)> = c.iter().filter(|(k, _)| k.starts_with("run (72)")).collect();
        let total: u64 = runs.iter().map(|(_, v)| **v).sum();
        let h47: u64 = runs.iter().filter(|(k, _)| k.contains(": H47")).map(|(_, v)| **v).sum();
        eprintln!(
            "    runs of the change programs: {tried} tried, {accepted} accepted, {resolves} of them re-solves after a change; {total} rejected runs ({h47} on H47); {replaced} models replaced before a run (NaN)"
        );
        for (k, v) in runs {
            eprintln!("      rejected run: {k}: {v}");
        }
    });
}

// ---------------------------------------------------------------------
// Encoding

fn set_bool(g8: &mut G8, name: &str, v: bool) -> bool {
    g8.op(|p| {
        p.i(6).s(name.as_bytes()).i(v as i64);
    })
}

fn set_int(g8: &mut G8, name: &str, v: i64) -> bool {
    g8.op(|p| {
        p.i(7).s(name.as_bytes()).i(v);
    })
}

fn set_double(g8: &mut G8, name: &str, v: f64) -> bool {
    g8.op(|p| {
        p.i(8).s(name.as_bytes()).d(v);
    })
}

fn set_string(g8: &mut G8, name: &str, v: &str) -> bool {
    g8.op(|p| {
        p.i(9).s(name.as_bytes()).s(v.as_bytes());
    })
}

fn simple(g8: &mut G8, code: i64) -> bool {
    g8.op(|p| {
        p.i(code);
    })
}

fn pass_lp8(g8: &mut G8, lp: &HighsLp) -> bool {
    g8.op(|p| {
        p.i(27);
        enc_lp(p, lp);
    })
}

fn pass_model8(g8: &mut G8, m: &HighsModel) -> bool {
    g8.op(|p| {
        p.i(26);
        enc_model(p, m);
    })
}

/// The options every generated program starts with (as in stage 8c).
fn prologue8(g8: &mut G8) {
    set_bool(g8, "timeless_log", true);
    set_int(g8, "threads", 1);
    set_string(g8, "presolve", "off");
    g8.run_domain = true;
}

/// A recording callback that starts the simplex interrupt (per-iteration
/// evidence), with an interrupt at call `at` (-1: none).
fn callback8(g8: &mut G8, at: i64) {
    g8.op(|p| {
        p.i(74).i(1).i(at).i(1);
    });
    g8.op(|p| {
        p.i(75).i(1);
    });
}

fn enc_out(p: &mut Prog, present: bool, cap: usize) {
    p.i(present as i64).i(cap as i64);
}

// ---------------------------------------------------------------------
// Values

fn small_value(g: &mut Gen) -> f64 {
    pick(g, &[-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 0.25, -1.25])
}

/// A cost: mostly small, sometimes infinite, beyond `infinite_cost`, zero
/// of either sign, huge or NaN.
fn cost_v(g: &mut Gen) -> f64 {
    match g.below(30) {
        0 => INF,
        1 => -INF,
        2 => f64::NAN,
        3 => 1e20,
        4 => -3e25,
        5 => 0.0,
        6 => -0.0,
        7 => 1e300,
        8 => 1e-300,
        _ => small_value(g),
    }
}

/// A pair of bounds: every kind of column or row, inconsistent pairs,
/// bounds beyond `infinite_bound`, and pairs that are errors (an infinite
/// lower bound of +inf, an upper bound of -inf, NaN).
fn bounds_v(g: &mut Gen) -> (f64, f64) {
    let v = small_value(g);
    match g.below(40) {
        0..=2 => (-INF, INF),
        3..=5 => (0.0, INF),
        6..=8 => (-INF, v),
        9..=11 => (v, v),
        12..=14 => (v, INF),
        15 => (2.0, 1.0),
        16 => (v, v - 1.0),
        17 => (INF, INF),
        18 => (-INF, -INF),
        19 => (f64::NAN, 1.0),
        20 => (0.0, f64::NAN),
        21 => (1e20, 1e21),
        22 => (-1e25, 1e25),
        23 => (-1e20, 3.0),
        24 => (0.0, 1e-12),
        25 => (-0.0, 0.0),
        _ => {
            let lo = v - pick(g, &[0.0, 0.5, 1.0, 2.0, 5.0]);
            (lo, lo + pick(g, &[0.0, 1.0, 3.0, 10.0]))
        }
    }
}

/// A matrix value: mostly small, sometimes zero, tiny (at or below
/// `small_matrix_value`), huge (at or above `large_matrix_value`),
/// infinite or NaN.
fn coeff_v(g: &mut Gen) -> f64 {
    match g.below(40) {
        0 => 0.0,
        1 => -0.0,
        2 => 1e-10,
        3 => -1e-9,
        4 => 1e15,
        5 => -2e16,
        6 => INF,
        7 => f64::NAN,
        8 => 1e-300,
        9 => 5e-9,
        _ => small_value(g),
    }
}

/// A scale factor: positive, negative, zero, tiny, huge, infinite, NaN.
fn scale_v(g: &mut Gen) -> f64 {
    match g.below(24) {
        0 => 0.0,
        1 => -0.0,
        2 => f64::NAN,
        3 => INF,
        4 => -INF,
        5 => 1e-300,
        6 => 1e300,
        7 => -1e-10,
        8 => 1e10,
        _ => pick(g, &[2.0, 0.5, -1.0, -2.0, 4.0, -0.25, 3.0, 1.0]),
    }
}

fn type_v(g: &mut Gen) -> HighsInt {
    if g.coin(60) {
        pick(g, &[0, 1])
    } else {
        g.below(5) as HighsInt
    }
}

/// An index for a dimension: mostly in range, sometimes -1, the dimension
/// or beyond.
fn index_v(g: &mut Gen, dim: HighsInt) -> HighsInt {
    if dim > 0 && g.coin(88) {
        g.below(dim as u64) as HighsInt
    } else {
        pick(g, &[-1, dim, dim + 3, -100, HighsInt::MAX])
    }
}

/// An interval: in range, empty, reversed, starting below zero or ending
/// at or past the dimension.
fn range_v(g: &mut Gen, dim: HighsInt) -> (HighsInt, HighsInt) {
    if dim > 0 && g.coin(80) {
        let a = g.below(dim as u64) as HighsInt;
        let b = g.below(dim as u64) as HighsInt;
        if g.coin(85) {
            (a.min(b), a.max(b))
        } else {
            (a.max(b), a.min(b))
        }
    } else {
        match g.below(6) {
            0 => (0, -1),
            1 => (-1, 0),
            2 => (0, dim),
            3 => (dim, dim - 1),
            4 => (3, 1),
            _ => (0, dim - 1),
        }
    }
}

/// A set: (count, array). Mostly strictly increasing and in range;
/// sometimes unsorted, with duplicates, out of range, empty, a count
/// above the array's length (read past it: rejected), or null.
fn set_v(g: &mut Gen, dim: HighsInt) -> (HighsInt, Option<Vec<HighsInt>>) {
    let k = if dim > 0 { 1 + g.below(dim.min(6) as u64) as usize } else { 1 + g.below(2) as usize };
    let mut v: Vec<HighsInt> = Vec::new();
    if dim > 0 {
        let mut all: Vec<HighsInt> = (0..dim).collect();
        for _ in 0..k.min(dim as usize) {
            let j = g.below(all.len() as u64) as usize;
            v.push(all.swap_remove(j));
        }
    }
    match g.below(20) {
        0..=10 => v.sort(),
        11..=13 => {}
        14 => {
            v.sort();
            if let Some(&x) = v.first() {
                v.push(x);
            }
        }
        15 => v.push(pick(g, &[-1, dim, dim + 2])),
        16 => return (0, if g.coin(50) { None } else { Some(v) }),
        17 => return (pick(g, &[-1, -3]), Some(v)),
        18 => return (v.len() as HighsInt, None),
        _ => {
            v.sort();
            let n = v.len() as HighsInt + if g.coin(20) { 1 } else { 0 };
            if g.coin(50) {
                v.push(0);
            }
            return (n, Some(v));
        }
    }
    (v.len() as HighsInt, Some(v))
}

/// A mask: of the dimension (mostly), longer, shorter (read past:
/// rejected) or null; entries 0 or 1, sometimes other nonzero values.
fn mask_v(g: &mut Gen, dim: HighsInt) -> Option<Vec<HighsInt>> {
    if g.coin(5) {
        return None;
    }
    let d = dim.max(0) as usize;
    let len = match g.below(20) {
        0 => d + 2,
        1 if d > 0 => d - 1,
        _ => d,
    };
    let share = pick(g, &[10, 30, 50, 90, 0, 100]);
    Some((0..len).map(|_| if g.coin(share) { pick(g, &[1, 1, 1, 2, -1]) } else { 0 }).collect())
}

/// `n` values (`f` each), sometimes with an extra entry, one short
/// (rejected) or null.
fn data_v(g: &mut Gen, n: usize, f: &mut dyn FnMut(&mut Gen) -> f64) -> Option<Vec<f64>> {
    if g.coin(4) {
        return None;
    }
    let len = match g.below(25) {
        0 => n + 1,
        1 if n > 0 => n - 1,
        _ => n,
    };
    Some((0..len).map(|_| f(g)).collect())
}

/// The entries of `num_vec` new vectors over `other_dim`: starts, indices
/// and values, mostly legal, sometimes with duplicate or out-of-range
/// indices, extreme values, bad starts, or a count that does not fit.
fn vectors_v(g: &mut Gen, num_vec: usize, other_dim: HighsInt) -> (HighsInt, Option<Vec<HighsInt>>, Option<Vec<HighsInt>>, Option<Vec<f64>>) {
    let mut start = Vec::new();
    let mut index = Vec::new();
    let mut value = Vec::new();
    let density = pick(g, &[0, 30, 50, 80]);
    for _ in 0..num_vec {
        start.push(index.len() as HighsInt);
        for i in 0..other_dim.max(0) {
            if g.coin(density) {
                index.push(i);
                value.push(if g.coin(85) { small_value(g) } else { coeff_v(g) });
            }
        }
        if !index.is_empty() && g.coin(5) {
            // a duplicate in this vector (or an index of another)
            let k = g.below(index.len() as u64) as usize;
            index.push(index[k]);
            value.push(1.0);
        }
    }
    let mut nnz = index.len() as HighsInt;
    match g.below(40) {
        0 => index.push(other_dim),
        1 => index.push(-1),
        2 if !start.is_empty() => start[0] = 1,
        3 if start.len() > 1 => start.swap(0, 1),
        4 if !start.is_empty() => *start.last_mut().unwrap() = nnz + 1,
        5 => nnz += 1,
        6 => nnz = -1,
        7 => return (nnz, None, Some(index), Some(value)),
        8 => return (nnz, Some(start), None, Some(value)),
        9 => return (nnz, Some(start), Some(index), None),
        10 => return (0, None, None, None),
        _ => {}
    }
    if matches!(g.below(40), 0) {
        index.push(0);
        value.push(1.0);
        nnz = index.len() as HighsInt;
        if !start.is_empty() && g.coin(50) {
            let last = start.len() - 1;
            start[last] = nnz;
        }
    }
    if index.len() < nnz.max(0) as usize {
        // value and index of the count (else read past: rejected)
        if g.coin(80) {
            index.resize(nnz as usize, 0);
            value.resize(nnz as usize, 1.0);
        }
    }
    if value.len() < index.len() {
        value.resize(index.len(), 2.0);
    }
    (nnz, Some(start), Some(index), Some(value))
}

// ---------------------------------------------------------------------
// LPs

/// A random LP for change programs, as `run_lp` of stage 8c: with
/// probability 3/4 feasible by construction; sometimes with names, a
/// maximisation, an offset.
fn change_lp(g: &mut Gen) -> HighsLp {
    if g.coin(15) {
        let mut lp = random_lp(g);
        while lp.num_col_ > 30 || lp.num_row_ > 30 {
            lp = random_lp(g);
        }
        for v in lp.a_matrix_.value_.iter_mut() {
            if v.abs() >= 1e15 || v.abs() <= 1e-9 || v.is_nan() {
                *v = 1.5;
            }
        }
        for c in lp.col_cost_.iter_mut() {
            if c.is_nan() {
                *c = 1.0;
            }
        }
        return lp;
    }
    let nc = if g.coin(85) { 1 + g.below(8) } else { 9 + g.below(20) } as usize;
    let nr = if g.coin(6) { 0 } else if g.coin(85) { 1 + g.below(8) } else { 9 + g.below(20) } as usize;
    let mut lp = HighsLp::new();
    lp.num_col_ = nc as HighsInt;
    lp.num_row_ = nr as HighsInt;
    let mut x0 = vec![0.0; nc];
    for (c, x0c) in x0.iter_mut().enumerate() {
        let x = pick(g, &[0.0, 0.0, 1.0, 2.0, -1.0, 0.5, 3.0]);
        *x0c = x;
        let (lo, up) = match g.below(8) {
            0 | 1 => (x - pick(g, &[0.0, 1.0, 2.0]), x + pick(g, &[1.0, 2.0, 5.0])),
            2 | 3 => (pick(g, &[0.0_f64, x, x - 1.0]).min(x), INF),
            4 => (-INF, x + pick(g, &[0.0, 1.0])),
            5 => (-INF, INF),
            6 => (x, x),
            _ => (0.0_f64.min(x), 10.0_f64.max(x)),
        };
        let _ = c;
        lp.col_lower_.push(lo);
        lp.col_upper_.push(up);
        lp.col_cost_.push(if g.coin(15) { 0.0 } else { small_value(g) });
    }
    let mut start = vec![0];
    let mut index = Vec::new();
    let mut val = Vec::new();
    let mut activity = vec![0.0; nr];
    let density = pick(g, &[25, 40, 60]);
    for x in x0.iter() {
        for (r, act) in activity.iter_mut().enumerate() {
            if g.coin(density) {
                let a = small_value(g);
                index.push(r as HighsInt);
                val.push(a);
                *act += a * x;
            }
        }
        start.push(index.len() as HighsInt);
    }
    lp.a_matrix_.start_ = start;
    lp.a_matrix_.index_ = index;
    lp.a_matrix_.value_ = val;
    for &a in activity.iter() {
        let (lo, up) = match g.below(7) {
            0 => (a, a),
            1 | 2 => (a - pick(g, &[0.0, 1.0, 3.0]), a + pick(g, &[0.0, 2.0, 4.0])),
            3 => (-INF, a + pick(g, &[0.0, 1.0])),
            4 => (a - pick(g, &[0.0, 1.0]), INF),
            5 => (-INF, INF),
            _ => (a - 10.0, a + 10.0),
        };
        lp.row_lower_.push(lo);
        lp.row_upper_.push(up);
    }
    if g.coin(25) {
        lp.sense_ = ObjSense::Maximize;
    }
    if g.coin(20) {
        lp.offset_ = small_value(g);
    }
    if g.coin(30) {
        lp.col_names_ = (0..nc).map(|k| format!("c{k}").into_bytes()).collect();
        lp.row_names_ = (0..nr).map(|k| format!("r{k}").into_bytes()).collect();
    }
    if g.coin(15) {
        lp.integrality_ = (0..nc).map(|_| if g.coin(40) { HighsVarType::Integer } else { HighsVarType::Continuous }).collect();
    }
    lp.set_matrix_dimensions();
    lp
}

// ---------------------------------------------------------------------
// Generators of the operations

/// `addCol`/`addCols`/`addVar`/`addVars`.
fn gen_add_cols(g8: &mut G8, g: &mut Gen) {
    let nr = g8.nr();
    match g.below(8) {
        0 | 1 => {
            let (lo, up) = bounds_v(g);
            let c = cost_v(g);
            let (nnz, _, index, value) = vectors_v(g, 1, nr);
            op8(g8, |p| {
                p.i(82).d(c).d(lo).d(up).i(nnz as i64);
                enc_arr_i(p, &index);
                enc_arr_d(p, &value);
            });
        }
        2..=4 => {
            let n = if g.coin(90) { 1 + g.below(4) as HighsInt } else { pick(g, &[0, -1]) };
            let k = n.max(0) as usize;
            let cost = data_v(g, k, &mut cost_v);
            let (lower, upper) = bounds_pair_arrays(g, k);
            let (nnz, start, index, value) = vectors_v(g, k, nr);
            op8(g8, |p| {
                p.i(83).i(n as i64);
                enc_arr_d(p, &cost);
                enc_arr_d(p, &lower);
                enc_arr_d(p, &upper);
                p.i(nnz as i64);
                enc_arr_i(p, &start);
                enc_arr_i(p, &index);
                enc_arr_d(p, &value);
            });
        }
        5 => {
            let (lo, up) = if g.coin(40) { (0.0, INF) } else { bounds_v(g) };
            op8(g8, |p| {
                p.i(84).d(lo).d(up);
            });
        }
        _ => {
            let n = if g.coin(85) { 1 + g.below(3) as HighsInt } else { pick(g, &[0, -2]) };
            let (lower, upper) = bounds_pair_arrays(g, n.max(0) as usize);
            op8(g8, |p| {
                p.i(85).i(n as i64);
                enc_arr_d(p, &lower);
                enc_arr_d(p, &upper);
            });
        }
    }
}

/// Lower and upper bound arrays of `n` pairs (each sometimes null or of
/// another length).
fn bounds_pair_arrays(g: &mut Gen, n: usize) -> (Option<Vec<f64>>, Option<Vec<f64>>) {
    let pairs: Vec<(f64, f64)> = (0..n).map(|_| bounds_v(g)).collect();
    let mut lower: Option<Vec<f64>> = Some(pairs.iter().map(|p| p.0).collect());
    let mut upper: Option<Vec<f64>> = Some(pairs.iter().map(|p| p.1).collect());
    match g.below(30) {
        0 => lower = None,
        1 => upper = None,
        2 => {
            if let Some(v) = lower.as_mut() {
                v.pop();
            }
        }
        3 => {
            if let Some(v) = upper.as_mut() {
                v.push(1.0);
            }
        }
        _ => {}
    }
    (lower, upper)
}

/// `addRow`/`addRows`.
fn gen_add_rows(g8: &mut G8, g: &mut Gen) {
    let nc = g8.nc();
    if g.coin(35) {
        let (lo, up) = bounds_v(g);
        let (nnz, _, index, value) = vectors_v(g, 1, nc);
        op8(g8, |p| {
            p.i(86).d(lo).d(up).i(nnz as i64);
            enc_arr_i(p, &index);
            enc_arr_d(p, &value);
        });
    } else {
        let n = if g.coin(90) { 1 + g.below(4) as HighsInt } else { pick(g, &[0, -1]) };
        let k = n.max(0) as usize;
        let (lower, upper) = bounds_pair_arrays(g, k);
        let (nnz, start, index, value) = vectors_v(g, k, nc);
        op8(g8, |p| {
            p.i(87).i(n as i64);
            enc_arr_d(p, &lower);
            enc_arr_d(p, &upper);
            p.i(nnz as i64);
            enc_arr_i(p, &start);
            enc_arr_i(p, &index);
            enc_arr_d(p, &value);
        });
    }
}

/// The integrality changes.
fn gen_integrality(g8: &mut G8, g: &mut Gen) {
    let nc = g8.nc();
    let types = |g: &mut Gen, n: usize| -> Option<Vec<HighsInt>> {
        if g.coin(5) {
            return None;
        }
        let len = if n > 0 && g.coin(4) { n - 1 } else { n };
        Some((0..len).map(|_| type_v(g)).collect())
    };
    match g.below(4) {
        0 => {
            let col = index_v(g, nc);
            let t = type_v(g);
            op8(g8, |p| {
                p.i(90).i(col as i64).i(t as i64);
            });
        }
        1 => {
            let (from, to) = range_v(g, nc);
            let t = types(g, (to - from + 1).max(0) as usize);
            op8(g8, |p| {
                p.i(91).i(from as i64).i(to as i64);
                enc_arr_i(p, &t);
            });
        }
        2 => {
            let (n, set) = set_v(g, nc);
            let t = types(g, n.max(0) as usize);
            op8(g8, |p| {
                p.i(92).i(n as i64);
                enc_arr_i(p, &set);
                enc_arr_i(p, &t);
            });
        }
        _ => {
            let mask = mask_v(g, nc);
            let t = types(g, nc.max(0) as usize);
            op8(g8, |p| {
                p.i(93);
                enc_arr_i(p, &mask);
                enc_arr_i(p, &t);
            });
        }
    }
}

/// The cost changes.
fn gen_costs(g8: &mut G8, g: &mut Gen) {
    let nc = g8.nc();
    match g.below(4) {
        0 => {
            let col = index_v(g, nc);
            let c = cost_v(g);
            op8(g8, |p| {
                p.i(94).i(col as i64).d(c);
            });
        }
        1 => {
            let (from, to) = range_v(g, nc);
            let c = data_v(g, (to - from + 1).max(0) as usize, &mut cost_v);
            op8(g8, |p| {
                p.i(95).i(from as i64).i(to as i64);
                enc_arr_d(p, &c);
            });
        }
        2 => {
            let (n, set) = set_v(g, nc);
            let c = data_v(g, n.max(0) as usize, &mut cost_v);
            op8(g8, |p| {
                p.i(96).i(n as i64);
                enc_arr_i(p, &set);
                enc_arr_d(p, &c);
            });
        }
        _ => {
            let mask = mask_v(g, nc);
            let c = data_v(g, nc.max(0) as usize, &mut cost_v);
            op8(g8, |p| {
                p.i(97);
                enc_arr_i(p, &mask);
                enc_arr_d(p, &c);
            });
        }
    }
}

/// The bound changes of columns (`base` 98) or rows (102).
fn gen_bounds(g8: &mut G8, g: &mut Gen, cols: bool) {
    let dim = if cols { g8.nc() } else { g8.nr() };
    let base = if cols { 98 } else { 102 };
    match g.below(4) {
        0 => {
            let ix = index_v(g, dim);
            let (lo, up) = bounds_v(g);
            op8(g8, |p| {
                p.i(base).i(ix as i64).d(lo).d(up);
            });
        }
        1 => {
            let (from, to) = range_v(g, dim);
            let (lower, upper) = bounds_pair_arrays(g, (to - from + 1).max(0) as usize);
            op8(g8, |p| {
                p.i(base + 1).i(from as i64).i(to as i64);
                enc_arr_d(p, &lower);
                enc_arr_d(p, &upper);
            });
        }
        2 => {
            let (n, set) = set_v(g, dim);
            let (lower, upper) = bounds_pair_arrays(g, n.max(0) as usize);
            op8(g8, |p| {
                p.i(base + 2).i(n as i64);
                enc_arr_i(p, &set);
                enc_arr_d(p, &lower);
                enc_arr_d(p, &upper);
            });
        }
        _ => {
            let mask = mask_v(g, dim);
            let (lower, upper) = bounds_pair_arrays(g, dim.max(0) as usize);
            op8(g8, |p| {
                p.i(base + 3);
                enc_arr_i(p, &mask);
                enc_arr_d(p, &lower);
                enc_arr_d(p, &upper);
            });
        }
    }
}

/// `changeCoeff`: an existing entry (changed, zeroed, made tiny), a new
/// one, or indices out of range.
fn gen_coeff(g8: &mut G8, g: &mut Gen) {
    let (nr, nc) = (g8.nr(), g8.nc());
    let lp = g8.h().get_lp();
    let m = &lp.a_matrix_;
    let (mut row, mut col) = (index_v(g, nr), index_v(g, nc));
    if g.coin(60) && m.is_colwise() && m.num_nz() > 0 && nc > 0 {
        // an existing entry
        let el = g.below(m.num_nz() as u64) as usize;
        let c = m.start_.iter().rposition(|&s| s as usize <= el).unwrap_or(0).min(nc as usize - 1);
        if (m.start_[c] as usize) <= el && el < m.start_[c + 1] as usize {
            row = m.index_[el];
            col = c as HighsInt;
        }
    }
    let v = match g.below(10) {
        0 => 0.0,
        1 => 1e-10,
        2 => pick(g, &[1e15, 1e300, INF, -1e16]),
        3 => f64::NAN,
        _ => small_value(g),
    };
    op8(g8, |p| {
        p.i(106).i(row as i64).i(col as i64).d(v);
    });
}

/// The output arrays of a getter: present (mostly) with exactly what the
/// call writes, more, less (rejected) or null.
fn get_outs(g: &mut Gen, n: usize, nnz: usize) -> Vec<(bool, usize)> {
    (0..6)
        .map(|k| {
            let need = if k < 4 { n } else { nnz };
            let present = g.coin(85);
            let cap = match g.below(12) {
                0 => need + 2,
                1 if need > 0 => need - 1,
                _ => need,
            };
            (present, cap)
        })
        .collect()
}

fn enc_get_outs(p: &mut Prog, outs: &[(bool, usize)]) {
    for &(present, cap) in outs {
        enc_out(p, present, cap);
    }
}

/// The getters: `getCols`, `getRows`, `getCoeff`, the objective.
fn gen_getters(g8: &mut G8, g: &mut Gen) {
    let (nr, nc) = (g8.nr(), g8.nc());
    let nnz = g8.h().get_num_nz().max(0) as usize;
    let which = g.below(8);
    let cols = which < 3;
    let dim = if cols { nc } else { nr };
    let n = dim.max(0) as usize;
    match which {
        0 | 3 => {
            let (from, to) = range_v(g, dim);
            let outs = get_outs(g, n, nnz);
            op8(g8, |p| {
                p.i(if cols { 107 } else { 110 }).i(from as i64).i(to as i64);
                enc_get_outs(p, &outs);
            });
        }
        1 | 4 => {
            let (k, set) = set_v(g, dim);
            let outs = get_outs(g, n, nnz);
            op8(g8, |p| {
                p.i(if cols { 108 } else { 111 }).i(k as i64);
                enc_arr_i(p, &set);
                enc_get_outs(p, &outs);
            });
        }
        2 | 5 => {
            let mask = mask_v(g, dim);
            let outs = get_outs(g, n, nnz);
            op8(g8, |p| {
                p.i(if cols { 109 } else { 112 });
                enc_arr_i(p, &mask);
                enc_get_outs(p, &outs);
            });
        }
        6 => {
            let (row, col) = (index_v(g, nr), index_v(g, nc));
            op8(g8, |p| {
                p.i(113).i(row as i64).i(col as i64);
            });
        }
        _ => {
            op8(g8, |p| {
                p.i(123);
            });
        }
    }
}

/// The deletions of columns (`cols`) or rows.
fn gen_delete(g8: &mut G8, g: &mut Gen, cols: bool) {
    let dim = if cols { g8.nc() } else { g8.nr() };
    let vars = cols && g.coin(25);
    let base = if cols { 114 } else { 118 };
    match g.below(3) {
        0 => {
            let (from, to) = if g.coin(10) { (0, dim - 1) } else { range_v(g, dim) };
            op8(g8, |p| {
                if vars {
                    p.i(117).i(0);
                } else {
                    p.i(base);
                }
                p.i(from as i64).i(to as i64);
            });
        }
        1 => {
            let (n, set) = set_v(g, dim);
            op8(g8, |p| {
                if vars {
                    p.i(117).i(1);
                } else {
                    p.i(base + 1);
                }
                p.i(n as i64);
                enc_arr_i(p, &set);
            });
        }
        _ => {
            let mask = mask_v(g, dim);
            op8(g8, |p| {
                if vars {
                    p.i(117).i(2);
                } else {
                    p.i(base + 2);
                }
                enc_arr_i(p, &mask);
            });
        }
    }
}

/// Deletes basic columns (or nonbasic rows), which invalidates the basis.
fn gen_delete_basic(g8: &mut G8, g: &mut Gen) {
    let b = g8.h().get_basis().clone();
    let cols = g.coin(60);
    let st = if cols { &b.col_status } else { &b.row_status };
    let want_basic = cols;
    let set: Vec<HighsInt> = st
        .iter()
        .enumerate()
        .filter(|(_, &s)| (s == HighsBasisStatus::Basic) == want_basic)
        .map(|(k, _)| k as HighsInt)
        .take(1 + g.below(2) as usize)
        .collect();
    if set.is_empty() {
        return;
    }
    op8(g8, |p| {
        p.i(if cols { 115 } else { 119 }).i(set.len() as i64);
        enc_arr_i(p, &Some(set.clone()));
    });
}

/// `scaleCol`/`scaleRow`.
fn gen_scale(g8: &mut G8, g: &mut Gen) {
    let cols = g.coin(50);
    let dim = if cols { g8.nc() } else { g8.nr() };
    let ix = index_v(g, dim);
    let v = scale_v(g);
    op8(g8, |p| {
        p.i(if cols { 121 } else { 122 }).i(ix as i64).d(v);
    });
}

/// One change, getter or objective operation.
fn gen_change(g8: &mut G8, g: &mut Gen) {
    match g.below(100) {
        0..=9 => gen_add_cols(g8, g),
        10..=19 => gen_add_rows(g8, g),
        20..=26 => gen_costs(g8, g),
        27..=36 => gen_bounds(g8, g, true),
        37..=44 => gen_bounds(g8, g, false),
        45..=49 => gen_integrality(g8, g),
        50..=55 => gen_coeff(g8, g),
        56..=63 => gen_getters(g8, g),
        64..=69 => gen_delete(g8, g, true),
        70..=75 => gen_delete(g8, g, false),
        76..=78 => gen_delete_basic(g8, g),
        79..=84 => gen_scale(g8, g),
        85..=87 => {
            let s = if g.coin(50) { -1 } else { 1 };
            op8(g8, |p| {
                p.i(88).i(s);
            });
        }
        _ => {
            let v = pick(g, &[0.0, 1.5, -2.0, INF, f64::NAN, 1e300]);
            op8(g8, |p| {
                p.i(89).d(v);
            });
        }
    }
}

/// An option or operation around the runs: the run options of 8c that
/// matter here, a cleared solver, a basis dropped, an interrupt.
fn gen_context(g8: &mut G8, g: &mut Gen) {
    match g.below(20) {
        0 | 1 => {
            set_int(g8, "simplex_strategy", pick(g, &[0, 1, 1, 4, 4, 2, 3]));
        }
        2 => {
            set_int(g8, "simplex_scale_strategy", g.below(6) as i64);
        }
        3 | 4 => {
            set_int(g8, "simplex_iteration_limit", pick(g, &[0, 1, 2, 5, HighsInt::MAX as i64, HighsInt::MAX as i64]));
        }
        5 => {
            set_double(g8, "time_limit", pick(g, &[0.0, INF, INF, 1e-300]));
        }
        6 => {
            set_int(g8, "log_dev_level", pick(g, &[0, 1, 2, 3]));
        }
        7 => {
            set_int(g8, "highs_debug_level", pick(g, &[0, 0, 1, 2]));
        }
        8 => {
            set_int(g8, "user_objective_scale", pick(g, &[0, 0, 1, -1, 2]));
        }
        9 => {
            set_int(g8, "user_bound_scale", pick(g, &[0, 0, 1, -1, 2]));
        }
        10 => {
            set_bool(g8, "solve_relaxation", g.coin(60));
        }
        11 => {
            set_double(g8, "infinite_cost", pick(g, &[1e20, 10.0, 3.0]));
        }
        12 => {
            set_bool(g8, "allow_unbounded_or_infeasible", g.coin(50));
        }
        13 => {
            simple(g8, pick(g, &[3, 3, 4]));
        }
        14 => {
            simple(g8, 50);
        }
        15 => {
            let at = pick(g, &[-1, 1, 2, 4]);
            callback8(g8, at);
        }
        16 => {
            set_double(g8, "small_matrix_value", pick(g, &[1e-9, 1e-6, 0.3]));
        }
        17 => {
            set_double(g8, "large_matrix_value", pick(g, &[1e15, 1e3, 3.5]));
        }
        18 => {
            set_double(g8, "infinite_bound", pick(g, &[1e20, 1e3, 10.0]));
        }
        _ => {
            set_bool(g8, "output_flag", g.coin(85));
        }
    }
}

/// A random change program: the prologue, an LP, options, a first run,
/// then changes, runs and other operations; the per-iteration callback in
/// part of the programs.
fn changes_program(g: &mut Gen) -> (Prog, String) {
    let mut g8 = G8::new();
    prologue8(&mut g8);
    if g.coin(40) {
        set_int(&mut g8, "log_dev_level", pick(g, &[1, 2, 3]));
    }
    if g.coin(35) {
        callback8(&mut g8, -1);
    }
    if g.coin(60) {
        // Integrality changes: most runs solve the relaxation (the MIP
        // solver is Phase 11)
        set_bool(&mut g8, "solve_relaxation", true);
    }
    if g.coin(20) {
        set_int(&mut g8, "simplex_scale_strategy", pick(g, &[0, 2, 4]));
    }
    if g.coin(30) {
        set_int(&mut g8, "simplex_strategy", pick(g, &[1, 4, 2]));
    }
    if g.coin(8) {
        // Start from an empty model and add to it
        if g.coin(50) {
            let mut lp = HighsLp::new();
            lp.a_matrix_.start_ = vec![0];
            pass_lp8(&mut g8, &lp);
        }
    } else {
        let lp = change_lp(g);
        pass_lp8(&mut g8, &lp);
    }
    run8(&mut g8, g);
    let len = 6 + g.below(25);
    for _ in 0..len {
        match g.below(20) {
            0..=10 => gen_change(&mut g8, g),
            11..=14 => {
                run8(&mut g8, g);
            }
            15 | 16 => gen_context(&mut g8, g),
            17 => gen_names_ops(&mut g8, g),
            18 => {
                // A warm start from the current basis
                let b = g8.h().get_basis().clone();
                if b.col_status.len() == g8.nc().max(0) as usize && b.row_status.len() == g8.nr().max(0) as usize && g8.nr() > 0 {
                    g8.op(|p| {
                        p.i(49);
                        enc_basis(p, &b);
                        p.s(b"");
                    });
                }
            }
            _ => gen_step(&mut g8, g, None),
        }
    }
    run8(&mut g8, g);
    g8.finish()
}

/// Random change programs.
#[test]
fn highs_changes_programs_match() {
    ensure_header();
    let mut g = Gen::new(0x8d8d_0001);
    let mut t = Tally::default();
    for case in 0..n(300) {
        let (p, dir) = changes_program(&mut g);
        check_prog_in("highs changes programs", case, &p, dir);
        t.cases += 1;
    }
    report8(&t, "Highs change programs");
}

// ---------------------------------------------------------------------
// Instances

/// The kind and size of an instance model (read with the port).
fn instance_kind8(path: &str) -> (&'static str, HighsInt, HighsInt, HighsInt) {
    let quiet = HighsOptions::new();
    quiet.output_flag.set(false);
    let Some(mut reader) = highs_rust::io::filereader::Filereader::get_filereader(&quiet.log_options, path.as_bytes()) else {
        return ("unread", 0, 0, 0);
    };
    let mut model = HighsModel::default();
    let r = reader.read_model_from_file(&quiet, path.as_bytes(), &mut model);
    if r != highs_rust::io::filereader::FilereaderRetcode::Ok && r != highs_rust::io::filereader::FilereaderRetcode::Warning {
        return ("unread", 0, 0, 0);
    }
    let lp = &model.lp_;
    let kind = if model.hessian_.dim_ > 0 {
        "QP"
    } else if lp.integrality_.iter().any(|&v| v != HighsVarType::Continuous) {
        "MIP"
    } else {
        "LP"
    };
    (kind, lp.num_col_, lp.num_row_, lp.a_matrix_.value_.len() as HighsInt)
}

/// A scripted program on one instance: read and solve, then change each
/// kind of data and solve again from what the change left.
fn instance_changes_program(g: &mut Gen, path: &str, kind: &str, nc: HighsInt, nr: HighsInt, variant: u64) -> (Prog, String) {
    let mut g8 = G8::new();
    prologue8(&mut g8);
    let small = nc + nr <= 600;
    if small && g.coin(40) {
        set_int(&mut g8, "log_dev_level", pick(g, &[1, 2, 3]));
    }
    if !mps_read_ok(&g8, path) {
        reject("readModel (40): H21/H23 fixed-format reader outside its domain".to_string());
        return g8.finish();
    }
    g8.op(|p| {
        p.i(40).s(path.as_bytes());
    });
    if kind == "MIP" {
        set_bool(&mut g8, "solve_relaxation", true);
    }
    match variant % 4 {
        0 => {}
        1 => {
            set_int(&mut g8, "simplex_strategy", 4);
        }
        2 => {
            set_int(&mut g8, "simplex_scale_strategy", pick(g, &[0, 2, 4]));
        }
        _ => {
            if small {
                callback8(&mut g8, -1);
            }
        }
    }
    run8(&mut g8, g);
    let nc = g8.nc();
    let nr = g8.nr();
    let step = |g: &mut Gen, dim: HighsInt| -> Vec<HighsInt> {
        if dim <= 0 {
            return Vec::new();
        }
        let k = 1 + g.below(dim.min(5) as u64) as usize;
        let mut v: Vec<HighsInt> = (0..k).map(|_| g.below(dim as u64) as HighsInt).collect();
        v.sort();
        v.dedup();
        v
    };
    // Costs
    let set = step(g, nc);
    let costs: Vec<f64> = set.iter().map(|_| small_value(g)).collect();
    op8(&mut g8, |p| {
        p.i(96).i(set.len() as i64);
        enc_arr_i(p, &Some(set.clone()));
        enc_arr_d(p, &Some(costs.clone()));
    });
    run8(&mut g8, g);
    // Column bounds of nonbasic columns, so that statuses move
    let b = g8.h().get_basis().clone();
    let nonbasic: Vec<HighsInt> =
        b.col_status.iter().enumerate().filter(|(_, &s)| s != HighsBasisStatus::Basic).map(|(k, _)| k as HighsInt).take(4).collect();
    if !nonbasic.is_empty() {
        let lp = g8.h().get_lp();
        let (lower, upper): (Vec<f64>, Vec<f64>) = nonbasic
            .iter()
            .map(|&c| {
                let (l, u) = (lp.col_lower_[c as usize], lp.col_upper_[c as usize]);
                match c % 3 {
                    0 => (if l.is_finite() { l - 1.0 } else { -1.0 }, u),
                    1 => (-INF, if u.is_finite() { u } else { 5.0 }),
                    _ => (l, if l.is_finite() { l + 2.0 } else { INF }),
                }
            })
            .unzip();
        op8(&mut g8, |p| {
            p.i(100).i(nonbasic.len() as i64);
            enc_arr_i(p, &Some(nonbasic.clone()));
            enc_arr_d(p, &Some(lower.clone()));
            enc_arr_d(p, &Some(upper.clone()));
        });
        run8(&mut g8, g);
    }
    // Row bounds
    let set = step(g, nr);
    if !set.is_empty() {
        let lp = g8.h().get_lp();
        let (lower, upper): (Vec<f64>, Vec<f64>) = set
            .iter()
            .map(|&r| {
                let (l, u) = (lp.row_lower_[r as usize], lp.row_upper_[r as usize]);
                (if l.is_finite() { l - 0.5 } else { l }, if u.is_finite() { u + 0.5 } else { u })
            })
            .unzip();
        op8(&mut g8, |p| {
            p.i(104).i(set.len() as i64);
            enc_arr_i(p, &Some(set.clone()));
            enc_arr_d(p, &Some(lower.clone()));
            enc_arr_d(p, &Some(upper.clone()));
        });
        run8(&mut g8, g);
    }
    // A new column and a new row (with a valid basis and invert)
    if nr > 0 {
        let rows = step(g, nr);
        let vals: Vec<f64> = rows.iter().map(|_| small_value(g)).collect();
        op8(&mut g8, |p| {
            p.i(82).d(-1.0).d(0.0).d(10.0).i(rows.len() as i64);
            enc_arr_i(p, &Some(rows.clone()));
            enc_arr_d(p, &Some(vals.clone()));
        });
    }
    let nc2 = g8.nc();
    if nc2 > 0 {
        let cols = step(g, nc2);
        let vals: Vec<f64> = cols.iter().map(|_| small_value(g)).collect();
        op8(&mut g8, |p| {
            p.i(86).d(-1e3).d(1e3).i(cols.len() as i64);
            enc_arr_i(p, &Some(cols.clone()));
            enc_arr_d(p, &Some(vals.clone()));
        });
    }
    run8(&mut g8, g);
    // A coefficient, and a scaled column and row
    if g8.nr() > 0 && g8.nc() > 0 {
        let (r, c) = (g.below(g8.nr() as u64) as i64, g.below(g8.nc() as u64) as i64);
        let v = pick(g, &[0.0, 2.5, -1.0]);
        op8(&mut g8, |p| {
            p.i(106).i(r).i(c).d(v);
        });
        run8(&mut g8, g);
        let (r, c) = (g.below(g8.nr() as u64) as i64, g.below(g8.nc() as u64) as i64);
        op8(&mut g8, |p| {
            p.i(121).i(c).d(pick(g, &[2.0, -0.5, 4.0]));
        });
        op8(&mut g8, |p| {
            p.i(122).i(r).d(pick(g, &[0.5, -2.0, 8.0]));
        });
        run8(&mut g8, g);
    }
    // Getters on the changed model
    let (nc, nr) = (g8.nc(), g8.nr());
    if nc > 0 {
        let nnz = g8.h().get_num_nz().max(0) as usize;
        let (from, to) = (0, (nc - 1).min(3));
        op8(&mut g8, |p| {
            p.i(107).i(from).i(to as i64);
            for k in 0..6 {
                enc_out(p, true, if k < 4 { (to + 1) as usize } else { nnz });
            }
        });
    }
    if nr > 0 {
        let nnz = g8.h().get_num_nz().max(0) as usize;
        let mask: Vec<HighsInt> = (0..nr).map(|k| (k % 2) as HighsInt).collect();
        op8(&mut g8, |p| {
            p.i(112);
            enc_arr_i(p, &Some(mask.clone()));
            for k in 0..6 {
                enc_out(p, k != 0, if k < 4 { nr as usize } else { nnz });
            }
        });
    }
    // Deletions: basic columns, rows, then a re-solve
    let b = g8.h().get_basis().clone();
    let basic: Vec<HighsInt> =
        b.col_status.iter().enumerate().filter(|(_, &s)| s == HighsBasisStatus::Basic).map(|(k, _)| k as HighsInt).take(2).collect();
    if !basic.is_empty() && g.coin(70) {
        op8(&mut g8, |p| {
            p.i(115).i(basic.len() as i64);
            enc_arr_i(p, &Some(basic.clone()));
        });
    } else if nc > 1 {
        op8(&mut g8, |p| {
            p.i(114).i(0).i(0);
        });
    }
    let nr = g8.nr();
    if nr > 1 {
        let mut mask = vec![0 as HighsInt; nr as usize];
        mask[g.below(nr as u64) as usize] = 1;
        op8(&mut g8, |p| {
            p.i(120);
            enc_arr_i(p, &Some(mask.clone()));
        });
    }
    run8(&mut g8, g);
    // Integrality (a MIP's relaxation) and the objective
    if g8.nc() > 0 {
        let col = g.below(g8.nc() as u64) as i64;
        op8(&mut g8, |p| {
            p.i(90).i(col).i(pick(g, &[1, 0, 2]));
        });
        set_bool(&mut g8, "solve_relaxation", true);
    }
    op8(&mut g8, |p| {
        p.i(88).i(-1);
    });
    op8(&mut g8, |p| {
        p.i(89).d(3.25);
    });
    run8(&mut g8, g);
    g8.finish()
}

/// The models of `check/instances`: the LPs with scripted changes and
/// re-solves, the MIPs as relaxations, the QPs up to their solver (the
/// changes themselves are compared; the runs end at the QP stub).
#[test]
fn highs_changes_on_instances_match() {
    ensure_header();
    let mut g = Gen::new(0x8d8d_0002);
    let mut t = Tally::default();
    let files = instance_files();
    let mut case = 0;
    let infos: Vec<(String, &'static str, HighsInt, HighsInt, HighsInt)> = files
        .iter()
        .map(|(p, _)| {
            let (k, nc, nr, nnz) = instance_kind8(p);
            (p.clone(), k, nc, nr, nnz)
        })
        .collect();
    for round in 0..n(1) {
        for (k, (path, kind, nc, nr, nnz)) in infos.iter().enumerate() {
            if *kind == "unread" {
                continue;
            }
            // The dumps hold the whole model after every operation: the
            // largest models are left to the 8c gate
            if *nnz > 20000 {
                continue;
            }
            let (p, dir) = instance_changes_program(&mut g, path, kind, *nc, *nr, round + k as u64);
            check_prog_in("highs changes on instances", case, &p, dir);
            case += 1;
            t.cases += 1;
        }
    }
    report8(&t, "Highs changes on the instance models");
}

// ---------------------------------------------------------------------
// Edges

fn lp_from8(cost: &[f64], cl: &[f64], cu: &[f64], rows: &[(&[f64], f64, f64)]) -> HighsLp {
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

/// A feasible LP needing several iterations (as 8c's `edge_lp_iter`).
fn edge_lp8() -> HighsLp {
    lp_from8(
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

fn named(mut lp: HighsLp) -> HighsLp {
    lp.col_names_ = (0..lp.num_col_).map(|k| format!("x{k}").into_bytes()).collect();
    lp.row_names_ = (0..lp.num_row_).map(|k| format!("y{k}").into_bytes()).collect();
    lp
}

fn add_cols8(
    g8: &mut G8,
    n: i64,
    cost: Option<&[f64]>,
    lower: Option<&[f64]>,
    upper: Option<&[f64]>,
    nnz: i64,
    start: Option<&[HighsInt]>,
    index: Option<&[HighsInt]>,
    value: Option<&[f64]>,
) {
    op8(g8, |p| {
        p.i(83).i(n);
        enc_arr_d(p, &cost.map(|v| v.to_vec()));
        enc_arr_d(p, &lower.map(|v| v.to_vec()));
        enc_arr_d(p, &upper.map(|v| v.to_vec()));
        p.i(nnz);
        enc_arr_i(p, &start.map(|v| v.to_vec()));
        enc_arr_i(p, &index.map(|v| v.to_vec()));
        enc_arr_d(p, &value.map(|v| v.to_vec()));
    });
}

#[allow(clippy::too_many_arguments)]
fn add_rows8(
    g8: &mut G8,
    n: i64,
    lower: Option<&[f64]>,
    upper: Option<&[f64]>,
    nnz: i64,
    start: Option<&[HighsInt]>,
    index: Option<&[HighsInt]>,
    value: Option<&[f64]>,
) {
    op8(g8, |p| {
        p.i(87).i(n);
        enc_arr_d(p, &lower.map(|v| v.to_vec()));
        enc_arr_d(p, &upper.map(|v| v.to_vec()));
        p.i(nnz);
        enc_arr_i(p, &start.map(|v| v.to_vec()));
        enc_arr_i(p, &index.map(|v| v.to_vec()));
        enc_arr_d(p, &value.map(|v| v.to_vec()));
    });
}

fn get8(g8: &mut G8, op: i64, sel: &dyn Fn(&mut Prog), caps: [Option<usize>; 6]) {
    op8(g8, |p| {
        p.i(op);
        sel(p);
        for c in caps {
            enc_out(p, c.is_some(), c.unwrap_or(0));
        }
    });
}

fn set8(g8: &mut G8, op: i64, n: i64, set: Option<&[HighsInt]>, rest: &dyn Fn(&mut Prog)) {
    op8(g8, |p| {
        p.i(op).i(n);
        enc_arr_i(p, &set.map(|v| v.to_vec()));
        rest(p);
    });
}

fn mask8(g8: &mut G8, op: i64, mask: Option<&[HighsInt]>, rest: &dyn Fn(&mut Prog)) {
    op8(g8, |p| {
        p.i(op);
        enc_arr_i(p, &mask.map(|v| v.to_vec()));
        rest(p);
    });
}

fn d_arr(v: Option<&[f64]>) -> impl Fn(&mut Prog) + '_ {
    move |p: &mut Prog| enc_arr_d(p, &v.map(|v| v.to_vec()))
}

fn edge_programs8() -> Vec<(&'static str, Prog, String, usize)> {
    let mut out = Vec::new();
    let mut add = |name: &'static str, f: &dyn Fn(&mut G8)| {
        let mut g8 = G8::new();
        let before: u64 = REJECTIONS.with(|c| c.borrow().values().sum());
        prologue8(&mut g8);
        f(&mut g8);
        let after: u64 = REJECTIONS.with(|c| c.borrow().values().sum());
        let (p, dir) = g8.finish();
        out.push((name, p, dir, (after - before) as usize));
    };
    let run = |g8: &mut G8| {
        run_counted(g8);
    };
    let all6 = |n: usize, nnz: usize| [Some(n), Some(n), Some(n), Some(n), Some(nnz), Some(nnz)];

    add("addCols and addVars: argument errors and empty models", &|g8| {
        // Adding to an empty model
        add_cols8(g8, 2, Some(&[1.0, 2.0]), Some(&[0.0, 0.0]), Some(&[1.0, INF]), 0, None, None, None);
        add_cols8(g8, 1, Some(&[1.0]), Some(&[0.0]), Some(&[1.0]), 1, Some(&[0]), Some(&[0]), Some(&[1.0]));
        add_cols8(g8, -1, None, None, None, 0, None, None, None);
        add_cols8(g8, 1, Some(&[1.0]), Some(&[0.0]), Some(&[1.0]), -1, None, None, None);
        add_cols8(g8, 0, None, None, None, 0, None, None, None);
        add_cols8(g8, 1, None, Some(&[0.0]), Some(&[1.0]), 0, None, None, None);
        add_cols8(g8, 1, Some(&[1.0]), None, Some(&[1.0]), 0, None, None, None);
        add_cols8(g8, 1, Some(&[1.0]), Some(&[0.0]), None, 0, None, None, None);
        for k in 0..3 {
            let s: Option<&[HighsInt]> = if k == 0 { None } else { Some(&[0]) };
            let i: Option<&[HighsInt]> = if k == 1 { None } else { Some(&[0]) };
            let v: Option<&[f64]> = if k == 2 { None } else { Some(&[1.0]) };
            add_cols8(g8, 1, Some(&[1.0]), Some(&[0.0]), Some(&[1.0]), 1, s, i, v);
        }
        op8(g8, |p| {
            p.i(84).d(0.0).d(INF);
        });
        op8(g8, |p| {
            p.i(85).i(0);
            enc_arr_d(p, &None);
            enc_arr_d(p, &None);
        });
        op8(g8, |p| {
            p.i(85).i(-3);
            enc_arr_d(p, &None);
            enc_arr_d(p, &None);
        });
        op8(g8, |p| {
            p.i(85).i(2);
            enc_arr_d(p, &None);
            enc_arr_d(p, &Some(vec![1.0, 2.0]));
        });
        op8(g8, |p| {
            p.i(85).i(2);
            enc_arr_d(p, &Some(vec![-1.0, -INF]));
            enc_arr_d(p, &Some(vec![1.0, 2.0]));
        });
        run(g8);
        // addCol with entries but no rows
        op8(g8, |p| {
            p.i(82).d(1.0).d(0.0).d(1.0).i(1);
            enc_arr_i(p, &Some(vec![0]));
            enc_arr_d(p, &Some(vec![1.0]));
        });
        // Rows to the model without rows, then columns with entries
        add_rows8(g8, 2, Some(&[-INF, 0.0]), Some(&[4.0, INF]), 0, None, None, None);
        add_rows8(g8, 1, Some(&[0.0]), Some(&[1.0]), 2, Some(&[0]), Some(&[0, 1]), Some(&[1.0, 1.0]));
        op8(g8, |p| {
            p.i(82).d(-1.0).d(0.0).d(3.0).i(2);
            enc_arr_i(p, &Some(vec![0, 2]));
            enc_arr_d(p, &Some(vec![1.0, 2.0]));
        });
        run(g8);
    });

    add("addCols and addRows: costs, bounds and matrices assessed", &|g8| {
        pass_lp8(g8, &edge_lp8());
        run(g8);
        // Infinite costs, inconsistent and infinite bounds, bound errors
        add_cols8(g8, 4, Some(&[1e20, -INF, 2e25, 1.0]), Some(&[0.0, -1e25, 3.0, 0.0]), Some(&[1.0, 1e21, 1.0, 2.0]), 0, None, None, None);
        add_cols8(g8, 2, Some(&[1.0, 1.0]), Some(&[INF, 0.0]), Some(&[INF, 1.0]), 0, None, None, None);
        add_cols8(g8, 2, Some(&[1.0, 1.0]), Some(&[0.0, -INF]), Some(&[1.0, -INF]), 0, None, None, None);
        add_cols8(g8, 1, Some(&[1.0]), Some(&[f64::NAN]), Some(&[1.0]), 0, None, None, None);
        add_cols8(g8, 1, Some(&[f64::NAN]), Some(&[0.0]), Some(&[1.0]), 0, None, None, None);
        // Matrices: starts, indices, values
        let c3 = Some(&[1.0, 2.0, 3.0][..]);
        let l3 = Some(&[0.0, 0.0, 0.0][..]);
        let u3 = Some(&[1.0, 1.0, 1.0][..]);
        add_cols8(g8, 3, c3, l3, u3, 4, Some(&[1, 2, 3]), Some(&[0, 1, 2, 3]), Some(&[1.0; 4]));
        add_cols8(g8, 3, c3, l3, u3, 4, Some(&[0, 3, 2]), Some(&[0, 1, 2, 3]), Some(&[1.0; 4]));
        add_cols8(g8, 3, c3, l3, u3, 4, Some(&[0, 2, 5]), Some(&[0, 1, 2, 3]), Some(&[1.0; 4]));
        add_cols8(g8, 3, c3, l3, u3, 4, Some(&[0, 2, 3]), Some(&[0, 4, 2, 3]), Some(&[1.0; 4]));
        add_cols8(g8, 3, c3, l3, u3, 4, Some(&[0, 2, 3]), Some(&[0, -1, 2, 3]), Some(&[1.0; 4]));
        add_cols8(g8, 3, c3, l3, u3, 4, Some(&[0, 2, 3]), Some(&[0, 0, 2, 3]), Some(&[1.0; 4]));
        add_cols8(g8, 3, c3, l3, u3, 4, Some(&[0, 2, 3]), Some(&[0, 1, 2, 3]), Some(&[1e-10, 1.0, 0.0, 2.0]));
        add_cols8(g8, 3, c3, l3, u3, 4, Some(&[0, 2, 3]), Some(&[0, 1, 2, 3]), Some(&[1e16, 1.0, 1.0, 2.0]));
        add_cols8(g8, 3, c3, l3, u3, 4, Some(&[0, 2, 3]), Some(&[0, 1, 2, 3]), Some(&[INF, 1.0, -1.0, 2.0]));
        add_cols8(g8, 3, c3, l3, u3, 4, Some(&[0, 2, 3]), Some(&[0, 1, 2, 3]), Some(&[0.5, 1.0, -1.0, 2.0]));
        run(g8);
        add_rows8(g8, 1, Some(&[INF]), Some(&[INF]), 0, None, None, None);
        add_rows8(g8, 2, Some(&[2.0, -1e30]), Some(&[1.0, 1e30]), 0, None, None, None);
        let nc = g8.nc();
        add_rows8(g8, 2, Some(&[0.0, -1.0]), Some(&[5.0, 1.0]), 3, Some(&[0, 2]), Some(&[0, nc, 1]), Some(&[1.0; 3]));
        add_rows8(g8, 2, Some(&[0.0, -1.0]), Some(&[5.0, 1.0]), 3, Some(&[0, 2]), Some(&[0, 1, 1]), Some(&[1.0, 2.0, 3.0]));
        add_rows8(g8, 2, Some(&[0.0, -1.0]), Some(&[5.0, 1.0]), 3, Some(&[0, 2]), Some(&[0, 1, 1]), Some(&[1e-12, 2.0, 3.0]));
        add_rows8(g8, 2, Some(&[0.0, -1.0]), Some(&[5.0, 1.0]), 3, Some(&[1, 2]), Some(&[0, 1, 1]), Some(&[1.0, 2.0, 3.0]));
        add_rows8(g8, 2, Some(&[0.0, -1.0]), Some(&[5.0, 1.0]), 3, Some(&[0, 2]), Some(&[0, 3, 1]), Some(&[1e-9, -2.0, 3.0]));
        add_rows8(g8, -1, None, None, 0, None, None, None);
        add_rows8(g8, 1, Some(&[0.0]), Some(&[1.0]), -2, None, None, None);
        add_rows8(g8, 0, None, None, 0, None, None, None);
        add_rows8(g8, 1, None, Some(&[1.0]), 0, None, None, None);
        add_rows8(g8, 1, Some(&[0.0]), None, 0, None, None, None);
        for k in 0..3 {
            let s: Option<&[HighsInt]> = if k == 0 { None } else { Some(&[0]) };
            let i: Option<&[HighsInt]> = if k == 1 { None } else { Some(&[0]) };
            let v: Option<&[f64]> = if k == 2 { None } else { Some(&[1.0]) };
            add_rows8(g8, 1, Some(&[0.0]), Some(&[1.0]), 1, s, i, v);
        }
        op8(g8, |p| {
            p.i(86).d(-INF).d(2.0).i(2);
            enc_arr_i(p, &Some(vec![0, 4]));
            enc_arr_d(p, &Some(vec![1.0, 1.0]));
        });
        run(g8);
    });

    add("add with a solved, scaled LP, names and a Hessian", &|g8| {
        set_int(g8, "simplex_scale_strategy", 4);
        pass_lp8(g8, &named(edge_lp8()));
        callback8(g8, -1);
        set_int(g8, "log_dev_level", 2);
        run(g8);
        add_cols8(g8, 2, Some(&[-1.0, 0.5]), Some(&[0.0, -INF]), Some(&[2.0, INF]), 3, Some(&[0, 2]), Some(&[0, 3, 1]), Some(&[64.0, 0.01, 3.0]));
        op8(g8, |p| {
            p.i(54).s(b"x6");
        });
        op8(g8, |p| {
            p.i(54).s(b"");
        });
        run(g8);
        add_rows8(g8, 2, Some(&[-INF, 0.0]), Some(&[3.0, 2.0]), 4, Some(&[0, 2]), Some(&[0, 5, 1, 6]), Some(&[1000.0, 0.125, 1.0, 1.0]));
        op8(g8, |p| {
            p.i(55).s(b"y1");
        });
        op8(g8, |p| {
            p.i(55).s(b"");
        });
        run(g8);
        // A QP: the Hessian is extended with zero diagonal entries
        let qp = HighsModel { lp_: edge_lp8(), hessian_: diag_hessian(5) };
        pass_model8(g8, &qp);
        add_cols8(g8, 2, Some(&[1.0, 1.0]), Some(&[0.0, 0.0]), Some(&[1.0, 1.0]), 0, None, None, None);
        op8(g8, |p| {
            p.i(114).i(1).i(2);
        });
        op8(g8, |p| {
            p.i(84).d(-1.0).d(1.0);
        });
        set8(g8, 115, 2, Some(&[0, 4]), &|_| {});
    });

    add("costs, sense and offset with a dual solution", &|g8| {
        pass_lp8(g8, &edge_lp8());
        run(g8);
        op8(g8, |p| {
            p.i(94).i(1).d(-5.0);
        });
        run(g8);
        op8(g8, |p| {
            p.i(94).i(5).d(1.0);
        });
        op8(g8, |p| {
            p.i(94).i(-1).d(1.0);
        });
        op8(g8, |p| {
            p.i(95).i(0).i(2);
            enc_arr_d(p, &Some(vec![1e20, -1e21, INF]));
        });
        run(g8);
        op8(g8, |p| {
            p.i(95).i(2).i(1);
            enc_arr_d(p, &None);
        });
        op8(g8, |p| {
            p.i(95).i(1).i(2);
            enc_arr_d(p, &None);
        });
        op8(g8, |p| {
            p.i(95).i(-1).i(2);
            enc_arr_d(p, &Some(vec![1.0; 4]));
        });
        op8(g8, |p| {
            p.i(95).i(3).i(5);
            enc_arr_d(p, &Some(vec![1.0; 3]));
        });
        set8(g8, 96, 3, Some(&[4, 0, 2]), &d_arr(Some(&[1.0, -1.0, 2.0])));
        run(g8);
        set8(g8, 96, 3, Some(&[1, 0, 1]), &d_arr(Some(&[1.0, -1.0, 2.0])));
        set8(g8, 96, 2, Some(&[0, 5]), &d_arr(Some(&[1.0, -1.0])));
        set8(g8, 96, 2, Some(&[-2, 1]), &d_arr(Some(&[1.0, -1.0])));
        set8(g8, 96, -1, Some(&[0]), &d_arr(Some(&[1.0])));
        set8(g8, 96, 0, None, &d_arr(None));
        set8(g8, 96, 1, None, &d_arr(Some(&[1.0])));
        set8(g8, 96, 1, Some(&[0]), &d_arr(None));
        mask8(g8, 97, Some(&[1, 0, 2, 0, -1]), &d_arr(Some(&[0.5, 9.0, 0.25, 9.0, -0.125])));
        mask8(g8, 97, None, &d_arr(Some(&[1.0; 5])));
        mask8(g8, 97, Some(&[1; 5]), &d_arr(None));
        mask8(g8, 97, Some(&[0; 5]), &d_arr(Some(&[1.0; 5])));
        run(g8);
        for s in [1, -1, -1, 1] {
            op8(g8, |p| {
                p.i(88).i(s);
            });
            run(g8);
        }
        for v in [2.5, -1.0, INF, 0.0] {
            op8(g8, |p| {
                p.i(89).d(v);
            });
            op8(g8, |p| {
                p.i(123);
            });
        }
        // Infinite costs present when the costs change
        set8(g8, 96, 1, Some(&[2]), &d_arr(Some(&[-INF])));
        run(g8);
        set8(g8, 96, 1, Some(&[2]), &d_arr(Some(&[1.0])));
        run(g8);
        // An empty model
        simple(g8, 2);
        mask8(g8, 97, None, &d_arr(None));
        op8(g8, |p| {
            p.i(95).i(0).i(-1);
            enc_arr_d(p, &None);
        });
    });

    add("bounds: nonbasic statuses move, errors, feasibility without a basis", &|g8| {
        pass_lp8(g8, &edge_lp8());
        set_int(g8, "log_dev_level", 1);
        callback8(g8, -1);
        run(g8);
        // Every kind of bound for every column, then a hot start
        let kinds = [(-INF, INF), (0.0, INF), (-INF, 1.0), (2.0, 2.0), (-1.0, 3.0), (-3.0, 1.0)];
        for (k, (l, u)) in kinds.iter().enumerate() {
            op8(g8, |p| {
                p.i(98).i((k % 5) as i64).d(*l).d(*u);
            });
            run(g8);
        }
        // Free nonbasic columns and rows boxed again: the definitive
        // status (zero) decides the simplex move of the hot start
        for c in 0..5 {
            op8(g8, |p| {
                p.i(98).i(c).d(-INF).d(INF);
            });
            run(g8);
            op8(g8, |p| {
                p.i(98).i(c).d(-3.0 + c as f64).d(2.0 + c as f64);
            });
            run(g8);
        }
        for r in 0..4 {
            op8(g8, |p| {
                p.i(102).i(r).d(-INF).d(INF);
            });
            run(g8);
            op8(g8, |p| {
                p.i(102).i(r).d(-5.0 + r as f64).d(6.0);
            });
            run(g8);
        }
        op8(g8, |p| {
            p.i(99).i(0).i(4);
            enc_arr_d(p, &Some(vec![-1.0, -1.0, 0.0, -INF, -1.0]));
            enc_arr_d(p, &Some(vec![4.0, 3.0, 2.0, INF, 1.0]));
        });
        run(g8);
        for (lower, upper) in [(INF, INF), (-INF, -INF), (f64::NAN, 1.0), (1e20, 1e21), (-1e25, 1e25), (3.0, 1.0)] {
            op8(g8, |p| {
                p.i(98).i(3).d(lower).d(upper);
            });
            op8(g8, |p| {
                p.i(102).i(1).d(lower).d(upper);
            });
        }
        run(g8);
        op8(g8, |p| {
            p.i(99).i(1).i(0);
            enc_arr_d(p, &None);
            enc_arr_d(p, &None);
        });
        op8(g8, |p| {
            p.i(99).i(0).i(1);
            enc_arr_d(p, &None);
            enc_arr_d(p, &Some(vec![1.0, 1.0]));
        });
        op8(g8, |p| {
            p.i(99).i(0).i(1);
            enc_arr_d(p, &Some(vec![1.0, 1.0]));
            enc_arr_d(p, &None);
        });
        op8(g8, |p| {
            p.i(103).i(0).i(9);
            enc_arr_d(p, &Some(vec![1.0; 10]));
            enc_arr_d(p, &Some(vec![1.0; 10]));
        });
        for (code, dim) in [(100, 5), (104, 4)] {
            set8(g8, code, 2, Some(&[1, 1]), &|p| {
                enc_arr_d(p, &Some(vec![0.0, 0.0]));
                enc_arr_d(p, &Some(vec![1.0, 1.0]));
            });
            set8(g8, code, 2, Some(&[dim, 0]), &|p| {
                enc_arr_d(p, &Some(vec![0.0, 0.0]));
                enc_arr_d(p, &Some(vec![1.0, 1.0]));
            });
            set8(g8, code, -2, Some(&[0]), &|p| {
                enc_arr_d(p, &Some(vec![0.0]));
                enc_arr_d(p, &Some(vec![1.0]));
            });
            set8(g8, code, 0, None, &|p| {
                enc_arr_d(p, &None);
                enc_arr_d(p, &None);
            });
            set8(g8, code, 1, None, &|p| {
                enc_arr_d(p, &Some(vec![0.0]));
                enc_arr_d(p, &Some(vec![1.0]));
            });
            set8(g8, code, 1, Some(&[0]), &|p| {
                enc_arr_d(p, &None);
                enc_arr_d(p, &Some(vec![1.0]));
            });
            set8(g8, code, 1, Some(&[0]), &|p| {
                enc_arr_d(p, &Some(vec![0.0]));
                enc_arr_d(p, &None);
            });
            set8(g8, code, 3, Some(&[2, 0, 1]), &|p| {
                enc_arr_d(p, &Some(vec![-1.0, -INF, 0.0]));
                enc_arr_d(p, &Some(vec![1.0, 4.0, INF]));
            });
            let m: Vec<HighsInt> = (0..dim).map(|k| (k % 2) as HighsInt).collect();
            let lo: Vec<f64> = (0..dim).map(|k| -(k as f64)).collect();
            let up: Vec<f64> = (0..dim).map(|k| k as f64 + 0.5).collect();
            mask8(g8, code + 1, Some(&m), &|p| {
                enc_arr_d(p, &Some(lo.clone()));
                enc_arr_d(p, &Some(up.clone()));
            });
            mask8(g8, code + 1, None, &|p| {
                enc_arr_d(p, &Some(lo.clone()));
                enc_arr_d(p, &Some(up.clone()));
            });
            mask8(g8, code + 1, Some(&m), &|p| {
                enc_arr_d(p, &None);
                enc_arr_d(p, &Some(up.clone()));
            });
            mask8(g8, code + 1, Some(&m), &|p| {
                enc_arr_d(p, &Some(lo.clone()));
                enc_arr_d(p, &None);
            });
            run(g8);
        }
        // Without a basis: a feasible solution is kept (setBasis())
        pass_lp8(g8, &edge_lp8());
        run(g8);
        simple(g8, 50);
        op8(g8, |p| {
            p.i(98).i(0).d(-1.0).d(10.0);
        });
        op8(g8, |p| {
            p.i(102).i(0).d(-INF).d(100.0);
        });
        op8(g8, |p| {
            p.i(98).i(0).d(5.0).d(10.0);
        });
        run(g8);
        simple(g8, 50);
        op8(g8, |p| {
            p.i(102).i(3).d(50.0).d(100.0);
        });
        // On an empty model
        simple(g8, 2);
        mask8(g8, 101, None, &|p| {
            enc_arr_d(p, &None);
            enc_arr_d(p, &None);
        });
        mask8(g8, 105, None, &|p| {
            enc_arr_d(p, &None);
            enc_arr_d(p, &None);
        });
    });

    add("integrality and relaxations", &|g8| {
        pass_lp8(g8, &edge_lp8());
        run(g8);
        op8(g8, |p| {
            p.i(90).i(0).i(1);
        });
        run(g8);
        set_bool(g8, "solve_relaxation", true);
        run(g8);
        op8(g8, |p| {
            p.i(90).i(0).i(0);
        });
        op8(g8, |p| {
            p.i(90).i(9).i(1);
        });
        op8(g8, |p| {
            p.i(91).i(0).i(4);
            enc_arr_i(p, &Some(vec![0, 1, 2, 3, 4]));
        });
        run(g8);
        op8(g8, |p| {
            p.i(91).i(1).i(0);
            enc_arr_i(p, &None);
        });
        op8(g8, |p| {
            p.i(91).i(0).i(1);
            enc_arr_i(p, &None);
        });
        op8(g8, |p| {
            p.i(91).i(-1).i(1);
            enc_arr_i(p, &Some(vec![0; 3]));
        });
        op8(g8, |p| {
            p.i(91).i(0).i(5);
            enc_arr_i(p, &Some(vec![0; 6]));
        });
        let t = |v: &[HighsInt]| -> Box<dyn Fn(&mut Prog)> {
            let v = v.to_vec();
            Box::new(move |p: &mut Prog| enc_arr_i(p, &Some(v.clone())))
        };
        set8(g8, 92, 2, Some(&[3, 1]), &*t(&[2, 3]));
        set8(g8, 92, 2, Some(&[3, 3]), &*t(&[2, 3]));
        set8(g8, 92, 2, Some(&[3, 7]), &*t(&[2, 3]));
        set8(g8, 92, -1, Some(&[3]), &*t(&[2]));
        set8(g8, 92, 0, None, &|p| enc_arr_i(p, &None));
        set8(g8, 92, 1, None, &*t(&[2]));
        set8(g8, 92, 1, Some(&[0]), &|p| enc_arr_i(p, &None));
        mask8(g8, 93, Some(&[1, 0, 1, 0, 1]), &*t(&[0, 4, 0, 4, 0]));
        mask8(g8, 93, None, &*t(&[0; 5]));
        mask8(g8, 93, Some(&[1; 5]), &|p| enc_arr_i(p, &None));
        mask8(g8, 93, Some(&[1; 5]), &*t(&[0; 5]));
        set_bool(g8, "solve_relaxation", false);
        run(g8);
        // Semi-variables with inconsistent bounds
        op8(g8, |p| {
            p.i(98).i(2).d(3.0).d(1.0);
        });
        op8(g8, |p| {
            p.i(90).i(2).i(2);
        });
        run(g8);
        op8(g8, |p| {
            p.i(90).i(2).i(3);
        });
        set_bool(g8, "solve_relaxation", true);
        run(g8);
        simple(g8, 2);
        mask8(g8, 93, None, &|p| enc_arr_i(p, &None));
        op8(g8, |p| {
            p.i(91).i(0).i(-1);
            enc_arr_i(p, &None);
        });
    });

    add("coefficients: existing, new, zero, tiny, errors", &|g8| {
        pass_lp8(g8, &edge_lp8());
        run(g8);
        for (r, c, v) in [(0, 0, 2.0), (0, 4, 1.5), (1, 3, 0.0), (1, 0, 0.0), (2, 1, 1e-10), (3, 2, 1e-10), (2, 2, -0.0), (3, 4, 5e-10)] {
            op8(g8, |p| {
                p.i(106).i(r).i(c).d(v);
            });
            op8(g8, |p| {
                p.i(113).i(r).i(c);
            });
        }
        run(g8);
        for (r, c, v) in [(-1, 0, 1.0), (4, 0, 1.0), (0, -1, 1.0), (0, 5, 1.0), (0, 0, 1e15), (0, 0, -INF), (0, 0, 2e300)] {
            op8(g8, |p| {
                p.i(106).i(r).i(c).d(v);
            });
            op8(g8, |p| {
                p.i(113).i(r).i(c);
            });
        }
        // A basic column made zero: the basis is alien, then singular
        let b = g8.h().get_basis().clone();
        if let Some(c) = b.col_status.iter().position(|&s| s == HighsBasisStatus::Basic) {
            for r in 0..4 {
                op8(g8, |p| {
                    p.i(106).i(r).i(c as i64).d(0.0);
                });
            }
        }
        run(g8);
        // Row-wise matrix: getCoeff, then changeCoeff makes it column-wise
        op8(g8, |p| {
            p.i(71).i(3);
        });
        op8(g8, |p| {
            p.i(113).i(1).i(2);
        });
        op8(g8, |p| {
            p.i(106).i(1).i(2).d(7.0);
        });
        op8(g8, |p| {
            p.i(106).i(0).i(0).d(f64::NAN);
        });
        set_double(g8, "small_matrix_value", 0.6);
        op8(g8, |p| {
            p.i(106).i(1).i(2).d(0.5);
        });
        op8(g8, |p| {
            p.i(106).i(2).i(0).d(0.5);
        });
    });

    add("getCols, getRows, getCoeff", &|g8| {
        pass_lp8(g8, &edge_lp8());
        let nnz = g8.h().get_num_nz() as usize;
        for rowwise in [false, true] {
            if rowwise {
                op8(g8, |p| {
                    p.i(71).i(3);
                });
            }
            for op in [107, 110] {
                let dim: HighsInt = if op == 107 { 5 } else { 4 };
                for (from, to) in [(0, dim - 1), (1, 2), (2, 1), (-1, 0), (0, dim), (3, 3)] {
                    get8(g8, op, &|p: &mut Prog| {
                        p.i(from as i64).i(to as i64);
                    }, all6(dim as usize, nnz));
                }
                get8(g8, op, &|p: &mut Prog| {
                    p.i(0).i(1);
                }, [None, Some(2), None, None, Some(nnz), None]);
                get8(g8, op, &|p: &mut Prog| {
                    p.i(0).i(1);
                }, [None, None, None, Some(2), None, Some(nnz)]);
                get8(g8, op, &|p: &mut Prog| {
                    p.i(0).i(1);
                }, [None; 6]);
                get8(g8, op, &|p: &mut Prog| {
                    p.i(0).i(1);
                }, [Some(5), Some(5), Some(5), Some(5), Some(nnz + 3), Some(nnz + 3)]);
                for (n, set) in [(2, Some(vec![0, 2])), (2, Some(vec![2, 0])), (2, Some(vec![1, 1])), (1, Some(vec![dim])), (-1, Some(vec![0])), (0, None), (1, None), (2, Some(vec![1, 3, 7]))] {
                    get8(g8, op + 1, &|p: &mut Prog| {
                        p.i(n);
                        enc_arr_i(p, &set);
                    }, all6(dim as usize, nnz));
                }
                for mask in [Some(vec![1; dim as usize]), Some(vec![0; dim as usize]), Some((0..dim).map(|k| k % 2).collect()), None] {
                    get8(g8, op + 2, &|p: &mut Prog| {
                        enc_arr_i(p, &mask);
                    }, all6(dim as usize, nnz));
                }
            }
            for (r, c) in [(0, 0), (1, 4), (3, 3), (-1, 0), (4, 0), (0, -2), (0, 5)] {
                op8(g8, |p| {
                    p.i(113).i(r).i(c);
                });
            }
        }
        // An empty model
        simple(g8, 2);
        get8(g8, 109, &|p: &mut Prog| enc_arr_i(p, &None), [Some(0); 6]);
        get8(g8, 112, &|p: &mut Prog| enc_arr_i(p, &None), [Some(0); 6]);
        get8(g8, 107, &|p: &mut Prog| {
            p.i(0).i(0);
        }, [Some(0); 6]);
        op8(g8, |p| {
            p.i(113).i(0).i(0);
        });
    });

    add("deleteCols, deleteVars: basis kept or invalidated, masks, names", &|g8| {
        set_int(g8, "simplex_scale_strategy", 2);
        pass_lp8(g8, &named(edge_lp8()));
        run(g8);
        // Nothing deleted: reversed interval, zero mask
        op8(g8, |p| {
            p.i(114).i(3).i(1);
        });
        mask8(g8, 116, Some(&[0; 5]), &|_| {});
        // Nonbasic columns (the basis stays valid), then a re-solve
        let b = g8.h().get_basis().clone();
        let nonbasic: Vec<HighsInt> = b.col_status.iter().enumerate().filter(|(_, &s)| s != HighsBasisStatus::Basic).map(|(k, _)| k as HighsInt).collect();
        if let Some(&c) = nonbasic.first() {
            set8(g8, 115, 1, Some(&[c]), &|_| {});
        }
        op8(g8, |p| {
            p.i(54).s(b"x4");
        });
        run(g8);
        // A basic column
        let b = g8.h().get_basis().clone();
        if let Some(c) = b.col_status.iter().position(|&s| s == HighsBasisStatus::Basic) {
            op8(g8, |p| {
                p.i(117).i(0).i(c as i64).i(c as i64);
            });
        }
        run(g8);
        for (from, to) in [(-1, 0), (0, 9)] {
            op8(g8, |p| {
                p.i(114).i(from).i(to);
            });
        }
        set8(g8, 115, 2, Some(&[1, 0]), &|_| {});
        set8(g8, 115, 2, Some(&[0, 0]), &|_| {});
        set8(g8, 115, 1, Some(&[7]), &|_| {});
        set8(g8, 115, -1, Some(&[0]), &|_| {});
        set8(g8, 115, 0, None, &|_| {});
        set8(g8, 115, 1, None, &|_| {});
        mask8(g8, 116, None, &|_| {});
        op8(g8, |p| {
            p.i(117).i(1).i(1);
            enc_arr_i(p, &Some(vec![0]));
        });
        let nc = g8.nc() as usize;
        let mut m = vec![0; nc];
        if nc > 1 {
            m[1] = 5;
        }
        op8(g8, |p| {
            p.i(117).i(2);
            enc_arr_i(p, &Some(m.clone()));
        });
        run(g8);
        // Everything
        op8(g8, |p| {
            p.i(114).i(0).i(g8_nc_minus_one());
        });
        run(g8);
        mask8(g8, 116, None, &|_| {});
    });

    add("deleteRows: basic and nonbasic logicals, everything", &|g8| {
        pass_lp8(g8, &named(edge_lp8()));
        set_int(g8, "simplex_strategy", 4);
        run(g8);
        op8(g8, |p| {
            p.i(118).i(2).i(0);
        });
        let b = g8.h().get_basis().clone();
        if let Some(r) = b.row_status.iter().position(|&s| s == HighsBasisStatus::Basic) {
            set8(g8, 119, 1, Some(&[r as HighsInt]), &|_| {});
        }
        op8(g8, |p| {
            p.i(55).s(b"y3");
        });
        run(g8);
        let b = g8.h().get_basis().clone();
        if let Some(r) = b.row_status.iter().position(|&s| s != HighsBasisStatus::Basic) {
            let mut m = vec![0; b.row_status.len()];
            m[r] = 1;
            mask8(g8, 120, Some(&m), &|_| {});
        }
        run(g8);
        for (from, to) in [(-1, 0), (0, 9)] {
            op8(g8, |p| {
                p.i(118).i(from).i(to);
            });
        }
        set8(g8, 119, 2, Some(&[1, 0]), &|_| {});
        set8(g8, 119, 1, Some(&[7]), &|_| {});
        set8(g8, 119, -1, Some(&[0]), &|_| {});
        set8(g8, 119, 0, None, &|_| {});
        set8(g8, 119, 1, None, &|_| {});
        mask8(g8, 120, None, &|_| {});
        let nr = g8.nr();
        op8(g8, |p| {
            p.i(118).i(0).i((nr - 1) as i64);
        });
        run(g8);
        mask8(g8, 120, None, &|_| {});
        add_rows8(g8, 1, Some(&[-INF]), Some(&[1.0]), 2, Some(&[0]), Some(&[0, 1]), Some(&[1.0, 1.0]));
        run(g8);
    });

    add("scaleCol and scaleRow: values, statuses, a scaled LP", &|g8| {
        set_int(g8, "simplex_scale_strategy", 4);
        pass_lp8(g8, &edge_lp8());
        run(g8);
        for v in [2.0, -1.0, -0.5, 1e-300, 1e300, f64::NAN, INF, -INF, 0.0, -0.0] {
            op8(g8, |p| {
                p.i(121).i(1).d(v);
            });
            op8(g8, |p| {
                p.i(122).i(2).d(v);
            });
        }
        run(g8);
        pass_lp8(g8, &edge_lp8());
        run(g8);
        for (c, v) in [(0, -2.0), (3, -1.0), (4, 4.0)] {
            op8(g8, |p| {
                p.i(121).i(c).d(v);
            });
            run(g8);
        }
        for (r, v) in [(0, -2.0), (1, 0.5), (3, -1.0)] {
            op8(g8, |p| {
                p.i(122).i(r).d(v);
            });
            run(g8);
        }
        for ix in [-1, 5, 4] {
            op8(g8, |p| {
                p.i(121).i(ix).d(2.0);
            });
            op8(g8, |p| {
                p.i(122).i(ix).d(2.0);
            });
        }
        // An interrupted run, then a scaled column
        callback8(g8, 2);
        simple(g8, 3);
        run(g8);
        op8(g8, |p| {
            p.i(121).i(2).d(-3.0);
        });
        run(g8);
    });

    add("changes after limited runs, with user scaling and infinite costs", &|g8| {
        set_int(g8, "simplex_iteration_limit", 1);
        pass_lp8(g8, &edge_lp8());
        run(g8);
        op8(g8, |p| {
            p.i(98).i(4).d(-2.0).d(0.0);
        });
        set_int(g8, "simplex_iteration_limit", HighsInt::MAX as i64);
        run(g8);
        set_int(g8, "user_objective_scale", 2);
        set_int(g8, "user_bound_scale", -1);
        op8(g8, |p| {
            p.i(94).i(0).d(-3.0);
        });
        run(g8);
        add_cols8(g8, 1, Some(&[INF]), Some(&[0.0]), Some(&[2.0]), 1, Some(&[0]), Some(&[1]), Some(&[1.0]));
        run(g8);
        op8(g8, |p| {
            p.i(102).i(0).d(-INF).d(5.0);
        });
        run(g8);
        set_double(g8, "time_limit", 0.0);
        simple(g8, 3);
        run(g8);
        op8(g8, |p| {
            p.i(98).i(0).d(0.0).d(1.0);
        });
        set_double(g8, "time_limit", INF);
        run(g8);
        simple(g8, 3);
        op8(g8, |p| {
            p.i(114).i(0).i(0);
        });
        run(g8);
    });
    out
}

/// `deleteCols(0, num_col - 1)` in the edge "deleteCols" (5 columns, two
/// deleted before).
fn g8_nc_minus_one() -> i64 {
    2
}

#[test]
fn highs_changes_edges_match() {
    ensure_header();
    let mut t = Tally::default();
    for (case, (name, p, dir, rejected)) in edge_programs8().into_iter().enumerate() {
        eprintln!("    edge {case}: {name}, {rejected} operations rejected");
        check_prog_in(name, case as u64, &p, dir);
        t.cases += 1;
    }
    report8(&t, "Highs change edges");
}
