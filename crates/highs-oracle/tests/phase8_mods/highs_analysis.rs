//! Stage 8e: the basis and analysis API of the `Highs` class, gated as more
//! operations of program 8 (`step8e` in `shim/phase8.cpp`, `step` in
//! `highs_object.rs`).
//!
//! - **Operations 124 to 147**, one per public method: `getStandardFormLp`,
//!   `getFixedLp`, `getDualRay`, `getDualRaySparse`,
//!   `getDualUnboundednessDirection`, `getPrimalRay`, `getRanging`,
//!   `feasibilityRelaxation`, `getIllConditioning`,
//!   `getObjectiveBoundScaling`, `getIis`, `getBasicVariables`,
//!   `getBasisInverseRowSparse`, `getBasisInverseRow`,
//!   `getBasisInverseCol`, `getBasisSolve`, `getBasisTransposeSolve`,
//!   `getReducedRow`, `getReducedColumn`, `getKappa`, `putIterate`,
//!   `getIterate`, `crossover` and `writeIisModel`. Multi-objective
//!   optimisation runs through `run` (operation 72) with the linear
//!   objectives of stage 8b (34 to 36).
//! - **Outputs.** Arrays are `Out` arrays of stage 8d (presence, capacity,
//!   sentinel, dumped whole: a write past what the call reports shows); a
//!   `HighsInt*` output is a presence flag and a sentinel; an `HVector`
//!   buffer is set up with a size from the program and dumped whole. A
//!   capacity or a buffer below what the original writes is noted by the
//!   port and rejected. After every operation: its outputs, the IIS LP in
//!   full (`getIisLp`), and the state of stages 8b to 8d.
//! - **Inner runs.** The IIS (re-solve, elasticity filter, deletion filter
//!   with its own `Highs` object, the check of the IIS LP with another),
//!   the rays (a re-solve through `run`), ill-conditioning (its own
//!   `Highs` object with default options) and lexicographic optimisation
//!   (one `optimizeModel` per objective) solve inside one operation. Their
//!   logs are compared as all logs are; their wall-clock times (the IIS
//!   iteration lines, "HiGHS run time", the IIS information) are masked.
//! - **Time.** `iis_time_limit` is infinity, 0 or 1e-300 (as `time_limit`
//!   in stage 8c): the deletion filter's time limit is then decided
//!   without the clock.

use super::*;
use crate::pick;
use highs_rust::lp_data::highs_iis::HighsIis;
use highs_rust::lp_data::highs_ranging::{HighsRanging, HighsRangingRecord};
use highs_rust::lp_data::hstruct::HighsIllConditioning;
use highs_rust::util::hvector::HVector;
use std::cell::Cell;

const INF: f64 = f64::INFINITY;

// ---------------------------------------------------------------------
// The interpreter's stage 8e operations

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

fn out_h(r: &mut Reader) -> Option<HighsInt> {
    (r.i() != 0).then_some(-7)
}

fn dump_out_d(o: &mut Dump, k: &str, v: &Option<Vec<f64>>) {
    if let Some(v) = v {
        o.vd(k, v);
    }
}

fn dump_out_i(o: &mut Dump, k: &str, v: &Option<Vec<HighsInt>>) {
    if let Some(v) = v {
        o.vi(k, v);
    }
}

fn dump_out_h(o: &mut Dump, k: &str, v: &Option<HighsInt>) {
    if let Some(v) = v {
        o.i(k, *v as i64);
    }
}

/// `dump_hvector8`.
fn dump_hvector(o: &mut Dump, v: &HVector) {
    o.i("hv.size", v.size as i64);
    o.i("hv.count", v.count as i64);
    let idx: Vec<HighsInt> = v.index.iter().take(v.count.max(0) as usize).copied().collect();
    o.vi("hv.index", &idx);
    o.vd("hv.array", &v.array);
    o.d("hv.synthetic_tick", v.synthetic_tick);
    o.i("hv.packFlag", v.pack_flag as i64);
}

fn dump_ranging_record(o: &mut Dump, k: &str, r: &HighsRangingRecord) {
    o.vd(&format!("{k}.value_"), &r.value_);
    o.vd(&format!("{k}.objective_"), &r.objective_);
    o.vi(&format!("{k}.in_var_"), &r.in_var_);
    o.vi(&format!("{k}.ou_var_"), &r.ou_var_);
}

/// `dump_ranging8`.
fn dump_ranging(o: &mut Dump, r: &HighsRanging) {
    o.i("ranging.valid", r.valid as i64);
    dump_ranging_record(o, "ranging.col_cost_up", &r.col_cost_up);
    dump_ranging_record(o, "ranging.col_cost_dn", &r.col_cost_dn);
    dump_ranging_record(o, "ranging.col_bound_up", &r.col_bound_up);
    dump_ranging_record(o, "ranging.col_bound_dn", &r.col_bound_dn);
    dump_ranging_record(o, "ranging.row_bound_up", &r.row_bound_up);
    dump_ranging_record(o, "ranging.row_bound_dn", &r.row_bound_dn);
}

/// `dump_iis8`.
fn dump_iis(o: &mut Dump, iis: &HighsIis) {
    o.i("iis.valid_", iis.valid_ as i64);
    o.i("iis.status_", iis.status_ as i64);
    o.i("iis.strategy_", iis.strategy_ as i64);
    o.vi("iis.col_index_", &iis.col_index_);
    o.vi("iis.row_index_", &iis.row_index_);
    o.vi("iis.col_bound_", &iis.col_bound_);
    o.vi("iis.row_bound_", &iis.row_bound_);
    o.vi("iis.col_status_", &iis.col_status_);
    o.vi("iis.row_status_", &iis.row_status_);
    let f = &iis.info_;
    o.i("iis.info.num_lp_solved", f.num_lp_solved as i64);
    o.i("iis.info.sum_simplex_iteration_counts", f.sum_simplex_iteration_counts as i64);
    o.i("iis.info.min_simplex_iteration_count", f.min_simplex_iteration_count as i64);
    o.i("iis.info.max_simplex_iteration_count", f.max_simplex_iteration_count as i64);
    o.d("iis.info.sum_simplex_times", f.sum_simplex_times);
    o.d("iis.info.min_simplex_time", f.min_simplex_time);
    o.d("iis.info.max_simplex_time", f.max_simplex_time);
    o.d("iis.info.iis_last_disptime", f.iis_last_disptime);
    o.i("iis.info.iis_num_disp_lines", f.iis_num_disp_lines as i64);
    o.s.extend_from_slice(&dump_model(&iis.model_));
}

/// Operations 124 to 147 (the twin of `step8e`); returns whether the
/// operation is one of them.
pub(super) fn step_8e(st: &mut Interp, r: &mut Reader, o: &mut Dump, op: i64, status: &mut HighsStatus) -> bool {
    let h = st.h();
    match op {
        124 => {
            let mut cost = out_d(r);
            let mut rhs = out_d(r);
            let mut start = out_i(r);
            let mut index = out_i(r);
            let mut value = out_d(r);
            let (mut num_col, mut num_row, mut num_nz) = (-5, -5, -5);
            let mut offset = -7.5;
            *status = h.get_standard_form_lp(
                &mut num_col,
                &mut num_row,
                &mut num_nz,
                &mut offset,
                cost.as_deref_mut(),
                rhs.as_deref_mut(),
                start.as_deref_mut(),
                index.as_deref_mut(),
                value.as_deref_mut(),
            );
            o.i("sf.num_col", num_col as i64);
            o.i("sf.num_row", num_row as i64);
            o.i("sf.num_nz", num_nz as i64);
            o.d("sf.offset", offset);
            dump_out_d(o, "sf.cost", &cost);
            dump_out_d(o, "sf.rhs", &rhs);
            dump_out_i(o, "sf.start", &start);
            dump_out_i(o, "sf.index", &index);
            dump_out_d(o, "sf.value", &value);
        }
        125 => {
            let mut fixed = HighsModel::default();
            *status = h.get_fixed_lp(&mut fixed.lp_);
            o.s.extend_from_slice(&dump_model(&fixed));
        }
        126 | 128 | 129 => {
            let mut v = out_d(r);
            let mut has = true;
            *status = match op {
                126 => h.get_dual_ray(&mut has, v.as_deref_mut()),
                128 => h.get_dual_unboundedness_direction(&mut has, v.as_deref_mut()),
                _ => h.get_primal_ray(&mut has, v.as_deref_mut()),
            };
            o.i("has", has as i64);
            dump_out_d(o, "out", &v);
        }
        127 | 136 => {
            let row = if op == 136 { h_of(r) } else { 0 };
            let mut buf = HVector::default();
            buf.setup(h_of(r));
            let mut has = true;
            if op == 127 {
                *status = h.get_dual_ray_sparse(&mut has, &mut buf);
                o.i("has", has as i64);
            } else {
                *status = h.get_basis_inverse_row_sparse(row, &mut buf);
            }
            dump_hvector(o, &buf);
        }
        130 => {
            let mut ranging = HighsRanging::default();
            *status = h.get_ranging(&mut ranging);
            dump_ranging(o, &ranging);
        }
        131 => {
            let (gl, gu, gr) = (r.d(), r.d(), r.d());
            let (ll, lu, lr) = (arr_d(r), arr_d(r), arr_d(r));
            *status = h.feasibility_relaxation(gl, gu, gr, opt_slice(&ll), opt_slice(&lu), opt_slice(&lr));
        }
        132 => {
            let constraint = r.i() != 0;
            let method = h_of(r);
            let bound = r.d();
            let mut ic = HighsIllConditioning::default();
            *status = h.get_ill_conditioning(&mut ic, constraint, method, bound);
            let index: Vec<HighsInt> = ic.record.iter().map(|x| x.index).collect();
            let multiplier: Vec<f64> = ic.record.iter().map(|x| x.multiplier).collect();
            o.vi("ic.index", &index);
            o.vd("ic.multiplier", &multiplier);
        }
        133 => {
            let (mut a, mut b) = (-5, -5);
            *status = h.get_objective_bound_scaling(&mut a, &mut b);
            o.i("suggested_objective_scale", a as i64);
            o.i("suggested_bound_scale", b as i64);
        }
        134 => {
            let mut iis = HighsIis::default();
            iis.status_ = -9;
            *status = h.get_iis(&mut iis);
            dump_iis(o, &iis);
        }
        135 => {
            let mut v = out_i(r);
            *status = h.get_basic_variables(v.as_deref_mut());
            dump_out_i(o, "out", &v);
        }
        137 | 138 | 142 => {
            let ix = h_of(r);
            let mut v = out_d(r);
            let mut nnz = out_h(r);
            let mut idx = out_i(r);
            *status = match op {
                137 => h.get_basis_inverse_row(ix, v.as_deref_mut(), nnz.as_mut(), idx.as_deref_mut()),
                138 => h.get_basis_inverse_col(ix, v.as_deref_mut(), nnz.as_mut(), idx.as_deref_mut()),
                _ => h.get_reduced_column(ix, v.as_deref_mut(), nnz.as_mut(), idx.as_deref_mut()),
            };
            dump_out_d(o, "out", &v);
            dump_out_h(o, "out.num_nz", &nnz);
            dump_out_i(o, "out.indices", &idx);
        }
        139 | 140 => {
            let rhs = arr_d(r);
            let mut v = out_d(r);
            let mut nnz = out_h(r);
            let mut idx = out_i(r);
            *status = if op == 139 {
                h.get_basis_solve(opt_slice(&rhs), v.as_deref_mut(), nnz.as_mut(), idx.as_deref_mut())
            } else {
                h.get_basis_transpose_solve(opt_slice(&rhs), v.as_deref_mut(), nnz.as_mut(), idx.as_deref_mut())
            };
            dump_out_d(o, "out", &v);
            dump_out_h(o, "out.num_nz", &nnz);
            dump_out_i(o, "out.indices", &idx);
        }
        141 => {
            let row = h_of(r);
            let mut v = out_d(r);
            let mut nnz = out_h(r);
            let mut idx = out_i(r);
            let pass = arr_d(r);
            *status = h.get_reduced_row(row, v.as_deref_mut(), nnz.as_mut(), idx.as_deref_mut(), opt_slice(&pass));
            dump_out_d(o, "out", &v);
            dump_out_h(o, "out.num_nz", &nnz);
            dump_out_i(o, "out.indices", &idx);
        }
        143 => {
            let exact = r.i() != 0;
            let report = r.i() != 0;
            let mut kappa = -7.5;
            *status = h.get_kappa(&mut kappa, exact, report);
            o.d("kappa", kappa);
        }
        144 => *status = h.put_iterate(),
        145 => *status = h.get_iterate(),
        146 => {
            let sol = read_solution(r);
            *status = st.h().crossover(&sol);
        }
        147 => {
            let dir = st.dir.clone();
            let f = path_of(&dir, &r.s());
            *status = st.h().write_iis_model(&f);
        }
        _ => return false,
    }
    // The IIS LP in full
    let mut m = HighsModel::default();
    m.lp_ = st.h().get_iis_lp().clone();
    o.s.extend_from_slice(&dump_model(&m));
    true
}

// ---------------------------------------------------------------------
// Tallies

thread_local! {
    /// Accepted 8e operations that followed a run, by the model status
    /// of the last run: (status name, count).
    static AFTER: RefCell<BTreeMap<String, u64>> = const { RefCell::new(BTreeMap::new()) };
    /// (IIS operations accepted: getIis, feasibilityRelaxation and
    /// writeIisModel; of them, those that left an IIS LP; accepted
    /// multi-objective runs).
    static INNER: Cell<(u64, u64, u64)> = const { Cell::new((0, 0, 0)) };
}

fn report8e(t: &Tally, what: &str) {
    report_gen(t, what);
    AFTER.with(|c| {
        let c = c.borrow();
        let list: Vec<String> = c.iter().map(|(k, v)| format!("{k}: {v}")).collect();
        eprintln!("    8e operations by the model status they found: {}", list.join(", "));
    });
    let (iis_calls, lps, multi) = INNER.with(|c| c.get());
    eprintln!("    IIS operations accepted: {iis_calls}, {lps} of them leaving an IIS LP; {multi} accepted multi-objective runs");
    REJECTIONS.with(|c| {
        let c = c.borrow();
        let ours: Vec<String> = c.iter().filter(|(k, _)| k.split(" (").nth(1).and_then(|s| s.split(')').next()).and_then(|s| s.parse::<i64>().ok()).is_some_and(|op| op >= 124)).map(|(k, v)| format!("{k}: {v}")).collect();
        if !ours.is_empty() {
            eprintln!("    rejected 8e operations: {}", ours.join("; "));
        }
    });
}

/// An operation of this stage, tallied when kept.
fn op8e(g8: &mut G8, f: impl FnOnce(&mut Prog)) -> bool {
    let mut one = Prog::default();
    f(&mut one);
    let op = one.ia[0];
    let status_before = g8.h().model_status_to_string(*g8.h().get_model_status());
    let multi = op == 72 && g8.h().get_num_linear_objectives() > 0;
    let kept = g8.try_op(one);
    if kept {
        if op >= 124 {
            AFTER.with(|c| *c.borrow_mut().entry(status_before).or_insert(0) += 1);
        }
        if op == 134 || op == 131 || op == 147 {
            let formed = g8.h().get_iis_lp().num_col_ > 0 || g8.h().get_iis_lp().num_row_ > 0;
            INNER.with(|c| {
                let mut v = c.get();
                v.0 += 1;
                v.1 += formed as u64;
                c.set(v)
            });
        }
        if multi {
            INNER.with(|c| {
                let mut v = c.get();
                v.2 += 1;
                c.set(v)
            });
        }
    }
    kept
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

fn pass_lp(g8: &mut G8, lp: &HighsLp) -> bool {
    g8.op(|p| {
        p.i(27);
        enc_lp(p, lp);
    })
}

fn pass_model(g8: &mut G8, m: &HighsModel) -> bool {
    g8.op(|p| {
        p.i(26);
        enc_model(p, m);
    })
}

fn run(g8: &mut G8) -> bool {
    op8e(g8, |p| {
        p.i(72);
    })
}

fn enc_out(p: &mut Prog, present: bool, cap: usize) {
    p.i(present as i64).i(cap as i64);
}

/// The options every generated program starts with (as in stage 8c).
fn prologue(g8: &mut G8) {
    set_bool(g8, "timeless_log", true);
    set_int(g8, "threads", 1);
    set_string(g8, "presolve", "off");
    g8.run_domain = true;
}

/// A recording callback with the simplex interrupt started, interrupting
/// at call `at` (-1: none).
fn callback(g8: &mut G8, at: i64) {
    g8.op(|p| {
        p.i(74).i(1).i(at).i(1);
    });
    g8.op(|p| {
        p.i(75).i(1);
    });
}

// ---------------------------------------------------------------------
// Models

fn small_value(g: &mut Gen) -> f64 {
    pick(g, &[-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 0.25, -1.25])
}

/// The kinds of LP the generator builds.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Feasible,
    /// Two rows with the same coefficients and disjoint bounds.
    InfeasibleRows,
    /// A column with lower > upper.
    InconsistentCol,
    /// A row with lower > upper.
    InconsistentRow,
    /// An empty row that cannot have zero activity.
    EmptyRow,
    /// A row whose activity bounds exclude its bounds.
    RowValueBounds,
    /// A column with a cost that drives it to infinity.
    Unbounded,
    /// Infeasible over several rows (a chain of inequalities).
    InfeasibleChain,
}

const KINDS: [Kind; 8] = [
    Kind::Feasible,
    Kind::InfeasibleRows,
    Kind::InconsistentCol,
    Kind::InconsistentRow,
    Kind::EmptyRow,
    Kind::RowValueBounds,
    Kind::Unbounded,
    Kind::InfeasibleChain,
];

/// A feasible LP (by construction: `x0` satisfies it) with free, fixed,
/// boxed and one-sided columns and equality, ranged, one-sided and free
/// rows.
fn feasible_lp(g: &mut Gen, max_dim: u64) -> HighsLp {
    let nc = (1 + g.below(max_dim)) as usize;
    let nr = if g.coin(5) { 0 } else { (1 + g.below(max_dim)) as usize };
    let mut lp = HighsLp::new();
    lp.num_col_ = nc as HighsInt;
    lp.num_row_ = nr as HighsInt;
    let mut x0 = vec![0.0; nc];
    for x0c in x0.iter_mut() {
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
        lp.col_lower_.push(lo);
        lp.col_upper_.push(up);
        lp.col_cost_.push(if g.coin(15) { 0.0 } else { small_value(g) });
    }
    let mut start = vec![0];
    let mut index = Vec::new();
    let mut val = Vec::new();
    let mut activity = vec![0.0; nr];
    let density = pick(g, &[30, 50, 70]);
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
            5 => (if g.coin(10) { -INF } else { a - 2.0 }, if g.coin(10) { INF } else { a + 2.0 }),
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
    lp.set_matrix_dimensions();
    lp
}

/// Appends a row (column-wise matrix).
fn add_row_to(lp: &mut HighsLp, entries: &[(usize, f64)], lower: f64, upper: f64) {
    let nc = lp.num_col_ as usize;
    let nr = lp.num_row_;
    let m = &mut lp.a_matrix_;
    let mut cols: Vec<Vec<(HighsInt, f64)>> = (0..nc)
        .map(|c| (m.start_[c] as usize..m.start_[c + 1] as usize).map(|k| (m.index_[k], m.value_[k])).collect())
        .collect();
    for &(c, v) in entries {
        cols[c].push((nr, v));
    }
    m.start_ = vec![0];
    m.index_.clear();
    m.value_.clear();
    for col in cols {
        for (i, v) in col {
            m.index_.push(i);
            m.value_.push(v);
        }
        m.start_.push(m.index_.len() as HighsInt);
    }
    lp.row_lower_.push(lower);
    lp.row_upper_.push(upper);
    if !lp.row_names_.is_empty() {
        lp.row_names_.push(format!("r{nr}").into_bytes());
    }
    lp.num_row_ += 1;
    lp.set_matrix_dimensions();
}

/// Appends a column without entries.
fn add_col_to(lp: &mut HighsLp, cost: f64, lower: f64, upper: f64) {
    let nc = lp.num_col_;
    lp.col_cost_.push(cost);
    lp.col_lower_.push(lower);
    lp.col_upper_.push(upper);
    lp.a_matrix_.start_.push(*lp.a_matrix_.start_.last().unwrap());
    if !lp.col_names_.is_empty() {
        lp.col_names_.push(format!("c{nc}").into_bytes());
    }
    lp.num_col_ += 1;
    lp.set_matrix_dimensions();
}

/// An LP of the given kind.
fn kind_lp(g: &mut Gen, kind: Kind, max_dim: u64) -> HighsLp {
    let mut lp = feasible_lp(g, max_dim);
    let nc = lp.num_col_ as usize;
    match kind {
        Kind::Feasible => {}
        Kind::InfeasibleRows => {
            // A row of a few columns, twice, with disjoint bounds
            let k = 1 + g.below(nc.min(3) as u64) as usize;
            let entries: Vec<(usize, f64)> = (0..k).map(|_| (g.below(nc as u64) as usize, small_value(g))).collect();
            let mut e2: Vec<(usize, f64)> = Vec::new();
            for (c, v) in entries {
                if !e2.iter().any(|x| x.0 == c) {
                    e2.push((c, v));
                }
            }
            let a = pick(g, &[0.0, 1.0, -2.0]);
            add_row_to(&mut lp, &e2, a - 1.0, a + 1.0);
            add_row_to(&mut lp, &e2, a + 2.0, if g.coin(50) { INF } else { a + 4.0 });
        }
        Kind::InconsistentCol => {
            let c = g.below(nc as u64) as usize;
            lp.col_lower_[c] = 2.0;
            lp.col_upper_[c] = pick(g, &[1.0, 1.0 - 1e-8, 0.0]);
        }
        Kind::InconsistentRow => {
            if lp.num_row_ == 0 {
                add_row_to(&mut lp, &[(0, 1.0)], 0.0, 1.0);
            }
            let r = g.below(lp.num_row_ as u64) as usize;
            lp.row_lower_[r] = 3.0;
            lp.row_upper_[r] = pick(g, &[1.0, 3.0 - 1e-8, -1.0]);
        }
        Kind::EmptyRow => {
            if g.coin(50) {
                add_row_to(&mut lp, &[], pick(g, &[1.0, 1e-8, 1e-6]), INF);
            } else {
                add_row_to(&mut lp, &[], -INF, pick(g, &[-1.0, -1e-6]));
            }
        }
        Kind::RowValueBounds => {
            let a = g.below(nc as u64) as usize;
            let b = g.below(nc as u64) as usize;
            lp.col_lower_[a] = 0.0;
            lp.col_upper_[a] = 1.0;
            lp.col_lower_[b] = 0.0;
            lp.col_upper_[b] = 1.0;
            let entries: Vec<(usize, f64)> = if a == b { vec![(a, 1.0)] } else { vec![(a, 1.0), (b, -1.0)] };
            if g.coin(50) {
                add_row_to(&mut lp, &entries, 10.0, INF);
            } else {
                add_row_to(&mut lp, &entries, -INF, -10.0);
            }
        }
        Kind::Unbounded => {
            let cost = if lp.sense_ == ObjSense::Minimize { -1.0 } else { 1.0 };
            if g.coin(50) {
                add_col_to(&mut lp, cost, pick(g, &[0.0, -INF]), INF);
            } else {
                // A column in a row that only bounds it from one side
                add_col_to(&mut lp, cost, 0.0, INF);
                let c = lp.num_col_ as usize - 1;
                add_row_to(&mut lp, &[(c, 1.0)], 1.0, INF);
            }
        }
        Kind::InfeasibleChain => {
            // x_a - x_b >= 1, x_b - x_c >= 1, x_c - x_a >= 1 (sum: 0 >= 3)
            if nc >= 3 {
                let (a, b, c) = (0usize, 1usize, 2usize);
                add_row_to(&mut lp, &[(a, 1.0), (b, -1.0)], 1.0, INF);
                add_row_to(&mut lp, &[(b, 1.0), (c, -1.0)], 1.0, INF);
                add_row_to(&mut lp, &[(c, 1.0), (a, -1.0)], 1.0, pick(g, &[INF, 5.0]));
            } else {
                add_row_to(&mut lp, &[(0, 1.0)], 5.0, INF);
                add_row_to(&mut lp, &[(0, 1.0)], -INF, 2.0);
            }
        }
    }
    lp
}

// ---------------------------------------------------------------------
// Argument generators

/// An index: mostly in range, sometimes -1, `dim` or far out.
fn index_v(g: &mut Gen, dim: HighsInt) -> HighsInt {
    if dim > 0 && g.coin(85) {
        return g.below(dim as u64) as HighsInt;
    }
    pick(g, &[-1, dim, dim + 3, -100])
}

/// An output array of `n` entries: mostly present with room, sometimes
/// null, sometimes short (rejected), sometimes with room to spare.
fn out_v(g: &mut Gen, n: usize) -> (bool, usize) {
    match g.below(20) {
        0 => (false, 0),
        1 if n > 0 => (true, n - 1),
        2 => (true, n + 3),
        _ => (true, n),
    }
}

/// A right-hand side of `n` entries: values, zeros, NaN and infinity;
/// sometimes null or short.
fn rhs_v(g: &mut Gen, n: usize) -> Option<Vec<f64>> {
    if g.coin(4) {
        return None;
    }
    let len = if g.coin(4) && n > 0 { n - 1 } else { n };
    Some(
        (0..len)
            .map(|_| match g.below(12) {
                0..=3 => 0.0,
                4 => f64::NAN,
                5 => pick(g, &[INF, -INF]),
                6 => pick(g, &[1e-300, -1e300]),
                _ => small_value(g),
            })
            .collect(),
    )
}

/// A penalty: negative, zero, positive, infinite, NaN.
fn penalty_v(g: &mut Gen) -> f64 {
    match g.below(12) {
        0 | 1 => -1.0,
        2 => 0.0,
        3 => INF,
        4 => f64::NAN,
        5 => pick(g, &[-INF, 1e-12, 1e10]),
        _ => pick(g, &[1.0, 2.0, 0.5, 10.0]),
    }
}

fn penalties_v(g: &mut Gen, n: usize) -> Option<Vec<f64>> {
    if g.coin(55) {
        return None;
    }
    let len = if g.coin(5) && n > 0 { n - 1 } else { n };
    Some((0..len).map(|_| penalty_v(g)).collect())
}

/// The solve-like operations with a row/column index, a vector output, a
/// count and indices.
fn gen_inverse(g8: &mut G8, g: &mut Gen, op: i64) {
    let (nc, nr) = (g8.nc().max(0), g8.nr().max(0));
    let ix = index_v(g, if op == 142 { nc } else { nr });
    let v = out_v(g, nr as usize);
    let nnz = g.coin(60);
    let idx = if nnz || g.coin(10) { out_v(g, nr as usize) } else { (false, 0) };
    op8e(g8, |p| {
        p.i(op).i(ix as i64);
        enc_out(p, v.0, v.1);
        p.i(nnz as i64);
        enc_out(p, idx.0, idx.1);
    });
}

fn gen_solve(g8: &mut G8, g: &mut Gen, op: i64) {
    let nr = g8.nr().max(0) as usize;
    let rhs = rhs_v(g, nr);
    let v = out_v(g, nr);
    let nnz = g.coin(60);
    let idx = if nnz || g.coin(10) { out_v(g, nr) } else { (false, 0) };
    op8e(g8, |p| {
        p.i(op);
        enc_arr_d(p, &rhs);
        enc_out(p, v.0, v.1);
        p.i(nnz as i64);
        enc_out(p, idx.0, idx.1);
    });
}

fn gen_reduced_row(g8: &mut G8, g: &mut Gen) {
    let (nc, nr) = (g8.nc().max(0), g8.nr().max(0));
    let row = index_v(g, nr);
    let v = out_v(g, nc as usize);
    let nnz = g.coin(60);
    let idx = if nnz || g.coin(10) { out_v(g, nc as usize) } else { (false, 0) };
    let pass = if g.coin(25) { rhs_v(g, nr as usize) } else { None };
    op8e(g8, |p| {
        p.i(141).i(row as i64);
        enc_out(p, v.0, v.1);
        p.i(nnz as i64);
        enc_out(p, idx.0, idx.1);
        enc_arr_d(p, &pass);
    });
}

/// `getStandardFormLp` with room for any standard form of the shadow's
/// model (sometimes no room, or no arrays).
fn gen_standard_form(g8: &mut G8, g: &mut Gen) {
    let (nc, nr) = (g8.nc().max(0) as usize, g8.nr().max(0) as usize);
    let nnz = g8.h().get_lp().a_matrix_.value_.len();
    let cols = 3 * nc + 2 * nr + 1;
    let rows = 2 * nr + nc;
    let nzs = 4 * nnz + 2 * nc + 2 * nr;
    let caps = [cols, rows, cols + 1, nzs, nzs];
    let outs: Vec<(bool, usize)> =
        caps.iter().map(|&c| if g.coin(10) { (false, 0) } else if g.coin(5) { (true, g.below(3) as usize) } else { (true, c) }).collect();
    op8e(g8, |p| {
        p.i(124);
        for &(present, cap) in &outs {
            enc_out(p, present, cap);
        }
    });
}

fn gen_feasibility_relaxation(g8: &mut G8, g: &mut Gen) {
    let (nc, nr) = (g8.nc().max(0) as usize, g8.nr().max(0) as usize);
    let (gl, gu, gr) = (penalty_v(g), penalty_v(g), penalty_v(g));
    let (ll, lu, lr) = (penalties_v(g, nc), penalties_v(g, nc), penalties_v(g, nr));
    op8e(g8, |p| {
        p.i(131).d(gl).d(gu).d(gr);
        enc_arr_d(p, &ll);
        enc_arr_d(p, &lu);
        enc_arr_d(p, &lr);
    });
}

fn gen_ill_conditioning(g8: &mut G8, g: &mut Gen) {
    let constraint = g.coin(50);
    let method = pick(g, &[0, 0, 1, 1, 2]);
    let bound = pick(g, &[1e-4, 1e-4, 1e-2, 1e-8, 1.0]);
    op8e(g8, |p| {
        p.i(132).i(constraint as i64).i(method).d(bound);
    });
}

fn gen_crossover(g8: &mut G8, g: &mut Gen) {
    let (nc, nr) = (g8.nc().max(0) as usize, g8.nr().max(0) as usize);
    let sol = HighsSolution {
        value_valid: g.coin(70),
        dual_valid: g.coin(30),
        col_value: (0..nc).map(|_| small_value(g)).collect(),
        col_dual: Vec::new(),
        row_value: (0..nr).map(|_| small_value(g)).collect(),
        row_dual: Vec::new(),
    };
    op8e(g8, |p| {
        p.i(146);
        enc_solution(p, &sol);
    });
}

/// One stage 8e operation with generated arguments.
fn gen_8e_op(g8: &mut G8, g: &mut Gen) {
    let nr = g8.nr().max(0) as usize;
    let nc = g8.nc().max(0) as usize;
    match g.below(30) {
        0 => gen_standard_form(g8, g),
        1 => {
            // A MIP with a solution (set by the user: the MIP solver is
            // Phase 11), fractional or not
            if g8.h().get_lp().is_mip() && g.coin(70) {
                let sol = HighsSolution {
                    value_valid: true,
                    dual_valid: false,
                    col_value: (0..nc).map(|_| if g.coin(70) { pick(g, &[0.0, 1.0, 2.0, -1.0]) } else { pick(g, &[0.5, 1e-7, 2.25]) }).collect(),
                    col_dual: Vec::new(),
                    row_value: Vec::new(),
                    row_dual: Vec::new(),
                };
                g8.op(|p| {
                    p.i(47);
                    enc_solution(p, &sol);
                });
            }
            op8e(g8, |p| {
                p.i(125);
            });
        }
        2 | 3 => {
            let o = out_v(g, nr);
            op8e(g8, |p| {
                p.i(126);
                enc_out(p, o.0, o.1);
            });
        }
        4 => {
            let size = if g.coin(85) { nr } else { g.below(nr as u64 + 1) as usize };
            op8e(g8, |p| {
                p.i(127).i(size as i64);
            });
        }
        5 => {
            let o = out_v(g, nc);
            op8e(g8, |p| {
                p.i(128);
                enc_out(p, o.0, o.1);
            });
        }
        6 | 7 => {
            let o = out_v(g, nc);
            op8e(g8, |p| {
                p.i(129);
                enc_out(p, o.0, o.1);
            });
        }
        8 | 9 => {
            op8e(g8, |p| {
                p.i(130);
            });
        }
        10 | 11 => gen_feasibility_relaxation(g8, g),
        12 => gen_ill_conditioning(g8, g),
        13 => {
            op8e(g8, |p| {
                p.i(133);
            });
        }
        14 | 15 => {
            op8e(g8, |p| {
                p.i(134);
            });
        }
        16 => {
            let o = out_v(g, nr);
            op8e(g8, |p| {
                p.i(135);
                enc_out(p, o.0, o.1);
            });
        }
        17 => {
            let row = index_v(g, nr as HighsInt);
            let size = if g.coin(85) { nr } else { g.below(nr as u64 + 1) as usize };
            op8e(g8, |p| {
                p.i(136).i(row as i64).i(size as i64);
            });
        }
        18 => gen_inverse(g8, g, 137),
        19 => gen_inverse(g8, g, 138),
        20 => gen_solve(g8, g, 139),
        21 => gen_solve(g8, g, 140),
        22 => gen_reduced_row(g8, g),
        23 => gen_inverse(g8, g, 142),
        24 => {
            let (exact, report) = (g.coin(50), g.coin(20));
            op8e(g8, |p| {
                p.i(143).i(exact as i64).i(report as i64);
            });
        }
        25 => {
            op8e(g8, |p| {
                p.i(144);
            });
            if g.coin(50) {
                // Another solve or a change, then back to the iterate
                if g.coin(50) {
                    gen_change(g8, g);
                }
                run(g8);
                op8e(g8, |p| {
                    p.i(145);
                });
            }
        }
        26 => {
            op8e(g8, |p| {
                p.i(145);
            });
        }
        27 => gen_crossover(g8, g),
        _ => {
            let name = pick(g, &["@iis.lp", "@iis.mps", "", "@iis.xyz"]);
            op8e(g8, |p| {
                p.i(147).s(name.as_bytes());
            });
        }
    }
}

// ---------------------------------------------------------------------
// Context: options, model changes, linear objectives

fn gen_option(g8: &mut G8, g: &mut Gen) {
    match g.below(16) {
        0 | 1 => {
            set_int(g8, "iis_strategy", g.below(32) as i64);
        }
        2 => {
            set_double(g8, "iis_time_limit", pick(g, &[INF, INF, 0.0, 1e-300]));
        }
        3 => {
            set_int(g8, "simplex_strategy", pick(g, &[0, 1, 2, 3, 4]));
        }
        4 => {
            set_int(g8, "simplex_scale_strategy", pick(g, &[0, 1, 2, 3, 4, 5]));
        }
        5 => {
            set_int(g8, "user_objective_scale", pick(g, &[-2, -1, 0, 1, 3]));
        }
        6 => {
            set_int(g8, "user_bound_scale", pick(g, &[-2, -1, 0, 1, 2]));
        }
        7 => {
            set_int(g8, "highs_debug_level", pick(g, &[0, 0, 1, 2, 3]));
        }
        8 => {
            set_int(g8, "log_dev_level", pick(g, &[0, 1, 2, 3]));
        }
        9 => {
            set_int(g8, "simplex_iteration_limit", pick(g, &[0, 1, 3, i32::MAX as i64]));
        }
        10 => {
            set_double(g8, "time_limit", pick(g, &[INF, INF, 0.0, 1e-300]));
        }
        11 => {
            set_bool(g8, "allow_unbounded_or_infeasible", g.coin(50));
        }
        12 => {
            set_bool(g8, "blend_multi_objectives", g.coin(50));
        }
        13 => {
            set_double(g8, "objective_bound", pick(g, &[INF, -10.0, 0.0, 5.0]));
        }
        14 => {
            set_bool(g8, "output_flag", g.coin(80));
        }
        _ => {
            set_int(g8, "simplex_dualize_strategy", pick(g, &[0, 0, 1]));
        }
    }
}

/// A model change of stage 8d: costs, bounds, coefficients and the sense
/// keep the invert; adding and deleting clear it.
fn gen_change(g8: &mut G8, g: &mut Gen) {
    let (nc, nr) = (g8.nc(), g8.nr());
    match g.below(10) {
        0 if nc > 0 => {
            let c = index_v(g, nc);
            let v = small_value(g);
            g8.op(|p| {
                p.i(94).i(c as i64).d(v);
            });
        }
        1 if nc > 0 => {
            let c = index_v(g, nc);
            let (l, u) = pick(g, &[(0.0, 1.0), (-INF, 2.0), (1.0, INF), (-INF, INF), (2.0, 2.0), (3.0, 1.0)]);
            g8.op(|p| {
                p.i(98).i(c as i64).d(l).d(u);
            });
        }
        2 if nr > 0 => {
            let r = index_v(g, nr);
            let (l, u) = pick(g, &[(0.0, 1.0), (-INF, 2.0), (1.0, INF), (-INF, INF), (2.0, 2.0), (5.0, 1.0), (10.0, INF)]);
            g8.op(|p| {
                p.i(102).i(r as i64).d(l).d(u);
            });
        }
        3 if nc > 0 && nr > 0 => {
            let (r, c) = (index_v(g, nr), index_v(g, nc));
            let v = pick(g, &[0.0, 1.0, -2.0, 1e-3]);
            g8.op(|p| {
                p.i(106).i(r as i64).i(c as i64).d(v);
            });
        }
        4 => {
            let s = pick(g, &[1, -1]);
            g8.op(|p| {
                p.i(88).i(s);
            });
        }
        5 => {
            let cost = small_value(g);
            let (l, u) = pick(g, &[(0.0, INF), (-INF, INF), (0.0, 1.0)]);
            let k = if nr > 0 { 1 } else { 0 };
            let idx: Vec<HighsInt> = (0..k).map(|_| g.below(nr.max(1) as u64) as HighsInt).collect();
            let val: Vec<f64> = (0..k).map(|_| small_value(g)).collect();
            g8.op(|p| {
                p.i(82).d(cost).d(l).d(u).i(k);
                enc_arr_i(p, &Some(idx));
                enc_arr_d(p, &Some(val));
            });
        }
        6 if nc > 0 => {
            let k = 1.min(nc) as i64;
            let idx: Vec<HighsInt> = vec![g.below(nc as u64) as HighsInt];
            let val: Vec<f64> = vec![small_value(g)];
            let (l, u) = pick(g, &[(0.0, 1.0), (-INF, 3.0), (2.0, INF), (4.0, 4.0)]);
            g8.op(|p| {
                p.i(86).d(l).d(u).i(k);
                enc_arr_i(p, &Some(idx));
                enc_arr_d(p, &Some(val));
            });
        }
        7 if nc > 1 => {
            let c = g.below(nc as u64) as i64;
            g8.op(|p| {
                p.i(114).i(c).i(c);
            });
        }
        8 if nr > 1 => {
            let r = g.below(nr as u64) as i64;
            g8.op(|p| {
                p.i(118).i(r).i(r);
            });
        }
        _ if nc > 0 => {
            let c = index_v(g, nc);
            let v = pick(g, &[2.0, -1.0, 0.5]);
            g8.op(|p| {
                p.i(121).i(c as i64).d(v);
            });
        }
        _ => {}
    }
}

/// Linear objectives for multi-objective runs: priorities equal and
/// distinct, weights incl. zero and negative, tolerances, offsets.
fn gen_objectives(g8: &mut G8, g: &mut Gen) {
    let nc = g8.nc().max(0) as usize;
    match g.below(6) {
        0 => {
            g8.op(|p| {
                p.i(36);
            });
        }
        _ => {
            let k = 1 + g.below(3);
            for _ in 0..k {
                let n = if g.coin(92) { nc } else { nc + 1 };
                let lo = HighsLinearObjective {
                    weight: pick(g, &[1.0, -1.0, 0.0, 2.0, 0.5]),
                    offset: pick(g, &[0.0, 1.0, -2.5]),
                    coefficients: (0..n).map(|_| if g.coin(30) { 0.0 } else { small_value(g) }).collect(),
                    abs_tolerance: pick(g, &[-1.0, 0.0, 1e-6, 0.5]),
                    rel_tolerance: pick(g, &[-1.0, 0.0, 0.1, 1e-3]),
                    priority: pick(g, &[0, 1, 2, 3, 1]),
                };
                let i_obj = pick(g, &[-1, -1, 0]);
                g8.op(|p| {
                    p.i(35);
                    enc_objective(p, &lo);
                    p.i(i_obj);
                });
            }
        }
    }
}

/// The model of a program: an LP of some kind, sometimes a MIP (solved as
/// its relaxation or up to the MIP stub) or a QP.
fn gen_model(g8: &mut G8, g: &mut Gen, max_dim: u64) {
    let kind = if g.coin(40) { Kind::Feasible } else { pick(g, &KINDS) };
    let mut lp = kind_lp(g, kind, max_dim);
    if g.coin(10) {
        let nc = lp.num_col_ as usize;
        lp.integrality_ = (0..nc).map(|_| if g.coin(40) { HighsVarType::Integer } else { HighsVarType::Continuous }).collect();
    }
    if g.coin(6) {
        let nc = lp.num_col_ as usize;
        let m = HighsModel { lp_: lp, hessian_: diag_hessian(nc) };
        pass_model(g8, &m);
    } else {
        pass_lp(g8, &lp);
    }
}

/// A random analysis program.
fn analysis_program(g: &mut Gen) -> (Prog, String) {
    let mut g8 = G8::new();
    prologue(&mut g8);
    if g.coin(30) {
        callback(&mut g8, if g.coin(30) { 1 + g.below(6) as i64 } else { -1 });
    }
    if g.coin(30) {
        set_int(&mut g8, "iis_strategy", g.below(32) as i64);
    }
    if g.coin(30) {
        set_bool(&mut g8, "solve_relaxation", true);
    }
    let max_dim = if g.coin(85) { 6 } else { 12 };
    gen_model(&mut g8, g, max_dim);
    if g.coin(80) {
        run(&mut g8);
    }
    let len = 8 + g.below(25);
    for _ in 0..len {
        match g.below(30) {
            0..=9 => gen_8e_op(&mut g8, g),
            10..=15 => {
                // A solve, then a burst of analysis calls on its result
                run(&mut g8);
                for _ in 0..1 + g.below(4) {
                    gen_8e_op(&mut g8, g);
                }
            }
            16..=18 => gen_option(&mut g8, g),
            19..=21 => gen_change(&mut g8, g),
            22..=24 => {
                run(&mut g8);
            }
            25 => gen_objectives(&mut g8, g),
            26 => gen_model(&mut g8, g, 6),
            27 => {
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
            28 => {
                g8.op(|p| {
                    p.i(pick(g, &[3, 4, 50]));
                });
            }
            _ => gen_step(&mut g8, g, None),
        }
    }
    g8.finish()
}

/// Random analysis programs.
#[test]
fn highs_analysis_programs_match() {
    ensure_header();
    let mut g = Gen::new(0x8e8e_0001);
    let mut t = Tally::default();
    for case in 0..n(300) {
        let (p, dir) = analysis_program(&mut g);
        check_prog_in("highs analysis programs", case, &p, dir);
        t.cases += 1;
    }
    report8e(&t, "Highs analysis programs");
}

// ---------------------------------------------------------------------
// Instances

/// The kind and size of an instance model (read with the port).
fn instance_kind8e(path: &str) -> (&'static str, HighsInt, HighsInt, usize) {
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
    (kind, lp.num_col_, lp.num_row_, lp.a_matrix_.value_.len())
}

/// A scripted program on one instance LP: solve, then every 8e call (the
/// O(n^2) ones on sampled rows and columns).
fn instance_analysis_program(g: &mut Gen, path: &str, nc: HighsInt, nr: HighsInt, variant: u64) -> (Prog, String) {
    let mut g8 = G8::new();
    prologue(&mut g8);
    if !mps_read_ok(&g8, path) {
        reject("readModel (40): H21/H23 fixed-format reader outside its domain".to_string());
        return g8.finish();
    }
    g8.op(|p| {
        p.i(40).s(path.as_bytes());
    });
    match variant % 4 {
        0 => {}
        1 => {
            set_int(&mut g8, "simplex_strategy", 4);
        }
        2 => {
            set_int(&mut g8, "simplex_scale_strategy", pick(g, &[0, 2, 4]));
        }
        _ => {
            set_int(&mut g8, "simplex_strategy", 1);
        }
    }
    let small = nc + nr <= 400;
    run(&mut g8);
    let (nc, nr) = (g8.nc().max(0) as usize, g8.nr().max(0) as usize);
    // The basis and the solves
    op8e(&mut g8, |p| {
        p.i(135);
        enc_out(p, true, nr);
    });
    let samples = if small { 4 } else { 2 };
    for _ in 0..samples {
        if nr == 0 {
            break;
        }
        let row = g.below(nr as u64) as i64;
        for op in [137, 138] {
            op8e(&mut g8, |p| {
                p.i(op).i(row);
                enc_out(p, true, nr);
                p.i(1);
                enc_out(p, true, nr);
            });
        }
        op8e(&mut g8, |p| {
            p.i(141).i(row);
            enc_out(p, true, nc);
            p.i(1);
            enc_out(p, true, nc);
            enc_arr_d(p, &None);
        });
        let rhs: Vec<f64> = (0..nr).map(|k| if k % 3 == 0 { small_value(g) } else { 0.0 }).collect();
        for op in [139, 140] {
            op8e(&mut g8, |p| {
                p.i(op);
                enc_arr_d(p, &Some(rhs.clone()));
                enc_out(p, true, nr);
                p.i(1);
                enc_out(p, true, nr);
            });
        }
        op8e(&mut g8, |p| {
            p.i(136).i(row).i(nr as i64);
        });
    }
    if nc > 0 {
        let col = g.below(nc as u64) as i64;
        op8e(&mut g8, |p| {
            p.i(142).i(col);
            enc_out(p, true, nr);
            p.i(1);
            enc_out(p, true, nr);
        });
    }
    op8e(&mut g8, |p| {
        p.i(143).i(small as i64).i(0);
    });
    op8e(&mut g8, |p| {
        p.i(130);
    });
    op8e(&mut g8, |p| {
        p.i(144);
    });
    op8e(&mut g8, |p| {
        p.i(145);
    });
    for op in [126, 129, 128] {
        let n = if op == 126 { nr } else { nc };
        op8e(&mut g8, |p| {
            p.i(op);
            enc_out(p, true, n);
        });
    }
    op8e(&mut g8, |p| {
        p.i(127).i(nr as i64);
    });
    let nnz = g8.h().get_lp().a_matrix_.value_.len();
    let cols = 3 * nc + 2 * nr + 1;
    let nzs = 4 * nnz + 2 * nc + 2 * nr;
    op8e(&mut g8, |p| {
        p.i(124);
        enc_out(p, true, cols);
        enc_out(p, true, 2 * nr + nc);
        enc_out(p, true, cols + 1);
        enc_out(p, true, nzs);
        enc_out(p, true, nzs);
    });
    op8e(&mut g8, |p| {
        p.i(133);
    });
    if small {
        // The IIS (feasible instances: the "known to be feasible" path, or
        // a re-solve) and the feasibility relaxation
        set_int(&mut g8, "iis_strategy", pick(g, &[0, 2, 6, 14]));
        op8e(&mut g8, |p| {
            p.i(134);
        });
        op8e(&mut g8, |p| {
            p.i(131).d(1.0).d(1.0).d(1.0);
            enc_arr_d(p, &None);
            enc_arr_d(p, &None);
            enc_arr_d(p, &None);
        });
        op8e(&mut g8, |p| {
            p.i(132).i(1).i(0).d(1e-4);
        });
    }
    g8.finish()
}

#[test]
fn highs_analysis_on_instances_match() {
    ensure_header();
    let mut g = Gen::new(0x8e8e_0002);
    let mut t = Tally::default();
    let files = instance_files();
    let infos: Vec<(String, &'static str, HighsInt, HighsInt, usize)> = files
        .iter()
        .map(|(p, _)| {
            let (k, nc, nr, nnz) = instance_kind8e(p);
            (p.clone(), k, nc, nr, nnz)
        })
        .collect();
    let mut case = 0;
    for round in 0..n(1) {
        for (k, (path, kind, nc, nr, nnz)) in infos.iter().enumerate() {
            // The pure LPs of bounded size (the dumps hold the model and
            // the dense outputs after every operation)
            if *kind != "LP" || *nnz > 20000 || nc + nr > 6000 {
                continue;
            }
            let (p, dir) = instance_analysis_program(&mut g, path, *nc, *nr, round + k as u64);
            check_prog_in("highs analysis on instances", case, &p, dir);
            case += 1;
            t.cases += 1;
        }
    }
    report8e(&t, "Highs analysis on the instance LPs");
}

// ---------------------------------------------------------------------
// Edges

/// An LP from dense rows `(coefficients, lower, upper)`.
fn lpf(cost: &[f64], cl: &[f64], cu: &[f64], rows: &[(&[f64], f64, f64)]) -> HighsLp {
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

/// A feasible LP with every kind of column and row: free, lower, upper,
/// boxed and fixed columns; equality, ranged, upper, lower and free rows.
fn all_kinds_lp() -> HighsLp {
    lpf(
        &[1.0, -1.0, 2.0, 0.5, 1.0],
        &[-INF, 0.0, -INF, -1.0, 2.0],
        &[INF, INF, 3.0, 4.0, 2.0],
        &[
            (&[1.0, 1.0, 0.0, 0.0, 1.0], 4.0, 4.0),
            (&[1.0, 0.0, 1.0, 2.0, 0.0], -2.0, 6.0),
            (&[0.0, 1.0, -1.0, 0.0, 1.0], -INF, 5.0),
            (&[2.0, 0.0, 0.0, 1.0, 0.0], -3.0, INF),
            (&[1.0, -1.0, 1.0, 0.0, 0.0], -INF, INF),
        ],
    )
}

/// An infeasible LP over several rows (rows 0 and 1 contradict, row 2 is
/// harmless).
fn infeasible_lp() -> HighsLp {
    lpf(
        &[1.0, 1.0, 1.0],
        &[0.0, 0.0, 0.0],
        &[10.0, 10.0, INF],
        &[(&[1.0, 1.0, 0.0], -INF, 2.0), (&[1.0, 1.0, 0.0], 5.0, INF), (&[0.0, 1.0, 1.0], 1.0, 8.0)],
    )
}

/// An unbounded LP.
fn unbounded_lp() -> HighsLp {
    lpf(&[-1.0, 1.0], &[0.0, 0.0], &[INF, INF], &[(&[1.0, -1.0], -INF, 2.0)])
}

/// A degenerate optimum (several optimal bases).
fn degenerate_lp() -> HighsLp {
    lpf(&[-1.0, -1.0], &[0.0, 0.0], &[INF, INF], &[(&[1.0, 1.0], -INF, 1.0), (&[1.0, 0.0], -INF, 1.0), (&[0.0, 1.0], -INF, 1.0), (&[1.0, 1.0], -INF, 1.0)])
}

fn e_simple(g8: &mut G8, op: i64) -> bool {
    op8e(g8, |p| {
        p.i(op);
    })
}

fn e_out(p: &mut Prog, o: Option<usize>) {
    enc_out(p, o.is_some(), o.unwrap_or(0));
}

fn e_sf(g8: &mut G8, caps: [Option<usize>; 5]) -> bool {
    op8e(g8, |p| {
        p.i(124);
        for c in caps {
            e_out(p, c);
        }
    })
}

fn e_vec(g8: &mut G8, op: i64, cap: Option<usize>) -> bool {
    op8e(g8, |p| {
        p.i(op);
        e_out(p, cap);
    })
}

fn e_sparse(g8: &mut G8, op: i64, row: i64, size: i64) -> bool {
    op8e(g8, |p| {
        p.i(op);
        if op == 136 {
            p.i(row);
        }
        p.i(size);
    })
}

fn e_inv(g8: &mut G8, op: i64, ix: i64, v: Option<usize>, nnz: bool, idx: Option<usize>) -> bool {
    op8e(g8, |p| {
        p.i(op).i(ix);
        e_out(p, v);
        p.i(nnz as i64);
        e_out(p, idx);
    })
}

fn e_solve(g8: &mut G8, op: i64, rhs: Option<Vec<f64>>, v: Option<usize>, nnz: bool, idx: Option<usize>) -> bool {
    op8e(g8, |p| {
        p.i(op);
        enc_arr_d(p, &rhs);
        e_out(p, v);
        p.i(nnz as i64);
        e_out(p, idx);
    })
}

fn e_rr(g8: &mut G8, row: i64, v: Option<usize>, nnz: bool, idx: Option<usize>, pass: Option<Vec<f64>>) -> bool {
    op8e(g8, |p| {
        p.i(141).i(row);
        e_out(p, v);
        p.i(nnz as i64);
        e_out(p, idx);
        enc_arr_d(p, &pass);
    })
}

#[allow(clippy::too_many_arguments)]
fn e_fr(g8: &mut G8, gl: f64, gu: f64, gr: f64, ll: Option<Vec<f64>>, lu: Option<Vec<f64>>, lr: Option<Vec<f64>>) -> bool {
    op8e(g8, |p| {
        p.i(131).d(gl).d(gu).d(gr);
        enc_arr_d(p, &ll);
        enc_arr_d(p, &lu);
        enc_arr_d(p, &lr);
    })
}

fn e_ic(g8: &mut G8, constraint: bool, method: i64, bound: f64) -> bool {
    op8e(g8, |p| {
        p.i(132).i(constraint as i64).i(method).d(bound);
    })
}

fn e_kappa(g8: &mut G8, exact: bool, report: bool) -> bool {
    op8e(g8, |p| {
        p.i(143).i(exact as i64).i(report as i64);
    })
}

fn e_write_iis(g8: &mut G8, name: &str) -> bool {
    op8e(g8, |p| {
        p.i(147).s(name.as_bytes());
    })
}

fn e_obj(g8: &mut G8, weight: f64, offset: f64, coefficients: &[f64], abs_tolerance: f64, rel_tolerance: f64, priority: HighsInt) -> bool {
    let lo = HighsLinearObjective { weight, offset, coefficients: coefficients.to_vec(), abs_tolerance, rel_tolerance, priority };
    g8.op(|p| {
        p.i(35);
        enc_objective(p, &lo);
        p.i(-1);
    })
}

/// Every ray, solve and inverse call on the current state.
fn e_all_solves(g8: &mut G8) {
    let (nc, nr) = (g8.nc().max(0) as usize, g8.nr().max(0) as usize);
    e_vec(g8, 135, Some(nr));
    for r in 0..nr.min(3) as i64 {
        e_inv(g8, 137, r, Some(nr), true, Some(nr));
        e_inv(g8, 138, r, Some(nr), false, None);
        e_rr(g8, r, Some(nc), true, Some(nc), None);
        e_sparse(g8, 136, r, nr as i64);
    }
    for c in 0..nc.min(3) as i64 {
        e_inv(g8, 142, c, Some(nr), true, Some(nr));
    }
    let rhs: Vec<f64> = (0..nr).map(|k| [1.0, 0.0, -2.0][k % 3]).collect();
    e_solve(g8, 139, Some(rhs.clone()), Some(nr), true, Some(nr));
    e_solve(g8, 140, Some(rhs), Some(nr), false, None);
    e_kappa(g8, true, false);
}

fn edge_programs8e() -> Vec<(&'static str, Prog, String, usize)> {
    let mut out = Vec::new();
    let mut add = |name: &'static str, f: &dyn Fn(&mut G8)| {
        let mut g8 = G8::new();
        let before: u64 = REJECTIONS.with(|c| c.borrow().values().sum());
        prologue(&mut g8);
        f(&mut g8);
        let after: u64 = REJECTIONS.with(|c| c.borrow().values().sum());
        let (p, dir) = g8.finish();
        out.push((name, p, dir, (after - before) as usize));
    };

    add("every call without a model", &|g8| {
        e_sf(g8, [Some(1), Some(1), Some(2), Some(1), Some(1)]);
        e_simple(g8, 125);
        for op in [126, 128, 129] {
            e_vec(g8, op, Some(0));
            e_vec(g8, op, None);
        }
        // (getDualRaySparse reads the ray record that nothing has cleared:
        // rejected)
        e_sparse(g8, 127, 0, 0);
        e_simple(g8, 130);
        e_fr(g8, 1.0, 1.0, 1.0, None, None, None);
        e_ic(g8, true, 0, 1e-4);
        e_simple(g8, 133);
        e_simple(g8, 134);
        e_vec(g8, 135, Some(0));
        e_vec(g8, 135, None);
        e_inv(g8, 137, 0, Some(0), false, None);
        e_inv(g8, 138, 0, Some(0), false, None);
        e_inv(g8, 137, 0, None, false, None);
        e_inv(g8, 138, 0, None, false, None);
        e_solve(g8, 139, Some(vec![]), Some(0), false, None);
        e_solve(g8, 140, None, Some(0), false, None);
        e_solve(g8, 139, Some(vec![]), None, false, None);
        e_rr(g8, 0, Some(0), false, None, None);
        e_rr(g8, 0, None, false, None, None);
        e_inv(g8, 142, 0, Some(0), false, None);
        e_inv(g8, 142, 0, None, false, None);
        e_kappa(g8, false, false);
        e_simple(g8, 144);
        e_simple(g8, 145);
        e_write_iis(g8, "");
    });

    add("argument errors and no invert on an LP", &|g8| {
        pass_lp(g8, &all_kinds_lp());
        let (nc, nr) = (5usize, 5usize);
        // Without a solve: no invert
        for op in [137, 138] {
            e_inv(g8, op, 0, Some(nr), false, None);
        }
        e_inv(g8, 142, 0, Some(nr), false, None);
        e_solve(g8, 139, Some(vec![1.0; nr]), Some(nr), false, None);
        e_solve(g8, 140, Some(vec![1.0; nr]), Some(nr), false, None);
        e_rr(g8, 0, Some(nc), false, None, None);
        e_kappa(g8, false, false);
        e_simple(g8, 144);
        e_simple(g8, 145);
        // getBasicVariables without a basis
        e_vec(g8, 135, Some(nr));
        run(g8);
        // Indices out of range, null arguments
        for ix in [-1, nr as i64, 100] {
            e_inv(g8, 137, ix, Some(nr), false, None);
            e_inv(g8, 138, ix, Some(nr), false, None);
            e_rr(g8, ix, Some(nc), false, None, None);
            e_inv(g8, 142, ix.min(nc as i64), Some(nr), false, None);
        }
        e_inv(g8, 137, 0, None, true, Some(nr));
        e_inv(g8, 138, 0, None, true, Some(nr));
        e_inv(g8, 142, 0, None, true, Some(nr));
        e_rr(g8, 0, None, true, Some(nc), None);
        e_solve(g8, 139, None, Some(nr), false, None);
        e_solve(g8, 139, Some(vec![1.0; nr]), None, false, None);
        e_solve(g8, 140, None, Some(nr), false, None);
        e_solve(g8, 140, Some(vec![1.0; nr]), None, false, None);
        e_vec(g8, 135, None);
        // Indices without a count: the original writes through a null
        // pointer (rejected)
        e_inv(g8, 137, 0, Some(nr), false, Some(nr));
        // Short outputs and inputs (rejected)
        e_inv(g8, 137, 0, Some(nr - 1), false, None);
        e_solve(g8, 139, Some(vec![1.0; nr - 1]), Some(nr), false, None);
        e_vec(g8, 135, Some(nr - 1));
        // The reduced row with a given basis inverse row, and NaN and
        // infinite right-hand sides
        e_rr(g8, 1, Some(nc), true, Some(nc), Some(vec![1.0, 0.0, -1.0, 0.5, 2.0]));
        e_solve(g8, 139, Some(vec![f64::NAN, 0.0, INF, -INF, 1.0]), Some(nr), true, Some(nr));
        e_solve(g8, 140, Some(vec![0.0; nr]), Some(nr), true, Some(nr));
        // Everything on the optimal basis, in each scaling
        e_all_solves(g8);
        for strategy in [0, 2, 4] {
            set_int(g8, "simplex_scale_strategy", strategy);
            run(g8);
            e_all_solves(g8);
        }
        // Report of the condition number
        e_kappa(g8, false, true);
        // getBasicVariables forming an invert after a change that keeps
        // the basis but not the invert
        g8.op(|p| {
            p.i(106).i(0).i(0).d(3.0);
        });
        e_vec(g8, 135, Some(nr));
        e_all_solves(g8);
    });

    add("getBasicVariables: singular and alien bases, H53 at debug level 2", &|g8| {
        pass_lp(g8, &lpf(&[1.0, 1.0], &[0.0, 0.0], &[INF, INF], &[(&[1.0, 1.0], 1.0, INF), (&[2.0, 2.0], 2.0, INF)]));
        // A singular basis: both columns basic
        let b = HighsBasis {
            valid: true,
            alien: false,
            useful: true,
            was_alien: false,
            debug_id: 0,
            debug_update_count: 0,
            debug_origin_name: Vec::new(),
            col_status: vec![HighsBasisStatus::Basic, HighsBasisStatus::Basic],
            row_status: vec![HighsBasisStatus::Lower, HighsBasisStatus::Lower],
        };
        g8.op(|p| {
            p.i(49);
            enc_basis(p, &b);
            p.s(b"");
        });
        e_vec(g8, 135, Some(2));
        // A nonsingular basis, then a solve at debug level 2 (H53: rejected)
        let mut b2 = b.clone();
        b2.col_status = vec![HighsBasisStatus::Basic, HighsBasisStatus::Lower];
        b2.row_status = vec![HighsBasisStatus::Lower, HighsBasisStatus::Basic];
        g8.op(|p| {
            p.i(49);
            enc_basis(p, &b2);
            p.s(b"");
        });
        e_vec(g8, 135, Some(2));
        e_all_solves(g8);
        set_int(g8, "highs_debug_level", 2);
        run(g8);
        set_int(g8, "highs_debug_level", 0);
        run(g8);
        e_vec(g8, 135, Some(2));
    });

    add("rays on infeasible, unbounded and optimal LPs, each strategy", &|g8| {
        for strategy in [1, 4, 2] {
            set_int(g8, "simplex_strategy", strategy);
            pass_lp(g8, &infeasible_lp());
            run(g8);
            e_vec(g8, 126, None);
            e_vec(g8, 126, Some(3));
            e_vec(g8, 126, Some(3));
            e_sparse(g8, 127, 0, 3);
            e_vec(g8, 128, None);
            e_vec(g8, 128, Some(3));
            e_vec(g8, 129, Some(3));
            pass_lp(g8, &unbounded_lp());
            run(g8);
            e_vec(g8, 129, None);
            e_vec(g8, 129, Some(2));
            e_vec(g8, 129, Some(2));
            e_vec(g8, 126, Some(1));
            e_vec(g8, 128, Some(2));
            pass_lp(g8, &all_kinds_lp());
            run(g8);
            e_vec(g8, 126, Some(5));
            e_vec(g8, 129, Some(5));
            e_sparse(g8, 127, 0, 5);
        }
        // A maximisation, scaled
        let mut lp = unbounded_lp();
        lp.sense_ = ObjSense::Maximize;
        lp.col_cost_ = vec![1.0, -1.0];
        set_int(g8, "simplex_scale_strategy", 4);
        pass_lp(g8, &lp);
        run(g8);
        e_vec(g8, 129, Some(2));
        // Rays without a solve: the feasibility problem is solved first
        pass_lp(g8, &infeasible_lp());
        e_vec(g8, 126, Some(3));
        pass_lp(g8, &all_kinds_lp());
        e_vec(g8, 126, Some(5));
        pass_lp(g8, &unbounded_lp());
        e_vec(g8, 129, Some(2));
        pass_lp(g8, &infeasible_lp());
        e_vec(g8, 129, Some(3));
        // A QP: the Hessian is zeroed for the dual ray; no primal ray
        let m = HighsModel { lp_: infeasible_lp(), hessian_: diag_hessian(3) };
        pass_model(g8, &m);
        e_vec(g8, 126, Some(3));
        e_vec(g8, 129, Some(3));
        e_vec(g8, 129, None);
        // A MIP relaxation that is unbounded
        let mut lp = unbounded_lp();
        lp.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous];
        pass_lp(g8, &lp);
        e_vec(g8, 129, Some(2));
        // A time limit: the re-solve stops
        set_double(g8, "time_limit", 0.0);
        pass_lp(g8, &infeasible_lp());
        e_vec(g8, 126, Some(3));
        set_double(g8, "time_limit", INF);
    });

    add("standard form", &|g8| {
        let big = Some(64);
        pass_lp(g8, &all_kinds_lp());
        e_sf(g8, [big, big, big, big, big]);
        e_sf(g8, [None, big, None, big, None]);
        e_sf(g8, [None, None, None, None, None]);
        let mut lp = all_kinds_lp();
        lp.sense_ = ObjSense::Maximize;
        lp.offset_ = 2.5;
        pass_lp(g8, &lp);
        e_sf(g8, [big, big, big, big, big]);
        g8.op(|p| {
            p.i(94).i(0).d(7.0);
        });
        e_sf(g8, [big, big, big, big, big]);
        // Too short (rejected)
        e_sf(g8, [Some(1), big, big, big, big]);
        pass_lp(g8, &lpf(&[], &[], &[], &[]));
        e_sf(g8, [big, big, big, big, big]);
        pass_lp(g8, &lpf(&[1.0], &[-INF], &[INF], &[]));
        e_sf(g8, [big, big, big, big, big]);
    });

    add("fixed LP", &|g8| {
        pass_lp(g8, &all_kinds_lp());
        e_simple(g8, 125);
        let mut lp = all_kinds_lp();
        lp.integrality_ = vec![
            HighsVarType::Integer,
            HighsVarType::Continuous,
            HighsVarType::SemiContinuous,
            HighsVarType::SemiInteger,
            HighsVarType::Integer,
        ];
        lp.col_lower_[2] = 1.0;
        pass_lp(g8, &lp);
        e_simple(g8, 125);
        for vals in [[1.0, 2.0, 0.25, 1.0, 2.0], [0.5, 2.0, 3.0, 1.5, 2.0], [-1e-8, 0.0, 0.0, 3.0, 2.0 + 1e-7]] {
            let sol = HighsSolution {
                value_valid: true,
                dual_valid: false,
                col_value: vals.to_vec(),
                col_dual: Vec::new(),
                row_value: Vec::new(),
                row_dual: Vec::new(),
            };
            g8.op(|p| {
                p.i(47);
                enc_solution(p, &sol);
            });
            e_simple(g8, 125);
        }
    });

    add("ranging", &|g8| {
        pass_lp(g8, &all_kinds_lp());
        e_simple(g8, 130);
        run(g8);
        e_simple(g8, 130);
        pass_lp(g8, &degenerate_lp());
        run(g8);
        e_simple(g8, 130);
        set_int(g8, "simplex_strategy", 4);
        run(g8);
        e_simple(g8, 130);
        pass_lp(g8, &infeasible_lp());
        run(g8);
        e_simple(g8, 130);
    });

    add("IIS: every path of getIis", &|g8| {
        // Known to be feasible
        pass_lp(g8, &all_kinds_lp());
        run(g8);
        e_simple(g8, 134);
        // Early exit for a valid IIS
        e_simple(g8, 134);
        // Trivial: inconsistent column, then row (each priority)
        for strategy in [0, 8] {
            set_int(g8, "iis_strategy", strategy);
            let mut lp = infeasible_lp();
            lp.col_lower_[1] = 11.0;
            lp.row_lower_[2] = 9.0;
            pass_lp(g8, &lp);
            e_simple(g8, 134);
        }
        // Trivial: empty rows that cannot be zero
        set_int(g8, "iis_strategy", 0);
        let mut lp = infeasible_lp();
        lp.row_lower_ = vec![-INF, -INF, -INF];
        lp.row_upper_ = vec![INF, INF, INF];
        add_row_to(&mut lp, &[], 1.0, INF);
        pass_lp(g8, &lp);
        e_simple(g8, 134);
        let mut lp = all_kinds_lp();
        add_row_to(&mut lp, &[], -INF, -0.5);
        pass_lp(g8, &lp);
        e_simple(g8, 134);
        // No rows
        pass_lp(g8, &lpf(&[1.0, 2.0], &[0.0, 0.0], &[1.0, 1.0], &[]));
        e_simple(g8, 134);
        // Row value bounds, below the lower and above the upper bound,
        // column- and row-wise
        let lp = lpf(&[1.0, 1.0], &[0.0, 0.0], &[1.0, 1.0], &[(&[1.0, -1.0], 5.0, INF)]);
        pass_lp(g8, &lp);
        e_simple(g8, 134);
        let mut lp = lpf(&[1.0, 1.0], &[0.0, -1.0], &[1.0, 0.0], &[(&[2.0, 1.0], -INF, -5.0), (&[1.0, 1.0], 0.0, 1.0)]);
        lp.row_names_ = vec![b"first".to_vec(), b"second".to_vec()];
        lp.col_names_ = vec![b"x".to_vec(), b"y".to_vec()];
        pass_lp(g8, &lp);
        e_simple(g8, 134);
        g8.op(|p| {
            p.i(71).i(1).i(2);
        });
        e_simple(g8, 134);
        // Light strategy on an infeasible LP: nothing more
        pass_lp(g8, &infeasible_lp());
        run(g8);
        e_simple(g8, 134);
        // From the LP (elasticity filter) only; then irreducible; with
        // column priority; with names; each after a run and without one
        for strategy in [2, 6, 14, 4, 22] {
            set_int(g8, "iis_strategy", strategy);
            let mut lp = infeasible_lp();
            if strategy == 14 {
                lp.col_names_ = vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()];
                lp.row_names_ = vec![b"p".to_vec(), b"q".to_vec(), b"r".to_vec()];
            }
            pass_lp(g8, &lp);
            e_simple(g8, 134);
            pass_lp(g8, &lp);
            run(g8);
            e_simple(g8, 134);
            e_write_iis(g8, "@iis.lp");
            e_write_iis(g8, "@iis.mps");
        }
        // The model becomes feasible on the re-solve
        set_int(g8, "iis_strategy", 6);
        pass_lp(g8, &all_kinds_lp());
        e_simple(g8, 134);
        // The re-solve after an iteration limit
        set_int(g8, "simplex_iteration_limit", 0);
        pass_lp(g8, &infeasible_lp());
        run(g8);
        set_int(g8, "simplex_iteration_limit", i32::MAX as i64);
        e_simple(g8, 134);
        // A time limit before infeasibility is established
        set_double(g8, "iis_time_limit", 0.0);
        pass_lp(g8, &infeasible_lp());
        e_simple(g8, 134);
        e_write_iis(g8, "@iis2.lp");
        // A time limit in the elasticity filter
        pass_lp(g8, &infeasible_lp());
        run(g8);
        e_simple(g8, 134);
        // A time limit in the deletion filter (no elasticity filter)
        set_int(g8, "iis_strategy", 4);
        pass_lp(g8, &infeasible_lp());
        run(g8);
        e_simple(g8, 134);
        set_double(g8, "iis_time_limit", INF);
        // A model status that does not allow an IIS (an interrupt on the
        // re-solve)
        set_int(g8, "iis_strategy", 6);
        pass_lp(g8, &infeasible_lp());
        callback(g8, 1);
        e_simple(g8, 134);
        // An interrupt in the elasticity filter's first solve (the model
        // is known to be infeasible, so there is no re-solve)
        g8.op(|p| {
            p.i(74).i(0).i(-1).i(0);
        });
        set_int(g8, "iis_strategy", 2);
        pass_lp(g8, &infeasible_lp());
        run(g8);
        callback(g8, 1);
        e_simple(g8, 134);
        // ... and in the feasibility relaxation
        callback(g8, 1);
        e_fr(g8, 1.0, 1.0, 1.0, None, None, None);
        set_int(g8, "iis_strategy", 6);
        // The callback in the deletion filter (rejected: H47)
        g8.op(|p| {
            p.i(74).i(1).i(-1).i(1);
        });
        g8.op(|p| {
            p.i(75).i(1);
        });
        run(g8);
        e_simple(g8, 134);
        g8.op(|p| {
            p.i(74).i(0).i(-1).i(0);
        });
        // A chain of three rows, all in the IIS
        let lp = lpf(
            &[0.0, 0.0, 0.0],
            &[-INF, -INF, -INF],
            &[INF, INF, INF],
            &[(&[1.0, -1.0, 0.0], 1.0, INF), (&[0.0, 1.0, -1.0], 1.0, INF), (&[-1.0, 0.0, 1.0], 1.0, INF)],
        );
        pass_lp(g8, &lp);
        run(g8);
        e_simple(g8, 134);
        // A MIP: relaxation strategy
        set_int(g8, "iis_strategy", 22);
        let mut lp = infeasible_lp();
        lp.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous, HighsVarType::Continuous];
        pass_lp(g8, &lp);
        set_bool(g8, "solve_relaxation", true);
        run(g8);
        e_simple(g8, 134);
        set_bool(g8, "solve_relaxation", false);
    });

    add("feasibility relaxation", &|g8| {
        let mut lp = infeasible_lp();
        lp.col_names_ = vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()];
        lp.row_names_ = vec![b"p".to_vec(), b"q".to_vec(), b"r".to_vec()];
        pass_lp(g8, &lp);
        e_fr(g8, 1.0, 1.0, 1.0, None, None, None);
        e_fr(g8, -1.0, -1.0, 1.0, None, None, None);
        e_fr(g8, 1.0, -1.0, -1.0, None, None, None);
        e_fr(g8, 0.0, 0.0, 0.0, None, None, None);
        e_fr(g8, INF, 1.0, 2.0, None, None, None);
        e_fr(g8, -1.0, -1.0, -1.0, None, None, None);
        e_fr(g8, 1.0, 1.0, 1.0, Some(vec![1.0, -1.0, 2.0]), Some(vec![0.0, 1.0, -1.0]), Some(vec![1.0, 5.0, -1.0]));
        e_fr(g8, -1.0, -1.0, -1.0, None, None, Some(vec![1.0, 1.0, 1.0]));
        e_fr(g8, f64::NAN, 1.0, 1.0, None, None, None);
        // Short penalty arrays (rejected)
        e_fr(g8, 1.0, 1.0, 1.0, Some(vec![1.0]), None, None);
        pass_lp(g8, &infeasible_lp());
        run(g8);
        e_fr(g8, 1.0, 1.0, 1.0, None, None, None);
        pass_lp(g8, &all_kinds_lp());
        run(g8);
        e_fr(g8, 1.0, 1.0, 1.0, None, None, None);
        pass_lp(g8, &unbounded_lp());
        e_fr(g8, 1.0, 1.0, 1.0, None, None, None);
        set_double(g8, "time_limit", 0.0);
        pass_lp(g8, &infeasible_lp());
        e_fr(g8, 1.0, 1.0, 1.0, None, None, None);
        set_double(g8, "time_limit", INF);
        let mut lp = infeasible_lp();
        lp.integrality_ = vec![HighsVarType::Integer, HighsVarType::Continuous, HighsVarType::Continuous];
        pass_lp(g8, &lp);
        set_bool(g8, "solve_relaxation", true);
        e_fr(g8, 1.0, 1.0, 1.0, None, None, None);
    });

    add("ill-conditioning, kappa, iterates, crossover, objective and bound scaling", &|g8| {
        pass_lp(g8, &all_kinds_lp());
        e_ic(g8, true, 0, 1e-4);
        run(g8);
        for (c, m) in [(true, 0), (false, 0), (true, 1), (false, 1)] {
            e_ic(g8, c, m, 1e-4);
        }
        // An LP without rows: the analysis LP has no columns
        pass_lp(g8, &lpf(&[1.0], &[0.0], &[1.0], &[]));
        run(g8);
        for (c, m) in [(true, 0), (false, 1)] {
            e_ic(g8, c, m, 1e-4);
        }
        pass_lp(g8, &all_kinds_lp());
        e_simple(g8, 144);
        e_simple(g8, 145);
        run(g8);
        e_kappa(g8, false, false);
        e_kappa(g8, true, true);
        e_simple(g8, 145);
        e_simple(g8, 144);
        g8.op(|p| {
            p.i(94).i(1).d(3.0);
        });
        run(g8);
        e_simple(g8, 145);
        e_kappa(g8, true, false);
        e_simple(g8, 133);
        set_int(g8, "user_objective_scale", -3);
        set_int(g8, "user_bound_scale", 2);
        e_simple(g8, 133);
        let mut lp = all_kinds_lp();
        lp.col_cost_[0] = 1e12;
        lp.col_upper_[2] = 1e15;
        pass_lp(g8, &lp);
        e_simple(g8, 133);
        // crossover: MIP and QP errors; an LP reaches IPX (rejected)
        let sol = HighsSolution { value_valid: true, dual_valid: false, col_value: vec![0.0; 5], col_dual: Vec::new(), row_value: Vec::new(), row_dual: Vec::new() };
        let mut lp = all_kinds_lp();
        lp.integrality_ = vec![HighsVarType::Integer; 5];
        pass_lp(g8, &lp);
        g8.op(|p| {
            p.i(146);
            enc_solution(p, &sol);
        });
        pass_model(g8, &HighsModel { lp_: all_kinds_lp(), hessian_: diag_hessian(5) });
        g8.op(|p| {
            p.i(146);
            enc_solution(p, &sol);
        });
        pass_lp(g8, &all_kinds_lp());
        g8.op(|p| {
            p.i(146);
            enc_solution(p, &sol);
        });
    });

    add("multi-objective: blended and lexicographic", &|g8| {
        let lp = lpf(&[0.0, 0.0], &[0.0, 0.0], &[INF, INF], &[(&[1.0, 1.0], -INF, 4.0), (&[1.0, -1.0], -2.0, 2.0)]);
        pass_lp(g8, &lp);
        set_bool(g8, "blend_multi_objectives", true);
        e_obj(g8, 1.0, 0.5, &[-1.0, 0.0], -1.0, -1.0, 0);
        e_obj(g8, 0.0, 1.0, &[0.0, -1.0], -1.0, -1.0, 0);
        e_obj(g8, -2.0, 0.0, &[1.0, 1.0], -1.0, -1.0, 1);
        run(g8);
        // Repeated priorities are illegal for lexicographic optimisation
        set_bool(g8, "blend_multi_objectives", false);
        run(g8);
        g8.op(|p| {
            p.i(36);
        });
        // Lexicographic: minimise and maximise, each tolerance
        for (abs, rel) in [(-1.0, -1.0), (0.0, -1.0), (-1.0, 0.1), (0.5, 0.0), (1e-6, 1e-3)] {
            g8.op(|p| {
                p.i(36);
            });
            e_obj(g8, 1.0, 0.0, &[-1.0, 0.0], abs, rel, 2);
            e_obj(g8, -1.0, 1.5, &[0.0, 1.0], abs, rel, 1);
            e_obj(g8, 1.0, -1.0, &[1.0, 1.0], abs, rel, 0);
            run(g8);
        }
        // Positive objective values (the relative tolerances' other sign)
        g8.op(|p| {
            p.i(36);
        });
        e_obj(g8, 1.0, 3.0, &[1.0, 1.0], -1.0, 0.1, 1);
        e_obj(g8, -1.0, -3.0, &[1.0, 0.0], 0.0, 0.2, 0);
        run(g8);
        // A coefficient vector of the wrong size after a new column
        g8.op(|p| {
            p.i(82).d(0.0).d(0.0).d(1.0).i(0);
            enc_arr_i(p, &None);
            enc_arr_d(p, &None);
        });
        run(g8);
        // An infeasible priority solve
        g8.op(|p| {
            p.i(36);
        });
        pass_lp(g8, &infeasible_lp());
        e_obj(g8, 1.0, 0.0, &[1.0, 0.0, 0.0], 0.0, 0.0, 1);
        e_obj(g8, 1.0, 0.0, &[0.0, 1.0, 0.0], 0.0, 0.0, 0);
        run(g8);
        // A QP: lexicographic with more than one objective is an error
        g8.op(|p| {
            p.i(36);
        });
        pass_model(g8, &HighsModel { lp_: lp.clone(), hessian_: diag_hessian(2) });
        e_obj(g8, 1.0, 0.0, &[1.0, 0.0], 0.0, 0.0, 1);
        e_obj(g8, 1.0, 0.0, &[0.0, 1.0], 0.0, 0.0, 0);
        run(g8);
        // Ten or more columns: no coefficients in the logs
        g8.op(|p| {
            p.i(36);
        });
        let n = 11;
        let wide = lpf(&vec![0.0; n], &vec![0.0; n], &vec![1.0; n], &[(&vec![1.0; n], -INF, 5.0)]);
        pass_lp(g8, &wide);
        let c1: Vec<f64> = (0..n).map(|k| -(k as f64) - 1.0).collect();
        let c2: Vec<f64> = (0..n).map(|k| if k % 2 == 0 { 1.0 } else { -1.0 }).collect();
        e_obj(g8, 1.0, 0.0, &c1, 0.1, -1.0, 1);
        e_obj(g8, 1.0, 0.0, &c2, 0.1, -1.0, 0);
        run(g8);
        set_bool(g8, "blend_multi_objectives", true);
        run(g8);
    });
    out
}

#[test]
fn highs_analysis_edges_match() {
    ensure_header();
    let mut t = Tally::default();
    for (case, (name, p, dir, rejected)) in edge_programs8e().into_iter().enumerate() {
        eprintln!("    edge {case}: {name}, {rejected} operations rejected");
        check_prog_in(name, case as u64, &p, dir);
        t.cases += 1;
    }
    report8e(&t, "Highs analysis edges");
}
