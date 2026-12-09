//! Phase 8 gate, stage 8a, without solver state (`shim/phase8.cpp`):
//!
//! - the solver selection: `computeLpFeatures` (every field bitwise),
//!   `highsLpFeatureVector`, `highsLpFeatureNames` and `selectSolver` for
//!   every strategy, on the instance models, random LPs and edge LPs;
//! - the fitted model tables (bitwise against the header the reference is
//!   built from), and the trees evaluated through `selectSolver` on LPs made
//!   to reach many leaves (`evaluateModel` is `static` in the reference);
//! - `HighsExternalApi::isAvailable` as the reference build reports it;
//! - `highs::parallel` with one thread: `for_each` chunks and order, and
//!   spawn/sync/taskWait/cancel with nested task groups and an overflowing
//!   deque.
//!
//! The solver selection inside `solveLp` is gated by program 5 of Phase 7
//! (`phase7_mods/solve_lp.rs`).

mod harness;
#[path = "phase8_mods/select_mutant_edges.rs"] mod select_mutant_edges;

/// Stage 8b: program 8, operations on a `Highs` object.
#[path = "phase8_mods/highs_object.rs"]
mod highs_object;
#[path = "phase8_mods/highs_object_mutant_edges.rs"] mod highs_object_mutant_edges;
#[path = "phase8_mods/highs_run_mutant_edges.rs"] mod highs_run_mutant_edges;
#[path = "phase8_mods/highs_changes_mutant_edges.rs"] mod highs_changes_mutant_edges;
#[path = "phase8_mods/highs_analysis_mutant_edges.rs"] mod highs_analysis_mutant_edges;

use harness::{n, scale};
use highs_oracle::dump::{first_diff, Dump};
use highs_oracle::ffi5::Prog;
use highs_oracle::ffi8::run;
use highs_oracle::{Gen, Tally};
use highs_rust::highs_external_api::{HighsExternalApi, HighsExtrasFeature, HIPO};
use highs_rust::lp_data::hconst::MatrixFormat;
use highs_rust::lp_data::highs_lp::HighsLp;
use highs_rust::lp_data::highs_options::HighsOptions;
use highs_rust::parallel::{self, for_each, spawn, sync, with_worker_deque, TaskGroup, WorkerDeque};
use highs_rust::util::highs_int::HighsInt;
use highs_rust::util::highs_solver_select::{
    compute_lp_features, highs_lp_feature_names, highs_lp_feature_vector, model_leaf, s1_model, s2_model, select_solver, HighsLpFeatures,
    HighsSolverSelectModel,
};
use std::cell::RefCell;
use std::collections::BTreeSet;

fn pick<T: Copy>(g: &mut Gen, v: &[T]) -> T {
    v[g.below(v.len() as u64) as usize]
}

/// Compares a reference dump with the port's (NaN as a class, H17).
fn compare(what: &str, case: u64, cpp: &[u8], rust: &[u8]) {
    if cpp == rust {
        return;
    }
    let (a, b) = (harness::nan_class(cpp), harness::nan_class(rust));
    if a == b {
        highs_oracle::NAN_PAYLOAD_DIFFS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    panic!("{what} case {case}: dump differs:{}", first_diff(&a, &b));
}

// ---------------------------------------------------------------------
// Program 1: features and selection

/// One LP of program 1, with the strategies to select for and whether the
/// features are computed.
struct FCase {
    lp: HighsLp,
    strategies: Vec<i64>,
    features: bool,
}

fn encode_fcase(p: &mut Prog, c: &FCase) {
    let lp = &c.lp;
    let m = &lp.a_matrix_;
    let format = match m.format_ {
        MatrixFormat::Colwise => 1,
        MatrixFormat::Rowwise => 2,
        MatrixFormat::RowwisePartitioned => 3,
    };
    p.i(lp.num_col_ as i64)
        .i(lp.num_row_ as i64)
        .i(format)
        .i(m.num_col_ as i64)
        .i(m.num_row_ as i64)
        .vi(&m.start_)
        .vi(&m.index_)
        .vd(&m.value_)
        .vd(&lp.col_cost_)
        .vd(&lp.col_lower_)
        .vd(&lp.col_upper_)
        .vd(&lp.row_lower_)
        .vd(&lp.row_upper_)
        .vi(&c.strategies)
        .i(c.features as i64);
}

fn run_features_port(cases: &[FCase]) -> Dump {
    let mut o = Dump::default();
    for c in cases {
        if c.features {
            let f = compute_lp_features(&c.lp);
            let v = highs_lp_feature_vector(&f);
            o.i("features", v.len() as i64);
            for (name, value) in &v {
                o.d(std::str::from_utf8(name).unwrap(), *value);
            }
        }
        for &s in &c.strategies {
            o.i("select", select_solver(&c.lp, s as HighsInt) as i64);
        }
    }
    o.vs("names", &highs_lp_feature_names());
    o.i("default_features", highs_lp_feature_vector(&HighsLpFeatures::default()).len() as i64);
    o
}

/// Runs a batch of cases in both and compares.
fn check_features(what: &str, case: u64, cases: &[FCase]) {
    let mut p = Prog::default();
    for c in cases {
        encode_fcase(&mut p, c);
    }
    let cpp = run(1, &p);
    let rust = run_features_port(cases);
    compare(what, case, &cpp, &rust.s);
}

const ALL_STRATEGIES: [i64; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, -1, 9, 42];

/// A column-wise LP from dense rows.
fn lp_from_rows(a: &[Vec<f64>], cost: Vec<f64>, cl: Vec<f64>, cu: Vec<f64>, rl: Vec<f64>, ru: Vec<f64>) -> HighsLp {
    let nr = a.len();
    let nc = cost.len();
    let mut lp = HighsLp::default();
    lp.num_col_ = nc as HighsInt;
    lp.num_row_ = nr as HighsInt;
    lp.col_cost_ = cost;
    lp.col_lower_ = cl;
    lp.col_upper_ = cu;
    lp.row_lower_ = rl;
    lp.row_upper_ = ru;
    lp.a_matrix_.start_ = vec![0];
    for j in 0..nc {
        for (i, row) in a.iter().enumerate() {
            if row[j] != 0.0 {
                lp.a_matrix_.index_.push(i as HighsInt);
                lp.a_matrix_.value_.push(row[j]);
            }
        }
        lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
    }
    lp.set_matrix_dimensions();
    lp
}

/// The LP with its matrix stored row-wise.
fn rowwise(lp: &HighsLp) -> HighsLp {
    let mut r = lp.clone();
    let m = &lp.a_matrix_;
    let nr = lp.num_row_ as usize;
    let mut rows: Vec<Vec<(HighsInt, f64)>> = vec![Vec::new(); nr];
    for j in 0..lp.num_col_ as usize {
        for k in m.start_[j] as usize..m.start_[j + 1] as usize {
            rows[m.index_[k] as usize].push((j as HighsInt, m.value_[k]));
        }
    }
    r.a_matrix_.format_ = MatrixFormat::Rowwise;
    r.a_matrix_.start_ = vec![0];
    r.a_matrix_.index_.clear();
    r.a_matrix_.value_.clear();
    for row in rows {
        for (j, v) in row {
            r.a_matrix_.index_.push(j);
            r.a_matrix_.value_.push(v);
        }
        r.a_matrix_.start_.push(r.a_matrix_.index_.len() as HighsInt);
    }
    r
}

fn value(g: &mut Gen) -> f64 {
    match g.below(12) {
        0..=3 => g.range_i64(-9, 9) as f64,
        4 => pick(g, &[1e-300, -1e300, 1e-12, 1e15, 5e-324, f64::MAX]),
        5 => pick(g, &[1.0, 1.0 + 1e-10, 1.0 + 2e-9, 1.0 - 5e-10, -1.0, 1e9, 1e9 + 0.5, 1e9 + 2.0]),
        6 => pick(g, &[0.0, -0.0]),
        7 => (g.range_i64(-1000, 1000) as f64) / 7.0,
        _ => pick(g, &[0.5, 2.0, -3.0, 0.25, 1e-3, 1e4]),
    }
}

fn bound_pair(g: &mut Gen) -> (f64, f64) {
    let inf = f64::INFINITY;
    match g.below(10) {
        0 => (-inf, inf),
        1 => (0.0, inf),
        2 => (-inf, value(g)),
        3 => {
            let v = value(g);
            (v, v)
        }
        4 => (value(g), inf),
        5 => (pick(g, &[-1e300, -2.0, 0.0]), pick(g, &[3.0, 1e300])),
        6 => (pick(g, &[1.0, 2.0]), pick(g, &[1.0, 2.0])),
        _ => (0.0, pick(g, &[1.0, 4.0, 10.0])),
    }
}

/// A random LP: dense, sparse, without rows or columns, with duplicate or
/// almost identical columns and rows, extreme values, infinite bounds,
/// stored column- or row-wise.
fn random_lp(g: &mut Gen) -> HighsLp {
    let (nr, nc) = match g.below(10) {
        0 => (0, g.below(6) as usize),
        1 => (g.below(6) as usize, 0),
        2 => (0, 0),
        3..=6 => (1 + g.below(12) as usize, 1 + g.below(12) as usize),
        _ => (5 + g.below(60) as usize, 5 + g.below(60) as usize),
    };
    let density = pick(g, &[1.0, 0.5, 0.2, 0.05, 0.0]);
    let mut a = vec![vec![0.0; nc]; nr];
    for row in a.iter_mut() {
        for v in row.iter_mut() {
            if (g.below(1000) as f64) < density * 1000.0 {
                let x = value(g);
                *v = if x == 0.0 { 1.0 } else { x };
            }
        }
    }
    // Duplicate and almost identical columns and rows.
    if nc >= 2 && g.coin(30) {
        let (s, d) = (g.below(nc as u64) as usize, g.below(nc as u64) as usize);
        let f = pick(g, &[1.0, 1.0 + 1e-10, 1.0 + 3e-9]);
        for row in a.iter_mut() {
            row[d] = row[s] * f;
        }
    }
    if nr >= 2 && g.coin(30) {
        let (s, d) = (g.below(nr as u64) as usize, g.below(nr as u64) as usize);
        a[d] = a[s].clone();
    }
    // A dense row.
    if nr >= 3 && nc >= 11 && g.coin(20) {
        let i = g.below(nr as u64) as usize;
        for v in a[i].iter_mut() {
            *v = pick(g, &[1.0, 2.0]);
        }
    }
    let shared = value(g);
    let cost: Vec<f64> = (0..nc).map(|_| if g.coin(30) { shared } else { value(g) }).collect();
    let (cl, cu): (Vec<f64>, Vec<f64>) = (0..nc).map(|_| bound_pair(g)).unzip();
    let (rl, ru): (Vec<f64>, Vec<f64>) = (0..nr).map(|_| bound_pair(g)).unzip();
    let lp = lp_from_rows(&a, cost, cl, cu, rl, ru);
    if g.coin(25) {
        rowwise(&lp)
    } else {
        lp
    }
}

/// Every model in `check/instances` that the port's readers read (MIPs
/// and QPs by their LP).
#[test]
fn solver_select_features_on_instances_match() {
    use highs_rust::io::filereader::Filereader;
    use highs_rust::model::highs_model::HighsModel;
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../upstream/HiGHS/check/instances");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().map(|e| e == "mps" || e == "lp").unwrap_or(false))
        .collect();
    files.sort();
    let quiet = HighsOptions::new();
    quiet.output_flag.set(false);
    let mut t = Tally::default();
    let mut excluded = Vec::new();
    let mut choices = std::collections::BTreeMap::new();
    for (case, f) in files.iter().enumerate() {
        let path = f.to_str().unwrap().as_bytes().to_vec();
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        let mut model = HighsModel::default();
        let Some(mut reader) = Filereader::get_filereader(&quiet.log_options, &path) else {
            excluded.push(format!("{name}: no reader"));
            continue;
        };
        let _ = reader.read_model_from_file(&quiet, &path, &mut model);
        let mut lp = model.lp_;
        lp.set_matrix_dimensions();
        lp.a_matrix_.ensure_colwise();
        if lp.a_matrix_.start_.len() != lp.num_col_ as usize + 1 {
            excluded.push(format!("{name}: not read"));
            continue;
        }
        for s in 1..=8 {
            *choices.entry(format!("strategy {s}: {:?}", select_solver(&lp, s))).or_insert(0u64) += 1;
        }
        let row = rowwise(&lp);
        check_features("features of instances", case as u64, &[
            FCase { lp, strategies: ALL_STRATEGIES.to_vec(), features: true },
            FCase { lp: row, strategies: ALL_STRATEGIES.to_vec(), features: true },
        ]);
        t.cases += 1;
    }
    t.report("solver selection on the instance models");
    eprintln!("    excluded: {}", excluded.join("; "));
    eprintln!("    choices: {choices:?}");
}

/// Random LPs, in batches.
#[test]
fn solver_select_features_random_match() {
    let mut g = Gen::new(0x7373_6672);
    let mut t = Tally::default();
    for case in 0..n(2000) {
        let cases: Vec<FCase> =
            (0..8).map(|_| FCase { lp: random_lp(&mut g), strategies: ALL_STRATEGIES.to_vec(), features: true }).collect();
        check_features("features of random LPs", case, &cases);
        t.cases += cases.len() as u64;
    }
    t.report("solver selection on random LPs");
}

/// An LP whose matrix says it has `nnz` nonzeros (`numNz()`) without
/// holding them: the matrix has no columns and `start_ = [nnz]`, so the
/// features count the nonzeros but find no entries (`have_matrix` is
/// false unless the LP has no columns). `cost`, `col`, `row` are the LP's
/// vectors (empty for strategy 1, which reads only the sizes).
fn forged_lp(num_col: usize, num_row: usize, nnz: HighsInt, cost: Vec<f64>, col: (Vec<f64>, Vec<f64>), row: (Vec<f64>, Vec<f64>)) -> HighsLp {
    let mut lp = HighsLp::default();
    lp.num_col_ = num_col as HighsInt;
    lp.num_row_ = num_row as HighsInt;
    lp.col_cost_ = cost;
    lp.col_lower_ = col.0;
    lp.col_upper_ = col.1;
    lp.row_lower_ = row.0;
    lp.row_upper_ = row.1;
    lp.a_matrix_.num_col_ = 0;
    lp.a_matrix_.num_row_ = num_row as HighsInt;
    lp.a_matrix_.start_ = vec![nnz];
    lp
}

/// Deterministic edges of `selectSolver`: below `min_num_nz` (30808) and at
/// it, no constraints, no nonzeros, no columns, the heuristic's large,
/// very large, dense and ill-conditioned cases.
#[test]
fn solver_select_edges_match() {
    let inf = f64::INFINITY;
    let mut t = Tally::default();
    let mut cases = Vec::new();
    let all = ALL_STRATEGIES.to_vec();
    for nnz in [0, 1, 30807, 30808, 30809, 500000, 500001, 5000000, 5000001] {
        for (nc, nr) in [(0, 0), (0, 10), (10, 0), (1, 1), (100, 100), (2000, 3000), (40000, 1)] {
            let lp = forged_lp(nc, nr, nnz, vec![1.0; nc], (vec![0.0; nc], vec![inf; nc]), (vec![-inf; nr], vec![1.0; nr]));
            cases.push(FCase { lp, strategies: all.clone(), features: true });
        }
    }
    // Ill-conditioned: a real matrix with a ratio above 1e8, and rhs too.
    for (lo, hi, rhs) in [(1e-5, 1e4, 1.0), (1.0, 1.0, 1e9), (1e-9, 1.0, 1e-9)] {
        let a = vec![vec![lo, hi, 1.0], vec![1.0, 0.0, hi]];
        let lp = lp_from_rows(&a, vec![1.0, 2.0, 3.0], vec![0.0; 3], vec![1.0; 3], vec![-inf, 1.0], vec![rhs, 2.0]);
        cases.push(FCase { lp, strategies: all.clone(), features: true });
    }
    // Dense rows: one row of 100 entries among 99 rows of one.
    let mut a = vec![vec![0.0; 100]; 100];
    for (i, row) in a.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    a[7] = vec![1.0; 100];
    let lp = lp_from_rows(&a, vec![1.0; 100], vec![0.0; 100], vec![1.0; 100], vec![-inf; 100], vec![1.0; 100]);
    cases.push(FCase { lp: rowwise(&lp), strategies: all.clone(), features: true });
    cases.push(FCase { lp, strategies: all.clone(), features: true });
    // Empty LPs and LPs with a zero matrix.
    let lp = lp_from_rows(&[], vec![], vec![], vec![], vec![], vec![]);
    cases.push(FCase { lp, strategies: all.clone(), features: true });
    let lp = lp_from_rows(&[vec![0.0, 0.0]], vec![0.0, -0.0], vec![-inf, 0.0], vec![inf, 0.0], vec![1.0], vec![1.0]);
    cases.push(FCase { lp, strategies: all.clone(), features: true });
    for (k, c) in cases.chunks(4).enumerate() {
        check_features("selectSolver edges", k as u64, c);
        t.cases += c.len() as u64;
    }
    t.report("selectSolver edges");
}

// ---------------------------------------------------------------------
// The model tables and their trees

fn dump_model_table(o: &mut Dump, name: &str, m: &HighsSolverSelectModel) {
    let n = m.left.len();
    let ll = |v: &[HighsInt]| v.iter().map(|&x| x as i64).collect::<Vec<i64>>();
    o.i(&format!("{name}.num_solver"), m.num_solver as i64);
    o.vi(&format!("{name}.solver"), &m.solver.iter().map(|&s| s as i64).collect::<Vec<i64>>());
    o.vd(&format!("{name}.initial"), m.initial);
    o.d(&format!("{name}.learning_rate"), m.learning_rate);
    o.i(&format!("{name}.num_tree"), m.num_tree as i64);
    o.vi(&format!("{name}.root"), &ll(m.root));
    o.i(&format!("{name}.num_node"), n as i64);
    o.vi(&format!("{name}.left"), &ll(m.left));
    o.vi(&format!("{name}.right"), &ll(m.right));
    o.vi(&format!("{name}.feature"), &ll(m.feature));
    o.vd(&format!("{name}.threshold"), m.threshold);
    o.vd(&format!("{name}.value"), m.value);
    o.d(&format!("{name}.min_num_nz"), m.min_num_nz);
}

/// The generated tables equal the header's, bit for bit.
#[test]
fn solver_select_model_tables_match() {
    let cpp = run(2, &Prog::default());
    let mut o = Dump::default();
    dump_model_table(&mut o, "s1", s1_model());
    dump_model_table(&mut o, "s2", s2_model());
    compare("model tables", 0, &cpp, &o.s);
    eprintln!("    tables identical: {} bytes of dump", cpp.len());
}

/// The thresholds of the nodes that split on `feature`.
fn thresholds(m: &HighsSolverSelectModel, feature: usize) -> Vec<f64> {
    (0..m.left.len()).filter(|&k| m.left[k] >= 0 && m.feature[k] as usize == feature).map(|k| m.threshold[k]).collect()
}

/// A value near one of the thresholds (just below, at, just above, or
/// rounded to an integer), or anywhere in `[lo, hi]` (log-uniform).
fn near(g: &mut Gen, th: &[f64], lo: f64, hi: f64) -> f64 {
    if th.is_empty() || g.coin(25) {
        let e = lo.max(1e-12).ln() + (hi.ln() - lo.max(1e-12).ln()) * (g.below(1_000_000) as f64 / 1e6);
        return e.exp().clamp(lo, hi);
    }
    let t = pick(g, th);
    let v = match g.below(6) {
        0 => t,
        1 => t.floor(),
        2 => t.ceil(),
        3 => t * (1.0 - 1e-7),
        4 => t * (1.0 + 1e-7),
        _ => t + pick(g, &[-1.0, 1.0, 0.5]),
    };
    v.clamp(lo, hi)
}

/// Leaves of `m` reached by `f`, added to `seen`.
fn leaves(m: &HighsSolverSelectModel, f: &HighsLpFeatures, seen: &mut BTreeSet<usize>) {
    for s in 0..m.num_solver {
        for t in 0..m.num_tree {
            seen.insert(model_leaf(m, s, t, f));
        }
    }
}

fn num_leaves(m: &HighsSolverSelectModel) -> usize {
    m.left.iter().filter(|&&l| l < 0).count()
}

/// Bounds and values for `n` entries: a share `fixed` equal (l = u), a
/// share `no_upper` without upper bound, values spread over `ratio`
/// orders, a share `same` repeated.
fn vectors(g: &mut Gen, n: usize, fixed: f64, no_upper: f64, ratio: f64, same: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let inf = f64::INFINITY;
    let mut values = Vec::with_capacity(n);
    let mut lower = Vec::with_capacity(n);
    let mut upper = Vec::with_capacity(n);
    let repeated = 1.0 + g.below(7) as f64;
    for _ in 0..n {
        let u = g.below(1_000_000) as f64 / 1e6;
        let v = if (g.below(1_000_000) as f64 / 1e6) < same { repeated } else { 10f64.powf(u * ratio) * if g.coin(50) { 1.0 } else { -1.0 } };
        values.push(v);
        let r = g.below(1_000_000) as f64 / 1e6;
        if r < fixed {
            lower.push(v);
            upper.push(v);
        } else if r < fixed + no_upper {
            lower.push(if g.coin(50) { 0.0 } else { -inf });
            upper.push(inf);
        } else {
            lower.push(if g.coin(30) { -inf } else { v - 1.0 });
            upper.push(v);
        }
    }
    (values, lower, upper)
}

/// The trees of both models evaluated through `selectSolver` (`evaluateModel`
/// is `static` in the reference): strategy 1 on LPs of any size (only the
/// sizes are read), strategy 2 on LPs whose features are set near the
/// trees' thresholds, with the nonzeros counted but not stored, or stored
/// in a real matrix. The leaves reached are counted on the port.
#[test]
fn solver_select_trees_match() {
    let mut g = Gen::new(0x7373_7472);
    let mut t = Tally::default();
    let (m1, m2) = (s1_model(), s2_model());
    let th_row = thresholds(m1, 0);
    let th_col = thresholds(m1, 1);
    let th_nz = thresholds(m1, 2);
    let mut seen1 = BTreeSet::new();
    let mut seen2 = BTreeSet::new();
    let mut choices = std::collections::BTreeMap::new();
    // Strategy 1 (and 7, 8: sizes only).
    for case in 0..n(400) {
        let mut cases = Vec::new();
        for _ in 0..50 {
            let nr = near(&mut g, &th_row, 0.0, 2e8) as usize;
            let nc = near(&mut g, &th_col, 0.0, 2e8) as usize;
            let nnz = near(&mut g, &th_nz, 0.0, 2e9).max(30808.0) as HighsInt;
            let lp = forged_lp(nc, nr, nnz, vec![], (vec![], vec![]), (vec![], vec![]));
            let f = HighsLpFeatures { num_row: nr as f64, num_col: nc as f64, num_nz: nnz as f64, ..HighsLpFeatures::default() };
            leaves(m1, &f, &mut seen1);
            *choices.entry(format!("strategy 1: {:?}", select_solver(&lp, 1))).or_insert(0u64) += 1;
            cases.push(FCase { lp, strategies: vec![1, 7, 8], features: false });
        }
        check_features("trees of strategy 1", case, &cases);
        t.cases += cases.len() as u64;
    }
    // Strategy 2: features near the thresholds.
    let th = |k: usize| thresholds(m2, k);
    let (th_eq, th_noup, th_dens, th_avgc, th_avgr, th_objr, th_rhsr, th_iobj, th_irhs) = (th(4), th(8), th(26), th(27), th(28), th(18), th(19), th(15), th(16));
    let (th_ident, th_ratio, th_dense) = (th(14), th(17), th(29));
    for case in 0..n(300) {
        let mut cases = Vec::new();
        for k in 0..10 {
            let nr = (near(&mut g, &[], 1.0, 4000.0) as usize).max(1);
            let nc = (near(&mut g, &[], 1.0, 4000.0) as usize).max(1);
            // the nonzeros from a density, or an average per column or row
            let nnz = match g.below(3) {
                0 => near(&mut g, &th_dens, 1e-6, 1.0) * nr as f64 * nc as f64,
                1 => near(&mut g, &th_avgc, 1.0, 1e4) * nc as f64,
                _ => near(&mut g, &th_avgr, 1.0, 1e4) * nr as f64,
            }
            .clamp(30808.0, 2e9) as HighsInt;
            let fixed_rows = near(&mut g, &th_eq, 0.0, 1.0);
            let no_upper = near(&mut g, &th_noup, 0.0, 1.0);
            let obj_ratio = near(&mut g, &th_objr, 1.0, 1e12).log10();
            let rhs_ratio = near(&mut g, &th_rhsr, 1.0, 1e21).log10();
            let same_obj = near(&mut g, &th_iobj, 0.0, 1.0);
            let same_rhs = near(&mut g, &th_irhs, 0.0, 1.0);
            let fixed_cols = g.below(10) as f64 / 40.0;
            let (cost, cl, cu) = vectors(&mut g, nc, fixed_cols, no_upper, obj_ratio, same_obj);
            let no_upper_rows = g.below(10) as f64 / 20.0;
            let (_, rl, ru) = vectors(&mut g, nr, fixed_rows, no_upper_rows, rhs_ratio, same_rhs);
            let lp = if k < 5 {
                forged_lp(nc, nr, nnz, cost, (cl, cu), (rl, ru))
            } else {
                // A real matrix of at least min_num_nz entries: rows of
                // `mean` entries and a share of dense rows (more than ten
                // times the mean), values almost identical in a share and
                // spread over a ratio otherwise.
                let nr = (near(&mut g, &[], 100.0, 4000.0) as usize).max(100);
                let mean = 30808 / nr + 1 + g.below(3) as usize;
                let dense_share = near(&mut g, &th_dense, 0.0, 0.03);
                let num_dense = (dense_share * nr as f64).round() as usize;
                let dense_len = ((10 * mean) as f64 / (1.0 - 10.0 * num_dense as f64 / nr as f64)).ceil() as usize + 2;
                let nc = dense_len.max(mean) + g.below(50) as usize;
                let identical = near(&mut g, &th_ident, 0.0, 1.0);
                let log_ratio = near(&mut g, &th_ratio, 1.0, 1e10).log10();
                let base = pick(&mut g, &[1.0, 3.5, 1e-3]);
                let (cost, cl, cu) = vectors(&mut g, nc, 0.05, no_upper, obj_ratio, same_obj);
                let (_, rl, ru) = vectors(&mut g, nr, fixed_rows, 0.1, rhs_ratio, same_rhs);
                let mut cols: Vec<Vec<(HighsInt, f64)>> = vec![Vec::new(); nc];
                for i in 0..nr {
                    let len = if i < num_dense { dense_len } else { mean };
                    let first = g.below(nc as u64) as usize;
                    for q in 0..len {
                        let u = g.below(1_000_000) as f64 / 1e6;
                        let v = if (g.below(1_000_000) as f64 / 1e6) < identical {
                            base * (1.0 + 1e-10 * g.below(4) as f64)
                        } else {
                            base * 10f64.powf(u * log_ratio)
                        };
                        cols[(first + q) % nc].push((i as HighsInt, v));
                    }
                }
                let mut lp = HighsLp::default();
                lp.num_col_ = nc as HighsInt;
                lp.num_row_ = nr as HighsInt;
                lp.col_cost_ = cost;
                lp.col_lower_ = cl;
                lp.col_upper_ = cu;
                lp.row_lower_ = rl;
                lp.row_upper_ = ru;
                lp.a_matrix_.start_ = vec![0];
                for col in cols {
                    for (i, v) in col {
                        lp.a_matrix_.index_.push(i);
                        lp.a_matrix_.value_.push(v);
                    }
                    lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
                }
                lp.set_matrix_dimensions();
                lp
            };
            let f = compute_lp_features(&lp);
            leaves(m2, &f, &mut seen2);
            *choices.entry(format!("strategy 2: {:?}", select_solver(&lp, 2))).or_insert(0u64) += 1;
            cases.push(FCase { lp, strategies: vec![2, 3], features: true });
        }
        check_features("trees of strategy 2", case, &cases);
        t.cases += cases.len() as u64;
    }
    t.report("fitted models through selectSolver");
    eprintln!("    leaves reached: strategy 1 {} of {}, strategy 2 {} of {}", seen1.len(), num_leaves(m1), seen2.len(), num_leaves(m2));
    eprintln!("    choices: {choices:?}");
}

// ---------------------------------------------------------------------
// Program 3: the extras API

#[test]
fn solver_select_external_api_match() {
    use HighsExtrasFeature::*;
    let cpp = run(3, &Prog::default());
    let mut o = Dump::default();
    let a = |f: &[HighsExtrasFeature]| HighsExternalApi::is_available(f) as i64;
    o.i("hipo", HighsExternalApi::is_available_hipo() as i64);
    o.i("amd", a(&[Amd]));
    o.i("blas", a(&[Blas]));
    o.i("metis", a(&[Metis]));
    o.i("rcm", a(&[Rcm]));
    o.i("qdldl", a(&[Qdldl]));
    o.i("pdqsort", a(&[Pdqsort]));
    o.i("zstr", a(&[Zstr]));
    o.i("zlib", a(&[Zlib]));
    o.i("cuda", a(&[Cuda]));
    let mut hp = HIPO.to_vec();
    hp.push(Pdqsort);
    o.i("hipo_pdqsort", a(&hp));
    o.i("pdqsort_zstr", a(&[Pdqsort, Zstr]));
    compare("isAvailable", 0, &cpp, &o.s);
    eprintln!("    isAvailable: {}", String::from_utf8_lossy(&cpp));
}

// ---------------------------------------------------------------------
// Program 4: highs::parallel with one thread

/// A task program (see `run_task` in the shim).
#[derive(Clone, Default)]
struct TaskProg {
    tasks: Vec<Vec<i64>>,
}

fn encode_tasks(p: &mut Prog, prog: &TaskProg) {
    p.i(prog.tasks.len() as i64);
    for ops in &prog.tasks {
        p.i(ops.len() as i64);
        for &v in ops {
            p.i(v);
        }
    }
}

fn run_task<'a>(d: &mut WorkerDeque<'a>, prog: &'a TaskProg, k: usize, trace: &'a RefCell<Vec<i64>>) {
    let tg = TaskGroup::new(d);
    let ops = &prog.tasks[k];
    let mut p = 0;
    while p < ops.len() {
        let code = ops[p];
        p += 1;
        match code {
            0 => {
                trace.borrow_mut().push(ops[p]);
                p += 1;
            }
            1 => {
                let j = ops[p] as usize;
                p += 1;
                tg.spawn(d, move |d: &mut WorkerDeque<'a>| run_task(d, prog, j, trace));
            }
            2 => tg.sync(d),
            3 => tg.task_wait(d),
            4 => tg.cancel(d),
            5 => {
                let (s, e, g) = (ops[p] as HighsInt, ops[p + 1] as HighsInt, ops[p + 2] as HighsInt);
                p += 3;
                for_each(
                    s,
                    e,
                    |start, end| {
                        let mut t = trace.borrow_mut();
                        t.push(-1);
                        t.push(start as i64);
                        t.push(end as i64);
                    },
                    g,
                );
            }
            6 => {
                let j = ops[p] as usize;
                p += 1;
                spawn(d, move |d: &mut WorkerDeque<'a>| run_task(d, prog, j, trace));
            }
            7 => sync(d),
            8 => trace.borrow_mut().push(1000000 + d.current_head() as i64),
            _ => {
                let j = ops[p] as usize;
                p += 1;
                run_task(d, prog, j, trace);
            }
        }
    }
    // ~TaskGroup
    tg.finish(d);
}

fn run_tasks_port(prog: &TaskProg) -> Dump {
    parallel::initialize_scheduler(1);
    let mut o = Dump::default();
    let trace = RefCell::new(Vec::new());
    o.i("num_threads", parallel::num_threads() as i64);
    o.i("thread_num", parallel::thread_num() as i64);
    o.i("head", parallel::current_head() as i64);
    with_worker_deque(|d| run_task(d, prog, 0, &trace));
    o.i("head", parallel::current_head() as i64);
    o.vi("trace", &trace.into_inner());
    o
}

fn check_tasks(what: &str, case: u64, prog: &TaskProg) -> usize {
    let mut p = Prog::default();
    encode_tasks(&mut p, prog);
    let cpp = run(4, &p);
    let rust = run_tasks_port(prog);
    compare(what, case, &cpp, &rust.s);
    rust.s.len()
}

/// `for_each` chunk boundaries and order for many (start, end, grain).
#[test]
fn parallel_serial_for_each_match() {
    let mut g = Gen::new(0x7073_6665);
    let mut t = Tally::default();
    let mut triples = 0u64;
    for case in 0..n(200) {
        let mut ops = Vec::new();
        for _ in 0..20 {
            let start = g.range_i64(-60, 60);
            let len = match g.below(6) {
                0 => g.range_i64(-5, 2),
                1..=3 => g.range_i64(0, 100),
                4 => g.range_i64(100, 3000),
                _ => g.range_i64(0, 20),
            };
            let grain = match g.below(4) {
                0 => 1,
                1 => g.range_i64(1, 10),
                2 => g.range_i64(1, 200),
                _ => g.range_i64(1, 5000),
            };
            ops.extend([5, start, start + len, grain]);
            ops.extend([8]);
            triples += 1;
        }
        let prog = TaskProg { tasks: vec![ops] };
        check_tasks("for_each", case, &prog);
        t.cases += 1;
    }
    // Large ranges with grain 1, and extreme starts.
    let fixed = TaskProg {
        tasks: vec![vec![5, 0, 20000, 1, 5, -100000, 100000, 1000, 5, 1 << 29, (1 << 29) + 777, 3, 5, -(1 << 29), -(1 << 29) + 999, 7, 5, 7, 7, 1, 5, 9, 2, 1]],
    };
    check_tasks("for_each fixed", 0, &fixed);
    t.cases += 1;
    t.report(&format!("for_each programs ({triples} random ranges)"));
}

/// Random task programs: nested task groups, spawns and syncs (of the
/// group and plain), taskWait, cancel, for_each inside tasks, inline calls,
/// the deque head.
fn gen_task_prog(g: &mut Gen) -> TaskProg {
    let num_task = 2 + g.below(7) as usize;
    let mut tasks = Vec::new();
    for k in 0..num_task {
        let mut ops = Vec::new();
        let mut pending = 0;
        let mut spawns = 0;
        let len = g.below(14);
        for q in 0..len {
            let later = k + 1 < num_task;
            match g.below(12) {
                0 | 1 => ops.extend([0, (k * 100 + q as usize) as i64]),
                2 | 3 if later && spawns < 3 => {
                    let j = k + 1 + g.below((num_task - k - 1) as u64) as usize;
                    ops.extend([if g.coin(70) { 1 } else { 6 }, j as i64]);
                    pending += 1;
                    spawns += 1;
                }
                4 | 5 if pending > 0 => {
                    ops.push(if g.coin(70) { 2 } else { 7 });
                    pending -= 1;
                }
                6 => {
                    ops.push(3);
                    pending = 0;
                }
                7 => ops.push(4),
                8 => {
                    let s = g.range_i64(-5, 20);
                    ops.extend([5, s, s + g.range_i64(0, 30), g.range_i64(1, 6)]);
                }
                9 => ops.push(8),
                10 if later && g.coin(50) => {
                    let j = k + 1 + g.below((num_task - k - 1) as u64) as usize;
                    ops.extend([9, j as i64]);
                }
                _ => ops.extend([0, -(k as i64) - 1]),
            }
        }
        tasks.push(ops);
    }
    TaskProg { tasks }
}

/// Spawn/sync order with nested task groups.
#[test]
fn parallel_serial_task_groups_match() {
    let mut g = Gen::new(0x7073_7467);
    let mut t = Tally::default();
    let mut bytes = 0;
    for case in 0..n(1500) {
        let prog = gen_task_prog(&mut g);
        bytes += check_tasks("task groups", case, &prog);
        t.cases += 1;
    }
    t.report(&format!("task group programs ({} KiB of traces)", bytes >> 10));
}

/// More than `kTaskArraySize` (8192) tasks on the deque: the excess runs at
/// its spawn, and its sync only pops; nested groups and syncs inside the
/// overflown region; then the head back at zero.
#[test]
fn parallel_serial_overflow_match() {
    let mut t = Tally::default();
    for (case, (num, inner)) in [(8191i64, false), (8192, false), (8193, true), (8300, true), (9000, false)].into_iter().enumerate() {
        let mut root = Vec::new();
        for _ in 0..num {
            root.extend([1, 1]);
        }
        root.extend([8, 1, 2, 8, 2, 8, 6, 1, 7, 8, 5, 0, 40, 3, 8, 3, 8]);
        let task1 = if inner { vec![8, 1, 2, 8, 2, 0, 7] } else { vec![0, 7, 8] };
        let task2 = vec![0, 9, 8];
        let prog = TaskProg { tasks: vec![root, task1, task2] };
        check_tasks("overflow", case as u64, &prog);
        t.cases += 1;
    }
    let _ = scale();
    t.report("overflowing deque");
}
